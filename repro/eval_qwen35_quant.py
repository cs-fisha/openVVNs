#!/usr/bin/env python3
"""Evaluate Qwen3-VL with optional in-memory ViT channel ablation.

Mirrors `eval_qwen25vl_ablation.py` for Qwen3-VL family. Sites are named
`qwen3vit_attn_q/k/v/out` and `qwen3vit_mlp_fc1/fc2`, matching the keys produced
by `detect_qwen3vl_vit.py`.
"""

import argparse
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from PIL import Image, ImageFilter
from transformers import AutoModelForImageTextToText, AutoProcessor

from eval_error_utils import add_run_status, exit_if_generation_errors, generation_error

try:
    from ft_qwen35.packed_int4_vvn import load_packed_artifact
except ImportError:
    load_packed_artifact = None
from ft_qwen35.quantize_qwen35_vision import (
    apply_vision_quantization, assert_matched_protection_budget, load_selection,
)


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def _maybe_shrink_image(image: Image.Image, max_pixels: int) -> Image.Image:
    if max_pixels <= 0:
        return image
    w, h = image.size
    if w * h <= max_pixels:
        return image
    scale = math.sqrt(max_pixels / float(w * h))
    return image.resize((max(28, int(w * scale)), max(28, int(h * scale))), Image.BICUBIC)


def _blank_like(image: Image.Image) -> Image.Image:
    return Image.new("RGB", image.size, color=(0, 0, 0))


def _blur_image(image: Image.Image, radius: float = 24.0) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(radius=radius))


def _patch_shuffle(image: Image.Image, patch: int = 56, seed: int = 0) -> Image.Image:
    width, height = image.size
    nx = max(1, width // patch); ny = max(1, height // patch)
    if nx * ny <= 1:
        return image
    pw, ph = width // nx, height // ny
    tiles = [image.crop((i * pw, j * ph, (i + 1) * pw, (j + 1) * ph)) for j in range(ny) for i in range(nx)]
    rng = random.Random(seed); rng.shuffle(tiles)
    out = Image.new("RGB", (nx * pw, ny * ph)); k = 0
    for j in range(ny):
        for i in range(nx):
            out.paste(tiles[k], (i * pw, j * ph)); k += 1
    return out


def _zero_rows(weight: torch.Tensor, indices: List[int]) -> None:
    if indices:
        idx = torch.as_tensor(sorted(set(indices)), dtype=torch.long, device=weight.device)
        weight.data.index_fill_(0, idx, 0)


def _zero_cols(weight: torch.Tensor, indices: List[int]) -> None:
    if indices:
        idx = torch.as_tensor(sorted(set(indices)), dtype=torch.long, device=weight.device)
        weight.data.index_fill_(1, idx, 0)


def _valid_indices(indices: Iterable[int], dim: int) -> List[int]:
    return sorted({int(i) for i in indices if 0 <= int(i) < dim})


def _zero_rows_count(weight: torch.Tensor, indices: Iterable[int]) -> int:
    idxs = _valid_indices(indices, int(weight.shape[0]))
    if idxs:
        idx = torch.as_tensor(idxs, dtype=torch.long, device=weight.device)
        weight.data.index_fill_(0, idx, 0)
    return len(idxs)


def _zero_cols_count(weight: torch.Tensor, indices: Iterable[int]) -> int:
    idxs = _valid_indices(indices, int(weight.shape[1]))
    if idxs:
        idx = torch.as_tensor(idxs, dtype=torch.long, device=weight.device)
        weight.data.index_fill_(1, idx, 0)
    return len(idxs)


def apply_qwen35_lm_ablation(model, neurons_json: Dict[str, Any]) -> Dict[str, Any]:
    """Zero selected Qwen3.5 LM channels in-place.

    The detector records q/k/v/up output channels and o/down input channels.
    Indices are applied directly to the actual projection dimensions.
    """
    selected = neurons_json.get("selected", neurons_json)
    layers = model.model.language_model.layers
    acts = (
        "attn_q", "attn_k", "attn_v", "attn_o",
        "lin_attn_qkv", "lin_attn_z", "lin_attn_a", "lin_attn_b", "lin_attn_out",
        "fwd_gate", "fwd_up", "fwd_down",
    )
    requested = {act: 0 for act in acts}
    applied = {act: 0 for act in acts}
    with torch.no_grad():
        for layer_idx, layer in enumerate(layers):
            key = str(layer_idx)
            for act in acts:
                requested[act] += len(selected.get(act, {}).get(key, []))
            if hasattr(layer, "self_attn"):
                attn = layer.self_attn
                applied["attn_q"] += _zero_rows_count(attn.q_proj.weight, selected.get("attn_q", {}).get(key, []))
                applied["attn_k"] += _zero_rows_count(attn.k_proj.weight, selected.get("attn_k", {}).get(key, []))
                applied["attn_v"] += _zero_rows_count(attn.v_proj.weight, selected.get("attn_v", {}).get(key, []))
                applied["attn_o"] += _zero_cols_count(attn.o_proj.weight, selected.get("attn_o", {}).get(key, []))
                applied["lin_attn_qkv"] += _zero_rows_count(
                    attn.q_proj.weight, selected.get("lin_attn_qkv", {}).get(key, [])
                )
                applied["lin_attn_out"] += _zero_cols_count(
                    attn.o_proj.weight, selected.get("lin_attn_out", {}).get(key, [])
                )
            if hasattr(layer, "linear_attn"):
                attn = layer.linear_attn
                applied["lin_attn_qkv"] += _zero_rows_count(
                    attn.in_proj_qkv.weight, selected.get("lin_attn_qkv", {}).get(key, [])
                )
                applied["lin_attn_z"] += _zero_rows_count(
                    attn.in_proj_z.weight, selected.get("lin_attn_z", {}).get(key, [])
                )
                applied["lin_attn_a"] += _zero_rows_count(
                    attn.in_proj_a.weight, selected.get("lin_attn_a", {}).get(key, [])
                )
                applied["lin_attn_b"] += _zero_rows_count(
                    attn.in_proj_b.weight, selected.get("lin_attn_b", {}).get(key, [])
                )
                applied["lin_attn_out"] += _zero_cols_count(
                    attn.out_proj.weight, selected.get("lin_attn_out", {}).get(key, [])
                )
            if hasattr(layer, "mlp"):
                mlp = layer.mlp
                if hasattr(mlp, "gate_proj"):
                    applied["fwd_gate"] += _zero_rows_count(mlp.gate_proj.weight, selected.get("fwd_gate", {}).get(key, []))
                applied["fwd_up"] += _zero_rows_count(mlp.up_proj.weight, selected.get("fwd_up", {}).get(key, []))
                applied["fwd_down"] += _zero_cols_count(mlp.down_proj.weight, selected.get("fwd_down", {}).get(key, []))
    return {
        "requested_by_act": requested,
        "applied_by_act": applied,
        "requested_total": int(sum(requested.values())),
        "applied_total": int(sum(applied.values())),
    }


def _get_visual_model(model):
    if hasattr(model, "visual"):
        return model.visual
    nested = getattr(model, "model", None)
    if nested is not None and hasattr(nested, "visual"):
        return nested.visual
    raise AttributeError("Qwen3-VL model has no visual module at .visual or .model.visual")


def apply_qwen3vit_ablation(model, vit_json: Dict[str, Any]) -> int:
    selected = vit_json["selected"]
    blocks = _get_visual_model(model).blocks
    total = 0
    with torch.no_grad():
        for site, layers in selected.items():
            for layer_key, indices in layers.items():
                if not indices:
                    continue
                rows = [int(i) for i in indices]
                layer_idx = int(layer_key)
                block = blocks[layer_idx]
                if site == "qwen3vit_attn_q":
                    w = block.attn.qkv.weight; third = w.shape[0] // 3
                    _zero_rows(w[:third, :], rows)
                    if block.attn.qkv.bias is not None:
                        block.attn.qkv.bias.data[rows] = 0
                elif site == "qwen3vit_attn_k":
                    w = block.attn.qkv.weight; third = w.shape[0] // 3
                    _zero_rows(w[third:2 * third, :], rows)
                    if block.attn.qkv.bias is not None:
                        block.attn.qkv.bias.data[third + torch.as_tensor(rows, dtype=torch.long)] = 0
                elif site == "qwen3vit_attn_v":
                    w = block.attn.qkv.weight; third = w.shape[0] // 3
                    _zero_rows(w[2 * third:, :], rows)
                    if block.attn.qkv.bias is not None:
                        block.attn.qkv.bias.data[2 * third + torch.as_tensor(rows, dtype=torch.long)] = 0
                elif site == "qwen3vit_attn_out":
                    _zero_cols(block.attn.proj.weight, rows)
                elif site == "qwen3vit_mlp_fc1":
                    _zero_rows(block.mlp.linear_fc1.weight, rows)
                    if block.mlp.linear_fc1.bias is not None:
                        block.mlp.linear_fc1.bias.data[rows] = 0
                elif site == "qwen3vit_mlp_fc2":
                    _zero_rows(block.mlp.linear_fc2.weight, rows)
                    if block.mlp.linear_fc2.bias is not None:
                        block.mlp.linear_fc2.bias.data[rows] = 0
                else:
                    raise ValueError(f"unknown Qwen3-VL ViT site: {site}")
                total += len(indices)
    return total


def _scale_last_dim(tensor: torch.Tensor, indices: List[int], factor: float, offset: int = 0) -> torch.Tensor:
    if not indices or factor == 1.0:
        return tensor
    idx = torch.as_tensor([offset + int(i) for i in sorted(set(indices))], dtype=torch.long, device=tensor.device)
    scaled = tensor.clone()
    scaled.index_copy_(-1, idx, tensor.index_select(-1, idx) * factor)
    return scaled


def install_qwen3vit_activation_scaling(model, vit_json: Dict[str, Any], factor: float) -> Tuple[int, List[Any]]:
    selected = vit_json["selected"]
    blocks = _get_visual_model(model).blocks
    handles: List[Any] = []
    total = 0

    def qkv_hook(layer_selected: Dict[str, List[int]]):
        def hook(module, _inputs, output):
            values = output[0] if isinstance(output, tuple) else output
            hidden = module.out_features // 3
            scaled = values
            scaled = _scale_last_dim(scaled, layer_selected.get("qwen3vit_attn_q", []), factor, 0)
            scaled = _scale_last_dim(scaled, layer_selected.get("qwen3vit_attn_k", []), factor, hidden)
            scaled = _scale_last_dim(scaled, layer_selected.get("qwen3vit_attn_v", []), factor, 2 * hidden)
            if isinstance(output, tuple):
                return (scaled, *output[1:])
            return scaled

        return hook

    def in_hook(indices: List[int]):
        def hook(_module, inputs):
            return (_scale_last_dim(inputs[0], indices, factor), *inputs[1:])

        return hook

    def out_hook(indices: List[int]):
        def hook(_module, _inputs, output):
            values = output[0] if isinstance(output, tuple) else output
            scaled = _scale_last_dim(values, indices, factor)
            if isinstance(output, tuple):
                return (scaled, *output[1:])
            return scaled

        return hook

    by_layer: Dict[int, Dict[str, List[int]]] = {}
    for site, layers in selected.items():
        for layer_key, indices in layers.items():
            indices = [int(i) for i in indices]
            if not indices:
                continue
            by_layer.setdefault(int(layer_key), {})[site] = indices
            total += len(indices)

    for layer_idx, layer_selected in sorted(by_layer.items()):
        block = blocks[layer_idx]
        if any(site in layer_selected for site in ("qwen3vit_attn_q", "qwen3vit_attn_k", "qwen3vit_attn_v")):
            handles.append(block.attn.qkv.register_forward_hook(qkv_hook(layer_selected)))
        if "qwen3vit_attn_out" in layer_selected:
            handles.append(block.attn.proj.register_forward_pre_hook(in_hook(layer_selected["qwen3vit_attn_out"])))
        if "qwen3vit_mlp_fc1" in layer_selected:
            handles.append(block.mlp.linear_fc2.register_forward_pre_hook(in_hook(layer_selected["qwen3vit_mlp_fc1"])))
        if "qwen3vit_mlp_fc2" in layer_selected:
            handles.append(block.mlp.linear_fc2.register_forward_hook(out_hook(layer_selected["qwen3vit_mlp_fc2"])))

    return total, handles


def _health(text: str) -> Dict[str, Any]:
    stripped = text.strip()
    tokens = re.findall(r"\S+", stripped)
    repeated = len(tokens) >= 8 and len(set(tokens[-8:])) <= 2
    return {
        "chars": len(stripped),
        "words": len(tokens),
        "empty": len(stripped) == 0,
        "repeated_tail": repeated,
        "has_replacement_char": "�" in stripped,
    }


def _textvqa_probes(config_path: str, limit: int, short_prompt: bool) -> List[Dict[str, Any]]:
    cfg = _load_json(config_path)
    out = []
    for item in cfg["probes"][:limit]:
        prompt = item["prompt"]
        if short_prompt:
            question = item.get("source_question")
            if not question:
                marker = "Question:"
                idx = prompt.rfind(marker)
                question = prompt[idx + len(marker):].strip() if idx >= 0 else prompt.strip()
            prompt = (
                f"Question: {question}\n"
                "Reply with only the short answer in 1-3 words. "
                "Do not include any explanation. Do not repeat the question."
            )
        out.append({**item, "kind": "textvqa", "prompt": prompt})
    return out


def _text_probes() -> List[Dict[str, Any]]:
    return [
        {"name": "text_mmlu_easy", "kind": "text",
         "prompt": ("Q: Aesthetics deals with objects that are _____.\n"
                    "A. essential to our existence\nB. unimportant to most people\n"
                    "C. not essential to our existence\nD. rarely viewed\n"
                    "Answer strictly as: The final answer is [X]."), "image_path": None},
        {"name": "text_arithmetic", "kind": "text",
         "prompt": "Question: There are nine computers. Five more are installed each day for four days. How many computers are there now? Answer briefly.",
         "image_path": None},
        {"name": "text_instruction", "kind": "text",
         "prompt": "Write one concise sentence explaining why reading text in an image can require visual information.",
         "image_path": None},
    ]


def _build_inputs(processor, prompt: str, image_path: Optional[str], device,
                  blank_image: bool, image_transform: str, transform_seed: int,
                  wrong_image_path: Optional[str], max_pixels: int,
                  answer_prefix: str = "") -> Dict[str, Any]:
    if image_path:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if answer_prefix:
            text += answer_prefix
        if image_transform == "wrong" and wrong_image_path:
            image = _load_image(wrong_image_path)
        else:
            image = _load_image(image_path)
        if max_pixels > 0:
            image = _maybe_shrink_image(image, max_pixels)
        if blank_image:
            image = _blank_like(image)
        elif image_transform == "blur":
            image = _blur_image(image, radius=24.0)
        elif image_transform == "shuffle":
            image = _patch_shuffle(image, patch=56, seed=transform_seed)
        batch = processor(text=[text], images=[image], return_tensors="pt")
    else:
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if answer_prefix:
            text += answer_prefix
        batch = processor(text=[text], return_tensors="pt")
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/path/to/models/Qwen3-VL-8B-Instruct")
    parser.add_argument("--neurons_json", default="")
    parser.add_argument("--vit_json", default="")
    parser.add_argument("--vit_scale_json", default="")
    parser.add_argument("--vit_scale_factor", type=float, default=1.0)
    parser.add_argument("--blank_images", action="store_true")
    parser.add_argument("--textvqa_config", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--short_prompt", action="store_true")
    parser.add_argument("--image_transform", choices=["none", "blur", "shuffle", "wrong"], default="none")
    parser.add_argument("--transform_seed", type=int, default=0)
    parser.add_argument("--wrong_image_path", default="")
    parser.add_argument("--max_image_pixels", type=int, default=0)
    parser.add_argument("--skip_text_probes", action="store_true")
    parser.add_argument("--answer_prefix", default="")
    parser.add_argument("--log_every", type=int, default=1)
    parser.add_argument("--disable_thinking", action="store_true")
    parser.add_argument("--quant_strategy", choices=("base", "vvn", "random"))
    parser.add_argument("--packed_artifact", type=Path)
    parser.add_argument("--quant_bits", type=int, default=4)
    parser.add_argument("--quant_group_size", type=int, default=128)
    parser.add_argument("--quant_selection", default="")
    parser.add_argument("--quant_vvn_template", default="")
    parser.add_argument("--quant_protection_mapping", choices=("producer_only", "producer_consumer"), default="producer_consumer")
    args = parser.parse_args()
    if args.packed_artifact and not args.quant_strategy:
        parser.error("--packed_artifact requires --quant_strategy")
    if not args.packed_artifact and args.quant_strategy in {"vvn", "random"} and not args.quant_selection:
        parser.error("fake quantization with protection requires --quant_selection")
    if not args.packed_artifact and args.quant_strategy == "random" and not args.quant_vvn_template:
        parser.error("random fake quantization requires --quant_vvn_template")

    print(f"[eval-qwen3vl] loading {args.model_path}", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).to(torch.device(args.device))
    model.eval()

    vision_quantization: Dict[str, Any] = {}
    if args.packed_artifact:
        if load_packed_artifact is None:
            raise RuntimeError("packed INT4 runtime is unavailable")
        vision_quantization = load_packed_artifact(model, args.packed_artifact, args.device)
        vision_quantization.update({
            "strategy": args.quant_strategy,
            "packed_artifact": str(args.packed_artifact),
            "kernel": "aten._weight_int4pack_mm",
        })
        print(
            f"[eval-qwen3vl] loaded packed INT4 artifact={args.packed_artifact} "
            f"strategy={args.quant_strategy}",
            flush=True,
        )
    elif args.quant_strategy:
        selection = load_selection(args.quant_selection)
        if args.quant_strategy == "random":
            assert_matched_protection_budget(
                model, selection, load_selection(args.quant_vvn_template),
                protection_mapping=args.quant_protection_mapping, low_bits=args.quant_bits,
            )
        vision_quantization = apply_vision_quantization(
            model, selection, low_bits=args.quant_bits, group_size=args.quant_group_size,
            protection_mapping=args.quant_protection_mapping, quant_scheme="symmetric",
        )
        vision_quantization.update({"strategy": args.quant_strategy, "selection": args.quant_selection,
                                    "vvn_template": args.quant_vvn_template})

    ablated, ablated_count = False, 0
    lm_ablation: Dict[str, Any] = {}
    activation_handles: List[Any] = []
    if args.neurons_json:
        neurons = _load_json(args.neurons_json)
        lm_ablation = apply_qwen35_lm_ablation(model, neurons)
        ablated_count += int(lm_ablation["applied_total"])
        ablated = True
        print(f"[eval-qwen3vl] applied Qwen3.5 LM ablation {lm_ablation}", flush=True)
    if args.vit_json:
        vit = _load_json(args.vit_json)
        ablated_count += apply_qwen3vit_ablation(model, vit)
        ablated = True
        print(f"[eval-qwen3vl] applied Qwen3-VL ViT ablation channels={ablated_count}")
    if args.vit_scale_json:
        if args.vit_json:
            raise ValueError("--vit_scale_json is mutually exclusive with --vit_json")
        vit_scale = _load_json(args.vit_scale_json)
        ablated_count, activation_handles = install_qwen3vit_activation_scaling(model, vit_scale, args.vit_scale_factor)
        ablated = args.vit_scale_factor != 1.0
        print(
            "[eval-qwen3vl] installed Qwen3-VL ViT activation scaling "
            f"channels={ablated_count} factor={args.vit_scale_factor}",
            flush=True,
        )

    probes = ([] if args.skip_text_probes else _text_probes()) + _textvqa_probes(args.textvqa_config, args.limit, args.short_prompt)
    results = []
    generation_errors = []
    with torch.no_grad():
        for result_index, probe in enumerate(probes):
            inputs = generated = new_tokens = None
            try:
                inputs = _build_inputs(
                    processor, probe["prompt"], probe.get("image_path"), model.device,
                    blank_image=args.blank_images and probe.get("kind") == "textvqa",
                    image_transform=args.image_transform if probe.get("kind") == "textvqa" else "none",
                    transform_seed=args.transform_seed,
                    wrong_image_path=(args.wrong_image_path or None),
                    max_pixels=args.max_image_pixels,
                    answer_prefix=args.answer_prefix,
                )
                input_len = int(inputs["input_ids"].shape[1])
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=processor.tokenizer.eos_token_id,
                )
                new_tokens = generated[:, input_len:]
                text = processor.tokenizer.batch_decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            except Exception as exc:
                text, error = generation_error(exc, probe, result_index)
                generation_errors.append(error)
            row = {**probe, "generated": text, "health": _health(text)}
            results.append(row)
            if args.log_every <= 1 or result_index % args.log_every == 0 or result_index == len(probes) - 1:
                print(f"[eval-qwen3vl] {probe['name']} -> {text[:120]!r}", flush=True)
            del inputs, generated, new_tokens
            if torch.cuda.is_available() and str(model.device).startswith("cuda"):
                torch.cuda.empty_cache()

    summary = {
        "model_path": args.model_path,
        "neurons_json": args.neurons_json,
        "lm_ablation": lm_ablation,
        "vit_json": args.vit_json,
        "vit_scale_json": args.vit_scale_json,
        "vit_scale_factor": args.vit_scale_factor,
        "ablated": ablated,
        "ablated_count": ablated_count,
        "blank_images": args.blank_images,
        "image_transform": args.image_transform,
        "transform_seed": args.transform_seed,
        "wrong_image_path": args.wrong_image_path,
        "max_image_pixels": args.max_image_pixels,
        "short_prompt": args.short_prompt,
        "skip_text_probes": args.skip_text_probes,
        "answer_prefix": args.answer_prefix,
        "disable_thinking": args.disable_thinking,
        "vision_quantization": vision_quantization,
        "num_results": len(results),
        "results": results,
    }
    add_run_status(summary, generation_errors)
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[eval-qwen3vl] wrote {out}")
    for handle in activation_handles:
        handle.remove()
    exit_if_generation_errors(generation_errors)


if __name__ == "__main__":
    main()
