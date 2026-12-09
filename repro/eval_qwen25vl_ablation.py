#!/usr/bin/env python3
"""Evaluate Qwen2.5-VL with optional in-memory LM-channel ablation."""

import argparse
import json
import re
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image, ImageFilter
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from eval_error_utils import add_run_status, exit_if_generation_errors, generation_error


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
    import math
    scale = math.sqrt(max_pixels / float(w * h))
    new_w = max(28, int(w * scale))
    new_h = max(28, int(h * scale))
    return image.resize((new_w, new_h), Image.BICUBIC)


def _blank_like(image: Image.Image) -> Image.Image:
    return Image.new("RGB", image.size, color=(0, 0, 0))


def _blur_image(image: Image.Image, radius: float = 24.0) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(radius=radius))


def _patch_shuffle(image: Image.Image, patch: int = 56, seed: int = 0) -> Image.Image:
    width, height = image.size
    nx = max(1, width // patch)
    ny = max(1, height // patch)
    if nx * ny <= 1:
        return image
    pw, ph = width // nx, height // ny
    tiles = []
    for j in range(ny):
        for i in range(nx):
            box = (i * pw, j * ph, (i + 1) * pw, (j + 1) * ph)
            tiles.append(image.crop(box))
    rng = random.Random(seed)
    rng.shuffle(tiles)
    out = Image.new("RGB", (nx * pw, ny * ph))
    k = 0
    for j in range(ny):
        for i in range(nx):
            out.paste(tiles[k], (i * pw, j * ph))
            k += 1
    return out


def _move_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}


def _map_qspace_to_kv(indices: List[int], head_dim: int, kv_repeat: int) -> List[int]:
    mapped = set()
    for idx in indices:
        q_head = int(idx) // head_dim
        kv_head = q_head // kv_repeat
        offset = int(idx) % head_dim
        mapped.add(kv_head * head_dim + offset)
    return sorted(mapped)


def _zero_rows(weight: torch.Tensor, indices: List[int]) -> None:
    if indices:
        idx = torch.as_tensor(sorted(set(indices)), dtype=torch.long, device=weight.device)
        weight.data.index_fill_(0, idx, 0)


def _zero_cols(weight: torch.Tensor, indices: List[int]) -> None:
    if indices:
        idx = torch.as_tensor(sorted(set(indices)), dtype=torch.long, device=weight.device)
        weight.data.index_fill_(1, idx, 0)


def _mask_last_dim(tensor: torch.Tensor, indices: List[int]) -> torch.Tensor:
    if not indices:
        return tensor
    idx = torch.as_tensor(sorted(set(indices)), dtype=torch.long, device=tensor.device)
    masked = tensor.clone()
    masked.index_fill_(-1, idx, 0)
    return masked


def _mask_token_positions(tensor: torch.Tensor, ratio: float, seed: int) -> Tuple[torch.Tensor, List[int]]:
    if ratio <= 0:
        return tensor, []
    if tensor.ndim < 2:
        return tensor, []
    # Qwen2.5-VL merger output is usually [num_image_tokens, hidden].
    token_dim = 0 if tensor.ndim == 2 else 1
    n_tokens = int(tensor.shape[token_dim])
    n = max(1, min(n_tokens, int(n_tokens * ratio)))
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(n_tokens), n))
    idx = torch.as_tensor(indices, dtype=torch.long, device=tensor.device)
    masked = tensor.clone()
    masked.index_fill_(token_dim, idx, 0)
    return masked, indices


def apply_lm_ablation(model: Qwen2_5_VLForConditionalGeneration, neurons: Dict[str, Dict[str, List[int]]]) -> int:
    cfg = model.config.text_config
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    kv_repeat = cfg.num_attention_heads // cfg.num_key_value_heads
    layers = model.model.language_model.layers
    total = 0
    with torch.no_grad():
        for layer_idx, layer in enumerate(layers):
            key = str(layer_idx)
            q = neurons.get("attn_q", {}).get(key, [])
            k = neurons.get("attn_k", {}).get(key, [])
            v = neurons.get("attn_v", {}).get(key, [])
            o = neurons.get("attn_o", {}).get(key, [])
            up = neurons.get("fwd_up", {}).get(key, [])
            down = neurons.get("fwd_down", {}).get(key, [])
            _zero_rows(layer.self_attn.q_proj.weight, q)
            _zero_rows(layer.self_attn.k_proj.weight, _map_qspace_to_kv(k, head_dim, kv_repeat))
            _zero_rows(layer.self_attn.v_proj.weight, _map_qspace_to_kv(v, head_dim, kv_repeat))
            _zero_cols(layer.self_attn.o_proj.weight, o)
            _zero_rows(layer.mlp.up_proj.weight, up)
            _zero_cols(layer.mlp.down_proj.weight, down)
            total += sum(len(x) for x in (q, k, v, o, up, down))
    return total


def apply_merger_ablation(model: Qwen2_5_VLForConditionalGeneration, merger_json: Dict[str, Any]) -> int:
    selected = merger_json.get("selected", merger_json)
    merger = model.model.visual.merger
    fc1_out = selected.get("merger_fc1_out", [])
    fc2_in = selected.get("merger_fc2_in", [])
    fc2_out = selected.get("merger_fc2_out", [])
    merger_out = selected.get("merger_out", [])
    if merger_out:
        raise ValueError("merger_out requires --activation_mask; it cannot be converted to a simple weight ablation")
    with torch.no_grad():
        # fc1 output channel: row in first Linear.
        _zero_rows(merger.mlp[0].weight, fc1_out)
        if merger.mlp[0].bias is not None and fc1_out:
            idx = torch.as_tensor(sorted(set(fc1_out)), dtype=torch.long, device=merger.mlp[0].bias.device)
            merger.mlp[0].bias.data.index_fill_(0, idx, 0)

        # fc2 input channel: column in final Linear. fc1_out and fc2_in use the
        # same post-GELU hidden dimension, but keep both keys for diagnostics.
        _zero_cols(merger.mlp[2].weight, fc2_in)

        # fc2 output channel: row in final Linear, i.e. one image token feature
        # dimension before insertion into the language model.
        _zero_rows(merger.mlp[2].weight, fc2_out)
        if merger.mlp[2].bias is not None and fc2_out:
            idx = torch.as_tensor(sorted(set(fc2_out)), dtype=torch.long, device=merger.mlp[2].bias.device)
            merger.mlp[2].bias.data.index_fill_(0, idx, 0)
    return len(fc1_out) + len(fc2_in) + len(fc2_out)


def apply_vit_ablation(model: Qwen2_5_VLForConditionalGeneration, vit_json: Dict[str, Any]) -> int:
    selected = vit_json.get("selected", vit_json)
    blocks = model.model.visual.blocks
    total = 0
    with torch.no_grad():
        for layer_idx, block in enumerate(blocks):
            key = str(layer_idx)
            attn_q = selected.get("vit_attn_q", {}).get(key, [])
            attn_k = selected.get("vit_attn_k", {}).get(key, [])
            attn_v = selected.get("vit_attn_v", {}).get(key, [])
            attn_out = selected.get("vit_attn_out", {}).get(key, [])
            mlp_gate = selected.get("vit_mlp_gate", {}).get(key, [])
            mlp_up = selected.get("vit_mlp_up", {}).get(key, [])
            mlp_hidden = selected.get("vit_mlp_hidden", {}).get(key, [])
            mlp_out = selected.get("vit_mlp_out", {}).get(key, [])

            hidden = block.attn.qkv.in_features
            qkv_rows = list(attn_q) + [hidden + int(i) for i in attn_k] + [2 * hidden + int(i) for i in attn_v]
            _zero_rows(block.attn.qkv.weight, qkv_rows)
            if block.attn.qkv.bias is not None and qkv_rows:
                idx = torch.as_tensor(sorted(set(qkv_rows)), dtype=torch.long, device=block.attn.qkv.bias.device)
                block.attn.qkv.bias.data.index_fill_(0, idx, 0)

            # attn.proj output channel: row in attention output projection.
            _zero_rows(block.attn.proj.weight, attn_out)
            if block.attn.proj.bias is not None and attn_out:
                idx = torch.as_tensor(sorted(set(attn_out)), dtype=torch.long, device=block.attn.proj.bias.device)
                block.attn.proj.bias.data.index_fill_(0, idx, 0)

            _zero_rows(block.mlp.gate_proj.weight, mlp_gate)
            if block.mlp.gate_proj.bias is not None and mlp_gate:
                idx = torch.as_tensor(sorted(set(mlp_gate)), dtype=torch.long, device=block.mlp.gate_proj.bias.device)
                block.mlp.gate_proj.bias.data.index_fill_(0, idx, 0)

            _zero_rows(block.mlp.up_proj.weight, mlp_up)
            if block.mlp.up_proj.bias is not None and mlp_up:
                idx = torch.as_tensor(sorted(set(mlp_up)), dtype=torch.long, device=block.mlp.up_proj.bias.device)
                block.mlp.up_proj.bias.data.index_fill_(0, idx, 0)

            # MLP hidden channel: rows in gate/up projections and columns in down projection.
            _zero_rows(block.mlp.gate_proj.weight, mlp_hidden)
            _zero_rows(block.mlp.up_proj.weight, mlp_hidden)
            if block.mlp.gate_proj.bias is not None and mlp_hidden:
                idx = torch.as_tensor(sorted(set(mlp_hidden)), dtype=torch.long, device=block.mlp.gate_proj.bias.device)
                block.mlp.gate_proj.bias.data.index_fill_(0, idx, 0)
            if block.mlp.up_proj.bias is not None and mlp_hidden:
                idx = torch.as_tensor(sorted(set(mlp_hidden)), dtype=torch.long, device=block.mlp.up_proj.bias.device)
                block.mlp.up_proj.bias.data.index_fill_(0, idx, 0)
            _zero_cols(block.mlp.down_proj.weight, mlp_hidden)

            # MLP output channel: row in down projection.
            _zero_rows(block.mlp.down_proj.weight, mlp_out)
            if block.mlp.down_proj.bias is not None and mlp_out:
                idx = torch.as_tensor(sorted(set(mlp_out)), dtype=torch.long, device=block.mlp.down_proj.bias.device)
                block.mlp.down_proj.bias.data.index_fill_(0, idx, 0)
            total += (
                len(attn_q) + len(attn_k) + len(attn_v) + len(attn_out)
                + len(mlp_gate) + len(mlp_up) + len(mlp_hidden) + len(mlp_out)
            )
    return total


def install_merger_activation_masks(
    model: Qwen2_5_VLForConditionalGeneration,
    merger_json: Dict[str, Any],
) -> Tuple[int, List[Any]]:
    selected = merger_json.get("selected", merger_json)
    merger = model.model.visual.merger
    handles = []
    fc1_out = selected.get("merger_fc1_out", [])
    fc2_in = selected.get("merger_fc2_in", [])
    fc2_out = selected.get("merger_fc2_out", [])
    merger_out = selected.get("merger_out", [])

    def out_hook(indices: List[int]):
        def hook(_module, _inputs, output):
            if isinstance(output, tuple):
                return (_mask_last_dim(output[0], indices), *output[1:])
            return _mask_last_dim(output, indices)

        return hook

    def in_hook(indices: List[int]):
        def hook(_module, inputs):
            return (_mask_last_dim(inputs[0], indices), *inputs[1:])

        return hook

    handles.append(merger.mlp[0].register_forward_hook(out_hook(fc1_out)))
    handles.append(merger.mlp[2].register_forward_pre_hook(in_hook(fc2_in)))
    handles.append(merger.mlp[2].register_forward_hook(out_hook(fc2_out)))
    handles.append(merger.register_forward_hook(out_hook(merger_out)))
    return len(fc1_out) + len(fc2_in) + len(fc2_out) + len(merger_out), handles


def install_full_merger_output_mask(model: Qwen2_5_VLForConditionalGeneration) -> Tuple[int, List[Any]]:
    merger = model.model.visual.merger

    def hook(_module, _inputs, output):
        if isinstance(output, tuple):
            return (torch.zeros_like(output[0]), *output[1:])
        return torch.zeros_like(output)

    return int(merger.mlp[2].out_features), [merger.register_forward_hook(hook)]


def install_random_merger_output_mask(
    model: Qwen2_5_VLForConditionalGeneration,
    ratio: float,
    seed: int,
) -> Tuple[int, List[Any], List[int]]:
    merger = model.model.visual.merger
    dim = int(merger.mlp[2].out_features)
    rng = random.Random(seed)
    n = max(1, min(dim, int(dim * ratio)))
    indices = sorted(rng.sample(range(dim), n))

    def hook(_module, _inputs, output):
        if isinstance(output, tuple):
            return (_mask_last_dim(output[0], indices), *output[1:])
        return _mask_last_dim(output, indices)

    return n, [merger.register_forward_hook(hook)], indices


def install_random_merger_token_mask(
    model: Qwen2_5_VLForConditionalGeneration,
    ratio: float,
    seed: int,
) -> Tuple[int, List[Any], List[int]]:
    merger = model.model.visual.merger
    masked_indices: List[int] = []

    def hook(_module, _inputs, output):
        nonlocal masked_indices
        if isinstance(output, tuple):
            masked, masked_indices = _mask_token_positions(output[0], ratio, seed)
            return (masked, *output[1:])
        masked, masked_indices = _mask_token_positions(output, ratio, seed)
        return masked

    return 0, [merger.register_forward_hook(hook)], masked_indices


def install_vit_activation_masks(
    model: Qwen2_5_VLForConditionalGeneration,
    vit_json: Dict[str, Any],
) -> Tuple[int, List[Any]]:
    selected = vit_json.get("selected", vit_json)
    handles = []
    total = 0

    def out_hook(indices: List[int]):
        def hook(_module, _inputs, output):
            if isinstance(output, tuple):
                return (_mask_last_dim(output[0], indices), *output[1:])
            return _mask_last_dim(output, indices)

        return hook

    def in_hook(indices: List[int]):
        def hook(_module, inputs):
            return (_mask_last_dim(inputs[0], indices), *inputs[1:])

        return hook

    for layer_idx, block in enumerate(model.model.visual.blocks):
        key = str(layer_idx)
        attn_q = selected.get("vit_attn_q", {}).get(key, [])
        attn_k = selected.get("vit_attn_k", {}).get(key, [])
        attn_v = selected.get("vit_attn_v", {}).get(key, [])
        attn_out = selected.get("vit_attn_out", {}).get(key, [])
        mlp_gate = selected.get("vit_mlp_gate", {}).get(key, [])
        mlp_up = selected.get("vit_mlp_up", {}).get(key, [])
        mlp_hidden = selected.get("vit_mlp_hidden", {}).get(key, [])
        mlp_out = selected.get("vit_mlp_out", {}).get(key, [])
        if attn_q or attn_k or attn_v:
            def qkv_hook(q_idx: List[int], k_idx: List[int], v_idx: List[int]):
                def hook(module, _inputs, output):
                    values = output[0] if isinstance(output, tuple) else output
                    hidden = module.out_features // 3
                    q, k, v = values.split(hidden, dim=-1)
                    q = _mask_last_dim(q, q_idx)
                    k = _mask_last_dim(k, k_idx)
                    v = _mask_last_dim(v, v_idx)
                    masked = torch.cat([q, k, v], dim=-1)
                    if isinstance(output, tuple):
                        return (masked, *output[1:])
                    return masked

                return hook

            handles.append(block.attn.qkv.register_forward_hook(qkv_hook(attn_q, attn_k, attn_v)))
        if attn_out:
            handles.append(block.attn.proj.register_forward_hook(out_hook(attn_out)))
        if mlp_gate:
            handles.append(block.mlp.gate_proj.register_forward_hook(out_hook(mlp_gate)))
        if mlp_up:
            handles.append(block.mlp.up_proj.register_forward_hook(out_hook(mlp_up)))
        if mlp_hidden:
            handles.append(block.mlp.down_proj.register_forward_pre_hook(in_hook(mlp_hidden)))
        if mlp_out:
            handles.append(block.mlp.down_proj.register_forward_hook(out_hook(mlp_out)))
        total += (
            len(attn_q) + len(attn_k) + len(attn_v) + len(attn_out)
            + len(mlp_gate) + len(mlp_up) + len(mlp_hidden) + len(mlp_out)
        )
    return total, handles


def _build_inputs(
    processor,
    prompt: str,
    image_path: Optional[str],
    device: torch.device,
    blank_image: bool = False,
    image_transform: str = "none",
    transform_seed: int = 0,
    wrong_image_path: Optional[str] = None,
    max_pixels: int = 0,
    answer_prefix: str = "",
) -> Dict[str, Any]:
    if image_path:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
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
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if answer_prefix:
            text += answer_prefix
        batch = processor(text=[text], return_tensors="pt")
    return _move_to_device(dict(batch), device)


def _health(text: str) -> Dict[str, Any]:
    stripped = text.strip()
    tokens = re.findall(r"\S+", stripped)
    repeated = False
    if len(tokens) >= 8:
        repeated = len(set(tokens[-8:])) <= 2
    return {
        "chars": len(stripped),
        "words": len(tokens),
        "empty": len(stripped) == 0,
        "repeated_tail": repeated,
        "has_replacement_char": "\ufffd" in stripped,
    }


def _textvqa_probes(config_path: str, limit: int, short_prompt: bool = False) -> List[Dict[str, Any]]:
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
        out.append({
            **item,
            "kind": "textvqa",
            "prompt": prompt,
        })
    return out


def _text_probes() -> List[Dict[str, Any]]:
    return [
        {
            "name": "text_mmlu_easy",
            "kind": "text",
            "prompt": (
                "Q: Aesthetics deals with objects that are _____.\n"
                "A. essential to our existence\nB. unimportant to most people\n"
                "C. not essential to our existence\nD. rarely viewed\n"
                "Answer strictly as: The final answer is [X]."
            ),
            "image_path": None,
        },
        {
            "name": "text_arithmetic",
            "kind": "text",
            "prompt": "Question: There are nine computers. Five more are installed each day for four days. How many computers are there now? Answer briefly.",
            "image_path": None,
        },
        {
            "name": "text_instruction",
            "kind": "text",
            "prompt": "Write one concise sentence explaining why reading text in an image can require visual information.",
            "image_path": None,
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/path/to/models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--neurons_json", default="")
    parser.add_argument("--merger_json", default="")
    parser.add_argument("--vit_json", default="")
    parser.add_argument(
        "--activation_mask",
        action="store_true",
        help="mask selected merger/ViT activations at runtime instead of zeroing weights",
    )
    parser.add_argument(
        "--mask_full_merger_output",
        action="store_true",
        help="sanity check: zero the full visual merger output before LM insertion",
    )
    parser.add_argument("--random_merger_out_ratio", type=float, default=0.0)
    parser.add_argument("--random_merger_token_ratio", type=float, default=0.0)
    parser.add_argument("--random_seed", type=int, default=0)
    parser.add_argument("--blank_images", action="store_true")
    parser.add_argument("--textvqa_config", default="repro/phase1_qwen25vl_textvqa20_promptonly.json")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument(
        "--short_prompt",
        action="store_true",
        help="rewrite textvqa probe prompts to a strict 1-3 words instruction so 7B-style models stop emitting long explanations",
    )
    parser.add_argument(
        "--image_transform",
        choices=["none", "blur", "shuffle", "wrong"],
        default="none",
        help="apply an image-side control transform: blur(Gaussian r=24), shuffle(patch 56 shuffled), wrong(mismatched image from --wrong_image_path)",
    )
    parser.add_argument("--transform_seed", type=int, default=0)
    parser.add_argument(
        "--wrong_image_path",
        default="",
        help="when --image_transform=wrong, replace every textvqa probe image with this path",
    )
    parser.add_argument(
        "--max_image_pixels",
        type=int,
        default=0,
        help="if >0, downscale each TextVQA probe image so width*height <= max_image_pixels (avoid OOM on doc/chart images)",
    )
    parser.add_argument("--answer_prefix", default="")
    parser.add_argument("--skip_text_probes", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=True,
    ).to(device)
    model.eval()

    ablated = False
    ablated_count = 0
    activation_handles = []
    random_merger_indices = []
    random_merger_token_indices = []
    if args.neurons_json:
        if args.activation_mask:
            raise ValueError("--activation_mask is only implemented for merger_json/vit_json")
        neurons = _load_json(args.neurons_json)
        ablated_count = apply_lm_ablation(model, neurons)
        ablated = True
        print(f"[eval] applied ablation channels={ablated_count}")
    if args.merger_json:
        merger = _load_json(args.merger_json)
        if args.activation_mask:
            merger_count, handles = install_merger_activation_masks(model, merger)
            activation_handles.extend(handles)
        else:
            merger_count = apply_merger_ablation(model, merger)
        ablated_count += merger_count
        ablated = True
        print(f"[eval] applied merger ablation channels={merger_count}")
    if args.vit_json:
        vit = _load_json(args.vit_json)
        if args.activation_mask:
            vit_count, handles = install_vit_activation_masks(model, vit)
            activation_handles.extend(handles)
        else:
            vit_count = apply_vit_ablation(model, vit)
        ablated_count += vit_count
        ablated = True
        print(f"[eval] applied ViT ablation channels={vit_count}")
    if args.mask_full_merger_output:
        merger_count, handles = install_full_merger_output_mask(model)
        activation_handles.extend(handles)
        ablated_count += merger_count
        ablated = True
        print(f"[eval] applied full merger output mask channels={merger_count}")
    if args.random_merger_out_ratio > 0:
        merger_count, handles, random_merger_indices = install_random_merger_output_mask(
            model, args.random_merger_out_ratio, args.random_seed
        )
        activation_handles.extend(handles)
        ablated_count += merger_count
        ablated = True
        print(f"[eval] applied random merger output mask channels={merger_count}")
    if args.random_merger_token_ratio > 0:
        merger_count, handles, random_merger_token_indices = install_random_merger_token_mask(
            model, args.random_merger_token_ratio, args.random_seed
        )
        activation_handles.extend(handles)
        ablated_count += merger_count
        ablated = True
        print(f"[eval] applied random merger token mask ratio={args.random_merger_token_ratio}")

    probes = ([] if args.skip_text_probes else _text_probes()) + _textvqa_probes(
        args.textvqa_config,
        args.limit,
        short_prompt=args.short_prompt,
    )
    results = []
    generation_errors = []
    with torch.no_grad():
        for result_index, probe in enumerate(probes):
            try:
                inputs = _build_inputs(
                    processor,
                    probe["prompt"],
                    probe.get("image_path"),
                    device,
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
                )
                new_tokens = generated[:, input_len:]
                text = processor.tokenizer.batch_decode(
                    new_tokens,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0]
            except Exception as exc:  # noqa: BLE001
                text, error = generation_error(exc, probe, result_index)
                generation_errors.append(error)
            row = {
                **probe,
                "generated": text,
                "health": _health(text),
            }
            results.append(row)
            print(f"[eval] {probe['name']} -> {text[:120]!r}")

    summary = {
        "model_path": args.model_path,
        "neurons_json": args.neurons_json,
        "merger_json": args.merger_json,
        "vit_json": args.vit_json,
        "ablated": ablated,
        "activation_mask": args.activation_mask,
        "mask_full_merger_output": args.mask_full_merger_output,
        "random_merger_out_ratio": args.random_merger_out_ratio,
        "random_merger_token_ratio": args.random_merger_token_ratio,
        "random_seed": args.random_seed,
        "blank_images": args.blank_images,
        "image_transform": args.image_transform,
        "transform_seed": args.transform_seed,
        "wrong_image_path": args.wrong_image_path,
        "random_merger_indices": random_merger_indices,
        "random_merger_token_indices": random_merger_token_indices,
        "ablated_count": ablated_count,
        "num_results": len(results),
        "answer_prefix": args.answer_prefix,
        "skip_text_probes": args.skip_text_probes,
        "results": results,
    }
    add_run_status(summary, generation_errors)
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[eval] wrote {out}")
    exit_if_generation_errors(generation_errors)


if __name__ == "__main__":
    main()
