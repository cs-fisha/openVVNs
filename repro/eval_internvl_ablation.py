#!/usr/bin/env python3
"""Evaluate InternVL3.5 with optional in-memory InternViT channel ablation.

Mirrors `eval_qwen25vl_ablation.py` for the cross-family second model. Supports:
    --vit_json        weight-ablation channel set (detected or matched-random)
    --short_prompt    rewrite TextVQA-style prompts to 1-3 word answers
    --blank_images    blank-image lower bound
    --skip_text_probes omit diagnostic text-only probes for main-table smoke
    --image_transform none|blur|shuffle|wrong (visual control)
"""

import argparse
import io
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image, ImageFilter
from torchvision import transforms as T
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

from eval_error_utils import add_run_status, exit_if_generation_errors, generation_error


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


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
            tiles.append(image.crop((i * pw, j * ph, (i + 1) * pw, (j + 1) * ph)))
    rng = random.Random(seed)
    rng.shuffle(tiles)
    out = Image.new("RGB", (nx * pw, ny * ph))
    k = 0
    for j in range(ny):
        for i in range(nx):
            out.paste(tiles[k], (i * pw, j * ph))
            k += 1
    return out


def _build_transform(input_size: int) -> T.Compose:
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _zero_rows(weight: torch.Tensor, indices: List[int]) -> None:
    if indices:
        idx = torch.as_tensor(sorted(set(indices)), dtype=torch.long, device=weight.device)
        weight.data.index_fill_(0, idx, 0)


def _zero_cols(weight: torch.Tensor, indices: List[int]) -> None:
    if indices:
        idx = torch.as_tensor(sorted(set(indices)), dtype=torch.long, device=weight.device)
        weight.data.index_fill_(1, idx, 0)


def apply_internvit_ablation(model, vit_json: Dict[str, Any]) -> int:
    """Zero rows/cols of InternViT weights matching the selected channels per layer."""
    selected = vit_json["selected"]
    blocks = model.vision_model.encoder.layers
    total = 0
    with torch.no_grad():
        for site, layers in selected.items():
            for layer_key, indices in layers.items():
                if not indices:
                    continue
                layer_idx = int(layer_key)
                block = blocks[layer_idx]
                if site == "internvit_attn_q":
                    w = block.attn.qkv.weight
                    third = w.shape[0] // 3
                    rows = [int(i) for i in indices]
                    _zero_rows(w[:third, :], rows)
                    if block.attn.qkv.bias is not None:
                        block.attn.qkv.bias.data[rows] = 0
                elif site == "internvit_attn_k":
                    w = block.attn.qkv.weight
                    third = w.shape[0] // 3
                    rows = [int(i) for i in indices]
                    _zero_rows(w[third:2 * third, :], rows)
                    if block.attn.qkv.bias is not None:
                        block.attn.qkv.bias.data[third + torch.as_tensor(rows, dtype=torch.long)] = 0
                elif site == "internvit_attn_v":
                    w = block.attn.qkv.weight
                    third = w.shape[0] // 3
                    rows = [int(i) for i in indices]
                    _zero_rows(w[2 * third:, :], rows)
                    if block.attn.qkv.bias is not None:
                        block.attn.qkv.bias.data[2 * third + torch.as_tensor(rows, dtype=torch.long)] = 0
                elif site == "internvit_attn_out":
                    _zero_cols(block.attn.proj.weight, [int(i) for i in indices])
                elif site == "internvit_mlp_fc1":
                    rows = [int(i) for i in indices]
                    _zero_rows(block.mlp.fc1.weight, rows)
                    if block.mlp.fc1.bias is not None:
                        block.mlp.fc1.bias.data[rows] = 0
                elif site == "internvit_mlp_fc2":
                    rows = [int(i) for i in indices]
                    _zero_rows(block.mlp.fc2.weight, rows)
                    if block.mlp.fc2.bias is not None:
                        block.mlp.fc2.bias.data[rows] = 0
                else:
                    raise ValueError(f"unknown InternViT site: {site}")
                total += len(indices)
    return total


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
        out.append({
            **item,
            "kind": "textvqa",
            "prompt": prompt,
        })
    return out


def _text_probes() -> List[Dict[str, Any]]:
    return [
        {"name": "text_mmlu_easy", "kind": "text",
         "prompt": ("Q: Aesthetics deals with objects that are _____.\n"
                    "A. essential to our existence\nB. unimportant to most people\n"
                    "C. not essential to our existence\nD. rarely viewed\n"
                    "Answer strictly as: The final answer is [X]."),
         "image_path": None},
        {"name": "text_arithmetic", "kind": "text",
         "prompt": "Question: There are nine computers. Five more are installed each day for four days. How many computers are there now? Answer briefly.",
         "image_path": None},
        {"name": "text_instruction", "kind": "text",
         "prompt": "Write one concise sentence explaining why reading text in an image can require visual information.",
         "image_path": None},
    ]


def _generate_with_image(model, tokenizer, image: Image.Image, question: str, input_size: int, max_new_tokens: int) -> str:
    pixel = _build_transform(input_size)(image).unsqueeze(0).to(model.device).to(model.dtype)
    generation_config = {"max_new_tokens": max_new_tokens, "do_sample": False}
    response = model.chat(tokenizer, pixel, question, generation_config)
    return response


def _generate_text_only(model, tokenizer, question: str, max_new_tokens: int) -> str:
    generation_config = {"max_new_tokens": max_new_tokens, "do_sample": False}
    response = model.chat(tokenizer, None, question, generation_config)
    return response


def _patch_internvl_transformers_compat(model_path: str) -> None:
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

    try:
        internvl_cls = get_class_from_dynamic_module(
            "modeling_internvl_chat.InternVLChatModel",
            model_path,
            local_files_only=True,
        )
        if not hasattr(internvl_cls, "all_tied_weights_keys"):
            internvl_cls.all_tied_weights_keys = {}
    except Exception:
        pass
    Qwen3Config.validate_layer_type = lambda self: None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/path/to/models/InternVL3_5-8B")
    parser.add_argument("--vit_json", default="")
    parser.add_argument("--blank_images", action="store_true")
    parser.add_argument("--textvqa_config", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--short_prompt", action="store_true")
    parser.add_argument("--skip_text_probes", action="store_true")
    parser.add_argument("--image_transform", choices=["none", "blur", "shuffle", "wrong"], default="none")
    parser.add_argument("--transform_seed", type=int, default=0)
    parser.add_argument("--wrong_image_path", default="")
    parser.add_argument("--input_size", type=int, default=448)
    args = parser.parse_args()

    print(f"[eval-internvl] loading {args.model_path}", flush=True)
    _patch_internvl_transformers_compat(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, use_fast=False)
    model = AutoModel.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).to(torch.device(args.device))
    model.eval()

    ablated = False
    ablated_count = 0
    if args.vit_json:
        vit = _load_json(args.vit_json)
        ablated_count = apply_internvit_ablation(model, vit)
        ablated = True
        print(f"[eval-internvl] applied InternViT ablation channels={ablated_count}")

    probes = ([] if args.skip_text_probes else _text_probes()) + _textvqa_probes(
        args.textvqa_config,
        args.limit,
        args.short_prompt,
    )
    results = []
    generation_errors = []
    with torch.no_grad():
        for result_index, probe in enumerate(probes):
            kind = probe.get("kind")
            try:
                if probe.get("image_path") and kind == "textvqa":
                    if args.image_transform == "wrong" and args.wrong_image_path:
                        image = _load_image(args.wrong_image_path)
                    else:
                        image = _load_image(probe["image_path"])
                    if args.blank_images:
                        image = _blank_like(image)
                    elif args.image_transform == "blur":
                        image = _blur_image(image, radius=24.0)
                    elif args.image_transform == "shuffle":
                        image = _patch_shuffle(image, patch=56, seed=args.transform_seed)
                    text = _generate_with_image(model, tokenizer, image, probe["prompt"], args.input_size, args.max_new_tokens)
                else:
                    text = _generate_text_only(model, tokenizer, probe["prompt"], args.max_new_tokens)
            except Exception as exc:  # noqa: BLE001
                text, error = generation_error(exc, probe, result_index)
                generation_errors.append(error)
            row = {**probe, "generated": text, "health": _health(text)}
            results.append(row)
            print(f"[eval-internvl] {probe['name']} -> {text[:120]!r}")

    summary = {
        "model_path": args.model_path,
        "vit_json": args.vit_json,
        "ablated": ablated,
        "ablated_count": ablated_count,
        "blank_images": args.blank_images,
        "image_transform": args.image_transform,
        "transform_seed": args.transform_seed,
        "wrong_image_path": args.wrong_image_path,
        "short_prompt": args.short_prompt,
        "input_size": args.input_size,
        "num_results": len(results),
        "results": results,
    }
    add_run_status(summary, generation_errors)
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[eval-internvl] wrote {out}")
    exit_if_generation_errors(generation_errors)


if __name__ == "__main__":
    main()
