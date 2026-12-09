#!/usr/bin/env python3
"""Evaluate LLaVA-OneVision-2 with optional vision-channel ablation."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageFilter
from transformers import AutoModelForImageTextToText, AutoProcessor

from eval_error_utils import add_run_status, exit_if_generation_errors, generation_error


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def blank_like(image: Image.Image) -> Image.Image:
    return Image.new("RGB", image.size, color=(0, 0, 0))


def resize_to_max_pixels(image: Image.Image, max_image_pixels: int) -> Image.Image:
    if max_image_pixels <= 0:
        return image
    width, height = image.size
    pixels = width * height
    if pixels <= max_image_pixels:
        return image
    scale = math.sqrt(max_image_pixels / float(pixels))
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def blur_image(image: Image.Image, radius: float = 24.0) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(radius=radius))


def patch_shuffle(image: Image.Image, patch: int = 56, seed: int = 0) -> Image.Image:
    width, height = image.size
    nx = max(1, width // patch)
    ny = max(1, height // patch)
    if nx * ny <= 1:
        return image
    pw, ph = width // nx, height // ny
    tiles = [image.crop((i * pw, j * ph, (i + 1) * pw, (j + 1) * ph)) for j in range(ny) for i in range(nx)]
    rng = random.Random(seed)
    rng.shuffle(tiles)
    out = Image.new("RGB", (nx * pw, ny * ph))
    for idx, tile in enumerate(tiles):
        out.paste(tile, ((idx % nx) * pw, (idx // nx) * ph))
    return out


def zero_rows(weight: torch.Tensor, indices: list[int]) -> None:
    if indices:
        idx = torch.as_tensor(sorted(set(indices)), dtype=torch.long, device=weight.device)
        weight.data.index_fill_(0, idx, 0)


def zero_cols(weight: torch.Tensor, indices: list[int]) -> None:
    if indices:
        idx = torch.as_tensor(sorted(set(indices)), dtype=torch.long, device=weight.device)
        weight.data.index_fill_(1, idx, 0)


def apply_ablation(model, vit_json: dict[str, Any]) -> int:
    blocks = model.model.visual.encoder.layers
    total = 0
    with torch.no_grad():
        for site, layers in vit_json["selected"].items():
            for layer_key, indices in layers.items():
                if not indices:
                    continue
                rows = [int(i) for i in indices]
                block = blocks[int(layer_key)]
                if site == "llavaovvit_attn_q":
                    w = block.self_attn.qkv.weight
                    third = w.shape[0] // 3
                    zero_rows(w[:third, :], rows)
                    if block.self_attn.qkv.bias is not None:
                        block.self_attn.qkv.bias.data[rows] = 0
                elif site == "llavaovvit_attn_k":
                    w = block.self_attn.qkv.weight
                    third = w.shape[0] // 3
                    zero_rows(w[third:2 * third, :], rows)
                    if block.self_attn.qkv.bias is not None:
                        block.self_attn.qkv.bias.data[third + torch.as_tensor(rows, dtype=torch.long)] = 0
                elif site == "llavaovvit_attn_v":
                    w = block.self_attn.qkv.weight
                    third = w.shape[0] // 3
                    zero_rows(w[2 * third:, :], rows)
                    if block.self_attn.qkv.bias is not None:
                        block.self_attn.qkv.bias.data[2 * third + torch.as_tensor(rows, dtype=torch.long)] = 0
                elif site == "llavaovvit_attn_out":
                    zero_cols(block.self_attn.proj.weight, rows)
                elif site == "llavaovvit_mlp_fc1":
                    zero_rows(block.mlp.fc1.weight, rows)
                    if block.mlp.fc1.bias is not None:
                        block.mlp.fc1.bias.data[rows] = 0
                elif site == "llavaovvit_mlp_fc2":
                    zero_rows(block.mlp.fc2.weight, rows)
                    if block.mlp.fc2.bias is not None:
                        block.mlp.fc2.bias.data[rows] = 0
                else:
                    raise ValueError(f"unknown LLaVA-OneVision site: {site}")
                total += len(rows)
    return total


def health(text: str) -> dict[str, Any]:
    stripped = text.strip()
    tokens = re.findall(r"\S+", stripped)
    return {
        "chars": len(stripped),
        "words": len(tokens),
        "empty": len(stripped) == 0,
        "repeated_tail": len(tokens) >= 8 and len(set(tokens[-8:])) <= 2,
        "has_replacement_char": "\ufffd" in stripped,
    }


def textvqa_probes(config_path: str, limit: int, short_prompt: bool, start_index: int = 0) -> list[dict[str, Any]]:
    cfg = load_json(config_path)
    rows = []
    end_index = None if limit <= 0 else start_index + limit
    for item in cfg["probes"][start_index:end_index]:
        question = item.get("source_question") or item["prompt"]
        prompt = (
            f"Question: {question}\n"
            "Reply with only the short answer in 1-3 words. Do not include any explanation. Do not repeat the question."
        ) if short_prompt else item["prompt"]
        rows.append({**item, "kind": "textvqa", "prompt": prompt})
    return rows


def build_inputs(processor, prompt: str, image: Image.Image, device: torch.device) -> dict[str, Any]:
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[text], images=[image], return_tensors="pt", padding=True)
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/path/to/models/LLaVA-OneVision-2-8B-Instruct")
    parser.add_argument("--vit_json", default="")
    parser.add_argument("--blank_images", action="store_true")
    parser.add_argument("--textvqa_config", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--max_image_pixels", type=int, default=0)
    parser.add_argument("--short_prompt", action="store_true")
    parser.add_argument("--skip_text_probes", action="store_true")
    parser.add_argument("--image_transform", choices=["none", "blur", "shuffle", "wrong"], default="none")
    parser.add_argument("--transform_seed", type=int, default=0)
    parser.add_argument("--wrong_image_path", default="")
    args = parser.parse_args()

    print(f"[eval-llavaov] loading {args.model_path}", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).to(torch.device(args.device))
    model.eval()

    ablated_count = 0
    if args.vit_json:
        ablated_count = apply_ablation(model, load_json(args.vit_json))
        print(f"[eval-llavaov] applied LLaVA-OneVision ViT ablation channels={ablated_count}", flush=True)

    probes = textvqa_probes(args.textvqa_config, args.limit, args.short_prompt, args.start_index)
    results = []
    generation_errors = []
    with torch.no_grad():
        for result_index, probe in enumerate(probes):
            image = Image.open(args.wrong_image_path if args.image_transform == "wrong" and args.wrong_image_path else probe["image_path"]).convert("RGB")
            if args.blank_images:
                image = blank_like(image)
            elif args.image_transform == "blur":
                image = blur_image(image)
            elif args.image_transform == "shuffle":
                image = patch_shuffle(image, seed=args.transform_seed)
            image = resize_to_max_pixels(image, args.max_image_pixels)
            try:
                inputs = build_inputs(processor, probe["prompt"], image, model.device)
                input_len = int(inputs["input_ids"].shape[1])
                output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
                text = processor.tokenizer.batch_decode(output[:, input_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            except Exception as exc:  # noqa: BLE001
                text, error = generation_error(exc, probe, result_index)
                generation_errors.append(error)
            row = {**probe, "generated": text, "health": health(text)}
            results.append(row)
            print(f"[eval-llavaov] {probe['name']} -> {text[:120]!r}", flush=True)

    summary = {
        "model_path": args.model_path,
        "vit_json": args.vit_json,
        "ablated": bool(args.vit_json),
        "ablated_count": ablated_count,
        "blank_images": args.blank_images,
        "image_transform": args.image_transform,
        "transform_seed": args.transform_seed,
        "wrong_image_path": args.wrong_image_path,
        "max_image_pixels": args.max_image_pixels,
        "short_prompt": args.short_prompt,
        "skip_text_probes": args.skip_text_probes,
        "num_results": len(results),
        "start_index": args.start_index,
        "results": results,
    }
    add_run_status(summary, generation_errors)
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(f"[eval-llavaov] wrote {out}")
    exit_if_generation_errors(generation_errors)


if __name__ == "__main__":
    main()
