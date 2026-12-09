#!/usr/bin/env python3
"""Evaluate LLaVA-1.5 with optional CLIP-ViT channel ablation."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageFilter
from transformers import AutoProcessor, LlavaForConditionalGeneration

from eval_error_utils import add_run_status, exit_if_generation_errors, generation_error


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def blank_like(image: Image.Image) -> Image.Image:
    return Image.new("RGB", image.size, color=(0, 0, 0))


def blur_image(image: Image.Image, radius: float = 24.0) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(radius=radius))


def patch_shuffle(image: Image.Image, patch: int = 56, seed: int = 0) -> Image.Image:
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


def apply_clipvit_ablation(model: LlavaForConditionalGeneration, vit_json: dict[str, Any]) -> int:
    selected = vit_json["selected"]
    blocks = model.model.vision_tower.encoder.layers
    total = 0
    with torch.no_grad():
        for site, layers in selected.items():
            for layer_key, indices in layers.items():
                if not indices:
                    continue
                layer_idx = int(layer_key)
                block = blocks[layer_idx]
                rows = [int(i) for i in indices]
                if site == "clipvit_attn_q":
                    zero_rows(block.self_attn.q_proj.weight, rows)
                    if block.self_attn.q_proj.bias is not None:
                        block.self_attn.q_proj.bias.data[rows] = 0
                elif site == "clipvit_attn_k":
                    zero_rows(block.self_attn.k_proj.weight, rows)
                    if block.self_attn.k_proj.bias is not None:
                        block.self_attn.k_proj.bias.data[rows] = 0
                elif site == "clipvit_attn_v":
                    zero_rows(block.self_attn.v_proj.weight, rows)
                    if block.self_attn.v_proj.bias is not None:
                        block.self_attn.v_proj.bias.data[rows] = 0
                elif site == "clipvit_attn_out":
                    zero_cols(block.self_attn.out_proj.weight, rows)
                elif site == "clipvit_mlp_fc1":
                    zero_rows(block.mlp.fc1.weight, rows)
                    if block.mlp.fc1.bias is not None:
                        block.mlp.fc1.bias.data[rows] = 0
                elif site == "clipvit_mlp_fc2":
                    zero_rows(block.mlp.fc2.weight, rows)
                    if block.mlp.fc2.bias is not None:
                        block.mlp.fc2.bias.data[rows] = 0
                else:
                    raise ValueError(f"unknown CLIP-ViT site: {site}")
                total += len(rows)
    return total


def health(text: str) -> dict[str, Any]:
    stripped = text.strip()
    tokens = re.findall(r"\S+", stripped)
    repeated = len(tokens) >= 8 and len(set(tokens[-8:])) <= 2
    return {
        "chars": len(stripped),
        "words": len(tokens),
        "empty": len(stripped) == 0,
        "repeated_tail": repeated,
        "has_replacement_char": "\ufffd" in stripped,
    }


def textvqa_probes(config_path: str, limit: int, short_prompt: bool) -> list[dict[str, Any]]:
    cfg = load_json(config_path)
    out = []
    for item in cfg["probes"][:limit]:
        question = item.get("source_question")
        if not question:
            prompt = item["prompt"]
            marker = "Question:"
            idx = prompt.rfind(marker)
            question = prompt[idx + len(marker):].strip() if idx >= 0 else prompt.strip()
        if short_prompt:
            prompt = (
                f"Question: {question}\n"
                "Reply with only the short answer in 1-3 words. "
                "Do not include any explanation. Do not repeat the question."
            )
        else:
            prompt = item["prompt"]
        out.append({
            **item,
            "kind": "textvqa",
            "prompt": prompt,
        })
    return out


def llava_prompt(question: str) -> str:
    return f"USER: <image>\n{question}\nASSISTANT:"


def generate(model, processor, image: Image.Image, prompt: str, device: str, max_new_tokens: int) -> str:
    text_prompt = llava_prompt(prompt)
    inputs = processor(text=text_prompt, images=image, return_tensors="pt")
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=model.dtype)
    output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    prompt_len = int(inputs["input_ids"].shape[1])
    gen_ids = output_ids[0, prompt_len:]
    return processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/path/to/models/llava-1.5-7b-hf")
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
    args = parser.parse_args()

    print(f"[eval-llava15] loading {args.model_path}", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path)
    model = LlavaForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    ).to(torch.device(args.device))
    model.eval()

    ablated = False
    ablated_count = 0
    if args.vit_json:
        vit = load_json(args.vit_json)
        ablated_count = apply_clipvit_ablation(model, vit)
        ablated = True
        print(f"[eval-llava15] applied CLIP-ViT ablation channels={ablated_count}", flush=True)

    probes = textvqa_probes(args.textvqa_config, args.limit, args.short_prompt)
    results = []
    generation_errors = []
    with torch.no_grad():
        for result_index, probe in enumerate(probes):
            if args.image_transform == "wrong" and args.wrong_image_path:
                image = Image.open(args.wrong_image_path).convert("RGB")
            else:
                image = Image.open(probe["image_path"]).convert("RGB")
            if args.blank_images:
                image = blank_like(image)
            elif args.image_transform == "blur":
                image = blur_image(image)
            elif args.image_transform == "shuffle":
                image = patch_shuffle(image, seed=args.transform_seed)
            try:
                text = generate(model, processor, image, probe["prompt"], args.device, args.max_new_tokens)
            except Exception as exc:  # noqa: BLE001
                text, error = generation_error(exc, probe, result_index)
                generation_errors.append(error)
            row = {**probe, "generated": text, "health": health(text)}
            results.append(row)
            print(f"[eval-llava15] {probe['name']} -> {text[:120]!r}", flush=True)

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
        "num_results": len(results),
        "results": results,
    }
    add_run_status(summary, generation_errors)
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(f"[eval-llava15] wrote {out}")
    exit_if_generation_errors(generation_errors)


if __name__ == "__main__":
    main()
