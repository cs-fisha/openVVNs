#!/usr/bin/env python3
"""Evaluate DeepSeek-VL with optional hybrid vision-channel ablation."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageFilter
from transformers import AutoModelForCausalLM

from deepseek_vl_compat import import_deepseek_vl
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


def zero_bias(bias: torch.Tensor | None, indices: list[int]) -> None:
    if bias is not None and indices:
        bias.data[sorted(set(indices))] = 0


def apply_ablation(model, vit_json: dict[str, Any]) -> int:
    high_blocks = model.vision_model.vision_tower_high.vision_tower.blocks
    low_blocks = model.vision_model.vision_tower_low.vision_tower.blocks
    total = 0
    with torch.no_grad():
        for site, layers in vit_json["selected"].items():
            for layer_key, indices in layers.items():
                if not indices:
                    continue
                rows = [int(i) for i in indices]
                if site.startswith("deepseek_high_"):
                    block = high_blocks[int(layer_key)]
                    if site == "deepseek_high_attn_q":
                        third = block.attn.qkv.weight.shape[0] // 3
                        zero_rows(block.attn.qkv.weight[:third, :], rows)
                        zero_bias(block.attn.qkv.bias[:third], rows)
                    elif site == "deepseek_high_attn_k":
                        third = block.attn.qkv.weight.shape[0] // 3
                        zero_rows(block.attn.qkv.weight[third:2 * third, :], rows)
                        zero_bias(block.attn.qkv.bias[third:2 * third], rows)
                    elif site == "deepseek_high_attn_v":
                        third = block.attn.qkv.weight.shape[0] // 3
                        zero_rows(block.attn.qkv.weight[2 * third:, :], rows)
                        zero_bias(block.attn.qkv.bias[2 * third:], rows)
                    elif site == "deepseek_high_attn_out":
                        zero_cols(block.attn.proj.weight, rows)
                    elif site == "deepseek_high_mlp_hidden":
                        zero_rows(block.mlp.lin1.weight, rows)
                        zero_bias(block.mlp.lin1.bias, rows)
                        zero_cols(block.mlp.lin2.weight, rows)
                    elif site == "deepseek_high_mlp_out":
                        zero_rows(block.mlp.lin2.weight, rows)
                        zero_bias(block.mlp.lin2.bias, rows)
                    else:
                        raise ValueError(f"unknown DeepSeek high site: {site}")
                elif site.startswith("deepseek_low_"):
                    block = low_blocks[int(layer_key)]
                    if site == "deepseek_low_attn_q":
                        third = block.attn.qkv.weight.shape[0] // 3
                        zero_rows(block.attn.qkv.weight[:third, :], rows)
                        zero_bias(block.attn.qkv.bias[:third], rows)
                    elif site == "deepseek_low_attn_k":
                        third = block.attn.qkv.weight.shape[0] // 3
                        zero_rows(block.attn.qkv.weight[third:2 * third, :], rows)
                        zero_bias(block.attn.qkv.bias[third:2 * third], rows)
                    elif site == "deepseek_low_attn_v":
                        third = block.attn.qkv.weight.shape[0] // 3
                        zero_rows(block.attn.qkv.weight[2 * third:, :], rows)
                        zero_bias(block.attn.qkv.bias[2 * third:], rows)
                    elif site == "deepseek_low_attn_out":
                        zero_cols(block.attn.proj.weight, rows)
                    elif site == "deepseek_low_mlp_hidden":
                        zero_rows(block.mlp.fc1.weight, rows)
                        zero_bias(block.mlp.fc1.bias, rows)
                        zero_cols(block.mlp.fc2.weight, rows)
                    elif site == "deepseek_low_mlp_out":
                        zero_rows(block.mlp.fc2.weight, rows)
                        zero_bias(block.mlp.fc2.bias, rows)
                    else:
                        raise ValueError(f"unknown DeepSeek low site: {site}")
                else:
                    raise ValueError(f"unknown DeepSeek site: {site}")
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


def clean_generated(text: str) -> str:
    text = text.replace("Ġ", " ").replace("▁", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def textvqa_probes(config_path: str, limit: int, short_prompt: bool) -> list[dict[str, Any]]:
    cfg = load_json(config_path)
    rows = []
    for item in cfg["probes"][:limit]:
        question = item.get("source_question") or item["prompt"]
        prompt = (
            f"Question: {question}\n"
            "Reply with only the short answer in 1-3 words. Do not include any explanation. Do not repeat the question."
        ) if short_prompt else item["prompt"]
        rows.append({**item, "kind": "textvqa", "prompt": prompt})
    return rows


def build_conversation(prompt: str, image_path: str) -> list[dict[str, Any]]:
    return [
        {"role": "User", "content": f"<image_placeholder>{prompt}", "images": [image_path]},
        {"role": "Assistant", "content": ""},
    ]


def generate_one(model, processor, prompt: str, image: Image.Image, image_path: str, max_new_tokens: int) -> str:
    prepare = processor(conversations=build_conversation(prompt, image_path), images=[image], force_batchify=True).to(model.device)
    inputs_embeds = model.prepare_inputs_embeds(**prepare)
    output = model.language_model.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=prepare.attention_mask,
        pad_token_id=processor.tokenizer.eos_token_id,
        bos_token_id=processor.tokenizer.bos_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
    )
    return processor.tokenizer.decode(output[0].detach().cpu().tolist(), skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/path/to/models/deepseek-vl-7b-chat")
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

    print(f"[eval-deepseek-vl] loading {args.model_path}", flush=True)
    processor_cls, _model_cls = import_deepseek_vl()
    processor = processor_cls.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(torch.device(args.device))
    model.eval()

    ablated_count = 0
    if args.vit_json:
        ablated_count = apply_ablation(model, load_json(args.vit_json))
        print(f"[eval-deepseek-vl] applied DeepSeek-VL ablation channels={ablated_count}", flush=True)

    probes = textvqa_probes(args.textvqa_config, args.limit, args.short_prompt)
    results = []
    generation_errors = []
    with torch.no_grad():
        for result_index, probe in enumerate(probes):
            image_path = args.wrong_image_path if args.image_transform == "wrong" and args.wrong_image_path else probe["image_path"]
            image = Image.open(image_path).convert("RGB")
            if args.blank_images:
                image = blank_like(image)
            elif args.image_transform == "blur":
                image = blur_image(image)
            elif args.image_transform == "shuffle":
                image = patch_shuffle(image, seed=args.transform_seed)
            try:
                text = clean_generated(generate_one(model, processor, probe["prompt"], image, image_path, args.max_new_tokens))
            except Exception as exc:  # noqa: BLE001
                text, error = generation_error(exc, probe, result_index)
                generation_errors.append(error)
            row = {**probe, "generated": text, "health": health(text)}
            results.append(row)
            print(f"[eval-deepseek-vl] {probe['name']} -> {text[:120]!r}", flush=True)

    summary = {
        "model_path": args.model_path,
        "vit_json": args.vit_json,
        "ablated": bool(args.vit_json),
        "ablated_count": ablated_count,
        "blank_images": args.blank_images,
        "image_transform": args.image_transform,
        "transform_seed": args.transform_seed,
        "wrong_image_path": args.wrong_image_path,
        "short_prompt": args.short_prompt,
        "skip_text_probes": args.skip_text_probes,
        "num_results": len(results),
        "results": results,
    }
    add_run_status(summary, generation_errors)
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(f"[eval-deepseek-vl] wrote {out}")
    exit_if_generation_errors(generation_errors)


if __name__ == "__main__":
    main()
