#!/usr/bin/env python3
"""Evaluate original LLaVA on a fixed VQA config with fake or packed quantization."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from PIL import Image

from eval_textvqa import load_model


def shrink(image: Image.Image, max_pixels: int) -> Image.Image:
    if max_pixels <= 0 or image.width * image.height <= max_pixels:
        return image
    scale = math.sqrt(max_pixels / float(image.width * image.height))
    return image.resize((max(28, int(image.width * scale)), max(28, int(image.height * scale))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--max_image_pixels", type=int, default=200704)
    parser.add_argument("--experiment", choices=["bf16", "simulation", "vit_packed", "full_packed"], required=True)
    parser.add_argument("--method", choices=["bf16", "base", "vvn", "random"], required=True)
    parser.add_argument("--artifact", default="")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    template = root / "selections/quantization/llava15_textvqa2_alpha0004.json"
    selections = {
        "base": root / "selections/quantization/llava_empty_selection.json",
        "vvn": template,
        "random": root / "selections/quantization/llava15_textvqa2_alpha0004_random_seed0.json",
    }
    fake = args.experiment == "simulation" and args.method != "bf16"
    model, processor, quantization = load_model(
        args.model, "", "", args.device,
        vision_quant_strategy=args.method if fake else "",
        vision_quant_selection=str(selections[args.method]) if fake else "",
        vision_quant_template=str(template) if fake else "",
        vision_quant_high_norm_output="", vision_quant_low_bits=4,
        vision_quant_group_size=128, vision_quant_producer_consumer=True,
        packed_artifact=args.artifact, packed_strategy=args.method if args.method != "bf16" else "base",
    )
    probes = json.loads(Path(args.config).read_text(encoding="utf-8"))["probes"][:args.limit]
    results = []
    with torch.inference_mode():
        for index, probe in enumerate(probes, 1):
            question = probe.get("source_question") or probe["prompt"]
            prompt = (
                f"Question: {question}\nReply with only the short answer in 1-3 words. "
                "Do not include any explanation. Do not repeat the question."
            )
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image = shrink(Image.open(probe["image_path"]).convert("RGB"), args.max_image_pixels)
            inputs = processor(text=text, images=image, return_tensors="pt")
            inputs = {key: value.to(args.device) for key, value in inputs.items()}
            generated = model.generate(**inputs, max_new_tokens=32, do_sample=False, num_beams=1)
            answer = processor.decode(generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            results.append({**probe, "kind": "textvqa", "generated": answer})
            if index % 50 == 0 or index == len(probes):
                print(f"[eval-llava] {index}/{len(probes)} {probe['name']} -> {answer[:80]!r}", flush=True)
    output = {
        "model_path": args.model,
        "checkpoint": None, "vision_state": None, "base_weights_only": True,
        "experiment": args.experiment, "method": args.method,
        "quantization": quantization, "num_results": len(results), "results": results,
        "run_status": "passed", "generation_error_count": 0,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
