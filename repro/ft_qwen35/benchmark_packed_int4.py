#!/usr/bin/env python3
"""Benchmark BF16 or packed-INT4 Qwen3.5 vision inference and memory."""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from packed_int4_vvn import load_packed_artifact


def tensor_storage_bytes(model: torch.nn.Module) -> int:
    seen = set()
    total = 0
    for tensor in [*model.parameters(), *model.buffers()]:
        pointer = tensor.untyped_storage().data_ptr()
        if pointer not in seen:
            seen.add(pointer)
            total += tensor.untyped_storage().nbytes()
    return total


def cuda_time_ms(function, warmup: int, repeats: int) -> dict[str, float | list[float]]:
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        function()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    values = torch.tensor(samples)
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
        "p50": float(torch.quantile(values, 0.50)),
        "p90": float(torch.quantile(values, 0.90)),
        "p95": float(torch.quantile(values, 0.95)),
        "p99": float(torch.quantile(values, 0.99)),
        "cv": float(values.std() / values.mean()),
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--visual_repeats", type=int, default=30)
    parser.add_argument("--generate_repeats", type=int, default=10)
    parser.add_argument("--max_image_pixels", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    torch.cuda.reset_peak_memory_stats()
    load_started = time.perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to(args.device).eval()
    metadata = None
    if args.artifact:
        metadata = load_packed_artifact(model, args.artifact, args.device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_started
    steady_allocated = torch.cuda.memory_allocated()
    steady_reserved = torch.cuda.memory_reserved()
    model_storage = tensor_storage_bytes(model)

    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": args.question},
    ]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image = Image.open(args.image).convert("RGB")
    original_image_size = image.size
    if args.max_image_pixels > 0 and image.width * image.height > args.max_image_pixels:
        scale = math.sqrt(args.max_image_pixels / float(image.width * image.height))
        image = image.resize((max(28, int(image.width * scale)), max(28, int(image.height * scale))))
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    inputs = {key: value.to(args.device) for key, value in inputs.items()}

    def visual_forward() -> None:
        with torch.inference_mode():
            model.model.get_image_features(
                inputs["pixel_values"], image_grid_thw=inputs["image_grid_thw"]
            )

    def generate() -> None:
        with torch.inference_mode():
            model.generate(
                **inputs,
                min_new_tokens=16,
                max_new_tokens=16,
                do_sample=False,
                pad_token_id=processor.tokenizer.eos_token_id,
            )

    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            min_new_tokens=16,
            max_new_tokens=16,
            do_sample=False,
            pad_token_id=processor.tokenizer.eos_token_id,
        )
    generated_new_tokens = int(generated.shape[1] - inputs["input_ids"].shape[1])

    torch.cuda.reset_peak_memory_stats()
    visual_timing = cuda_time_ms(visual_forward, warmup=3, repeats=args.visual_repeats)
    generation_timing = cuda_time_ms(generate, warmup=2, repeats=args.generate_repeats)
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()

    result = {
        "mode": "packed_int4" if args.artifact else "bf16",
        "model": args.model,
        "artifact": str(args.artifact) if args.artifact else None,
        "artifact_metadata": {
            key: value for key, value in (metadata or {}).items() if key != "layers"
        } or None,
        "load_seconds": load_seconds,
        "model_tensor_storage_bytes": model_storage,
        "steady_cuda_allocated_bytes": steady_allocated,
        "steady_cuda_reserved_bytes": steady_reserved,
        "peak_cuda_allocated_bytes": peak_allocated,
        "peak_cuda_reserved_bytes": peak_reserved,
        "image_path": str(args.image),
        "original_image_size": list(original_image_size),
        "evaluated_image_size": list(image.size),
        "max_image_pixels": args.max_image_pixels,
        "visual_tokens": int(inputs["pixel_values"].shape[0]),
        "image_grid_thw": inputs["image_grid_thw"].detach().cpu().tolist(),
        "visual_encode_ms_mean": visual_timing["mean"],
        "visual_encode_ms_std": visual_timing["std"],
        "visual_encode_ms_p50": visual_timing["p50"],
        "visual_encode_ms_p95": visual_timing["p95"],
        "visual_timing": visual_timing,
        "generate_16_tokens_ms_mean": generation_timing["mean"],
        "generate_16_tokens_ms_std": generation_timing["std"],
        "generate_16_tokens_ms_p50": generation_timing["p50"],
        "generate_16_tokens_ms_p95": generation_timing["p95"],
        "generation_timing": generation_timing,
        "generated_new_tokens": generated_new_tokens,
        "fixed_new_tokens": generated_new_tokens == 16,
        "sequential_generations_per_second": 1000.0 / generation_timing["mean"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
