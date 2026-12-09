#!/usr/bin/env python3
"""Measure LLaVA BF16 and packed-INT4 storage, CUDA memory, and latency."""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration

from packed_int4_llava import load_artifact


def tensor_storage_bytes(model: torch.nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for tensor in [*model.parameters(), *model.buffers()]:
        pointer = tensor.untyped_storage().data_ptr()
        if pointer not in seen:
            seen.add(pointer)
            total += tensor.untyped_storage().nbytes()
    return total


def timed(function, warmup: int, repeats: int) -> dict[str, float | list[float]]:
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    values = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        function()
        end.record()
        torch.cuda.synchronize()
        values.append(float(start.elapsed_time(end)))
    values_t = torch.tensor(values)
    return {
        "mean": float(values_t.mean()),
        "std": float(values_t.std()),
        "p50": float(torch.quantile(values_t, 0.50)),
        "p95": float(torch.quantile(values_t, 0.95)),
        "samples": values,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--artifact", default="")
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--visual_repeats", type=int, default=20)
    parser.add_argument("--generate_repeats", type=int, default=8)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    probe = config["probes"][0]
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    started = time.perf_counter()
    model = LlavaForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    )
    metadata = load_artifact(model, Path(args.artifact), "cpu") if args.artifact else None
    model = model.to(args.device).eval()
    model.config.use_cache = True
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    steady_allocated = torch.cuda.memory_allocated()
    steady_reserved = torch.cuda.memory_reserved()
    model_storage = tensor_storage_bytes(model)

    question = probe.get("source_question") or probe.get("prompt") or "What is shown?"
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image = Image.open(probe["image_path"]).convert("RGB")
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    inputs = {key: value.to(args.device) for key, value in inputs.items()}

    def visual_forward() -> None:
        with torch.inference_mode():
            model.get_image_features(pixel_values=inputs["pixel_values"])

    def generate() -> None:
        with torch.inference_mode():
            model.generate(**inputs, min_new_tokens=16, max_new_tokens=16, do_sample=False, num_beams=1)

    with torch.inference_mode():
        generated = model.generate(**inputs, min_new_tokens=16, max_new_tokens=16, do_sample=False, num_beams=1)
    generated_tokens = int(generated.shape[1] - inputs["input_ids"].shape[1])
    torch.cuda.reset_peak_memory_stats()
    visual = timed(visual_forward, warmup=3, repeats=args.visual_repeats)
    generation = timed(generate, warmup=2, repeats=args.generate_repeats)
    output = {
        "mode": "packed_int4" if args.artifact else "bf16",
        "model": args.model,
        "artifact": args.artifact or None,
        "artifact_metadata": {k: v for k, v in (metadata or {}).items() if k != "layers"} or None,
        "load_seconds": time.perf_counter() - started,
        "model_tensor_storage_bytes": model_storage,
        "steady_cuda_allocated_bytes": steady_allocated,
        "steady_cuda_reserved_bytes": steady_reserved,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        "visual_encode_ms_mean": visual["mean"], "visual_encode_ms_p95": visual["p95"],
        "generate_16_tokens_ms_mean": generation["mean"], "generate_16_tokens_ms_p95": generation["p95"],
        "visual_timing": visual, "generation_timing": generation,
        "generated_new_tokens": generated_tokens, "fixed_new_tokens": generated_tokens == 16,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
