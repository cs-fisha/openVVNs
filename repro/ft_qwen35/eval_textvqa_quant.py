#!/usr/bin/env python3
"""Evaluate Qwen3.5 TextVQA with optional VVN-aware vision quantization."""

from __future__ import annotations

import argparse
import json
import re
import string
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from quantize_qwen35_vision import (
    apply_vision_quantization,
    assert_matched_protection_budget,
    load_selection,
)
from packed_int4_vvn import load_packed_artifact


ARTICLES = {"a", "an", "the"}
NUMBER_WORDS = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}


def normalize_answer(text: str) -> str:
    text = text.replace("\n", " ").replace("\t", " ").strip().lower()
    text = re.sub(r"(?<!\d)[.,](?!\d)", " ", text)
    text = "".join(" " if char in string.punctuation and char not in {"'", ":"} else char for char in text)
    return " ".join(NUMBER_WORDS.get(word, word) for word in text.split() if word not in ARTICLES)


def vqa_soft_score(prediction: str, answers: list[str]) -> float:
    matches = sum(answer == prediction for answer in answers)
    matched_annotator = min(max(matches - 1, 0) / 3.0, 1.0)
    other_annotator = min(matches / 3.0, 1.0)
    return (matches * matched_annotator + (len(answers) - matches) * other_annotator) / len(answers)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--image_root", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample_offset", type=int, default=0)
    parser.add_argument("--limit_samples", type=int, default=500)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument(
        "--disable_thinking",
        action="store_true",
        help="ask the Qwen3.5 chat template to skip its reasoning block",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--quant_strategy", choices=["none", "base", "vvn", "random"], default="none")
    parser.add_argument("--selection", default="")
    parser.add_argument("--vvn_template", default="")
    parser.add_argument("--low_bits", type=int, default=4)
    parser.add_argument("--group_size", type=int, default=128)
    parser.add_argument(
        "--quant_scheme",
        choices=["symmetric", "affine"],
        default="symmetric",
        help="affine is a diagnostic full-codebook control, not the Phase-1 main-table quantizer",
    )
    parser.add_argument(
        "--protection_mapping",
        choices=["producer_only", "producer_consumer"],
        default="producer_only",
        help="protect producer rows only, or producer rows plus direct consumer columns",
    )
    parser.add_argument("--packed_artifact", type=Path)
    parser.add_argument(
        "--packed_load_device",
        default="cpu",
        help="device used while loading packed buffers before the full model is moved",
    )
    args = parser.parse_args()
    if not args.packed_artifact and args.quant_strategy in {"vvn", "random"} and not args.selection:
        parser.error("--selection is required for vvn/random protection")
    if not args.packed_artifact and args.quant_strategy == "random" and not args.vvn_template:
        parser.error("--vvn_template is required to audit random-match counts")

    all_rows = json.loads(Path(args.annotations).read_text(encoding="utf-8"))["data"]
    rows = all_rows[args.sample_offset: args.sample_offset + args.limit_samples]
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, low_cpu_mem_usage=True
    )

    quantization = None
    if args.packed_artifact:
        quantization = load_packed_artifact(model, args.packed_artifact, args.packed_load_device)
        quantization = {
            **quantization,
            "strategy": args.quant_strategy,
            "packed_artifact": str(args.packed_artifact),
            "kernel": "aten._weight_int4pack_mm",
        }
        print(
            f"[vision-quant] packed strategy={args.quant_strategy} "
            f"artifact={args.packed_artifact}", flush=True
        )
    elif args.quant_strategy != "none":
        selection = load_selection(args.selection)
        if args.quant_strategy == "random":
            assert_matched_protection_budget(
                model,
                selection,
                load_selection(args.vvn_template),
                protection_mapping=args.protection_mapping,
                low_bits=args.low_bits,
            )
        quantization = apply_vision_quantization(
            model,
            selection,
            low_bits=args.low_bits,
            group_size=args.group_size,
            protection_mapping=args.protection_mapping,
            quant_scheme=args.quant_scheme,
        )
        quantization.update({
            "strategy": args.quant_strategy,
            "selection": args.selection or None,
            "vvn_template": args.vvn_template or None,
        })
        print(
            f"[vision-quant] strategy={args.quant_strategy} low_bits={args.low_bits} "
            f"protected={quantization['protected_scalars']}/{quantization['total_scalars']} "
            f"effective_bits={quantization['effective_bits_per_quantized_weight']:.6f} "
            f"relative_mse={quantization['relative_weight_mse']:.8f}", flush=True
        )
    model.to(args.device).eval()

    predictions = []
    soft_total = 0.0
    modal_total = 0
    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            messages = [{"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": f'{row["question"]} Answer using a single word or phrase.'},
            ]}]
            prompt = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=not args.disable_thinking,
            )
            inputs = processor(
                text=prompt,
                images=Image.open(Path(args.image_root) / f'{row["image_id"]}.jpg').convert("RGB"),
                return_tensors="pt",
            )
            inputs = {key: value.to(args.device) for key, value in inputs.items()}
            generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            answer = processor.decode(
                generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
            ).strip()
            normalized = normalize_answer(answer)
            gold = [normalize_answer(item) for item in row["answers"]]
            modal_answer = Counter(gold).most_common(1)[0][0]
            soft_score = vqa_soft_score(normalized, gold)
            modal_match = int(normalized == modal_answer)
            soft_total += soft_score
            modal_total += modal_match
            predictions.append({
                "question_id": row["question_id"], "image_id": row["image_id"],
                "question": row["question"], "prediction": answer,
                "normalized_prediction": normalized, "answers": row["answers"],
                "modal_answer": modal_answer, "vqa_soft_score": soft_score,
                "modal_exact_match": modal_match,
            })
            if index % 25 == 0 or index == len(rows):
                print(
                    f"[eval] {index}/{len(rows)} soft={soft_total/index:.4f} "
                    f"modal_em={modal_total/index:.4f}", flush=True
                )

    result = {
        "model": args.model,
        "annotations": args.annotations,
        "sample_policy": "contiguous_official_val_slice",
        "sample_offset": args.sample_offset,
        "num_samples": len(rows),
        "max_new_tokens": args.max_new_tokens,
        "disable_thinking": args.disable_thinking,
        "prompt_suffix": "Answer using a single word or phrase.",
        "vision_quantization": quantization,
        "vqa_soft_accuracy": soft_total / len(rows),
        "modal_exact_match": modal_total / len(rows),
        "predictions": predictions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    summary = {key: value for key, value in result.items() if key != "predictions"}
    if quantization:
        summary["vision_quantization"] = {
            key: value
            for key, value in quantization.items()
            if key not in {"tensor_budget", "layers"}
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
