#!/usr/bin/env python3
"""Evaluate a local LLaVA checkpoint on a deterministic TextVQA val slice."""

from __future__ import annotations

import argparse
import json
import re
import string
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoProcessor, LlavaForConditionalGeneration

from mask_grad_clipvit import load_selection
from quantize_clipvit import (
    apply_mixed_precision_quantization,
    apply_producer_consumer_quantization,
    assert_matched_counts,
    build_high_norm_selection,
    save_selection,
)
from packed_int4_llava import load_artifact


ARTICLES = {"a", "an", "the"}
CONTRACTIONS = {
    "cant": "can't", "couldnt": "couldn't", "didnt": "didn't", "doesnt": "doesn't",
    "dont": "don't", "hasnt": "hasn't", "havent": "haven't", "hes": "he's",
    "im": "i'm", "isnt": "isn't", "its": "it's", "ive": "i've", "shouldnt": "shouldn't",
    "wasnt": "wasn't", "werent": "weren't", "wont": "won't", "wouldnt": "wouldn't",
    "youre": "you're", "youve": "you've",
}
NUMBER_WORDS = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}


def normalize_answer(text: str) -> str:
    text = text.replace("\n", " ").replace("\t", " ").strip().lower()
    text = re.sub(r"(?<!\d)[.,](?!\d)", " ", text)
    text = "".join(" " if char in string.punctuation and char not in {"'", ":"} else char for char in text)
    words = []
    for word in text.split():
        word = NUMBER_WORDS.get(word, word)
        if word not in ARTICLES:
            words.append(CONTRACTIONS.get(word, word))
    return " ".join(words)


def vqa_soft_score(prediction: str, answers: list[str]) -> float:
    matches = sum(answer == prediction for answer in answers)
    matched_annotator = min(max(matches - 1, 0) / 3.0, 1.0)
    other_annotator = min(matches / 3.0, 1.0)
    return (matches * matched_annotator + (len(answers) - matches) * other_annotator) / len(answers)


def load_model(
    base_model: str,
    checkpoint: str,
    vision_state: str,
    device: str,
    *,
    vision_quant_strategy: str,
    vision_quant_selection: str,
    vision_quant_template: str,
    vision_quant_high_norm_output: str,
    vision_quant_low_bits: int,
    vision_quant_group_size: int,
    vision_quant_producer_consumer: bool,
    packed_artifact: str,
    packed_strategy: str,
) -> tuple[Any, Any, dict[str, Any] | None]:
    processor_path = checkpoint or base_model
    processor = AutoProcessor.from_pretrained(processor_path, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    if checkpoint and (Path(checkpoint) / "adapter_config.json").exists():
        from peft import PeftModel

        model = LlavaForConditionalGeneration.from_pretrained(
            base_model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
        )
        model = PeftModel.from_pretrained(model, checkpoint, local_files_only=True)
    else:
        model = LlavaForConditionalGeneration.from_pretrained(
            checkpoint or base_model,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
    if vision_state:
        target = model.get_base_model() if hasattr(model, "get_base_model") else model
        incompatible = target.load_state_dict(load_file(vision_state), strict=False)
        loaded = len(load_file(vision_state))
        print(
            f"[vision-state] loaded={loaded} missing={len(incompatible.missing_keys)} "
            f"unexpected={len(incompatible.unexpected_keys)}",
            flush=True,
        )
    quantization = None
    if packed_artifact:
        quantization = load_artifact(model, Path(packed_artifact), "cpu")
        quantization = {**quantization, "strategy": packed_strategy, "packed_artifact": packed_artifact}
        print(f"[packed-int4] strategy={packed_strategy} artifact={packed_artifact}", flush=True)
    elif vision_quant_strategy:
        template = load_selection(vision_quant_template)
        if vision_quant_strategy == "high_norm":
            selection = build_high_norm_selection(model, template)
            if vision_quant_high_norm_output:
                save_selection(
                    Path(vision_quant_high_norm_output), selection,
                    source_template=vision_quant_template,
                )
        else:
            selection = load_selection(vision_quant_selection)
            if any(selection.values()):
                assert_matched_counts(selection, template)
        quantize = apply_producer_consumer_quantization if vision_quant_producer_consumer else apply_mixed_precision_quantization
        quantization = quantize(
            model,
            selection,
            low_bits=vision_quant_low_bits,
            group_size=vision_quant_group_size,
        )
        quantization["strategy"] = vision_quant_strategy
        quantization["selection"] = vision_quant_selection or vision_quant_high_norm_output
        quantization["template"] = vision_quant_template
        print(
            "[vision-quant] "
            f"strategy={vision_quant_strategy} low_bits={vision_quant_low_bits} "
            f"protected={quantization['protected_scalars']}/{quantization['total_scalars']} "
            f"effective_bits={quantization['effective_bits_per_quantized_weight']:.6f} "
            f"relative_mse={quantization['relative_weight_mse']:.8f}",
            flush=True,
        )
    model.to(device).eval()
    model.config.use_cache = True
    return model, processor, quantization


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--vision_state", default="")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--image_root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample_offset", type=int, default=0)
    parser.add_argument("--limit_samples", type=int, default=500)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--prompt_suffix", default="Answer using a single word or phrase.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--vision_quant_strategy", choices=["vvn", "random", "high_norm"], default="")
    parser.add_argument("--vision_quant_selection", default="")
    parser.add_argument("--vision_quant_template", default="")
    parser.add_argument("--vision_quant_high_norm_output", default="")
    parser.add_argument("--vision_quant_low_bits", type=int, default=4)
    parser.add_argument("--vision_quant_group_size", type=int, default=128)
    parser.add_argument("--vision_quant_producer_consumer", action="store_true")
    parser.add_argument("--packed_artifact", default="")
    parser.add_argument("--packed_strategy", choices=["base", "vvn", "random"], default="base")
    args = parser.parse_args()

    if args.vision_quant_strategy:
        if not args.vision_quant_template:
            parser.error("--vision_quant_template is required for mixed-precision vision quantization")
        if args.vision_quant_strategy != "high_norm" and not args.vision_quant_selection:
            parser.error("--vision_quant_selection is required for vvn/random protection")

    with open(args.annotations, "r", encoding="utf-8") as handle:
        all_rows = json.load(handle)["data"]
    rows = all_rows[args.sample_offset: args.sample_offset + args.limit_samples]
    model, processor, quantization = load_model(
        args.base_model, args.checkpoint, args.vision_state, args.device,
        vision_quant_strategy=args.vision_quant_strategy,
        vision_quant_selection=args.vision_quant_selection,
        vision_quant_template=args.vision_quant_template,
        vision_quant_high_norm_output=args.vision_quant_high_norm_output,
        vision_quant_low_bits=args.vision_quant_low_bits,
        vision_quant_group_size=args.vision_quant_group_size,
        vision_quant_producer_consumer=args.vision_quant_producer_consumer,
        packed_artifact=args.packed_artifact,
        packed_strategy=args.packed_strategy,
    )

    predictions: list[dict[str, Any]] = []
    soft_total = 0.0
    modal_total = 0
    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            image_path = Path(args.image_root) / f'{row["image_id"]}.jpg'
            question = f'{row["question"]} {args.prompt_suffix}'.strip()
            user = [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": question}
            ]}]
            prompt = processor.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=prompt, images=Image.open(image_path).convert("RGB"), return_tensors="pt")
            inputs = {key: value.to(args.device) for key, value in inputs.items()}
            generated = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1
            )
            answer = processor.decode(
                generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
            ).strip()
            normalized = normalize_answer(answer)
            gold = [normalize_answer(item) for item in row["answers"]]
            counts = Counter(gold)
            soft_score = vqa_soft_score(normalized, gold)
            modal_answer = counts.most_common(1)[0][0]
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
        "base_model": args.base_model,
        "checkpoint": args.checkpoint or None,
        "vision_state": args.vision_state or None,
        "base_weights_only": not args.checkpoint and not args.vision_state,
        "annotations": args.annotations,
        "sample_policy": "contiguous_official_val_slice",
        "sample_offset": args.sample_offset,
        "num_samples": len(rows),
        "max_new_tokens": args.max_new_tokens,
        "prompt_suffix": args.prompt_suffix,
        "vision_quantization": quantization,
        "vqa_soft_accuracy": soft_total / len(rows),
        "modal_exact_match": modal_total / len(rows),
        "predictions": predictions,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {key: value for key, value in result.items() if key != "predictions"}
    if summary["vision_quantization"]:
        summary["vision_quantization"] = {
            key: value
            for key, value in summary["vision_quantization"].items()
            if key != "tensor_budget"
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
