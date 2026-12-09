#!/usr/bin/env python3
"""Detect Qwen3.5 vision channels that are highly active for two TextVQA probes."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


SITE_MODULES = {
    "qwen35_attn_out": "attn.proj",
    "qwen35_mlp_fc1": "mlp.linear_fc1",
    "qwen35_mlp_fc2": "mlp.linear_fc2",
}


def channel_scores(output: torch.Tensor) -> torch.Tensor:
    return output.detach().float().reshape(-1, output.shape[-1]).abs().amax(dim=0).cpu()


def collect_probe_scores(
    model: torch.nn.Module,
    processor: Any,
    *,
    image_path: Path,
    question: str,
    device: str,
) -> dict[str, dict[int, torch.Tensor]]:
    scores: dict[str, dict[int, torch.Tensor]] = {
        site: {} for site in ["qwen35_attn_q", "qwen35_attn_k", "qwen35_attn_v", *SITE_MODULES]
    }
    handles = []
    blocks = model.model.visual.blocks

    for layer, block in enumerate(blocks):
        def qkv_hook(_module: torch.nn.Module, _inputs: Any, output: torch.Tensor, layer: int = layer) -> None:
            q, k, v = output.chunk(3, dim=-1)
            scores["qwen35_attn_q"][layer] = channel_scores(q)
            scores["qwen35_attn_k"][layer] = channel_scores(k)
            scores["qwen35_attn_v"][layer] = channel_scores(v)

        handles.append(block.attn.qkv.register_forward_hook(qkv_hook))
        for site, module_path in SITE_MODULES.items():
            parent, leaf = module_path.split(".")
            module = getattr(getattr(block, parent), leaf)

            def output_hook(
                _module: torch.nn.Module,
                _inputs: Any,
                output: torch.Tensor,
                *,
                site: str = site,
                layer: int = layer,
            ) -> None:
                scores[site][layer] = channel_scores(output)

            handles.append(module.register_forward_hook(output_hook))

    messages = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": f"{question} Answer using a single word or phrase."},
    ]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=prompt,
        images=Image.open(image_path).convert("RGB"),
        return_tensors="pt",
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    try:
        with torch.inference_mode():
            model(**inputs, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()

    expected = len(blocks) * len(scores)
    observed = sum(len(layers) for layers in scores.values())
    if observed != expected:
        raise RuntimeError(f"incomplete activation capture: observed {observed}/{expected}")
    return scores


def top_indices(scores: torch.Tensor, alpha: float) -> list[int]:
    count = max(1, math.floor(alpha * scores.numel()))
    return sorted(torch.topk(scores, count, largest=True, sorted=False).indices.tolist())


def random_matched_selection(
    selected: dict[str, dict[int, list[int]]],
    dimensions: dict[str, dict[int, int]],
    *,
    seed: int,
) -> dict[str, dict[int, list[int]]]:
    rng = random.Random(seed)
    result: dict[str, dict[int, list[int]]] = {}
    for site, layers in selected.items():
        result[site] = {}
        for layer, indices in layers.items():
            candidates = sorted(set(range(dimensions[site][layer])) - set(indices))
            result[site][layer] = sorted(rng.sample(candidates, len(indices)))
    return result


def serializable_selection(selection: dict[str, dict[int, list[int]]]) -> dict[str, dict[str, list[int]]]:
    return {
        site: {str(layer): indices for layer, indices in layers.items()}
        for site, layers in selection.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--image_root", required=True)
    parser.add_argument("--probe_image_id", action="append", required=True)
    parser.add_argument("--alpha", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--random_output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if len(args.probe_image_id) != 2:
        parser.error("exactly two --probe_image_id values are required")

    annotations = json.loads(Path(args.annotations).read_text(encoding="utf-8"))["data"]
    probes = []
    for image_id in args.probe_image_id:
        row = next((item for item in annotations if item["image_id"] == image_id), None)
        if row is None:
            parser.error(f"probe image ID not found in annotations: {image_id}")
        probes.append({
            "image_id": image_id,
            "image_path": str(Path(args.image_root) / f"{image_id}.jpg"),
            "question_id": row["question_id"],
            "question": row["question"],
        })

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to(args.device).eval()

    probe_scores = [
        collect_probe_scores(
            model, processor,
            image_path=Path(probe["image_path"]),
            question=probe["question"],
            device=args.device,
        )
        for probe in probes
    ]
    selected: dict[str, dict[int, list[int]]] = {}
    dimensions: dict[str, dict[int, int]] = {}
    summaries = [{"probe": probe, "sites": {}} for probe in probes]
    for site, first_layers in probe_scores[0].items():
        selected[site] = {}
        dimensions[site] = {}
        for layer, first_score in first_layers.items():
            dimensions[site][layer] = first_score.numel()
            per_probe = [top_indices(scores[site][layer], args.alpha) for scores in probe_scores]
            selected[site][layer] = sorted(set(per_probe[0]) & set(per_probe[1]))
            for probe_index, scores in enumerate(probe_scores):
                summaries[probe_index]["sites"].setdefault(site, {})[str(layer)] = {
                    "dimension": scores[site][layer].numel(),
                    "k": len(per_probe[probe_index]),
                    "max_abs_activation": float(scores[site][layer].max()),
                    "top_indices": per_probe[probe_index],
                }

    random_selection = random_matched_selection(selected, dimensions, seed=args.seed)
    total_selected = sum(len(v) for layers in selected.values() for v in layers.values())
    payload = {
        "model_path": args.model,
        "config": "qwen3.5 vision max_abs_activation two_probe_intersection",
        "score_mode": "max_abs_activation_over_visual_tokens",
        "alpha": args.alpha,
        "num_probes": len(probes),
        "probes": probes,
        "selected": serializable_selection(selected),
        "selected_counts": {
            site: {str(layer): len(indices) for layer, indices in layers.items()}
            for site, layers in selected.items()
        },
        "dimensions": {
            site: {str(layer): dim for layer, dim in layers.items()}
            for site, layers in dimensions.items()
        },
        "total_selected": total_selected,
        "per_probe_summary": summaries,
    }
    random_payload = {
        "source_template": str(args.output),
        "seed": args.seed,
        "matched_by": "site + layer + count",
        "excluded_detected_indices": True,
        "selected": serializable_selection(random_selection),
        "total_selected": total_selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.random_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    args.random_output.write_text(json.dumps(random_payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "model": args.model,
        "alpha": args.alpha,
        "depth": len(model.model.visual.blocks),
        "total_selected": total_selected,
        "selected_by_site": {
            site: sum(len(indices) for indices in layers.values())
            for site, layers in selected.items()
        },
        "output": str(args.output),
        "random_output": str(args.random_output),
    }, indent=2))


if __name__ == "__main__":
    main()
