#!/usr/bin/env python3
"""Build layer-module matched random ViT channel sets."""

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict


VIT_DIMS = {
    "vit_attn_q": 1280,
    "vit_attn_k": 1280,
    "vit_attn_v": 1280,
    "vit_attn_out": 1280,
    "vit_mlp_gate": 3420,
    "vit_mlp_up": 3420,
    "vit_mlp_hidden": 3420,
    "vit_mlp_out": 1280,
}


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(data: Any, path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template_json", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    template = _load_json(args.template_json)
    selected_template: Dict[str, Dict[str, list]] = template["selected"]
    rng = random.Random(args.seed)

    selected = {}
    selected_counts = {}
    for act_type, layers in selected_template.items():
        if act_type not in VIT_DIMS:
            raise ValueError(f"unknown ViT act_type: {act_type}")
        dim = VIT_DIMS[act_type]
        selected[act_type] = {}
        selected_counts[act_type] = {}
        for layer_key, original_indices in layers.items():
            count = len(original_indices)
            if count > dim:
                raise ValueError(f"count {count} exceeds dim {dim} for {act_type}/{layer_key}")
            random_indices = sorted(rng.sample(range(dim), count)) if count else []
            selected[act_type][layer_key] = random_indices
            selected_counts[act_type][layer_key] = count

    summary = {
        "source_template": args.template_json,
        "seed": args.seed,
        "matched_by": "act_type + layer + count",
        "selected": selected,
        "selected_counts": selected_counts,
        "total_selected": int(sum(sum(layer_counts.values()) for layer_counts in selected_counts.values())),
    }
    _save_json(summary, args.output_json)
    print(f"[matched-random-vit] wrote {args.output_json}")
    print({"total_selected": summary["total_selected"]})


if __name__ == "__main__":
    main()
