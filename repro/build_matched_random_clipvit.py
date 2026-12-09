#!/usr/bin/env python3
"""Build matched-random CLIP-ViT channel sets for LLaVA-1.5."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


CLIPVIT_DIMS = {
    "clipvit_attn_q": 1024,
    "clipvit_attn_k": 1024,
    "clipvit_attn_v": 1024,
    "clipvit_attn_out": 1024,
    "clipvit_mlp_fc1": 4096,
    "clipvit_mlp_fc2": 1024,
}


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: str, data: Any) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template_json", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    template = load_json(args.template_json)
    selected_template = template["selected"]
    rng = random.Random(args.seed)

    selected, selected_counts = {}, {}
    for site, layers in selected_template.items():
        if site not in CLIPVIT_DIMS:
            raise ValueError(f"unknown CLIP-ViT site: {site}")
        dim = CLIPVIT_DIMS[site]
        selected[site], selected_counts[site] = {}, {}
        for layer_key, original in layers.items():
            count = len(original)
            selected[site][layer_key] = sorted(rng.sample(range(dim), count)) if count else []
            selected_counts[site][layer_key] = count

    summary = {
        "source_template": args.template_json,
        "seed": args.seed,
        "matched_by": "act_type + layer + count",
        "selected": selected,
        "selected_counts": selected_counts,
        "total_selected": int(sum(sum(layer_counts.values()) for layer_counts in selected_counts.values())),
    }
    save_json(args.output_json, summary)
    print(f"[matched-random-clipvit] wrote {args.output_json} total={summary['total_selected']}")


if __name__ == "__main__":
    main()
