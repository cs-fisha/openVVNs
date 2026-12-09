#!/usr/bin/env python3
"""Build matched-random InternViT channel sets, matched per (act_type, layer, count).

The dims are different from Qwen2.5-VL ViT, so we ship a separate builder."""

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict


INTERNVIT_DIMS = {
    "internvit_attn_q": 1024,
    "internvit_attn_k": 1024,
    "internvit_attn_v": 1024,
    "internvit_attn_out": 1024,
    "internvit_mlp_fc1": 4096,
    "internvit_mlp_fc2": 1024,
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

    selected, selected_counts = {}, {}
    for act_type, layers in selected_template.items():
        if act_type not in INTERNVIT_DIMS:
            raise ValueError(f"unknown InternViT act_type: {act_type}")
        dim = INTERNVIT_DIMS[act_type]
        selected[act_type], selected_counts[act_type] = {}, {}
        for layer_key, original in layers.items():
            count = len(original)
            selected[act_type][layer_key] = sorted(rng.sample(range(dim), count)) if count else []
            selected_counts[act_type][layer_key] = count

    summary = {
        "source_template": args.template_json,
        "seed": args.seed,
        "matched_by": "act_type + layer + count",
        "selected": selected,
        "selected_counts": selected_counts,
        "total_selected": int(sum(sum(c.values()) for c in selected_counts.values())),
    }
    _save_json(summary, args.output_json)
    print(f"[matched-random-internvit] wrote {args.output_json} total={summary['total_selected']}")


if __name__ == "__main__":
    main()
