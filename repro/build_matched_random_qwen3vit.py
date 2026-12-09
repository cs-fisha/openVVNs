#!/usr/bin/env python3
"""Build matched-random Qwen3-VL ViT channel sets, matched per (act_type, layer, count)."""

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict


QWEN3VIT_DIMS = {
    "qwen3vit_attn_q": 1152,
    "qwen3vit_attn_k": 1152,
    "qwen3vit_attn_v": 1152,
    "qwen3vit_attn_out": 1152,
    "qwen3vit_mlp_fc1": 4304,
    "qwen3vit_mlp_fc2": 1152,
}


def _load_json(p): return json.load(open(p, "r", encoding="utf-8"))


def _save_json(d, p):
    out = Path(p); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template_json", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--exclude_template_json",
        default="",
        help="VVN template whose selected channels must be excluded from random draws",
    )
    args = parser.parse_args()
    template = _load_json(args.template_json)
    dims = template.get("site_dims") or QWEN3VIT_DIMS
    selected_template: Dict[str, Dict[str, list]] = template["selected"]
    exclude_template = _load_json(args.exclude_template_json) if args.exclude_template_json else None
    excluded_selected = (exclude_template or {}).get("selected", {})
    rng = random.Random(args.seed)
    selected, counts = {}, {}
    for act_type, layers in selected_template.items():
        if act_type not in dims:
            raise ValueError(f"unknown qwen3vit act_type: {act_type}")
        dim = int(dims[act_type])
        selected[act_type], counts[act_type] = {}, {}
        for layer_key, original in layers.items():
            n = len(original)
            excluded = {int(i) for i in excluded_selected.get(act_type, {}).get(layer_key, [])}
            available = [i for i in range(dim) if i not in excluded]
            if n > len(available):
                raise ValueError(
                    f"cannot draw {n} channels for {act_type}/{layer_key}: "
                    f"dimension={dim}, excluded={len(excluded)}"
                )
            selected[act_type][layer_key] = sorted(rng.sample(available, n)) if n else []
            counts[act_type][layer_key] = n
    summary = {
        "source_template": args.template_json,
        "seed": args.seed,
        "matched_by": "act_type + layer + count",
        "disjoint_from": args.exclude_template_json or None,
        "site_dims": dims,
        "selected": selected,
        "selected_counts": counts,
        "total_selected": int(sum(sum(c.values()) for c in counts.values())),
    }
    _save_json(summary, args.output_json)
    print(f"[matched-random-qwen3vit] wrote {args.output_json} total={summary['total_selected']}")


if __name__ == "__main__":
    main()
