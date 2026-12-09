#!/usr/bin/env python3
"""Build module-matched random channel sets for flat multifamily VL detect JSON."""

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def module_dims(template: Dict[str, Any]) -> Dict[str, int]:
    dims: Dict[str, int] = {}
    for probe in template.get("probe_summaries", []):
        for name, info in probe.get("modules", {}).items():
            dim = info.get("dim")
            if dim is None:
                continue
            dim = int(dim)
            old = dims.get(name)
            if old is not None and old != dim:
                raise ValueError(f"inconsistent dim for {name}: {old} vs {dim}")
            dims[name] = dim
    return dims


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template_json", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    template = load_json(args.template_json)
    dims = module_dims(template)
    rng = random.Random(args.seed)

    selected: Dict[str, list[int]] = {}
    selected_counts: Dict[str, int] = {}
    for name, indices in template.get("selected", {}).items():
        count = len(indices)
        dim = dims.get(name)
        if dim is None:
            raise ValueError(f"missing dim for selected module: {name}")
        if count > dim:
            raise ValueError(f"count {count} exceeds dim {dim} for {name}")
        random_indices = sorted(rng.sample(range(dim), count)) if count else []
        selected[name] = random_indices
        selected_counts[name] = count

    summary = {
        "model_key": template.get("model_key"),
        "model_path": template.get("model_path"),
        "loader": template.get("loader"),
        "source_template": args.template_json,
        "seed": args.seed,
        "matched_by": "module_name + selected_count",
        "selected": selected,
        "selected_counts": selected_counts,
        "total_selected": int(sum(selected_counts.values())),
    }
    save_json(summary, args.output_json)
    print(f"[matched-random-flat-vl] wrote {args.output_json}")
    print({"total_selected": summary["total_selected"]})


if __name__ == "__main__":
    main()
