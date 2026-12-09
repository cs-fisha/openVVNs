#!/usr/bin/env python3
"""Bootstrap an equal-weight mean effect across aligned per-model evaluations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def scores(path: Path) -> tuple[list[int], np.ndarray]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["predictions"]
    return [row["question_id"] for row in rows], np.asarray(
        [row["vqa_soft_score"] for row in rows], dtype=np.float64
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", action="append", nargs=3, metavar=("MODEL", "LEFT", "RIGHT"), required=True)
    parser.add_argument("--resamples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    differences = []
    per_model = []
    for model, left_path, right_path in args.pair:
        left_ids, left = scores(Path(left_path))
        right_ids, right = scores(Path(right_path))
        if left_ids != right_ids:
            parser.error(f"unaligned question IDs for model {model}")
        difference = left - right
        differences.append(difference)
        per_model.append({"model": model, "num_samples": len(difference), "difference": float(difference.mean())})

    if len({len(values) for values in differences}) != 1:
        parser.error("all model strata must contain the same number of examples")
    rng = np.random.default_rng(args.seed)
    sampled = np.empty(args.resamples, dtype=np.float64)
    for resample in range(args.resamples):
        model_means = []
        for values in differences:
            indices = rng.integers(0, len(values), size=len(values))
            model_means.append(values[indices].mean())
        sampled[resample] = np.mean(model_means)

    observed = float(np.mean([values.mean() for values in differences]))
    result = {
        "estimand": "equal-weight mean of within-model paired VQA soft-score differences",
        "num_models": len(differences),
        "samples_per_model": len(differences[0]),
        "resamples": args.resamples,
        "seed": args.seed,
        "per_model": per_model,
        "difference": observed,
        "ci95_low": float(np.percentile(sampled, 2.5)),
        "ci95_high": float(np.percentile(sampled, 97.5)),
        "bootstrap_probability_difference_gt_zero": float((sampled > 0).mean()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
