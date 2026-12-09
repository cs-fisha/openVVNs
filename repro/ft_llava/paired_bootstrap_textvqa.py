#!/usr/bin/env python3
"""Compute paired bootstrap intervals for aligned TextVQA evaluation files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = ("vqa_soft_score", "modal_exact_match")


def parse_named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    name, path = value.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("expected non-empty NAME=PATH")
    return name, Path(path)


def load_scores(path: Path) -> tuple[list[int], dict[str, np.ndarray]]:
    result = json.loads(path.read_text(encoding="utf-8"))
    predictions = result["predictions"]
    question_ids = [row["question_id"] for row in predictions]
    scores = {
        metric: np.asarray([row[metric] for row in predictions], dtype=np.float64)
        for metric in METRICS
    }
    return question_ids, scores


def paired_bootstrap(
    left: np.ndarray,
    right: np.ndarray,
    resamples: int,
    seed: int,
) -> dict[str, float]:
    differences = left - right
    rng = np.random.default_rng(seed)
    sampled_means = np.empty(resamples, dtype=np.float64)
    chunk_size = 1000
    for start in range(0, resamples, chunk_size):
        stop = min(start + chunk_size, resamples)
        indices = rng.integers(0, len(differences), size=(stop - start, len(differences)))
        sampled_means[start:stop] = differences[indices].mean(axis=1)

    return {
        "left_mean": float(left.mean()),
        "right_mean": float(right.mean()),
        "difference": float(differences.mean()),
        "ci95_low": float(np.percentile(sampled_means, 2.5)),
        "ci95_high": float(np.percentile(sampled_means, 97.5)),
        "bootstrap_probability_difference_gt_zero": float((sampled_means > 0).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", action="append", required=True, type=parse_named_path)
    parser.add_argument(
        "--comparison", action="append", required=True,
        help="Ordered comparison as LEFT,RIGHT; reported difference is LEFT minus RIGHT.",
    )
    parser.add_argument("--resamples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    named_paths = dict(args.result)
    if len(named_paths) != len(args.result):
        parser.error("duplicate result name")

    reference_ids: list[int] | None = None
    all_scores: dict[str, dict[str, np.ndarray]] = {}
    for name, path in named_paths.items():
        question_ids, scores = load_scores(path)
        if reference_ids is None:
            reference_ids = question_ids
        elif question_ids != reference_ids:
            parser.error(f"question IDs or ordering for {name} do not match the first result")
        all_scores[name] = scores

    comparisons = []
    for value in args.comparison:
        try:
            left_name, right_name = value.split(",", 1)
            left_scores = all_scores[left_name]
            right_scores = all_scores[right_name]
        except (ValueError, KeyError) as error:
            parser.error(f"invalid comparison {value!r}: {error}")
        comparisons.append({
            "left": left_name,
            "right": right_name,
            "metrics": {
                metric: paired_bootstrap(
                    left_scores[metric], right_scores[metric], args.resamples, args.seed
                )
                for metric in METRICS
            },
        })

    output = {
        "num_samples": len(reference_ids or []),
        "resamples": args.resamples,
        "seed": args.seed,
        "results": {name: str(path) for name, path in named_paths.items()},
        "comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
