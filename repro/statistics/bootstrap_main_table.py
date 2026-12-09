#!/usr/bin/env python3
"""Recompute the paired four-task bootstrap from main_table_v2 score files."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "outputs/main_table"
MODELS = ["qwen35_9b", "qwen3vl_8b", "qwen25vl_7b", "qwen35_2b", "llava_ov_8b", "llava15_7b"]
TASKS = ["textvqa", "ocrbench", "docvqa", "chartqa"]
B = 20_000
SEED = 20260628

def load(model, task, condition):
    if task == "textvqa":
        obj = json.loads((ROOT / model / "score/textvqa" / f"{condition}.json").read_text())
        return {r["name"]: float(r["accuracy"]) for r in obj["results"]}
    obj = json.loads((ROOT / model / "score" / task / "summary.json").read_text())
    return {r["name"]: float(r["primary_score"]) for r in obj["groups"][condition]["details"]}

def main():
    rng = np.random.default_rng(SEED)
    out = []
    for model in MODELS:
        task_gaps, random_means, vital_means = [], [], []
        for task in TASKS:
            rnd, vit = load(model, task, "random"), load(model, task, "detected")
            if set(rnd) != set(vit) or len(rnd) != 500:
                raise ValueError(f"alignment failure: {model} {task}")
            names = sorted(rnd)
            rv, vv = np.array([rnd[n] for n in names]), np.array([vit[n] for n in names])
            random_means.append(float(rv.mean())); vital_means.append(float(vv.mean()))
            idx = rng.integers(0, len(names), size=(B, len(names)))
            task_gaps.append((rv[idx] - vv[idx]).mean(axis=1))
        gaps = np.mean(np.stack(task_gaps), axis=0)
        random_mean, vital_mean = float(np.mean(random_means)), float(np.mean(vital_means))
        out.append({"model": model, "random": random_mean,
                    "vital": vital_mean, "gap": random_mean - vital_mean,
                    "ci95": [float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))],
                    "B": B, "seed": SEED})
    (Path(__file__).with_name("bootstrap_results.json")).write_text(json.dumps(out, indent=2) + "\n")
    for r in out:
        print(r["model"], r["random"], r["vital"], r["gap"], r["ci95"])

if __name__ == "__main__":
    main()
