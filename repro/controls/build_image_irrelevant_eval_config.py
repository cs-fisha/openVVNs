#!/usr/bin/env python3
"""Build per-model TextVQA-style eval configs for the image-irrelevant 500.

Reads:
  - ../datasets/image_irrelevant_500.jsonl          (500 question rows)
  - repo-relative phase1 textvqa config             (500 image_path entries)

Writes (deterministic 1-to-1 pairing by index, ascending question id):
  ../datasets/image_irrelevant_500_for_<model_key>.json

Each output is schema-compatible with `eval_qwen3vl_ablation.py::_textvqa_probes`,
so the eval script reads `probes[i]['prompt']` and `probes[i]['image_path']`
directly. Extra fields (`id`, `question_type`, `expected_answer`,
`expected_match_mode`, `acceptable_answers`, `forbidden_answers`) survive into
the result rows via the `{**probe, ...}` spread on line 277 of the eval script,
which gives the scorer everything it needs.
"""

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PHASE1_CONFIG = REPO / "repro/phase1_qwen25vl_textvqa_eval500_excl_uniqueB5.json"

MODEL_PATHS = {
    "qwen3vl_2b": "/path/to/models/Qwen3-VL-2B-Instruct",
    "qwen3vl_8b": "/path/to/models/Qwen3-VL-8B-Instruct",
    "qwen35_2b":  "/path/to/models/Qwen3.5-2B",
    "qwen35_9b":  "/path/to/models/Qwen3.5-9B",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--question_bank", required=True)
    p.add_argument("--phase1_config", default=str(DEFAULT_PHASE1_CONFIG))
    p.add_argument("--out_dir", required=True)
    p.add_argument("--limit", type=int, default=500,
                   help="number of probes to include (default 500; use 50 for smoke)")
    p.add_argument("--max_new_tokens", type=int, default=24)
    p.add_argument("--models", nargs="+", default=list(MODEL_PATHS.keys()))
    p.add_argument("--suffix", default="",
                   help="optional filename suffix, e.g. _smoke50")
    p.add_argument("--balanced_per_type", type=int, default=0,
                   help="if >0, take exactly N from each question_type instead of "
                        "the first --limit; --limit is then ignored")
    args = p.parse_args()

    # Load question bank (jsonl) — sort by id ascending for deterministic order
    qbank = []
    with open(args.question_bank, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                qbank.append(json.loads(line))
    qbank.sort(key=lambda r: r["id"])

    # Load phase1 textvqa config to get the 500 image_paths
    with open(args.phase1_config, "r", encoding="utf-8") as f:
        phase1 = json.load(f)
    image_paths = [p["image_path"] for p in phase1["probes"]]
    if len(image_paths) < 500:
        raise SystemExit(f"phase1 config has only {len(image_paths)} probes (<500)")

    n = min(args.limit, len(qbank), len(image_paths))
    if args.balanced_per_type > 0:
        by_type = {}
        for q in qbank:
            by_type.setdefault(q["question_type"], []).append(q)
        selected = []
        for tname in sorted(by_type.keys()):
            selected.extend(by_type[tname][:args.balanced_per_type])
        # keep original order by id, but truncate to selected
        selected_ids = {r["id"] for r in selected}
        # re-derive index positions in the global sorted qbank
        # (since image pairing is by index position into qbank == phase1)
        idx_in_qbank = [i for i, q in enumerate(qbank) if q["id"] in selected_ids]
        # construct probes using those indices
        probes = []
        for j, gi in enumerate(idx_in_qbank):
            q = qbank[gi]
            img = image_paths[gi]
            probe = {
                "name": f"img_irrel_{gi:04d}",
                "prompt": q["question"],
                "image_path": img,
                "answers": [q["expected_answer"]],
                "max_new_tokens": args.max_new_tokens,
                "id": q["id"],
                "question_type": q["question_type"],
                "expected_answer": q["expected_answer"],
                "expected_match_mode": q["expected_match_mode"],
                "acceptable_answers": q.get("acceptable_answers", []),
            }
            if "forbidden_answers" in q:
                probe["forbidden_answers"] = q["forbidden_answers"]
            probes.append(probe)
    else:
        probes = []
        for i in range(n):
            q = qbank[i]
            img = image_paths[i]
            probe = {
                # eval_qwen3vl_ablation.py reads these:
                "name": f"img_irrel_{i:04d}",
                "prompt": q["question"],
                "image_path": img,
                # placeholder to satisfy any downstream schema check; we DO NOT use
                # this for scoring (we use expected_answer / acceptable_answers).
                "answers": [q["expected_answer"]],
                "max_new_tokens": args.max_new_tokens,
                # Pass-through fields for our scorer (preserved via **probe spread):
                "id": q["id"],
                "question_type": q["question_type"],
                "expected_answer": q["expected_answer"],
                "expected_match_mode": q["expected_match_mode"],
                "acceptable_answers": q.get("acceptable_answers", []),
            }
            if "forbidden_answers" in q:
                probe["forbidden_answers"] = q["forbidden_answers"]
            probes.append(probe)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    for model_key in args.models:
        if model_key not in MODEL_PATHS:
            print(f"[warn] unknown model_key {model_key}, skipping")
            continue
        cfg = {
            "model_name": f"image-irrelevant-500-for-{model_key}",
            "model_path": MODEL_PATHS[model_key],
            "max_new_tokens": args.max_new_tokens,
            "temperature": 0,
            "source_question_bank": args.question_bank,
            "source_image_config": args.phase1_config,
            "pairing": "1-to-1 by ascending id index",
            "probes": probes,
        }
        out_path = Path(args.out_dir) / f"image_irrelevant_500_for_{model_key}{args.suffix}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        print(f"wrote {out_path} ({len(probes)} probes)")


if __name__ == "__main__":
    main()
