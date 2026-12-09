#!/usr/bin/env python3
"""Rebuild the final JSON/CSV summary from resumable matrix artifacts."""

import argparse
import csv
import json
from pathlib import Path


def load(p): return json.loads(Path(p).read_text(encoding="utf-8"))


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--root", required=True); a = p.parse_args(); root = Path(a.root)
    rows = []
    for status_path in sorted(root.glob("qwen35_*/alpha*/**/status.json")):
        status = load(status_path); run = status_path.parent
        model, tag, condition = run.parts[-3:]
        selection_path = run / "selection_vvn.json"; score_path = run / "score.json"
        selection = load(selection_path) if selection_path.exists() else {}
        score = load(score_path) if score_path.exists() else {}; summary = score.get("textvqa_summary", {})
        rows.append({"model": model, "alpha": selection.get("alpha"), "condition": condition,
                     "selected_count": selection.get("total_selected"), "textvqa_soft_accuracy": summary.get("accuracy"),
                     "strict_modal_accuracy": summary.get("strict_modal_accuracy", summary.get("modal_accuracy")),
                     "vvn_minus_random_soft_accuracy": None, "output_path": str(run), "run_status": status.get("status")})
    for model, alpha in sorted({(r["model"], r["alpha"]) for r in rows}):
        pair = {r["condition"]: r for r in rows if r["model"] == model and r["alpha"] == alpha}
        if pair.get("vvn_off", {}).get("textvqa_soft_accuracy") is not None and pair.get("random_off", {}).get("textvqa_soft_accuracy") is not None:
            diff = pair["vvn_off"]["textvqa_soft_accuracy"] - pair["random_off"]["textvqa_soft_accuracy"]
            pair["vvn_off"]["vvn_minus_random_soft_accuracy"] = diff; pair["random_off"]["vvn_minus_random_soft_accuracy"] = diff
    fields = ["model", "alpha", "condition", "selected_count", "textvqa_soft_accuracy", "strict_modal_accuracy",
              "vvn_minus_random_soft_accuracy", "output_path", "run_status"]
    (root / "summary.json").write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(f"wrote {root / 'summary.json'} and {root / 'summary.csv'} rows={len(rows)}")


if __name__ == "__main__": main()
