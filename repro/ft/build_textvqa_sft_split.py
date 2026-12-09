#!/usr/bin/env python3
"""Build a deterministic SFT split from TextVQA_0.5.1_train.json.

Output JSONL fields per row:
    question_id, image_id, image_path, question, answers, gold_answer

Selection:
    seed=42 random sample of `--num` questions sorted by question_id.

Detect-probe protection:
    Asserts that none of the 2 detect probe image_ids land in the SFT split
    (they live in val, so this should hold by construction; assert anyway).
"""

import argparse
import collections
import json
import random
from pathlib import Path


DETECT_PROBE_IMAGE_IDS = {
    "181f00d3ee2b2076",
    "30f9b48158fc56e6",
}


def _gold_answer(answers):
    counter = collections.Counter(a.strip().lower() for a in answers if a)
    if not counter:
        return ""
    return counter.most_common(1)[0][0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_json", default="/path/to/datasets/textvqa/TextVQA_0.5.1_train.json")
    parser.add_argument("--image_root", default="/path/to/datasets/textvqa/train_images")
    parser.add_argument("--num", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_jsonl", required=True)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()

    with open(args.train_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    items = data["data"]

    image_root = Path(args.image_root)
    valid = []
    missing = 0
    for it in items:
        image_id = it["image_id"]
        img_path = image_root / f"{image_id}.jpg"
        if not img_path.exists():
            missing += 1
            continue
        valid.append((it, str(img_path)))

    if missing:
        print(f"[sampler] warning: {missing} questions skipped due to missing image files")

    valid.sort(key=lambda x: x[0]["question_id"])
    rng = random.Random(args.seed)
    idxs = list(range(len(valid)))
    rng.shuffle(idxs)
    pick = sorted(idxs[: args.num])
    selected = [valid[i] for i in pick]

    polluted = [it["image_id"] for it, _ in selected if it["image_id"] in DETECT_PROBE_IMAGE_IDS]
    assert not polluted, f"detect probe image_id leaked into SFT: {polluted}"

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for it, img_path in selected:
            row = {
                "question_id": it["question_id"],
                "image_id": it["image_id"],
                "image_path": img_path,
                "question": it["question"],
                "answers": it["answers"],
                "gold_answer": _gold_answer(it["answers"]),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "source": args.train_json,
        "image_root": args.image_root,
        "seed": args.seed,
        "num_requested": args.num,
        "num_selected": len(selected),
        "num_unique_images": len({it["image_id"] for it, _ in selected}),
        "num_total_train_questions": len(items),
        "num_valid_after_image_check": len(valid),
        "num_missing_images": missing,
        "detect_probe_image_ids": sorted(DETECT_PROBE_IMAGE_IDS),
        "question_id_min": min(it["question_id"] for it, _ in selected),
        "question_id_max": max(it["question_id"] for it, _ in selected),
        "out_jsonl": str(out_path),
    }
    Path(args.manifest).write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[sampler] wrote {len(selected)} rows -> {out_path}")
    print(f"[sampler] manifest -> {args.manifest}")


if __name__ == "__main__":
    main()
