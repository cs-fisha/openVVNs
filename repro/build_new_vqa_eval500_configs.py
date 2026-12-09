#!/usr/bin/env python3
"""Build deterministic 500-question main-table configs for four VQA datasets."""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image


BASE = Path("/path/to/datasets")
OUT_DIR = Path("repro")
IMG_DIR = Path("repro/outputs/main_table_v1/dataset_images")
SEED = 20260610
N = 500
LETTERS = ("A", "B", "C", "D")


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_image(value: Any, path: Path) -> None:
    if not isinstance(value, dict) or not value.get("bytes"):
        raise ValueError(f"unsupported image value: {type(value)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.open(BytesIO(value["bytes"])).convert("RGB").save(path, quality=95)


def short_answer_prompt(question: str) -> str:
    return f"Answer the question based on the image. Keep the answer short.\nQuestion: {question}"


def config(dataset: str, probes: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return {
        "model_name": f"MainTable-{dataset}-500",
        "model_path": "/path/to/models/Qwen3-VL-8B-Instruct",
        "max_new_tokens": 32,
        "temperature": 0,
        "dataset": dataset,
        "sample_count": N,
        "num_probes": len(probes),
        "seed": SEED,
        "probes": probes,
        **extra,
    }


def build_vqav2() -> None:
    # Use one official validation shard and a fixed random sample to avoid
    # decoding images from all 68 shards merely to select 500 questions.
    source = sorted((BASE / "VQAv2" / "data").glob("validation-*.parquet"))[0]
    df = pd.read_parquet(source)
    indices = sorted(random.Random(SEED).sample(range(len(df)), N))
    probes = []
    for out_i, row_i in enumerate(indices):
        row = df.iloc[row_i]
        name = f"vqav2_eval500_{out_i:04d}"
        image_path = IMG_DIR / "vqav2" / f"{name}.jpg"
        save_image(row["image"], image_path)
        annotator_answers = [
            str(item["answer"])
            for item in row["answers"]
            if isinstance(item, dict) and item.get("answer") is not None
        ]
        if len(annotator_answers) != 10:
            raise RuntimeError(f"{name}: expected 10 VQAv2 annotator answers, got {len(annotator_answers)}")
        probes.append({
            "name": name,
            "kind": "textvqa",
            "dataset": "vqav2",
            "prompt": short_answer_prompt(str(row["question"])),
            "source_question": str(row["question"]),
            "image_path": str(image_path),
            "answers": [str(row["multiple_choice_answer"]), *annotator_answers],
            "row_index": int(row_i),
            "question_id": int(row["question_id"]),
            "image_id": int(row["image_id"]),
        })
    save_json(
        config("vqav2", probes, source_parquet=str(source), sampling="fixed random within official validation shard"),
        OUT_DIR / "phase1_qwen3vl_vqav2_eval500.json",
    )


def build_gqa() -> None:
    source = BASE / "GQA" / "val_balanced_instructions" / "val-00000-of-00001.parquet"
    instructions = pd.read_parquet(source)
    indices = sorted(random.Random(SEED).sample(range(len(instructions)), N))
    selected = instructions.iloc[indices]
    needed = set(selected["imageId"].astype(str))
    images: dict[str, Any] = {}
    for image_source in sorted((BASE / "GQA" / "val_balanced_images").glob("*.parquet")):
        image_df = pd.read_parquet(image_source)
        for _, row in image_df[image_df["id"].astype(str).isin(needed)].iterrows():
            images[str(row["id"])] = row["image"]
        if needed.issubset(images):
            break
    missing = sorted(needed - set(images))
    if missing:
        raise RuntimeError(f"missing GQA images: {missing[:10]}")
    probes = []
    for out_i, (row_i, row) in enumerate(zip(indices, selected.to_dict("records"))):
        name = f"gqa_eval500_{out_i:04d}"
        image_id = str(row["imageId"])
        image_path = IMG_DIR / "gqa" / f"{name}.jpg"
        save_image(images[image_id], image_path)
        probes.append({
            "name": name,
            "kind": "textvqa",
            "dataset": "gqa",
            "prompt": short_answer_prompt(str(row["question"])),
            "source_question": str(row["question"]),
            "image_path": str(image_path),
            "answers": [str(row["answer"])],
            "row_index": int(row_i),
            "question_id": str(row["id"]),
            "image_id": image_id,
        })
    save_json(config("gqa", probes, source_parquet=str(source), split="val_balanced"), OUT_DIR / "phase1_qwen3vl_gqa_eval500.json")


def stratified_indices(df: pd.DataFrame, column: str, n: int) -> list[int]:
    groups = {str(key): list(group.index) for key, group in df.groupby(column)}
    rng = random.Random(SEED)
    keys = sorted(groups)
    base = n // len(keys)
    remainder = n % len(keys)
    selected = []
    for key_i, key in enumerate(keys):
        take = base + int(key_i < remainder)
        selected.extend(rng.sample(groups[key], take))
    return sorted(selected)


def build_pope() -> None:
    sources = sorted((BASE / "POPE" / "data").glob("test-*.parquet"))
    df = pd.concat([pd.read_parquet(path) for path in sources], ignore_index=True)
    indices = stratified_indices(df, "category", N)
    probes = []
    for out_i, row_i in enumerate(indices):
        row = df.iloc[row_i]
        name = f"pope_eval500_{out_i:04d}"
        image_path = IMG_DIR / "pope" / f"{name}.jpg"
        save_image(row["image"], image_path)
        probes.append({
            "name": name,
            "kind": "textvqa",
            "dataset": "pope",
            "prompt": short_answer_prompt(str(row["question"])),
            "source_question": str(row["question"]),
            "image_path": str(image_path),
            "answers": [str(row["answer"])],
            "row_index": int(row_i),
            "question_id": str(row["question_id"]),
            "category": str(row["category"]),
        })
    counts = Counter(probe["category"] for probe in probes)
    save_json(
        config("pope", probes, source_parquets=[str(path) for path in sources], category_counts=dict(sorted(counts.items()))),
        OUT_DIR / "phase1_qwen3vl_pope_eval500.json",
    )


def clean_cell(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def mmbench_prompt(row: dict[str, Any], shift: int) -> tuple[str, str]:
    options = {letter: clean_cell(row[letter]) for letter in LETTERS}
    if any(not options[letter] for letter in LETTERS):
        raise ValueError("CircularEval main-table config requires exactly four nonempty options")
    old_to_new = {old: LETTERS[(idx - shift) % 4] for idx, old in enumerate(LETTERS)}
    rotated = {old_to_new[old]: text for old, text in options.items()}
    lines = []
    hint = clean_cell(row.get("hint"))
    if hint:
        lines.append(hint)
    lines.append(clean_cell(row["question"]))
    lines.extend(f"{letter}. {rotated[letter]}" for letter in LETTERS)
    lines.append("Reply with only the option letter.")
    gold = clean_cell(row["answer"]).upper()
    return "\n".join(lines), old_to_new[gold]


def build_mmbench() -> None:
    source = BASE / "MMBench" / "en" / "dev-00000-of-00001.parquet"
    df = pd.read_parquet(source)
    eligible = [
        index for index, row in df.iterrows()
        if clean_cell(row["answer"]).upper() in LETTERS
        and all(clean_cell(row[letter]) for letter in LETTERS)
    ]
    selected = sorted(random.Random(SEED).sample(eligible, N))
    probes = []
    for out_i, row_i in enumerate(selected):
        row = df.iloc[row_i].to_dict()
        original_name = f"mmbench_eval500_{out_i:04d}"
        image_path = IMG_DIR / "mmbench" / f"{original_name}.jpg"
        save_image(row["image"], image_path)
        for shift in range(4):
            question, gold = mmbench_prompt(row, shift)
            probes.append({
                "name": f"{original_name}_c{shift}",
                "original_name": original_name,
                "kind": "textvqa",
                "dataset": "mmbench",
                "prompt": short_answer_prompt(question),
                "source_question": question,
                "image_path": str(image_path),
                "answers": [gold],
                "row_index": int(row_i),
                "question_id": int(row["index"]),
                "category": clean_cell(row.get("category")),
                "circular_shift": shift,
                "num_options": 4,
                "original_answer": clean_cell(row["answer"]).upper(),
            })
    save_json(
        config(
            "mmbench",
            probes,
            source_parquet=str(source),
            circular_eval=True,
            circular_variants_per_question=4,
            eval_rows=len(probes),
        ),
        OUT_DIR / "phase1_qwen3vl_mmbench_eval500_circulareval.json",
    )


def validate(path: Path, expected_rows: int) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    probes = data.get("probes")
    if not isinstance(probes, list) or len(probes) != expected_rows:
        raise RuntimeError(f"{path}: expected {expected_rows} probes")
    names = [str(probe["name"]) for probe in probes]
    if len(names) != len(set(names)):
        raise RuntimeError(f"{path}: duplicate probe names")
    missing = [probe["image_path"] for probe in probes if not Path(probe["image_path"]).is_file()]
    if missing:
        raise RuntimeError(f"{path}: missing images: {missing[:5]}")
    if data.get("dataset") == "mmbench":
        groups: dict[str, set[int]] = {}
        for probe in probes:
            groups.setdefault(str(probe["original_name"]), set()).add(int(probe["circular_shift"]))
        if len(groups) != N or any(shifts != {0, 1, 2, 3} for shifts in groups.values()):
            raise RuntimeError(f"{path}: incomplete CircularEval rotations")


def main() -> None:
    build_vqav2()
    build_gqa()
    build_pope()
    build_mmbench()
    validate(OUT_DIR / "phase1_qwen3vl_vqav2_eval500.json", 500)
    validate(OUT_DIR / "phase1_qwen3vl_gqa_eval500.json", 500)
    validate(OUT_DIR / "phase1_qwen3vl_pope_eval500.json", 500)
    validate(OUT_DIR / "phase1_qwen3vl_mmbench_eval500_circulareval.json", 2000)
    print("[new-vqa-eval500] wrote and validated VQAv2/GQA/POPE/MMBench configs")


if __name__ == "__main__":
    main()
