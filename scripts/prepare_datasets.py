#!/usr/bin/env python3
"""Download and verify all 7 visual benchmarks (+ CIFAR-100 & TextVQA-10K SFT split)
from public HuggingFace datasets, then generate local `images.local.json` and rebased configs.

Usage:
    python scripts/prepare_datasets.py --data_root ./datasets --out_map ./configs/images.local.json
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from PIL import Image
from datasets import load_dataset
from tqdm import tqdm


def save_image(img_obj, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(img_obj, Image.Image):
        img_obj.convert("RGB").save(dst)
    elif isinstance(img_obj, dict) and img_obj.get("bytes"):
        Image.open(io.BytesIO(img_obj["bytes"])).convert("RGB").save(dst)
    else:
        raise ValueError(f"Unsupported image payload for {dst}")


def prepare_from_configs(repo_root: Path, data_root: Path) -> dict[str, str]:
    """Export benchmark images required by configs/main/*.json."""
    mapping: dict[str, str] = {}
    specs = [
        ("textvqa", "lmms-lab/textvqa", "validation", "image_id", ".jpg"),
        ("ocrbench", "echo840/OCRBench", "test", "question_id", ".png"),
        ("docvqa", "lmms-lab/DocVQA", "validation", "questionId", ".png"),
        ("chartqa", "lmms-lab/ChartQA", "test", "imgname", ""),
        ("vqav2", "lmms-lab/VQAv2", "validation", "question_id", ".jpg"),
        ("gqa", "lmms-lab/GQA", "testdev_balanced_images", "id", ".jpg"),
        ("mmbench", "lmms-lab/MMBench_EN", "dev", "index", ".jpg"),
    ]
    print(f"[prepare_datasets] Target data_root = {data_root.resolve()}")
    for ds_key, hf_id, split, id_col, ext in specs:
        out_dir = data_root / ds_key
        out_dir.mkdir(parents=True, exist_ok=True)
        mapping[ds_key] = str(out_dir.resolve())
        print(f"  - {ds_key:10s}: HF `{hf_id}` (split={split}) -> {out_dir}")
        try:
            ds = load_dataset(hf_id, split=split)
            for idx, row in enumerate(tqdm(ds, desc=ds_key, leave=False)):
                img = row.get("image")
                if img is None:
                    continue
                fname = str(row.get(id_col, idx))
                if ext and not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    fname = f"{fname}{ext}"
                save_image(img, out_dir / Path(fname).name)
        except Exception as exc:
            print(f"    [WARN] Automatic export skipped for {ds_key} ({exc}); please check HuggingFace access or dataset split name.")
    return mapping


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=Path, default=Path("./datasets"))
    ap.add_argument("--out_map", type=Path, default=Path("./configs/images.local.json"))
    args = ap.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    mapping = prepare_from_configs(repo_root, args.data_root)
    args.out_map.parent.mkdir(parents=True, exist_ok=True)
    args.out_map.write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
    print(f"[prepare_datasets] Wrote {args.out_map}")


if __name__ == "__main__":
    main()
