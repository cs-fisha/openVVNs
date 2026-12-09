#!/usr/bin/env python3
"""Download LVLM and standalone vision checkpoints from HuggingFace Hub and generate `paths.local.json`.

Usage:
    python scripts/download_models.py --models_root ./models --models qwen35_08b,qwen35_2b,qwen35_9b
    python scripts/download_models.py --models_root ./models --models all
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from huggingface_hub import snapshot_download

MODEL_REGISTRY: dict[str, tuple[str, str]] = {
    "qwen35_08b": ("Qwen/Qwen3.5-0.8B", "Qwen3.5-0.8B"),
    "qwen35_2b": ("Qwen/Qwen3.5-2B", "Qwen3.5-2B"),
    "qwen35_9b": ("Qwen/Qwen3.5-9B", "Qwen3.5-9B"),
    "qwen3vl_8b": ("Qwen/Qwen3-VL-8B-Instruct", "Qwen3-VL-8B-Instruct"),
    "qwen25vl_7b": ("Qwen/Qwen2.5-VL-7B-Instruct", "Qwen2.5-VL-7B-Instruct"),
    "llava15_7b": ("llava-hf/llava-1.5-7b-hf", "llava-1.5-7b-hf"),
    "llava_ov_8b": ("lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct", "LLaVA-OneVision-2-8B-Instruct"),
    "minicpm_v46": ("openbmb/MiniCPM-V-4.6", "MiniCPM-V-4.6"),
    "minicpm_v46_thinking": ("openbmb/MiniCPM-V-4.6-Thinking", "MiniCPM-V-4.6-Thinking"),
    "internvl35_1b": ("OpenGVLab/InternVL3_5-1B", "InternVL3_5-1B"),
    "internvl35_8b": ("OpenGVLab/InternVL3_5-8B", "InternVL3_5-8B"),
    "glm46v_flash": ("zai-org/GLM-4.6V-Flash", "GLM-4.6V-Flash"),
    "deepseek_vl_7b": ("deepseek-ai/deepseek-vl-7b-chat", "deepseek-vl-7b-chat"),
    "clip_vit_l_336": ("openai/clip-vit-large-patch14-336", "clip-vit-large-patch14-336"),
    "dinov2_small": ("facebook/dinov2-small", "dinov2-small"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models_root", type=Path, default=Path("./models"))
    ap.add_argument("--models", default="qwen35_08b,qwen35_2b,qwen35_9b",
                    help="Comma-separated model keys or `all`")
    ap.add_argument("--out_map", type=Path, default=Path("./configs/paths.local.json"))
    args = ap.parse_args()

    keys = list(MODEL_REGISTRY.keys()) if args.models.strip() == "all" else [k.strip() for k in args.models.split(",") if k.strip()]
    paths: dict[str, str] = {}
    if args.out_map.exists():
        paths = json.loads(args.out_map.read_text(encoding="utf-8"))

    args.models_root.mkdir(parents=True, exist_ok=True)
    for k in keys:
        if k not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model key: {k}. Available: {list(MODEL_REGISTRY.keys())}")
        hf_repo, dirname = MODEL_REGISTRY[k]
        local_dir = args.models_root / dirname
        print(f"[download_models] {k} <- {hf_repo} -> {local_dir}")
        snapshot_download(repo_id=hf_repo, local_dir=str(local_dir), local_dir_use_symlinks=False)
        paths[k] = str(local_dir.resolve())

    args.out_map.parent.mkdir(parents=True, exist_ok=True)
    args.out_map.write_text(json.dumps(paths, indent=2) + "\n", encoding="utf-8")
    print(f"[download_models] Wrote {args.out_map}")


if __name__ == "__main__":
    main()
