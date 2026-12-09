#!/usr/bin/env python3
"""Build a reusable packed INT4 Qwen3.5 vision artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText

from packed_int4_vvn import (
    convert_qwen35_vision_and_llm_to_packed_int4,
    convert_qwen35_vision_to_packed_int4,
    save_packed_artifact,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--selection", default="")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--group_size", type=int, default=128)
    parser.add_argument(
        "--scope",
        choices=["vision", "vision_llm"],
        default="vision",
        help="quantize only vision blocks, or vision blocks plus all LLM decoder Linear modules",
    )
    parser.add_argument(
        "--protection_mapping",
        choices=["producer_only", "producer_consumer"],
        default="producer_consumer",
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    model = AutoModelForImageTextToText.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to(args.device).eval()
    convert = (
        convert_qwen35_vision_and_llm_to_packed_int4
        if args.scope == "vision_llm"
        else convert_qwen35_vision_to_packed_int4
    )
    metadata = convert(
        model,
        selection_path=args.selection,
        group_size=args.group_size,
        protection_mapping=args.protection_mapping,
    )
    metadata.update({"base_model": args.model, "torch_version": torch.__version__})
    save_packed_artifact(model, args.output_dir, metadata)
    metadata["artifact_bytes"] = sum(
        path.stat().st_size for path in args.output_dir.iterdir() if path.is_file()
    )
    (args.output_dir / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
