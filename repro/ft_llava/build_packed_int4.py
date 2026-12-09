#!/usr/bin/env python3
"""Build an original-weight LLaVA-1.5 packed INT4 artifact."""

import argparse
from pathlib import Path

import torch
from transformers import LlavaForConditionalGeneration

from packed_int4_llava import convert_llava_to_packed_int4, save_artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--selection", default="")
    parser.add_argument("--scope", choices=["vision", "vision_llm"], required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    model = LlavaForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to(args.device).eval()
    metadata = convert_llava_to_packed_int4(
        model, selection_path=args.selection, scope=args.scope
    )
    save_artifact(model, args.output_dir, metadata)
    print(metadata)


if __name__ == "__main__":
    main()
