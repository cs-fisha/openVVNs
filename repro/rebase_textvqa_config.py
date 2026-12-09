#!/usr/bin/env python3
"""Rebase fixed TextVQA config image paths without changing rows or order."""

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--image-root", required=True)
    args = p.parse_args()
    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    root = Path(args.image_root).expanduser().resolve()
    for row in data.get("probes", []):
        old = Path(str(row["image_path"]))
        row["image_path"] = str(root / old.name)
    data.setdefault("path_rebase", {})["image_root"] = str(root)
    data["path_rebase"]["source_config"] = str(Path(args.input).resolve())
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output} rows={len(data.get('probes', []))} root={root}")


if __name__ == "__main__": main()
