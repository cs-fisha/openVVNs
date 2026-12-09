#!/usr/bin/env python3
"""Run TextVQA ViT activation rescaling for Qwen3/Qwen3.5 VL models."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


REPO = Path(__file__).resolve().parents[1]
DEFAULT_TEXTVQA_CONFIG = "repro/phase1_qwen25vl_textvqa_eval500_excl_uniqueB5.json"
DEFAULT_SAMPLE_NAME = "textvqa500"
DEFAULT_LIMIT = 500
DEFAULT_OUT = REPO / "repro" / "outputs" / "vit_rescaling_textvqa500_alpha00005_20260702"
DEFAULT_MODELS = ["qwen35_9b", "qwen35_2b", "qwen3vl_8b", "qwen3vl_2b"]
DETECT_JSONS = {
    "qwen35_9b": "selections/main/041_detect_textvqa2_alpha00005.json",
    "qwen35_2b": "selections/main/039_detect_textvqa2_alpha00005.json",
    "qwen3vl_8b": "repro/outputs/qwen3vl_8b_alpha_sweep_textvqa2_global_budget_20260702/detect/detect_textvqa2_alpha00005.json",
    "qwen3vl_2b": "repro/outputs/qwen3vl_2b_alpha_sweep_textvqa2_global_budget_20260702/detect/detect_textvqa2_alpha00005.json",
}


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, data: Any) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def rel(path: str | Path) -> str:
    path = Path(path)
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def load_runner() -> Any:
    spec = importlib.util.spec_from_file_location("main_table_runner", REPO / "repro" / "main_table_runner.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load main_table_runner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def factor_tag(value: float) -> str:
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return "r" + text.replace(".", "p")


def model_env(gpu: int) -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def score_row(path: Path) -> dict[str, Any]:
    summary = load_json(path)["textvqa_summary"]
    return {
        "accuracy": float(summary["accuracy"]),
        "score_sum": float(summary["score_sum"]),
        "full_credit": int(summary["full_credit"]),
        "partial_credit": int(summary["partial_credit"]),
        "zero_credit": int(summary["zero_credit"]),
    }


def ensure_random_json(model_key: str, detected_json: Path, out_root: Path) -> Path:
    random_json = out_root / model_key / "matched_random_alpha00005_seed0.json"
    if random_json.exists():
        return random_json
    subprocess.run(
        [
            sys.executable,
            "repro/build_matched_random_qwen3vit.py",
            "--template_json",
            rel(detected_json),
            "--output_json",
            rel(random_json),
            "--seed",
            "0",
        ],
        cwd=REPO,
        check=True,
    )
    return random_json


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    model_key = job["model_key"]
    cfg = job["cfg"]
    condition = job["condition"]
    factor = float(job["factor"])
    scale_json = Path(job["scale_json"])
    out_root = Path(job["out_root"])
    gpu = int(job["gpu"])
    force = bool(job["force"])
    sample_name = str(job["sample_name"])
    use_short_prompt = bool(job["short_prompt"])

    out_dir = out_root / model_key / condition / factor_tag(factor)
    eval_path = out_dir / f"eval_{sample_name}.json"
    score_path = out_dir / f"score_{sample_name}.json"
    log_path = out_dir / f"eval_{sample_name}.log"
    if score_path.exists() and not force:
        row = score_row(score_path)
        row.update(
            {
                "model_key": model_key,
                "condition": condition,
                "factor": factor,
                "gpu": gpu,
                "eval_json": rel(eval_path),
                "score_json": rel(score_path),
                "status": "skipped_existing",
            }
        )
        return row

    cmd = [
        sys.executable,
        str(cfg["eval_script"]),
        "--model_path",
        str(cfg["model_path"]),
        "--textvqa_config",
        str(job["textvqa_config"]),
        "--output_json",
        rel(eval_path),
        "--device",
        "cuda:0",
        "--limit",
        str(job["limit"]),
        "--max_new_tokens",
        str(job["max_new_tokens"]),
        "--skip_text_probes",
        "--max_image_pixels",
        str(job["max_image_pixels"]),
        "--vit_scale_json",
        rel(scale_json),
        "--vit_scale_factor",
        str(factor),
        "--log_every",
        "100",
    ]
    if use_short_prompt:
        cmd.append("--short_prompt")
    for item in cfg.get("eval_extra_args", []):
        cmd.append(str(item))

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[rescale:{sample_name}] gpu={gpu} {model_key} {condition} r={factor:g}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write("[cmd] " + " ".join(cmd) + "\n")
        log.flush()
        subprocess.run(cmd, cwd=REPO, env=model_env(gpu), stdout=log, stderr=subprocess.STDOUT, check=True)

    subprocess.run(
        [
            sys.executable,
            "repro/score_textvqa_outputs.py",
            "--input_json",
            rel(eval_path),
            "--output_json",
            rel(score_path),
        ],
        cwd=REPO,
        check=True,
    )
    row = score_row(score_path)
    row.update(
        {
            "model_key": model_key,
            "condition": condition,
            "factor": factor,
            "gpu": gpu,
            "eval_json": rel(eval_path),
            "score_json": rel(score_path),
            "status": "ran",
        }
    )
    return row


def plot_model(df: pd.DataFrame, model_key: str, out_path: Path, sample_name: str) -> None:
    part = df[df["model_key"] == model_key].copy()
    if part.empty:
        return
    factors = sorted(float(x) for x in part["factor"].unique())
    positions = {factor: idx for idx, factor in enumerate(factors)}
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    for condition, group in part.groupby("condition"):
        group = group.sort_values("factor")
        color = "#d62728" if condition == "detected" else "#1f77b4"
        ax.plot(
            [positions[float(x)] for x in group["factor"]],
            group["accuracy"],
            marker="o",
            linewidth=2.0,
            label=condition,
            color=color,
        )
    ax.set_xticks(list(range(len(factors))))
    ax.set_xticklabels([f"{factor:g}" for factor in factors])
    ax.set_xlabel("ViT selected-channel activation scale factor r")
    ax.set_ylabel(f"{sample_name} VQA accuracy")
    ax.set_title(f"{model_key} ViT activation rescaling")
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def parse_gpus(spec: str) -> list[int]:
    return [int(x) for x in spec.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--out_root", default=str(DEFAULT_OUT))
    parser.add_argument("--textvqa_config", default=DEFAULT_TEXTVQA_CONFIG)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--sample_name", default=DEFAULT_SAMPLE_NAME)
    parser.add_argument("--factors", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 4.0])
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--max_parallel", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--max_image_pixels", type=int, default=1_048_576)
    parser.add_argument("--no_short_prompt", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    runner = load_runner()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    model_meta = {}
    jobs = []
    gpus = parse_gpus(args.gpus)[: args.max_parallel]
    if not gpus:
        raise SystemExit("no GPUs provided")

    for model_key in args.models:
        cfg = dict(runner.MODEL_REGISTRY[model_key])
        detected_json = REPO / DETECT_JSONS[model_key]
        if not detected_json.exists():
            raise SystemExit(f"missing detect JSON for {model_key}: {detected_json}")
        random_json = ensure_random_json(model_key, detected_json, out_root)
        detect = load_json(detected_json)
        model_meta[model_key] = {
            "model_path": cfg["model_path"],
            "detected_json": rel(detected_json),
            "matched_random_json": rel(random_json),
            "alpha": detect.get("alpha"),
            "selection_mode": detect.get("selection_mode"),
            "total_selected": detect.get("total_selected"),
        }
        for condition, scale_json in (("detected", detected_json), ("matched_random", random_json)):
            for factor in args.factors:
                jobs.append(
                    {
                        "model_key": model_key,
                        "cfg": cfg,
                        "condition": condition,
                        "factor": float(factor),
                        "scale_json": str(scale_json),
                        "out_root": str(out_root),
                        "textvqa_config": args.textvqa_config,
                        "limit": args.limit,
                        "sample_name": args.sample_name,
                        "max_image_pixels": args.max_image_pixels,
                        "max_new_tokens": args.max_new_tokens,
                        "short_prompt": not args.no_short_prompt,
                        "force": args.force,
                    }
                )

    rows = []
    failures = []
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = []
        for idx, job in enumerate(jobs):
            job = dict(job)
            job["gpu"] = gpus[idx % len(gpus)]
            futures.append(pool.submit(run_job, job))
        for future in as_completed(futures):
            try:
                row = future.result()
                rows.append(row)
                print(
                    f"[rescale:{args.sample_name}] done {row['model_key']} {row['condition']} "
                    f"r={row['factor']:g} acc={row['accuracy']:.4f}",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                failures.append({"error": repr(exc)})
                print(f"[rescale:{args.sample_name}] FAILED {exc!r}", flush=True)

    df = pd.DataFrame(rows).sort_values(["model_key", "condition", "factor"])
    csv_path = out_root / f"rescaling_{args.sample_name}_summary.csv"
    xlsx_path = out_root / f"rescaling_{args.sample_name}_summary.xlsx"
    df.to_csv(csv_path, index=False)
    with pd.ExcelWriter(xlsx_path) as writer:
        df.to_excel(writer, sheet_name="summary", index=False)
        pd.DataFrame([{"model_key": k, **v} for k, v in model_meta.items()]).to_excel(writer, sheet_name="metadata", index=False)
    for model_key in args.models:
        plot_model(df, model_key, out_root / model_key / f"rescaling_{args.sample_name}_curve.png", args.sample_name)
    write_json(
        out_root / "summary.json",
        {
            "models": model_meta,
            "textvqa_config": args.textvqa_config,
            "limit": args.limit,
            "sample_name": args.sample_name,
            "short_prompt": not args.no_short_prompt,
            "max_new_tokens": args.max_new_tokens,
            "max_image_pixels": args.max_image_pixels,
            "factors": args.factors,
            "rows": rows,
            "failures": failures,
            "outputs": {"csv": rel(csv_path), "xlsx": rel(xlsx_path)},
        },
    )
    if failures:
        raise SystemExit(f"{len(failures)} jobs failed")
    print(f"[rescale:{args.sample_name}] wrote {rel(out_root)}", flush=True)


if __name__ == "__main__":
    main()
