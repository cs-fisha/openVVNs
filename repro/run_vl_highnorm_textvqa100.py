#!/usr/bin/env python3
"""Run TextVQA-100 high-norm alpha ablations for selected VL models."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


REPO = Path(__file__).resolve().parents[1]
TEXTVQA100_CONFIG = "repro/phase1_qwen3vl_textvqa_textvqa4test100.json"
OUT_ROOT = REPO / "repro" / "outputs" / "highnorm_alpha_sweep_textvqa100_20260702"
REALABS_TEXTVQA100_ROOT = REPO / "repro" / "outputs" / "alpha_sweep_textvqa100_20260702"
DEFAULT_MODELS = ["glm46v_flash", "internvl35_1b", "internvl35_8b"]
DEFAULT_ALPHAS = [
    0.00005,
    0.00010,
    0.00020,
    0.00050,
    0.00100,
    0.00200,
    0.00400,
    0.00800,
    0.01600,
    0.03200,
    0.06400,
    0.12800,
]


def load_runner() -> Any:
    spec = importlib.util.spec_from_file_location("main_table_runner", REPO / "repro" / "main_table_runner.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load main_table_runner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def alpha_tag(alpha: float) -> str:
    scaled = int(round(float(alpha) * 10000))
    if abs(float(alpha) - scaled / 10000.0) > 1e-12:
        text = f"{alpha:.8f}".rstrip("0").rstrip(".").replace(".", "p")
        return f"alpha{text}"
    return f"alpha{scaled:05d}"


def gpu_ids() -> list[int]:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"], text=True)
    except Exception:
        return []
    return [int(line.split(",", 1)[0].strip()) for line in out.splitlines() if "A6000" in line]


def model_env(gpu: int) -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def find_alpha_root(model_key: str) -> Path:
    candidates = sorted(
        (REPO / "repro" / "outputs").glob(f"{model_key}_alpha_sweep_textvqa2_global_budget_202607*"),
        reverse=True,
    )
    for candidate in candidates:
        if (candidate / "summary.json").exists() and (candidate / "detect").exists():
            return candidate
    raise SystemExit(f"cannot find real_abs alpha root for {model_key}")


def score_row(score_path: Path) -> dict[str, Any]:
    summary = load_json(score_path)["textvqa_summary"]
    return {
        "accuracy": float(summary["accuracy"]),
        "score_sum": float(summary["score_sum"]),
        "full_credit": int(summary["full_credit"]),
        "partial_credit": int(summary["partial_credit"]),
        "zero_credit": int(summary["zero_credit"]),
    }


def prior_base_blank(model_key: str) -> tuple[float | None, float | None]:
    path = REALABS_TEXTVQA100_ROOT / model_key / "summary.json"
    if not path.exists():
        return None, None
    meta = load_json(path).get("metadata", {})
    return meta.get("base_accuracy"), meta.get("blank_accuracy")


def ensure_highnorm_jsons(args: argparse.Namespace, model_key: str, alpha_root: Path, model_dir: Path, gpu: int) -> None:
    expected = [model_dir / "highnorm" / f"highnorm_textvqa2_{alpha_tag(alpha)}.json" for alpha in args.alphas]
    if all(path.exists() for path in expected) and not args.force_highnorm:
        return
    cmd = [
        sys.executable,
        "repro/build_highnorm_vl_sweep.py",
        "--model_key",
        model_key,
        "--alpha_root",
        rel(alpha_root),
        "--out_root",
        rel(model_dir),
        "--device",
        "cuda:0",
        "--alphas",
        *[str(alpha) for alpha in args.alphas],
    ]
    if args.force_highnorm:
        cmd.append("--force")
    print(f"[highnorm100] build highnorm JSONs {model_key} gpu={gpu}", flush=True)
    subprocess.run(cmd, cwd=REPO, env=model_env(gpu), check=True)


def eval_command(
    cfg: dict[str, Any],
    args: argparse.Namespace,
    *,
    output_json: Path,
    highnorm_json: Path,
) -> list[str]:
    cmd = [
        sys.executable,
        str(cfg["eval_script"]),
        "--model_path",
        str(cfg["model_path"]),
        "--textvqa_config",
        TEXTVQA100_CONFIG,
        "--output_json",
        rel(output_json),
        "--device",
        "cuda:0",
        "--limit",
        "100",
        "--max_new_tokens",
        "32",
        "--short_prompt",
        "--skip_text_probes",
        "--vit_json",
        rel(highnorm_json),
    ]
    eval_name = Path(str(cfg["eval_script"])).name
    if args.max_image_pixels > 0 and eval_name == "eval_glm46v_ablation.py":
        cmd.extend(["--max_image_pixels", str(args.max_image_pixels)])
    if args.input_size and eval_name == "eval_internvl_ablation.py":
        cmd.extend(["--input_size", str(args.input_size)])
    for item in cfg.get("eval_extra_args", []):
        cmd.append(str(item))
    return cmd


def run_eval(
    cfg: dict[str, Any],
    args: argparse.Namespace,
    *,
    model_key: str,
    alpha: float,
    model_dir: Path,
    gpu: int,
) -> dict[str, Any]:
    tag = alpha_tag(alpha)
    row_dir = model_dir / tag
    highnorm_json = model_dir / "highnorm" / f"highnorm_textvqa2_{tag}.json"
    highnorm = load_json(highnorm_json)
    eval_path = row_dir / "highnorm_textvqa100.json"
    score_path = row_dir / "score_highnorm_textvqa100.json"
    log_path = row_dir / "highnorm_textvqa100.log"
    status = "skipped_existing"
    if not (eval_path.exists() and score_path.exists()) or args.force_eval:
        row_dir.mkdir(parents=True, exist_ok=True)
        cmd = eval_command(cfg, args, output_json=eval_path, highnorm_json=highnorm_json)
        print(f"[highnorm100] launch {model_key} {tag} gpu={gpu}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            log.write("[cmd] " + " ".join(cmd) + "\n")
            log.flush()
            subprocess.run(cmd, cwd=REPO, env=model_env(gpu), stdout=log, stderr=subprocess.STDOUT, check=True)
        score_cmd = [
            sys.executable,
            "repro/score_textvqa_outputs.py",
            "--input_json",
            rel(eval_path),
            "--output_json",
            rel(score_path),
        ]
        subprocess.run(score_cmd, cwd=REPO, check=True)
        status = "completed"
    scored = score_row(score_path)
    print(f"[highnorm100] done {model_key} {tag} acc={scored['accuracy']:.4f}", flush=True)
    return {
        "model_key": model_key,
        "kind": "highnorm",
        "alpha": float(alpha),
        "alpha_tag": tag,
        "total_selected": int(highnorm["total_selected"]),
        "highnorm_json": rel(highnorm_json),
        "source_template": highnorm.get("source_template"),
        "eval_json": rel(eval_path),
        "score_json": rel(score_path),
        "status": status,
        **scored,
    }


def write_model_summary(model_dir: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    rows_df = pd.DataFrame(rows)
    meta_df = pd.DataFrame([metadata])
    xlsx = model_dir / "highnorm_textvqa100_alpha_sweep.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        rows_df.to_excel(writer, sheet_name="highnorm", index=False)
        meta_df.to_excel(writer, sheet_name="metadata", index=False)
    write_json(
        model_dir / "summary.json",
        {
            "metadata": metadata,
            "rows": rows,
            "excel": rel(xlsx),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        },
    )


def run_model(args: argparse.Namespace, runner: Any, model_key: str, gpu: int) -> None:
    cfg = dict(runner.MODEL_REGISTRY[model_key])
    alpha_root = find_alpha_root(model_key)
    model_dir = Path(args.out_root) / model_key
    model_dir.mkdir(parents=True, exist_ok=True)
    ensure_highnorm_jsons(args, model_key, alpha_root, model_dir, gpu)
    base_acc, blank_acc = prior_base_blank(model_key)
    metadata = {
        "model_key": model_key,
        "model_path": cfg["model_path"],
        "alpha_root": rel(alpha_root),
        "textvqa_config": TEXTVQA100_CONFIG,
        "num_samples": 100,
        "score_mode": "highnorm",
        "requested_alphas": args.alphas,
        "base_accuracy_ref": base_acc,
        "blank_accuracy_ref": blank_acc,
        "gpu": gpu,
    }

    rows: list[dict[str, Any]] = []
    for alpha in args.alphas:
        row = run_eval(cfg, args, model_key=model_key, alpha=alpha, model_dir=model_dir, gpu=gpu)
        row["base_accuracy_ref"] = base_acc
        row["blank_accuracy_ref"] = blank_acc
        if blank_acc is not None:
            row["blank_delta"] = float(row["accuracy"]) - float(blank_acc)
        rows.append(row)
        write_model_summary(model_dir, rows, metadata)
    write_model_summary(model_dir, rows, metadata)


def write_combined(args: argparse.Namespace, models: list[str]) -> None:
    out_root = Path(args.out_root)
    rows: list[dict[str, Any]] = []
    metadata: list[dict[str, Any]] = []
    for model_key in models:
        path = out_root / model_key / "summary.json"
        if not path.exists():
            continue
        summary = load_json(path)
        rows.extend(summary["rows"])
        metadata.append(summary["metadata"])
    if not rows:
        return
    long_df = pd.DataFrame(rows)
    acc_wide = long_df.pivot_table(index=["alpha", "alpha_tag"], columns="model_key", values="accuracy", aggfunc="first").reset_index()
    channels_wide = long_df.pivot_table(index=["alpha", "alpha_tag"], columns="model_key", values="total_selected", aggfunc="first").reset_index()
    meta_df = pd.DataFrame(metadata)
    xlsx = out_root / "highnorm_alpha_sweep_textvqa100_comparison.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        long_df.to_excel(writer, sheet_name="long", index=False)
        acc_wide.to_excel(writer, sheet_name="accuracy_wide", index=False)
        channels_wide.to_excel(writer, sheet_name="channels_wide", index=False)
        meta_df.to_excel(writer, sheet_name="metadata", index=False)
    long_df.to_csv(out_root / "highnorm_alpha_sweep_textvqa100_long.csv", index=False)
    acc_wide.to_csv(out_root / "highnorm_alpha_sweep_textvqa100_accuracy_wide.csv", index=False)
    write_json(
        out_root / "summary.json",
        {
            "models": models,
            "excel": rel(xlsx),
            "num_rows": len(rows),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        },
    )
    print(f"[highnorm100] wrote combined {rel(xlsx)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--alphas", type=float, nargs="+", default=DEFAULT_ALPHAS)
    parser.add_argument("--out_root", default=str(OUT_ROOT))
    parser.add_argument("--gpus", type=int, nargs="*", default=[])
    parser.add_argument("--max_parallel", type=int, default=0)
    parser.add_argument("--max_image_pixels", type=int, default=1_048_576)
    parser.add_argument("--input_size", type=int, default=0)
    parser.add_argument("--force_highnorm", action="store_true")
    parser.add_argument("--force_eval", action="store_true")
    parser.add_argument("--export_only", action="store_true")
    args = parser.parse_args()
    args.alphas = sorted(float(alpha) for alpha in args.alphas)
    Path(args.out_root).mkdir(parents=True, exist_ok=True)

    runner = load_runner()
    unknown = [model for model in args.models if model not in runner.MODEL_REGISTRY]
    if unknown:
        raise SystemExit(f"unknown models: {', '.join(unknown)}")
    if args.export_only:
        write_combined(args, args.models)
        return

    gpus = args.gpus or gpu_ids()
    if args.max_parallel:
        gpus = gpus[: args.max_parallel]
    if not gpus:
        raise SystemExit("no GPUs available")
    assignments: dict[int, list[str]] = {gpu: [] for gpu in gpus}
    for idx, model_key in enumerate(args.models):
        assignments[gpus[idx % len(gpus)]].append(model_key)

    def worker(gpu: int, model_keys: list[str]) -> None:
        for model_key in model_keys:
            run_model(args, runner, model_key, gpu)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(worker, gpu, model_keys) for gpu, model_keys in assignments.items() if model_keys]
        for future in as_completed(futures):
            future.result()
    write_combined(args, args.models)


if __name__ == "__main__":
    main()
