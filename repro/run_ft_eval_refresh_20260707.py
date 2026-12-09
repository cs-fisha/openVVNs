#!/usr/bin/env python3
"""Refresh base-only FT evaluation for the paper FT boundary table."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from openpyxl import Workbook


REPO = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO / "repro" / "outputs" / "ft_eval_refresh_20260707"
PYTHON = sys.executable
sys.path.insert(0, str(REPO / "repro"))
import main_table_runner as runner  # noqa: E402

FAMILIES = {
    "qwen35_08b": [
        ("qwen35_08b", "Base"),
        ("qwen35_08b_ft_full_seed42", "Full FT"),
        ("qwen35_08b_ft_full_vit_keystone_seed42", "Full ViT vital"),
        ("qwen35_08b_ft_full_vit_random_matched_seed42", "Full ViT random"),
        ("qwen35_08b_ft_full_vit_frozen_seed42", "Full ViT frozen"),
        ("qwen35_08b_ft_vit_only_seed42", "ViT only"),
    ],
    "qwen35_2b": [
        ("qwen35_2b", "Base"),
        ("qwen35_2b_ft_full_seed42", "Full FT"),
        ("qwen35_2b_ft_full_vit_keystone_seed42", "Full ViT vital"),
        ("qwen35_2b_ft_full_vit_random_matched_seed42", "Full ViT random"),
        ("qwen35_2b_ft_full_vit_frozen_seed42", "Full ViT frozen"),
        ("qwen35_2b_ft_vit_only_seed42", "ViT only"),
        ("qwen35_2b_ft_keystone_only_seed42", "Keystone only"),
    ],
}

DATASETS = ["textvqa", "ocrbench", "docvqa", "chartqa"]
METRIC_KEYS = {
    "textvqa": ("textvqa_summary", "accuracy"),
    "ocrbench": ("groups", "base", "primary_score"),
    "docvqa": ("groups", "base", "primary_score"),
    "chartqa": ("groups", "base", "primary_score"),
}


@dataclass(frozen=True)
class Job:
    family: str
    model_key: str
    variant: str
    dataset: str
    gpu: int

    @property
    def eval_path(self) -> Path:
        return OUT_ROOT / self.model_key / "eval" / self.dataset / "base.json"

    @property
    def score_path(self) -> Path:
        if self.dataset == "textvqa":
            return OUT_ROOT / self.model_key / "score" / self.dataset / "base.json"
        return OUT_ROOT / self.model_key / "score" / self.dataset / "summary.json"

    @property
    def log_path(self) -> Path:
        return OUT_ROOT / self.model_key / "logs" / f"{self.dataset}.log"


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    tmp.replace(path)


def run_command(command: list[str], log_path: Path, *, force: bool = False, output_path: Path | None = None) -> None:
    if output_path is not None and output_path.exists() and not force:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{now()}] $ {' '.join(command)}\n")
        log.flush()
        subprocess.run(command, cwd=REPO, check=True, stdout=log, stderr=subprocess.STDOUT)


def eval_command(job: Job, *, max_image_pixels: int) -> list[str]:
    cfg = runner.model_cfg(job.model_key)
    meta = runner.DATASETS[job.dataset]
    return runner.eval_command(
        cfg,
        output_json=job.eval_path,
        device=f"cuda:{job.gpu}",
        limit=int(meta.get("eval_rows", meta["samples"])),
        eval_config=str(meta["config"]),
        extra=["--max_image_pixels", str(max_image_pixels)],
    )


def score_command(job: Job) -> list[str]:
    if job.dataset == "textvqa":
        return [
            PYTHON,
            "repro/score_textvqa_outputs.py",
            "--input_json",
            rel(job.eval_path),
            "--output_json",
            rel(job.score_path),
        ]
    return [
        PYTHON,
        "repro/summarize_original_vqa_official_strict.py",
        "--dataset",
        job.dataset,
        "--group",
        f"base={rel(job.eval_path)}",
        "--output_json",
        rel(job.score_path),
    ]


def run_job(job: Job, *, force_eval: bool, force_score: bool, max_image_pixels: int) -> dict[str, Any]:
    job.eval_path.parent.mkdir(parents=True, exist_ok=True)
    job.score_path.parent.mkdir(parents=True, exist_ok=True)
    run_command(eval_command(job, max_image_pixels=max_image_pixels), job.log_path, force=force_eval, output_path=job.eval_path)
    runner.assert_eval_output(job.eval_path, int(runner.DATASETS[job.dataset].get("eval_rows", runner.DATASETS[job.dataset]["samples"])))
    run_command(score_command(job), job.log_path, force=force_score, output_path=job.score_path)
    return {
        "family": job.family,
        "model_key": job.model_key,
        "variant": job.variant,
        "dataset": job.dataset,
        "gpu": job.gpu,
        "eval_json": rel(job.eval_path),
        "score_json": rel(job.score_path),
        "status": "ok",
    }


def extract_score(dataset: str, score_path: Path) -> float:
    data = load_json(score_path)
    keys = METRIC_KEYS[dataset]
    value: Any = data
    for key in keys:
        value = value[key]
    return float(value)


def summarize(jobs: list[Job], metadata: dict[str, Any]) -> None:
    rows = []
    for family, models in FAMILIES.items():
        for model_key, variant in models:
            row = {
                "family": "Qwen3.5-0.8B" if family == "qwen35_08b" else "Qwen3.5-2B",
                "model_key": model_key,
                "variant": variant,
            }
            vals = []
            for dataset in DATASETS:
                score_path = OUT_ROOT / model_key / "score" / dataset / ("base.json" if dataset == "textvqa" else "summary.json")
                score = extract_score(dataset, score_path)
                row[dataset] = score
                vals.append(score)
            row["mean"] = sum(vals) / len(vals)
            rows.append(row)

    summary = {
        "created_at": now(),
        "output_root": rel(OUT_ROOT),
        "metadata": metadata,
        "datasets": DATASETS,
        "rows": rows,
    }
    write_json(OUT_ROOT / "ft_eval_refresh_summary.json", summary)

    wb = Workbook()
    ws = wb.active
    ws.title = "ft_refresh"
    headers = ["family", "variant", "model_key", *DATASETS, "mean"]
    ws.append(headers)
    for row in rows:
        ws.append([row["family"], row["variant"], row["model_key"], *[row[d] for d in DATASETS], row["mean"]])
    for col in range(4, 4 + len(DATASETS) + 1):
        for cell in ws.iter_cols(min_col=col, max_col=col, min_row=2, max_row=ws.max_row):
            for item in cell:
                item.number_format = "0.0%"
    wb.save(OUT_ROOT / "ft_eval_refresh_summary.xlsx")


def build_jobs(gpus: list[int]) -> list[Job]:
    jobs: list[Job] = []
    idx = 0
    for family, models in FAMILIES.items():
        for model_key, variant in models:
            for dataset in DATASETS:
                jobs.append(Job(family, model_key, variant, dataset, gpus[idx % len(gpus)]))
                idx += 1
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", nargs="+", type=int, default=list(range(8)))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max_image_pixels", type=int, default=1_048_576)
    parser.add_argument("--force_eval", action="store_true")
    parser.add_argument("--force_score", action="store_true")
    parser.add_argument("--summarize_only", action="store_true")
    args = parser.parse_args()

    if not args.gpus:
        raise SystemExit("--gpus must not be empty")
    jobs = build_jobs(args.gpus)
    metadata = {
        "protocol": "base-only FT refresh for TextVQA/OCRBench/DocVQA/ChartQA",
        "max_image_pixels": args.max_image_pixels,
        "short_prompt": True,
        "max_new_tokens": 32,
        "skip_text_probes": True,
        "jobs": len(jobs),
    }
    write_json(OUT_ROOT / "refresh_manifest.json", {"created_at": now(), **metadata})

    if not args.summarize_only:
        results = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(
                    run_job,
                    job,
                    force_eval=args.force_eval,
                    force_score=args.force_score,
                    max_image_pixels=args.max_image_pixels,
                ): job
                for job in jobs
            }
            for future in as_completed(futures):
                job = futures[future]
                try:
                    result = future.result()
                    print(f"[ft-refresh] ok {job.model_key} {job.dataset} gpu={job.gpu}", flush=True)
                except Exception as exc:
                    result = {
                        "family": job.family,
                        "model_key": job.model_key,
                        "variant": job.variant,
                        "dataset": job.dataset,
                        "gpu": job.gpu,
                        "eval_json": rel(job.eval_path),
                        "score_json": rel(job.score_path),
                        "status": "failed",
                        "error": repr(exc),
                    }
                    print(f"[ft-refresh] FAILED {job.model_key} {job.dataset}: {exc!r}", flush=True)
                results.append(result)
                write_json(OUT_ROOT / "job_status.json", {"updated_at": now(), "results": results})
        failed = [row for row in results if row["status"] != "ok"]
        if failed:
            raise SystemExit(f"{len(failed)} FT refresh jobs failed; inspect {rel(OUT_ROOT / 'job_status.json')}")

    summarize(jobs, metadata)
    print(f"[ft-refresh] wrote {rel(OUT_ROOT / 'ft_eval_refresh_summary.json')}")
    print(f"[ft-refresh] wrote {rel(OUT_ROOT / 'ft_eval_refresh_summary.xlsx')}")


if __name__ == "__main__":
    main()
