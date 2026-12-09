#!/usr/bin/env python3
"""Run Qwen3.5-9B detect repeat-overlap experiments and export Excel.

This script is intentionally scoped to detect-only experiments. It builds small
probe configs, runs `detect_qwen3vl_vit.py` on available GPUs, then compares the
selected channel sets without running downstream eval.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import pandas as pd
import torch
from transformers import AutoModelForImageTextToText


REPO = Path(__file__).resolve().parents[1]
MODEL_PATH = "/path/to/models/Qwen3.5-9B"
ALPHA = 0.004
OUT_ROOT = REPO / "repro" / "outputs" / "qwen35_9b_detect_repeat_overlap_20260701"
MAX_IMAGE_PIXELS = 1_048_576

TEXTVQA_DETECT_CONFIG = REPO / "repro" / "phase1_qwen3vl_textvqa4_detect.json"
TEXTVQA_POOL_CONFIG = REPO / "repro" / "phase1_qwen3vl_textvqa_textvqa4test20.json"
DATASET_2_CONFIGS = {
    "textvqa": TEXTVQA_DETECT_CONFIG,
    "ocrbench": REPO / "repro" / "phase1_qwen3vl_ocrbench_textvqa4test20.json",
    "docvqa": REPO / "repro" / "phase1_qwen3vl_docvqa_textvqa4test20.json",
    "chartqa": REPO / "repro" / "phase1_qwen3vl_chartqa_textvqa4test20.json",
}


Item = tuple[str, str, int]


@dataclass(frozen=True)
class DetectJob:
    label: str
    case: str
    dataset: str
    probes: tuple[dict[str, Any], ...]

    @property
    def num_probes(self) -> int:
        return len(self.probes)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, data: Any) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def alpha_tag(alpha: float) -> str:
    return f"alpha{int(round(alpha * 1000)):04d}"


def gpu_ids() -> list[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
            text=True,
        )
    except Exception:
        return []
    ids: list[int] = []
    for line in out.splitlines():
        if "A6000" in line:
            ids.append(int(line.split(",", 1)[0].strip()))
    return ids


def probes_from_config(path: str | Path) -> list[dict[str, Any]]:
    data = load_json(path)
    probes = data.get("probes")
    if not isinstance(probes, list):
        raise SystemExit(f"missing probes list in {path}")
    return [dict(p) for p in probes]


def build_jobs(seed: int) -> list[DetectJob]:
    jobs: list[DetectJob] = []
    textvqa4 = probes_from_config(TEXTVQA_DETECT_CONFIG)[:4]
    for n in range(1, 5):
        jobs.append(
            DetectJob(
                label=f"textvqa_prefix_n{n}",
                case="case1_textvqa_1to4",
                dataset="textvqa",
                probes=tuple(textvqa4[:n]),
            )
        )

    for dataset, cfg in DATASET_2_CONFIGS.items():
        jobs.append(
            DetectJob(
                label=f"{dataset}_first2",
                case="case2_four_datasets",
                dataset=dataset,
                probes=tuple(probes_from_config(cfg)[:2]),
            )
        )

    pool = probes_from_config(TEXTVQA_POOL_CONFIG)
    if len(pool) < 6:
        raise SystemExit(f"need at least 6 TextVQA pool probes, got {len(pool)}")
    rng = random.Random(seed)
    all_pairs = list(itertools.combinations(range(len(pool)), 2))
    rng.shuffle(all_pairs)
    for i, pair in enumerate(all_pairs[:5], start=1):
        jobs.append(
            DetectJob(
                label=f"textvqa_random2_seed{seed}_r{i}",
                case="case3_textvqa_random2",
                dataset="textvqa",
                probes=(pool[pair[0]], pool[pair[1]]),
            )
        )
    return jobs


def config_for_job(job: DetectJob, out_root: Path, model_path: str, alpha: float) -> Path:
    cfg_path = out_root / "configs" / f"{job.label}.json"
    write_json(
        cfg_path,
        {
            "model_name": "Qwen3.5-9B detect-repeat-overlap",
            "model_path": model_path,
            "dataset": job.dataset,
            "case": job.case,
            "label": job.label,
            "num_probes": job.num_probes,
            "alpha": alpha,
            "selection_rule": "script-built deterministic probe subset for repeat-overlap only",
            "probes": list(job.probes),
        },
    )
    return cfg_path


def run_detect_job(
    job: DetectJob,
    *,
    gpu: int,
    model_path: str,
    alpha: float,
    out_root: Path,
    max_image_pixels: int,
    force: bool,
) -> dict[str, Any]:
    cfg_path = config_for_job(job, out_root, model_path, alpha)
    json_path = out_root / "detect" / f"{job.label}_{alpha_tag(alpha)}.json"
    log_path = out_root / "logs" / f"{job.label}.log"
    if json_path.exists() and not force:
        data = load_json(json_path)
        return {
            "label": job.label,
            "case": job.case,
            "dataset": job.dataset,
            "num_probes": job.num_probes,
            "config_path": str(cfg_path),
            "detect_json": str(json_path),
            "log_path": str(log_path),
            "status": "skipped_existing",
            "total_selected": int(data.get("total_selected", 0)),
            "probe_names": "; ".join(str(p.get("name", "")) for p in job.probes),
            "gpu": gpu,
        }

    cmd = [
        sys.executable,
        "repro/detect_qwen3vl_vit.py",
        "--model_path",
        model_path,
        "--probe_config",
        str(cfg_path),
        "--num_probes",
        str(job.num_probes),
        "--alpha",
        str(alpha),
        "--layers",
        "all",
        "--score_mode",
        "real_abs",
        "--max_image_pixels",
        str(max_image_pixels),
        "--output_json",
        str(json_path),
        "--device",
        "cuda:0",
    ]
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[launch] gpu={gpu} {job.label}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write("[cmd] " + " ".join(cmd) + "\n")
        log.flush()
        subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    data = load_json(json_path)
    print(f"[done] {job.label} total_selected={data.get('total_selected')}", flush=True)
    return {
        "label": job.label,
        "case": job.case,
        "dataset": job.dataset,
        "num_probes": job.num_probes,
        "config_path": str(cfg_path),
        "detect_json": str(json_path),
        "log_path": str(log_path),
        "status": "completed",
        "total_selected": int(data.get("total_selected", 0)),
        "probe_names": "; ".join(str(p.get("name", "")) for p in job.probes),
        "gpu": gpu,
    }


def flatten_selected(data: dict[str, Any]) -> set[Item]:
    selected = data.get("selected")
    if not isinstance(selected, dict):
        raise SystemExit("channel JSON has no selected dict")
    return {
        (str(site), str(layer), int(idx))
        for site, layers in selected.items()
        for layer, indices in layers.items()
        for idx in indices
    }


def pair_stats(left_label: str, right_label: str, left: set[Item], right: set[Item]) -> dict[str, Any]:
    inter = len(left & right)
    union = len(left | right)
    smaller = min(len(left), len(right))
    return {
        "left": left_label,
        "right": right_label,
        "left_total": len(left),
        "right_total": len(right),
        "intersection": inter,
        "union": union,
        "jaccard": inter / union if union else 0.0,
        "overlap_coefficient": inter / smaller if smaller else 0.0,
        "left_contained_in_right": inter / len(left) if left else 0.0,
        "right_contained_in_left": inter / len(right) if right else 0.0,
    }


def pairwise_rows(labels: list[str], sets: dict[str, set[Item]], case: str) -> list[dict[str, Any]]:
    rows = []
    for left, right in itertools.combinations(labels, 2):
        row = pair_stats(left, right, sets[left], sets[right])
        row["case"] = case
        rows.append(row)
    return rows


def summary_row(case: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"case": case, "num_pairs": 0}
    return {
        "case": case,
        "num_pairs": len(rows),
        "mean_jaccard": mean(r["jaccard"] for r in rows),
        "min_jaccard": min(r["jaccard"] for r in rows),
        "max_jaccard": max(r["jaccard"] for r in rows),
        "mean_overlap_coefficient": mean(r["overlap_coefficient"] for r in rows),
        "min_overlap_coefficient": min(r["overlap_coefficient"] for r in rows),
        "max_overlap_coefficient": max(r["overlap_coefficient"] for r in rows),
        "mean_intersection": mean(r["intersection"] for r in rows),
    }


def build_random_matched_controls(template: dict[str, Any], out_root: Path, num_controls: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    selected_template = template["selected"]
    site_dims = template["site_dims"]
    layers = [str(layer) for layer in template["layers"]]
    rows = []
    for control_idx in range(1, num_controls + 1):
        selected: dict[str, dict[str, list[int]]] = {}
        selected_counts: dict[str, dict[str, int]] = {}
        for site, site_layers in selected_template.items():
            dim = int(site_dims[site])
            selected[site] = {}
            selected_counts[site] = {}
            for layer in layers:
                count = len(site_layers.get(layer, []))
                values = sorted(rng.sample(range(dim), count)) if count else []
                selected[site][layer] = values
                selected_counts[site][layer] = count
        data = {
            "source_template": "textvqa_prefix_n2",
            "seed": seed,
            "control_index": control_idx,
            "matched_by": "act_type + layer + count",
            "selected": selected,
            "selected_counts": selected_counts,
            "total_selected": int(sum(sum(v.values()) for v in selected_counts.values())),
        }
        path = out_root / "controls" / f"random_matched_{control_idx}.json"
        write_json(path, data)
        rows.append({"label": f"random_matched_{control_idx}", "path": str(path), "data": data})
    return rows


def get_visual_model(model: Any) -> Any:
    if hasattr(model, "visual"):
        return model.visual
    nested = getattr(model, "model", None)
    if nested is not None and hasattr(nested, "visual"):
        return nested.visual
    raise AttributeError("model has no visual module")


def channel_norms(visual: Any, site: str, layer_idx: int) -> torch.Tensor:
    block = visual.blocks[layer_idx]
    if site == "qwen3vit_attn_q":
        w = block.attn.qkv.weight
        third = w.shape[0] // 3
        return w[:third, :].float().norm(dim=1)
    if site == "qwen3vit_attn_k":
        w = block.attn.qkv.weight
        third = w.shape[0] // 3
        return w[third : 2 * third, :].float().norm(dim=1)
    if site == "qwen3vit_attn_v":
        w = block.attn.qkv.weight
        third = w.shape[0] // 3
        return w[2 * third :, :].float().norm(dim=1)
    if site == "qwen3vit_attn_out":
        return block.attn.proj.weight.float().norm(dim=0)
    if site == "qwen3vit_mlp_fc1":
        return block.mlp.linear_fc1.weight.float().norm(dim=1)
    if site == "qwen3vit_mlp_fc2":
        return block.mlp.linear_fc2.weight.float().norm(dim=1)
    raise ValueError(f"unknown site: {site}")


def build_highnorm_topalpha(model_path: str, template: dict[str, Any], alpha: float, out_root: Path) -> dict[str, Any]:
    print("[highnorm] loading model once for per-layer top-alpha weight-norm control", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.eval()
    visual = get_visual_model(model)
    layers = [int(layer) for layer in template["layers"]]
    site_dims = template["site_dims"]
    selected: dict[str, dict[str, list[int]]] = {}
    selected_counts: dict[str, dict[str, int]] = {}
    with torch.no_grad():
        for site, dim in site_dims.items():
            k = max(1, int(round(alpha * int(dim))))
            selected[site] = {}
            selected_counts[site] = {}
            for layer_idx in layers:
                norms = channel_norms(visual, site, layer_idx)
                top = torch.topk(norms, k=k).indices.tolist()
                selected[site][str(layer_idx)] = sorted(int(i) for i in top)
                selected_counts[site][str(layer_idx)] = k
    data = {
        "model_path": model_path,
        "alpha": alpha,
        "ranked_by": "top alpha by per-channel weight L2 norm, fixed k per layer/site",
        "layers": layers,
        "site_dims": site_dims,
        "selected": selected,
        "selected_counts": selected_counts,
        "total_selected": int(sum(sum(v.values()) for v in selected_counts.values())),
    }
    path = out_root / "controls" / f"highnorm_topalpha_{alpha_tag(alpha)}.json"
    write_json(path, data)
    data["path"] = str(path)
    print(f"[highnorm] wrote {path} total_selected={data['total_selected']}", flush=True)
    return data


def export_excel(path: Path, sheets: dict[str, list[dict[str, Any]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet, rows in sheets.items():
            df = pd.DataFrame(rows)
            if df.empty:
                df = pd.DataFrame([{"empty": True}])
            df.to_excel(writer, sheet_name=sheet[:31], index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default=MODEL_PATH)
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--out_root", default=str(OUT_ROOT))
    parser.add_argument("--seed", type=int, default=20260701)
    parser.add_argument("--max_parallel", type=int, default=0)
    parser.add_argument("--max_image_pixels", type=int, default=MAX_IMAGE_PIXELS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(args.seed)
    unique_jobs = {job.label: job for job in jobs}
    jobs = list(unique_jobs.values())

    gpus = gpu_ids()
    if not gpus:
        raise SystemExit("no A6000 GPUs found by nvidia-smi")
    max_parallel = args.max_parallel or len(gpus)
    active_gpus = gpus[:max_parallel]
    print(
        f"[setup] jobs={len(jobs)} alpha={args.alpha} gpus={active_gpus} out_root={out_root}",
        flush=True,
    )

    run_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=len(active_gpus)) as pool:
        future_to_job = {}
        for idx, job in enumerate(jobs):
            gpu = active_gpus[idx % len(active_gpus)]
            future = pool.submit(
                run_detect_job,
                job,
                gpu=gpu,
                model_path=args.model_path,
                alpha=args.alpha,
                out_root=out_root,
                max_image_pixels=args.max_image_pixels,
                force=args.force,
            )
            future_to_job[future] = job
        for future in as_completed(future_to_job):
            run_rows.append(future.result())

    run_rows = sorted(run_rows, key=lambda row: row["label"])
    data_by_label = {row["label"]: load_json(row["detect_json"]) for row in run_rows}
    sets_by_label = {label: flatten_selected(data) for label, data in data_by_label.items()}

    case1_labels = [f"textvqa_prefix_n{n}" for n in range(1, 5)]
    case2_labels = [f"{dataset}_first2" for dataset in DATASET_2_CONFIGS]
    case3_labels = [row["label"] for row in run_rows if row["case"] == "case3_textvqa_random2"]

    case1_rows = pairwise_rows(case1_labels, sets_by_label, "case1_textvqa_1to4")
    case2_rows = pairwise_rows(case2_labels, sets_by_label, "case2_four_datasets")
    case3_rows = pairwise_rows(case3_labels, sets_by_label, "case3_textvqa_random2")

    template = data_by_label["textvqa_prefix_n2"]
    random_controls = build_random_matched_controls(template, out_root, num_controls=4, seed=args.seed)
    random_sets = {row["label"]: flatten_selected(row["data"]) for row in random_controls}
    random_rows = pairwise_rows(list(random_sets), random_sets, "control_random_matched")

    highnorm = build_highnorm_topalpha(args.model_path, template, args.alpha, out_root)
    highnorm_set = flatten_selected(highnorm)
    highnorm_row = pair_stats("textvqa_prefix_n2", "highnorm_topalpha", sets_by_label["textvqa_prefix_n2"], highnorm_set)
    highnorm_row["case"] = "control_highnorm_vs_textvqa2"
    highnorm_row["highnorm_json"] = highnorm["path"]

    summaries = [
        summary_row("case1_textvqa_1to4", case1_rows),
        summary_row("case2_four_datasets", case2_rows),
        summary_row("case3_textvqa_random2", case3_rows),
        summary_row("control_random_matched", random_rows),
        summary_row("control_highnorm_vs_textvqa2", [highnorm_row]),
    ]

    meta = [
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "model_path": args.model_path,
            "alpha": args.alpha,
            "score_mode": "real_abs",
            "max_image_pixels": args.max_image_pixels,
            "detect_script": "repro/detect_qwen3vl_vit.py",
            "num_detect_jobs": len(jobs),
            "gpu_ids": ",".join(map(str, active_gpus)),
            "out_root": str(out_root),
            "excel": str(out_root / "qwen35_9b_detect_repeat_overlap.xlsx"),
            "note": "detect-only; no eval was run",
        }
    ]

    sheets = {
        "metadata": meta,
        "detect_runs": run_rows,
        "case1_pairs": case1_rows,
        "case2_pairs": case2_rows,
        "case3_pairs": case3_rows,
        "random_matched_pairs": random_rows,
        "highnorm_vs_textvqa2": [highnorm_row],
        "summaries": summaries,
        "random_control_files": [{k: v for k, v in row.items() if k != "data"} for row in random_controls],
        "all_pairs": case1_rows + case2_rows + case3_rows + random_rows + [highnorm_row],
    }
    excel_path = out_root / "qwen35_9b_detect_repeat_overlap.xlsx"
    export_excel(excel_path, sheets)
    write_json(
        out_root / "summary.json",
        {
            "metadata": meta[0],
            "summaries": summaries,
            "highnorm_vs_textvqa2": highnorm_row,
            "excel": str(excel_path),
        },
    )
    print(f"[export] wrote {excel_path}", flush=True)
    for row in summaries:
        print(
            f"[summary] {row['case']} mean_jaccard={row.get('mean_jaccard', 0):.6f} "
            f"mean_overlap={row.get('mean_overlap_coefficient', 0):.6f}",
            flush=True,
        )
    print(
        f"[summary] highnorm_vs_textvqa2 jaccard={highnorm_row['jaccard']:.6f} "
        f"overlap={highnorm_row['overlap_coefficient']:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
