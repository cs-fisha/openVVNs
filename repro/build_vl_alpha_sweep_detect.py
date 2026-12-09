#!/usr/bin/env python3
"""Build global-budget alpha-sweep detect JSONs for registered VL models."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import pandas as pd


REPO = Path(__file__).resolve().parents[1]
DEFAULT_ALPHAS = (
    0.00005,
    0.00010,
    0.00015,
    0.00025,
    0.00035,
    0.00045,
    0.00050,
    0.00100,
    0.00150,
    0.00200,
    0.00400,
)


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
    if not math.isclose(float(alpha), scaled / 10000.0, rel_tol=0, abs_tol=1e-12):
        text = f"{alpha:.8f}".rstrip("0").rstrip(".").replace(".", "p")
        return f"alpha{text}"
    return f"alpha{scaled:05d}"


def top_indices(values: list[float], alpha: float, *, min_count: int = 1) -> set[int]:
    if not values:
        return set()
    k = max(min_count, int(round(alpha * len(values))))
    ranked = sorted(enumerate(values), key=lambda item: item[1], reverse=True)
    return {int(idx) for idx, _score in ranked[:k]}


def empty_selected(score_dump: dict[str, Any]) -> dict[str, dict[str, list[int]]]:
    probes = score_dump["probes"]
    return {
        site: {layer: [] for layer in sorted(probes[0]["scores"][site].keys(), key=int)}
        for site in sorted(probes[0]["scores"].keys())
    }


def channel_universe_size(score_dump: dict[str, Any]) -> int:
    return int(
        sum(
            len(values)
            for layers in score_dump["probes"][0]["scores"].values()
            for values in layers.values()
        )
    )


def probe_intersection_candidates(score_dump: dict[str, Any], alpha: float) -> list[dict[str, Any]]:
    probes = score_dump["probes"]
    candidates: list[dict[str, Any]] = []
    for site in sorted(probes[0]["scores"].keys()):
        for layer in sorted(probes[0]["scores"][site].keys(), key=int):
            inter: set[int] | None = None
            for probe in probes:
                top = top_indices(probe["scores"][site][layer], alpha, min_count=1)
                inter = top if inter is None else inter & top
            for idx in sorted(inter or []):
                scores = [float(probe["scores"][site][layer][idx]) for probe in probes]
                candidates.append(
                    {
                        "site": site,
                        "layer": layer,
                        "idx": int(idx),
                        "mean_score": mean(scores),
                        "min_score": min(scores),
                    }
                )
    return candidates


def selected_from_score_dump(
    score_dump: dict[str, Any],
    alpha: float,
    *,
    selection_mode: str,
) -> tuple[dict[str, dict[str, list[int]]], dict[str, Any]]:
    selected = empty_selected(score_dump)
    candidates = probe_intersection_candidates(score_dump, alpha)
    universe = channel_universe_size(score_dump)
    if selection_mode == "per_layer":
        kept = candidates
        target = None
    elif selection_mode == "global_budget":
        target = max(0, int(round(alpha * universe)))
        kept = sorted(
            candidates,
            key=lambda item: (item["mean_score"], item["min_score"], -int(item["idx"])),
            reverse=True,
        )[:target]
    else:
        raise ValueError(f"unknown selection_mode={selection_mode!r}")
    for item in kept:
        selected[item["site"]][item["layer"]].append(int(item["idx"]))
    for layers in selected.values():
        for layer, indices in layers.items():
            layers[layer] = sorted(indices)
    return selected, {
        "selection_mode": selection_mode,
        "channel_universe_size": universe,
        "candidate_count": len(candidates),
        "global_target_selected": target,
        "rank_score": "mean_probe_score_then_min_probe_score",
    }


def selected_counts(selected: dict[str, dict[str, list[int]]]) -> dict[str, dict[str, int]]:
    return {
        site: {layer: len(indices) for layer, indices in layers.items()}
        for site, layers in selected.items()
    }


def flatten_selected(selected: dict[str, dict[str, list[int]]]) -> set[tuple[str, str, int]]:
    return {
        (site, layer, int(idx))
        for site, layers in selected.items()
        for layer, indices in layers.items()
        for idx in indices
    }


def ensure_score_dump(args: argparse.Namespace, cfg: dict[str, Any], score_dump_path: Path) -> None:
    if score_dump_path.exists() and not args.force_score_dump:
        print(f"[vl-alpha] reuse score dump: {rel(score_dump_path)}", flush=True)
        return
    output_json = Path(args.out_root) / "detect" / "reference_alpha00040.json"
    log_path = Path(args.out_root) / "logs" / "score_dump_detect.log"
    cmd = [
        sys.executable,
        str(cfg["detect_script"]),
        "--model_path",
        str(cfg["model_path"]),
        "--probe_config",
        str(cfg["detect_probe_config"]),
        "--num_probes",
        str(args.num_probes),
        "--alpha",
        "0.004",
        "--layers",
        "all",
        "--output_json",
        rel(output_json),
        "--score_dump_json",
        rel(score_dump_path),
        "--device",
        args.device,
        "--score_mode",
        "real_abs",
    ]
    detect_name = Path(str(cfg["detect_script"])).name
    if args.max_image_pixels > 0 and detect_name in {"detect_minicpm_vit.py"}:
        cmd.extend(["--max_image_pixels", str(args.max_image_pixels)])
    if args.input_size and detect_name in {"detect_internvl_vit.py"}:
        cmd.extend(["--input_size", str(args.input_size)])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("[vl-alpha] run score dump detect: " + " ".join(cmd), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write("[cmd] " + " ".join(cmd) + "\n")
        log.flush()
        subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)


def default_out_root(model_key: str) -> Path:
    return REPO / "repro" / "outputs" / f"{model_key}_alpha_sweep_textvqa2_global_budget_20260702"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_key", required=True)
    parser.add_argument("--out_root", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_probes", type=int, default=2)
    parser.add_argument("--alphas", type=float, nargs="+", default=list(DEFAULT_ALPHAS))
    parser.add_argument("--selection_mode", choices=("global_budget", "per_layer"), default="global_budget")
    parser.add_argument("--score_dump_json", default="")
    parser.add_argument("--max_image_pixels", type=int, default=1_048_576)
    parser.add_argument("--input_size", type=int, default=0)
    parser.add_argument("--force_score_dump", action="store_true")
    args = parser.parse_args()

    runner = load_runner()
    cfg = dict(runner.MODEL_REGISTRY[args.model_key])
    out_root = Path(args.out_root) if args.out_root else default_out_root(args.model_key)
    args.out_root = str(out_root)

    if args.score_dump_json:
        score_dump_path = Path(args.score_dump_json)
        if not score_dump_path.exists():
            raise SystemExit(f"score dump does not exist: {score_dump_path}")
        print(f"[vl-alpha] reuse external score dump: {rel(score_dump_path)}", flush=True)
    else:
        score_dump_path = out_root / "score_dump_textvqa2_real_abs.json"
        ensure_score_dump(args, cfg, score_dump_path)

    score_dump = load_json(score_dump_path)
    probe_names = [str(p.get("name")) for p in score_dump["probes"]]
    site_dims = {
        site: len(next(iter(layers.values())))
        for site, layers in score_dump["probes"][0]["scores"].items()
    }
    layers = sorted({int(layer) for layers in score_dump["probes"][0]["scores"].values() for layer in layers})

    rows: list[dict[str, Any]] = []
    prev_flat: set[tuple[str, str, int]] | None = None
    prev_tag = ""
    for alpha in sorted(float(a) for a in args.alphas):
        tag = alpha_tag(alpha)
        selected, selection_metadata = selected_from_score_dump(
            score_dump,
            alpha,
            selection_mode=args.selection_mode,
        )
        counts = selected_counts(selected)
        total = int(sum(sum(layer_counts.values()) for layer_counts in counts.values()))
        flat = flatten_selected(selected)
        detect = {
            "model_path": cfg["model_path"],
            "config": f"{args.model_key} textvqa2 real_abs alpha sweep from score dump",
            "score_mode": "real_abs",
            "selection_mode": args.selection_mode,
            "selection_metadata": selection_metadata,
            "layers": layers,
            "site_dims": site_dims,
            "alpha": alpha,
            "num_probes": len(score_dump["probes"]),
            "probe_config": cfg["detect_probe_config"],
            "score_dump_json": rel(score_dump_path),
            "selected": selected,
            "selected_counts": counts,
            "total_selected": total,
            "probe_names": probe_names,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        detect_path = out_root / "detect" / f"detect_textvqa2_{tag}.json"
        write_json(detect_path, detect)
        row = {
            "alpha": alpha,
            "alpha_tag": tag,
            "detect_json": rel(detect_path),
            "total_selected": total,
            "selection_mode": args.selection_mode,
            "candidate_count": selection_metadata["candidate_count"],
            "global_target_selected": selection_metadata["global_target_selected"],
            "channel_universe_size": selection_metadata["channel_universe_size"],
            "mean_selected_per_site_layer": total / max(1, sum(len(v) for v in counts.values())),
        }
        if prev_flat is not None:
            inter = len(flat & prev_flat)
            union = len(flat | prev_flat)
            smaller = min(len(flat), len(prev_flat))
            row.update(
                {
                    "prev_alpha_tag": prev_tag,
                    "prev_intersection": inter,
                    "prev_jaccard": inter / union if union else 0.0,
                    "prev_overlap_coefficient": inter / smaller if smaller else 0.0,
                }
            )
        rows.append(row)
        prev_flat = flat
        prev_tag = tag
        print(f"[vl-alpha] {args.model_key} {tag} total_selected={total}", flush=True)

    excel_path = out_root / f"{args.model_key}_alpha_sweep_detect.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        pd.DataFrame(rows).to_excel(writer, sheet_name="detect_grid", index=False)
        pd.DataFrame(
            [
                {
                    "model_key": args.model_key,
                    "model_path": cfg["model_path"],
                    "probe_config": cfg["detect_probe_config"],
                    "score_dump_json": rel(score_dump_path),
                    "selection_mode": args.selection_mode,
                    "probe_names": "; ".join(probe_names),
                    "num_alphas": len(rows),
                }
            ]
        ).to_excel(writer, sheet_name="metadata", index=False)
    write_json(
        out_root / "summary.json",
        {
            "model_key": args.model_key,
            "model_path": cfg["model_path"],
            "probe_config": cfg["detect_probe_config"],
            "score_dump_json": rel(score_dump_path),
            "selection_mode": args.selection_mode,
            "rows": rows,
            "excel": rel(excel_path),
        },
    )
    print(f"[vl-alpha] wrote {rel(excel_path)}", flush=True)


if __name__ == "__main__":
    main()
