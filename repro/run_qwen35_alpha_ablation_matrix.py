#!/usr/bin/env python3
"""Small, resumable runner for the Qwen3.5 VVN-off alpha ablation matrix.

This is orchestration only. Detection is delegated to the existing
``detect_qwen3vl_vit.py`` and selection ranking to
``build_vl_alpha_sweep_detect.py``; evaluation is delegated to the existing
``eval_qwen3vl_ablation.py`` and ``score_textvqa_outputs.py``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import random
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[1]
ALPHAS = (5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 4e-3)
MODELS = ("qwen35_08b", "qwen35_2b", "qwen35_9b")
DEFAULT_MODEL_PATHS = {
    "qwen35_08b": "/path/to/models/Qwen3.5-0.8B",
    "qwen35_2b": "/path/to/models/Qwen3.5-2B",
    "qwen35_9b": "/path/to/models/Qwen3.5-9B",
}


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SELECTOR = load_module("vvn_selector", REPO / "repro" / "build_vl_alpha_sweep_detect.py")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def alpha_tag(alpha: float) -> str:
    # Decimal tags are unambiguous for the requested grid.
    return {5e-5: "alpha00005", 1e-4: "alpha00010", 2e-4: "alpha00020",
            5e-4: "alpha00050", 1e-3: "alpha00100", 2e-3: "alpha00200",
            4e-3: "alpha00400"}[float(alpha)]


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_logged(command: list[str], cwd: Path, log_path: Path, *, dry_run: bool) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command_text = shlex.join(command)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{stamp()}] [cmd] {command_text}\n")
        log.flush()
        if dry_run:
            log.write("[dry-run] command not executed\n")
            return
        result = subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise subprocess.CalledProcessError(result.returncode, command)


def flatten(selected: dict[str, dict[str, list[int]]]) -> set[tuple[str, str, int]]:
    return {(s, l, int(i)) for s, layers in selected.items() for l, ids in layers.items() for i in ids}


def make_random(template: dict[str, Any], seed: int) -> dict[str, Any]:
    dims = template["site_dims"]
    source = template["selected"]
    rng = random.Random(seed)
    out: dict[str, dict[str, list[int]]] = {}
    counts: dict[str, dict[str, int]] = {}
    for site, layers in source.items():
        out[site], counts[site] = {}, {}
        for layer, ids in layers.items():
            excluded = {int(i) for i in ids}
            dim = int(dims[site])
            available = [i for i in range(dim) if i not in excluded]
            if len(ids) > len(available):
                raise ValueError(f"random budget exceeds complement at {site}/{layer}")
            out[site][layer] = sorted(rng.sample(available, len(ids))) if ids else []
            counts[site][layer] = len(ids)
    return {
        "source_template": template.get("_path"),
        "seed": seed,
        "matched_by": "act_type + layer + count",
        "disjoint_from": template.get("_path"),
        "site_dims": dims,
        "selected": out,
        "selected_counts": counts,
        "total_selected": sum(len(ids) for layers in out.values() for ids in layers.values()),
    }


def validate_pair(vvn: dict[str, Any], rnd: dict[str, Any]) -> None:
    v = vvn["selected"]; r = rnd["selected"]
    if set(v) != set(r):
        raise ValueError("VVN/random sites differ")
    for site in v:
        if set(v[site]) != set(r[site]):
            raise ValueError(f"VVN/random layers differ at {site}")
        for layer in v[site]:
            vi, ri = set(map(int, v[site][layer])), set(map(int, r[site][layer]))
            if len(vi) != len(ri):
                raise ValueError(f"count mismatch at {site}/{layer}")
            if vi & ri:
                raise ValueError(f"VVN/random overlap at {site}/{layer}")
            dim = int(vvn["site_dims"][site])
            if not vi <= set(range(dim)) or not ri <= set(range(dim)):
                raise ValueError(f"invalid index at {site}/{layer}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_path_for(args: argparse.Namespace, model: str) -> str:
    if args.model_paths_json:
        mapping = read_json(Path(args.model_paths_json))
        return str(Path(str(mapping[model])).expanduser())
    return str(Path(args.model_path or DEFAULT_MODEL_PATHS[model]).expanduser())


def one_run(args: argparse.Namespace, model: str, alpha: float, condition: str) -> dict[str, Any]:
    tag = alpha_tag(alpha)
    root = Path(args.out_root) / model / tag / condition
    log = root / "run.log"
    status_path = root / "status.json"
    result_path = root / "eval.json"
    score_path = root / "score.json"
    selection_path = root / "selection_vvn.json"
    random_path = root / "selection_random.json"
    model_path = model_path_for(args, model)
    probe_config = Path(args.probe_config)
    eval_config = Path(args.eval_config)
    if args.score_dumps_json:
        score_dump = Path(str(read_json(Path(args.score_dumps_json))[model]))
    else:
        score_dump = Path(args.score_dump) if args.score_dump else Path(args.out_root) / model / "score_dump_textvqa2_real_abs.json"
    root.mkdir(parents=True, exist_ok=True)

    if score_path.exists() and result_path.exists() and not args.force:
        scored = read_json(score_path)
        summary = scored.get("textvqa_summary", {})
        return {"model": model, "alpha": alpha, "condition": condition, "status": "skipped_existing",
                "selected_count": read_json(selection_path).get("total_selected") if selection_path.exists() else None,
                "textvqa_soft_accuracy": summary.get("accuracy"), "score_path": str(score_path),
                "result_path": str(result_path)}

    try:
        if not score_dump.exists():
            detect_cmd = [sys.executable, str(REPO / "repro" / "detect_qwen3vl_vit.py"),
                          "--model_path", model_path, "--probe_config", str(probe_config),
                          "--num_probes", "2", "--alpha", "0.004", "--layers", "all",
                          "--output_json", str(root / "detect_reference.json"),
                          "--score_dump_json", str(score_dump), "--device", args.gpu,
                          "--score_mode", "real_abs"]
            run_logged(detect_cmd, REPO, log, dry_run=args.dry_run)
            if args.dry_run:
                return {"model": model, "alpha": alpha, "condition": condition, "status": "dry_run"}
        dump = read_json(score_dump)
        selected, metadata = SELECTOR.selected_from_score_dump(dump, alpha, selection_mode="global_budget")
        vvn = {"model_path": model_path, "config": "Qwen3.5 VVN ViT causal ablation",
               "score_mode": "real_abs", "selection_mode": "global_budget", "selection_metadata": metadata,
               "alpha": alpha, "num_probes": len(dump["probes"]), "site_dims": {
                   site: len(next(iter(layers.values()))) for site, layers in dump["probes"][0]["scores"].items()},
               "selected": selected, "total_selected": len(flatten(selected)), "score_dump_json": str(score_dump)}
        vvn["_path"] = str(selection_path)
        write_json(selection_path, vvn)
        random_cmd = [sys.executable, str(REPO / "repro" / "build_matched_random_qwen3vit.py"),
                      "--template_json", str(selection_path), "--output_json", str(random_path),
                      "--seed", "0", "--exclude_template_json", str(selection_path)]
        run_logged(random_cmd, REPO, log, dry_run=args.dry_run)
        if args.dry_run:
            rnd = make_random(vvn, 0)
            write_json(random_path, rnd)
        else:
            rnd = read_json(random_path)
        validate_pair(vvn, rnd)
        chosen = selection_path if condition == "vvn_off" else random_path
        eval_cmd = [sys.executable, str(REPO / "repro" / "eval_qwen3vl_ablation.py"),
                    "--model_path", model_path, "--vit_json", str(chosen),
                    "--textvqa_config", str(eval_config), "--output_json", str(result_path),
                    "--device", args.gpu, "--limit", str(args.limit), "--max_new_tokens", str(args.max_new_tokens),
                    "--skip_text_probes"]
        if args.answer_prefix:
            eval_cmd += ["--answer_prefix", args.answer_prefix]
        run_logged(eval_cmd, REPO, log, dry_run=args.dry_run)
        score_cmd = [sys.executable, str(REPO / "repro" / "score_textvqa_outputs.py"),
                     "--input_json", str(result_path), "--output_json", str(score_path)]
        run_logged(score_cmd, REPO, log, dry_run=args.dry_run)
        if args.dry_run:
            return {"model": model, "alpha": alpha, "condition": condition, "status": "dry_run",
                    "selected_count": vvn["total_selected"]}
        scored = read_json(score_path); summary = scored.get("textvqa_summary", {})
        status = {"status": "completed", "finished_at": stamp(), "command_log": str(log),
                  "selection": str(selection_path), "random_selection": str(random_path),
                  "result": str(result_path), "score": str(score_path)}
        write_json(status_path, status)
        return {"model": model, "alpha": alpha, "condition": condition, "status": "completed",
                "selected_count": vvn["total_selected"], "textvqa_soft_accuracy": summary.get("accuracy"),
                "strict_modal_accuracy": summary.get("strict_modal_accuracy", summary.get("modal_accuracy")),
                "score_path": str(score_path), "result_path": str(result_path)}
    except Exception as exc:
        write_json(status_path, {"status": "failed", "failed_at": stamp(), "error": repr(exc), "command_log": str(log)})
        raise


def write_summary(rows: list[dict[str, Any]], out_root: Path) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    for r in rows:
        r["vvn_minus_random_soft_accuracy"] = None
    fields = ["model", "alpha", "condition", "selected_count", "textvqa_soft_accuracy",
              "strict_modal_accuracy", "vvn_minus_random_soft_accuracy", "score_path", "result_path", "status"]
    # Difference is filled after both rows are known.
    for model in MODELS:
        for alpha in ALPHAS:
            pair = [r for r in rows if r.get("model") == model and float(r.get("alpha", -1)) == alpha]
            vals = {r.get("condition"): r.get("textvqa_soft_accuracy") for r in pair}
            diff = None if vals.get("vvn_off") is None or vals.get("random_off") is None else vals["vvn_off"] - vals["random_off"]
            for r in pair: r["vvn_minus_random_soft_accuracy"] = diff
    write_json(out_root / "summary.json", {"created_at": stamp(), "rows": rows})
    with (out_root / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows({k: r.get(k) for k in fields} for r in rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, action="append")
    p.add_argument("--alpha", type=float, action="append")
    p.add_argument("--condition", choices=("vvn_off", "random_off"), action="append")
    p.add_argument("--all", action="store_true", help="run all 42 model/alpha/condition combinations")
    p.add_argument("--probe-config", required=True)
    p.add_argument("--eval-config", required=True)
    p.add_argument("--model-path", default="")
    p.add_argument("--model-paths-json", default="", help="JSON mapping model key to remote weight directory")
    p.add_argument("--score-dump", default="")
    p.add_argument("--score-dumps-json", default="", help="JSON mapping model key to an existing score dump")
    p.add_argument("--out-root", default=str(REPO / "repro" / "outputs" / "qwen35_alpha_ablation_textvqa500"))
    p.add_argument("--gpu", default="cuda:0")
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--answer-prefix", default="")
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    models = MODELS if args.all or not args.model else tuple(args.model)
    alphas = ALPHAS if args.all or not args.alpha else tuple(args.alpha)
    conditions = ("vvn_off", "random_off") if args.all or not args.condition else tuple(args.condition)
    rows: list[dict[str, Any]] = []
    for model in models:
        for alpha in alphas:
            for condition in conditions:
                rows.append(one_run(args, model, float(alpha), condition))
    out_root = Path(args.out_root)
    if len(rows) == 42:
        summary_root = out_root
    else:
        model_part = "-".join(models)
        alpha_part = "all" if len(alphas) == len(ALPHAS) else "-".join(alpha_tag(x) for x in alphas)
        cond_part = "both" if len(conditions) == 2 else "-".join(conditions)
        summary_root = out_root / "partial_summaries" / f"{model_part}_{alpha_part}_{cond_part}"
    write_summary(rows, summary_root)
    print(json.dumps({"runs": len(rows), "summary": str(summary_root / 'summary.json')}, indent=2))


if __name__ == "__main__":
    main()
