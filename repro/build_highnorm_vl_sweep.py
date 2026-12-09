#!/usr/bin/env python3
"""Build high-norm ViT channel sets for registered VL alpha sweeps.

For each alpha template, keep the same per (site, layer) channel count as the
real-activation detect JSON, but replace the selected indices with the highest
weight-L2-norm channels in that module. This is the layer/module/count-matched
high-norm control used by the paper-facing ablations.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModel, AutoModelForImageTextToText, LlavaForConditionalGeneration


REPO = Path(__file__).resolve().parents[1]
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
    if not math.isclose(float(alpha), scaled / 10000.0, rel_tol=0, abs_tol=1e-12):
        text = f"{alpha:.8f}".rstrip("0").rstrip(".").replace(".", "p")
        return f"alpha{text}"
    return f"alpha{scaled:05d}"


def patch_internvl_transformers_compat(model_path: str) -> None:
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

    try:
        internvl_cls = get_class_from_dynamic_module(
            "modeling_internvl_chat.InternVLChatModel",
            model_path,
            local_files_only=True,
        )
        if not hasattr(internvl_cls, "all_tied_weights_keys"):
            internvl_cls.all_tied_weights_keys = {}
    except Exception:
        pass
    Qwen3Config.validate_layer_type = lambda self: None


def load_model(model_key: str, model_path: str, device: str) -> Any:
    if model_key.startswith("qwen35_"):
        return AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        ).to(torch.device(device)).eval()
    if model_key.startswith("internvl35_"):
        patch_internvl_transformers_compat(model_path)
        return AutoModel.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        ).to(torch.device(device)).eval()
    if model_key == "glm46v_flash":
        return AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        ).to(torch.device(device)).eval()
    if model_key == "minicpm_v46":
        return AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        ).to(torch.device(device)).eval()
    if model_key == "llava_ov_8b":
        return AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        ).to(torch.device(device)).eval()
    if model_key == "llava15_7b":
        return LlavaForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            attn_implementation="eager",
        ).to(torch.device(device)).eval()
    raise ValueError(f"unsupported highnorm model_key={model_key!r}")


def get_qwen3_visual(model: Any) -> Any:
    if hasattr(model, "visual"):
        return model.visual
    nested = getattr(model, "model", None)
    if nested is not None and hasattr(nested, "visual"):
        return nested.visual
    raise AttributeError("Qwen3-style model has no visual module")


def qwen3vit_norms(model: Any, site: str, layer_idx: int) -> torch.Tensor:
    block = get_qwen3_visual(model).blocks[layer_idx]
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
    raise ValueError(f"unknown Qwen3-ViT site: {site}")


def internvit_norms(model: Any, site: str, layer_idx: int) -> torch.Tensor:
    block = model.vision_model.encoder.layers[layer_idx]
    if site == "internvit_attn_q":
        w = block.attn.qkv.weight
        third = w.shape[0] // 3
        return w[:third, :].float().norm(dim=1)
    if site == "internvit_attn_k":
        w = block.attn.qkv.weight
        third = w.shape[0] // 3
        return w[third : 2 * third, :].float().norm(dim=1)
    if site == "internvit_attn_v":
        w = block.attn.qkv.weight
        third = w.shape[0] // 3
        return w[2 * third :, :].float().norm(dim=1)
    if site == "internvit_attn_out":
        return block.attn.proj.weight.float().norm(dim=0)
    if site == "internvit_mlp_fc1":
        return block.mlp.fc1.weight.float().norm(dim=1)
    if site == "internvit_mlp_fc2":
        return block.mlp.fc2.weight.float().norm(dim=1)
    raise ValueError(f"unknown InternViT site: {site}")


def glmvit_norms(model: Any, site: str, layer_idx: int) -> torch.Tensor:
    block = model.model.visual.blocks[layer_idx]
    if site == "glmvit_attn_q":
        w = block.attn.qkv.weight
        third = w.shape[0] // 3
        return w[:third, :].float().norm(dim=1)
    if site == "glmvit_attn_k":
        w = block.attn.qkv.weight
        third = w.shape[0] // 3
        return w[third : 2 * third, :].float().norm(dim=1)
    if site == "glmvit_attn_v":
        w = block.attn.qkv.weight
        third = w.shape[0] // 3
        return w[2 * third :, :].float().norm(dim=1)
    if site == "glmvit_attn_out":
        return block.attn.proj.weight.float().norm(dim=0)
    if site == "glmvit_mlp_hidden":
        gate = block.mlp.gate_proj.weight.float().norm(dim=1)
        up = block.mlp.up_proj.weight.float().norm(dim=1)
        down_in = block.mlp.down_proj.weight.float().norm(dim=0)
        return gate + up + down_in
    if site == "glmvit_mlp_out":
        return block.mlp.down_proj.weight.float().norm(dim=1)
    raise ValueError(f"unknown GLM-ViT site: {site}")


def minicpmvit_norms(model: Any, site: str, layer_idx: int) -> torch.Tensor:
    block = model.model.vision_tower.encoder.layers[layer_idx]
    if site == "minicpmvit_attn_q":
        return block.self_attn.q_proj.weight.float().norm(dim=1)
    if site == "minicpmvit_attn_k":
        return block.self_attn.k_proj.weight.float().norm(dim=1)
    if site == "minicpmvit_attn_v":
        return block.self_attn.v_proj.weight.float().norm(dim=1)
    if site == "minicpmvit_attn_out":
        return block.self_attn.out_proj.weight.float().norm(dim=0)
    if site == "minicpmvit_mlp_fc1":
        return block.mlp.fc1.weight.float().norm(dim=1)
    if site == "minicpmvit_mlp_fc2":
        return block.mlp.fc2.weight.float().norm(dim=1)
    raise ValueError(f"unknown MiniCPM-ViT site: {site}")


def clipvit_norms(model: Any, site: str, layer_idx: int) -> torch.Tensor:
    block = model.model.vision_tower.encoder.layers[layer_idx]
    if site == "clipvit_attn_q":
        return block.self_attn.q_proj.weight.float().norm(dim=1)
    if site == "clipvit_attn_k":
        return block.self_attn.k_proj.weight.float().norm(dim=1)
    if site == "clipvit_attn_v":
        return block.self_attn.v_proj.weight.float().norm(dim=1)
    if site == "clipvit_attn_out":
        return block.self_attn.out_proj.weight.float().norm(dim=0)
    if site == "clipvit_mlp_fc1":
        return block.mlp.fc1.weight.float().norm(dim=1)
    if site == "clipvit_mlp_fc2":
        return block.mlp.fc2.weight.float().norm(dim=1)
    raise ValueError(f"unknown CLIP-ViT site: {site}")


def llavaovvit_norms(model: Any, site: str, layer_idx: int) -> torch.Tensor:
    block = model.model.visual.encoder.layers[layer_idx]
    if site == "llavaovvit_attn_q":
        w = block.self_attn.qkv.weight
        third = w.shape[0] // 3
        return w[:third, :].float().norm(dim=1)
    if site == "llavaovvit_attn_k":
        w = block.self_attn.qkv.weight
        third = w.shape[0] // 3
        return w[third : 2 * third, :].float().norm(dim=1)
    if site == "llavaovvit_attn_v":
        w = block.self_attn.qkv.weight
        third = w.shape[0] // 3
        return w[2 * third :, :].float().norm(dim=1)
    if site == "llavaovvit_attn_out":
        return block.self_attn.proj.weight.float().norm(dim=0)
    if site == "llavaovvit_mlp_fc1":
        return block.mlp.fc1.weight.float().norm(dim=1)
    if site == "llavaovvit_mlp_fc2":
        return block.mlp.fc2.weight.float().norm(dim=1)
    raise ValueError(f"unknown LLaVA-OV-ViT site: {site}")


def channel_norms(model_key: str, model: Any, site: str, layer_idx: int) -> torch.Tensor:
    if model_key.startswith("qwen35_"):
        return qwen3vit_norms(model, site, layer_idx)
    if model_key.startswith("internvl35_"):
        return internvit_norms(model, site, layer_idx)
    if model_key == "glm46v_flash":
        return glmvit_norms(model, site, layer_idx)
    if model_key == "minicpm_v46":
        return minicpmvit_norms(model, site, layer_idx)
    if model_key == "llava15_7b":
        return clipvit_norms(model, site, layer_idx)
    if model_key == "llava_ov_8b":
        return llavaovvit_norms(model, site, layer_idx)
    raise ValueError(f"unsupported model_key={model_key!r}")


def build_one(model_key: str, model: Any, cfg: dict[str, Any], template_path: Path, output_path: Path) -> dict[str, Any]:
    template = load_json(template_path)
    selected_template = template["selected"]
    selected: dict[str, dict[str, list[int]]] = {}
    selected_counts: dict[str, dict[str, int]] = {}
    site_dims: dict[str, int] = {}

    with torch.no_grad():
        for site, layers in selected_template.items():
            selected[site] = {}
            selected_counts[site] = {}
            for layer_key, original in layers.items():
                count = len(original)
                norms = channel_norms(model_key, model, site, int(layer_key))
                dim = int(norms.numel())
                site_dims[site] = dim
                if count > dim:
                    raise ValueError(f"{template_path}: count {count} exceeds dim {dim} for {site}/{layer_key}")
                if count == 0:
                    top: list[int] = []
                else:
                    top = torch.topk(norms, k=count).indices.tolist()
                selected[site][layer_key] = sorted(int(idx) for idx in top)
                selected_counts[site][layer_key] = count

    summary = {
        "source_template": rel(template_path),
        "model_path": cfg["model_path"],
        "config": f"{model_key} highnorm matched to real_abs alpha template",
        "score_mode": "highnorm",
        "alpha": float(template["alpha"]),
        "alpha_tag": output_path.stem.replace("highnorm_textvqa2_", ""),
        "ranked_by": "weight L2 norm; matched per site+layer+count to source_template",
        "site_dims": site_dims,
        "selected": selected,
        "selected_counts": selected_counts,
        "total_selected": int(sum(sum(layer_counts.values()) for layer_counts in selected_counts.values())),
    }
    write_json(output_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_key", required=True)
    parser.add_argument("--alpha_root", required=True)
    parser.add_argument("--out_root", required=True)
    parser.add_argument("--alphas", type=float, nargs="+", default=DEFAULT_ALPHAS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    runner = load_runner()
    cfg = dict(runner.MODEL_REGISTRY[args.model_key])
    alpha_root = Path(args.alpha_root)
    out_root = Path(args.out_root)
    detect_dir = alpha_root / "detect"
    highnorm_dir = out_root / "highnorm"
    highnorm_dir.mkdir(parents=True, exist_ok=True)

    missing_outputs = [
        highnorm_dir / f"highnorm_textvqa2_{alpha_tag(alpha)}.json"
        for alpha in args.alphas
        if args.force or not (highnorm_dir / f"highnorm_textvqa2_{alpha_tag(alpha)}.json").exists()
    ]
    if not missing_outputs:
        print(f"[highnorm-vl] reuse existing highnorm JSONs for {args.model_key}", flush=True)
        return

    print(f"[highnorm-vl] loading {args.model_key} {cfg['model_path']}", flush=True)
    model = load_model(args.model_key, cfg["model_path"], args.device)

    rows: list[dict[str, Any]] = []
    for alpha in args.alphas:
        tag = alpha_tag(alpha)
        template_path = detect_dir / f"detect_textvqa2_{tag}.json"
        output_path = highnorm_dir / f"highnorm_textvqa2_{tag}.json"
        if output_path.exists() and not args.force:
            data = load_json(output_path)
        else:
            if not template_path.exists():
                raise SystemExit(f"missing template detect JSON: {template_path}")
            data = build_one(args.model_key, model, cfg, template_path, output_path)
            print(f"[highnorm-vl] wrote {rel(output_path)} total_selected={data['total_selected']}", flush=True)
        rows.append(
            {
                "alpha": float(alpha),
                "alpha_tag": tag,
                "highnorm_json": rel(output_path),
                "source_template": data.get("source_template"),
                "total_selected": int(data["total_selected"]),
                "ranked_by": data.get("ranked_by"),
            }
        )

    write_json(
        out_root / "highnorm_summary.json",
        {
            "model_key": args.model_key,
            "model_path": cfg["model_path"],
            "alpha_root": rel(alpha_root),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
