#!/usr/bin/env python3
"""Packed INT4 artifacts for original LLaVA-1.5 vision and LLM decoder weights."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from mask_grad_clipvit import load_selection
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ft_qwen35.packed_int4_vvn import PackedInt4VVNLinear, get_child, set_child


VISION_PATHS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
    "self_attn.out_proj", "mlp.fc1", "mlp.fc2",
)


def vision_protection(selection: dict[str, dict[int, list[int]]], layer: int) -> dict[str, dict[str, list[int]]]:
    get = lambda site: selection.get(site, {}).get(layer, [])
    return {
        "self_attn.q_proj": {"rows": get("clipvit_attn_q"), "cols": []},
        "self_attn.k_proj": {"rows": get("clipvit_attn_k"), "cols": []},
        "self_attn.v_proj": {"rows": get("clipvit_attn_v"), "cols": []},
        "self_attn.out_proj": {
            "rows": [],
            "cols": sorted(set(get("clipvit_attn_v")) | set(get("clipvit_attn_out"))),
        },
        "mlp.fc1": {"rows": get("clipvit_mlp_fc1"), "cols": []},
        "mlp.fc2": {
            "rows": get("clipvit_mlp_fc2"),
            "cols": get("clipvit_mlp_fc1"),
        },
    }


@torch.no_grad()
def convert_llava_to_packed_int4(
    model: torch.nn.Module,
    *,
    selection_path: str = "",
    scope: str = "vision",
    group_size: int = 128,
    inner_k_tiles: int = 8,
) -> dict[str, Any]:
    if scope not in {"vision", "vision_llm"}:
        raise ValueError(f"unsupported scope: {scope}")
    selection = load_selection(selection_path) if selection_path else {}
    entries = []
    totals = {"vision_bf16": 0, "vision_packed": 0, "llm_bf16": 0, "llm_packed": 0}

    layers = model.model.vision_tower.encoder.layers
    for layer_index, block in enumerate(layers):
        protected = vision_protection(selection, layer_index)
        for module_path in VISION_PATHS:
            full_path = f"model.vision_tower.encoder.layers.{layer_index}.{module_path}"
            linear = get_child(model, full_path)
            totals["vision_bf16"] += linear.weight.numel() * 2
            packed = PackedInt4VVNLinear.from_linear(
                linear, protected[module_path]["rows"], protected[module_path]["cols"],
                group_size=group_size, inner_k_tiles=inner_k_tiles,
            )
            totals["vision_packed"] += packed.storage_bytes()["total"]
            set_child(model, full_path, packed)
            entries.append({
                "scope": "vision", "full_path": full_path,
                "in_features": packed.in_features, "packed_in_features": packed.packed_in_features,
                "out_features": packed.out_features,
                "protected_rows": int(packed.protected_indices.numel()),
                "protected_columns": int(packed.protected_columns.numel()),
                "storage_bytes": packed.storage_bytes(),
            })

    if scope == "vision_llm":
        root = model.model.language_model.layers
        linears = [(name, module) for name, module in root.named_modules() if name and isinstance(module, torch.nn.Linear)]
        for module_path, linear in linears:
            full_path = f"model.language_model.layers.{module_path}"
            totals["llm_bf16"] += linear.weight.numel() * 2
            packed = PackedInt4VVNLinear.from_linear(
                linear, [], [], group_size=group_size, inner_k_tiles=inner_k_tiles
            )
            totals["llm_packed"] += packed.storage_bytes()["total"]
            set_child(model, full_path, packed)
            entries.append({
                "scope": "llm_decoder", "full_path": full_path,
                "in_features": packed.in_features, "packed_in_features": packed.packed_in_features,
                "out_features": packed.out_features, "protected_rows": 0, "protected_columns": 0,
                "storage_bytes": packed.storage_bytes(),
            })

    total_bf16 = totals["vision_bf16"] + totals["llm_bf16"]
    total_packed = totals["vision_packed"] + totals["llm_packed"]
    return {
        "format": "llava15_packed_int4_v1",
        "base_model": "original_llava_1.5_7b_no_adapter",
        "scope": scope,
        "selection": selection_path or None,
        "protection_mapping": "producer_consumer",
        "group_size": group_size,
        "inner_k_tiles": inner_k_tiles,
        "artifact_filename": "model_int4.safetensors",
        "quantized_modules": len(entries),
        "vision_quantized_modules": sum(e["scope"] == "vision" for e in entries),
        "llm_quantized_modules": sum(e["scope"] == "llm_decoder" for e in entries),
        "vision_bf16_linear_weight_bytes": totals["vision_bf16"],
        "vision_packed_runtime_bytes": totals["vision_packed"],
        "llm_bf16_linear_weight_bytes": totals["llm_bf16"],
        "llm_packed_runtime_bytes": totals["llm_packed"],
        "bf16_linear_weight_bytes": total_bf16,
        "packed_runtime_bytes_including_residual": total_packed,
        "runtime_compression_ratio": total_packed / total_bf16,
        "excluded_from_quantization": [
            "token embedding", "lm_head", "multimodal projector", "vision patch embedding and norms",
        ],
        "layers": entries,
    }


def save_artifact(model: torch.nn.Module, output_dir: Path, metadata: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    state = {}
    for index, entry in enumerate(metadata["layers"]):
        prefix = f"modules.{index}"
        entry["state_prefix"] = prefix
        module = get_child(model, entry["full_path"])
        for name, tensor in module.named_buffers():
            state[f"{prefix}.{name}"] = tensor.detach().cpu().contiguous()
    save_file(state, output_dir / metadata["artifact_filename"])
    metadata["artifact_bytes"] = (output_dir / metadata["artifact_filename"]).stat().st_size
    (output_dir / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_artifact(model: torch.nn.Module, artifact_dir: Path, device: str) -> dict[str, Any]:
    metadata = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
    state = load_file(artifact_dir / metadata["artifact_filename"], device=device)
    for entry in metadata["layers"]:
        prefix = entry["state_prefix"]
        module = PackedInt4VVNLinear(
            in_features=entry["in_features"], packed_in_features=entry["packed_in_features"],
            out_features=entry["out_features"], group_size=metadata["group_size"],
            inner_k_tiles=metadata["inner_k_tiles"], packed_weight=state[f"{prefix}.packed_weight"],
            scales_and_zeros=state[f"{prefix}.scales_and_zeros"], bias=state[f"{prefix}.bias"],
            protected_indices=state[f"{prefix}.protected_indices"], residual_weight=state[f"{prefix}.residual_weight"],
            protected_columns=state[f"{prefix}.protected_columns"],
            column_residual_weight=state[f"{prefix}.column_residual_weight"],
        )
        set_child(model, entry["full_path"], module)
    return metadata
