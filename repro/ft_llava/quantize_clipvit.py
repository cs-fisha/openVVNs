#!/usr/bin/env python3
"""Fake-quantize CLIP-ViT weights while preserving selected channels in BF16."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from mask_grad_clipvit import SITE_BIND


def matched_counts(selection: dict[str, dict[int, list[int]]]) -> dict[str, dict[int, int]]:
    return {
        site: {layer: len(indices) for layer, indices in layers.items()}
        for site, layers in selection.items()
    }


def assert_matched_counts(
    selection: dict[str, dict[int, list[int]]],
    template: dict[str, dict[int, list[int]]],
) -> None:
    if matched_counts(selection) != matched_counts(template):
        raise ValueError("selection is not site/layer/count matched to the template")


def _weight_name(layer: int, leaf: str) -> str:
    return f"vision_tower.encoder.layers.{layer}.{leaf}.weight"


def _find_weight(model: torch.nn.Module, layer: int, leaf: str) -> tuple[str, torch.Tensor]:
    suffix = _weight_name(layer, leaf)
    matches = [(name, parameter) for name, parameter in model.named_parameters() if name.endswith(suffix)]
    if len(matches) != 1:
        raise RuntimeError(f"expected one parameter ending in {suffix!r}, found {len(matches)}")
    return matches[0]


def build_high_norm_selection(
    model: torch.nn.Module,
    template: dict[str, dict[int, list[int]]],
) -> dict[str, dict[int, list[int]]]:
    selection: dict[str, dict[int, list[int]]] = {}
    for site, layers in template.items():
        leaf, axis = SITE_BIND[site]
        selection[site] = {}
        for layer, template_indices in layers.items():
            _, weight = _find_weight(model, layer, leaf)
            oriented = weight.detach() if axis == "rows" else weight.detach().T
            count = len(template_indices)
            if count > oriented.shape[0]:
                raise ValueError(f"requested {count} channels from dimension {oriented.shape[0]}")
            norms = torch.linalg.vector_norm(oriented.float(), dim=1)
            indices = torch.topk(norms, count, largest=True, sorted=False).indices.tolist() if count else []
            selection[site][layer] = sorted(indices)
    assert_matched_counts(selection, template)
    return selection


def save_selection(
    path: Path,
    selection: dict[str, dict[int, list[int]]],
    *,
    source_template: str,
) -> None:
    serializable = {
        site: {str(layer): indices for layer, indices in layers.items()}
        for site, layers in selection.items()
    }
    payload = {
        "source_template": source_template,
        "matched_by": "site + layer + count",
        "ranking": "L2 norm of the protected weight row or column",
        "selected": serializable,
        "total_selected": sum(len(v) for layers in selection.values() for v in layers.values()),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _groupwise_symmetric_fake_quantize(
    oriented: torch.Tensor,
    *,
    bits: int,
    group_size: int,
) -> torch.Tensor:
    if not 2 <= bits <= 8:
        raise ValueError("low precision must be between 2 and 8 bits")
    rows, width = oriented.shape
    pad = (-width) % group_size
    values = oriented.float()
    if pad:
        values = torch.nn.functional.pad(values, (0, pad))
    grouped = values.reshape(rows, -1, group_size)
    qmax = 2 ** (bits - 1) - 1
    scales = grouped.abs().amax(dim=2, keepdim=True).clamp_min(1e-12) / qmax
    dequantized = (grouped / scales).round().clamp(-qmax, qmax) * scales
    return dequantized.reshape(rows, -1)[:, :width].to(oriented.dtype)


def apply_mixed_precision_quantization(
    model: torch.nn.Module,
    selection: dict[str, dict[int, list[int]]],
    *,
    low_bits: int,
    group_size: int,
    high_bits: int = 16,
) -> dict[str, Any]:
    total_scalars = 0
    protected_scalars = 0
    squared_error = 0.0
    original_squared = 0.0
    tensors = []

    with torch.no_grad():
        for site, layers in selection.items():
            leaf, axis = SITE_BIND[site]
            for layer, indices in layers.items():
                name, weight = _find_weight(model, layer, leaf)
                original = weight.detach().clone()
                oriented = original if axis == "rows" else original.T
                quantized = _groupwise_symmetric_fake_quantize(
                    oriented, bits=low_bits, group_size=group_size
                )
                if indices:
                    index = torch.tensor(indices, dtype=torch.long, device=quantized.device)
                    quantized[index] = oriented[index]
                restored = quantized if axis == "rows" else quantized.T
                weight.copy_(restored)

                error = restored.float() - original.float()
                tensor_total = original.numel()
                tensor_protected = len(indices) * oriented.shape[1]
                total_scalars += tensor_total
                protected_scalars += tensor_protected
                squared_error += float(error.square().sum())
                original_squared += float(original.float().square().sum())
                tensors.append({
                    "name": name,
                    "site": site,
                    "layer": layer,
                    "axis": axis,
                    "channels": oriented.shape[0],
                    "protected_channels": len(indices),
                    "total_scalars": tensor_total,
                    "protected_scalars": tensor_protected,
                })

    low_scalars = total_scalars - protected_scalars
    effective_bits = (low_scalars * low_bits + protected_scalars * high_bits) / total_scalars
    return {
        "scheme": "symmetric_weight_only_groupwise_fake_quantization",
        "scope": "CLIP-ViT encoder attention and MLP linear weights",
        "low_bits": low_bits,
        "high_bits": high_bits,
        "group_size": group_size,
        "quantized_tensors": len(tensors),
        "total_scalars": total_scalars,
        "protected_scalars": protected_scalars,
        "protected_fraction": protected_scalars / total_scalars,
        "effective_bits_per_quantized_weight": effective_bits,
        "packed_weight_bytes_without_index_overhead": (
            low_scalars * low_bits + protected_scalars * high_bits
        ) / 8,
        "relative_weight_mse": squared_error / original_squared,
        "tensor_budget": tensors,
    }


def apply_producer_consumer_quantization(
    model: torch.nn.Module,
    selection: dict[str, dict[int, list[int]]],
    *,
    low_bits: int,
    group_size: int,
    high_bits: int = 16,
) -> dict[str, Any]:
    """Fake-quantize each CLIP linear once and restore producer rows/consumer columns."""
    modules: dict[tuple[int, str], dict[str, set[int]]] = {
        (layer, leaf): {"rows": set(), "cols": set()}
        for layer in range(len(model.model.vision_tower.encoder.layers))
        for leaf in (
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
            "self_attn.out_proj", "mlp.fc1", "mlp.fc2",
        )
    }
    for site, layers in selection.items():
        leaf, axis = SITE_BIND[site]
        for layer, indices in layers.items():
            entry = modules.setdefault((layer, leaf), {"rows": set(), "cols": set()})
            entry[axis].update(indices)
            if site == "clipvit_attn_v":
                modules.setdefault((layer, "self_attn.out_proj"), {"rows": set(), "cols": set()})["cols"].update(indices)
            if site == "clipvit_mlp_fc1":
                modules.setdefault((layer, "mlp.fc2"), {"rows": set(), "cols": set()})["cols"].update(indices)

    total_scalars = protected_scalars = 0
    squared_error = original_squared = 0.0
    tensors = []
    with torch.no_grad():
        for (layer, leaf), protected in sorted(modules.items()):
            name, weight = _find_weight(model, layer, leaf)
            original = weight.detach().clone()
            quantized = _groupwise_symmetric_fake_quantize(
                original, bits=low_bits, group_size=group_size
            )
            rows = sorted(protected["rows"])
            cols = sorted(protected["cols"])
            if rows:
                quantized[torch.tensor(rows, device=weight.device), :] = original[torch.tensor(rows, device=weight.device), :]
            if cols:
                quantized[:, torch.tensor(cols, device=weight.device)] = original[:, torch.tensor(cols, device=weight.device)]
            weight.copy_(quantized)
            count = len(rows) * weight.shape[1] + len(cols) * weight.shape[0] - len(rows) * len(cols)
            total_scalars += weight.numel()
            protected_scalars += count
            squared_error += float((quantized.float() - original.float()).square().sum())
            original_squared += float(original.float().square().sum())
            tensors.append({"name": name, "layer": layer, "module": leaf, "rows": len(rows), "cols": len(cols), "protected_scalars": count})
    effective_bits = ((total_scalars - protected_scalars) * low_bits + protected_scalars * high_bits) / total_scalars
    return {
        "scheme": "symmetric_weight_only_groupwise_fake_quantization",
        "scope": "CLIP-ViT encoder attention and MLP linear weights",
        "protection_mapping": "producer_consumer",
        "low_bits": low_bits, "high_bits": high_bits, "group_size": group_size,
        "quantized_tensors": len(tensors), "total_scalars": total_scalars,
        "protected_scalars": protected_scalars, "protected_fraction": protected_scalars / total_scalars,
        "effective_bits_per_quantized_weight": effective_bits,
        "relative_weight_mse": squared_error / original_squared,
        "tensor_budget": tensors,
    }
