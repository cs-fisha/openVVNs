#!/usr/bin/env python3
"""Fake-quantize Qwen3.5 vision weights with optional protected channels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


SITE_ALIASES = {
    "qwen3vit_attn_q": "qwen35_attn_q",
    "qwen3vit_attn_k": "qwen35_attn_k",
    "qwen3vit_attn_v": "qwen35_attn_v",
    "qwen3vit_attn_out": "qwen35_attn_out",
    "qwen3vit_mlp_fc1": "qwen35_mlp_fc1",
    "qwen3vit_mlp_fc2": "qwen35_mlp_fc2",
}


def load_selection(path: str) -> dict[str, dict[int, list[int]]]:
    if not path:
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["selected"]
    selection = {}
    for site, layers in raw.items():
        canonical_site = SITE_ALIASES.get(site, site)
        if canonical_site in selection:
            raise ValueError(f"duplicate site after alias normalization: {canonical_site}")
        selection[canonical_site] = {
            int(layer): sorted(set(indices)) for layer, indices in layers.items()
        }
    return selection


def selection_counts(selection: dict[str, dict[int, list[int]]]) -> dict[str, dict[int, int]]:
    return {
        site: {layer: len(indices) for layer, indices in layers.items()}
        for site, layers in selection.items()
    }


def assert_matched_counts(
    selection: dict[str, dict[int, list[int]]],
    template: dict[str, dict[int, list[int]]],
) -> None:
    if selection_counts(selection) != selection_counts(template):
        raise ValueError("selection is not site/layer/count matched to the VVN template")


def groupwise_symmetric_fake_quantize(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int,
) -> torch.Tensor:
    if not 2 <= bits <= 8:
        raise ValueError("low precision must be between 2 and 8 bits")
    rows, width = weight.shape
    pad = (-width) % group_size
    values = weight.float()
    if pad:
        values = torch.nn.functional.pad(values, (0, pad))
    grouped = values.reshape(rows, -1, group_size)
    qmax = 2 ** (bits - 1) - 1
    scales = grouped.abs().amax(dim=2, keepdim=True).clamp_min(1e-12) / qmax
    dequantized = (grouped / scales).round().clamp(-qmax, qmax) * scales
    return dequantized.reshape(rows, -1)[:, :width].to(weight.dtype)


def groupwise_affine_fake_quantize(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int,
) -> torch.Tensor:
    """Diagnostic full-codebook affine quantizer (4 levels at W2, 8 at W3)."""
    if not 2 <= bits <= 8:
        raise ValueError("low precision must be between 2 and 8 bits")
    rows, width = weight.shape
    pad = (-width) % group_size
    values = weight.float()
    if pad:
        values = torch.nn.functional.pad(values, (0, pad))
    grouped = values.reshape(rows, -1, group_size)
    qmin, qmax = 0, 2**bits - 1
    minimum = grouped.amin(dim=2, keepdim=True)
    maximum = grouped.amax(dim=2, keepdim=True)
    scales = ((maximum - minimum) / (qmax - qmin)).clamp_min(1e-12)
    zero_points = (qmin - minimum / scales).round().clamp(qmin, qmax)
    quantized = (grouped / scales + zero_points).round().clamp(qmin, qmax)
    dequantized = (quantized - zero_points) * scales
    return dequantized.reshape(rows, -1)[:, :width].to(weight.dtype)


def protected_rows_for_block(
    selection: dict[str, dict[int, list[int]]],
    *,
    layer: int,
    hidden_size: int,
) -> dict[str, list[int]]:
    qkv_rows = []
    for offset, part in enumerate(("q", "k", "v")):
        qkv_rows.extend(
            index + offset * hidden_size
            for index in selection.get(f"qwen35_attn_{part}", {}).get(layer, [])
        )
    return {
        "attn.qkv": sorted(qkv_rows),
        "attn.proj": selection.get("qwen35_attn_out", {}).get(layer, []),
        "mlp.linear_fc1": selection.get("qwen35_mlp_fc1", {}).get(layer, []),
        "mlp.linear_fc2": selection.get("qwen35_mlp_fc2", {}).get(layer, []),
    }


def protected_channels_for_block(
    selection: dict[str, dict[int, list[int]]],
    *,
    layer: int,
    hidden_size: int,
    protection_mapping: str,
) -> dict[str, dict[str, list[int]]]:
    """Map detected activations to their producer rows and optional consumer columns."""
    if protection_mapping not in {"producer_only", "producer_consumer"}:
        raise ValueError(f"unsupported protection mapping: {protection_mapping}")

    rows = protected_rows_for_block(selection, layer=layer, hidden_size=hidden_size)
    columns: dict[str, list[int]] = {name: [] for name in rows}
    if protection_mapping == "producer_consumer":
        # V channels feed the output projection; FC1 channels feed FC2.
        columns["attn.proj"] = sorted(
            set(selection.get("qwen35_attn_v", {}).get(layer, []))
        )
        columns["mlp.linear_fc2"] = sorted(
            set(selection.get("qwen35_mlp_fc1", {}).get(layer, []))
        )
    return {
        name: {"rows": sorted(set(module_rows)), "cols": columns[name]}
        for name, module_rows in rows.items()
    }


def _protected_scalar_count(
    shape: tuple[int, int], rows: list[int], cols: list[int]
) -> int:
    output_width, input_width = shape
    return (
        len(rows) * input_width
        + len(cols) * output_width
        - len(rows) * len(cols)
    )


def protection_budget(
    model: torch.nn.Module,
    selection: dict[str, dict[int, list[int]]],
    *,
    protection_mapping: str,
    low_bits: int,
    high_bits: int = 16,
) -> dict[str, Any]:
    """Calculate the actual BF16 scalar budget without modifying model weights."""
    total_scalars = 0
    protected_scalars = 0
    tensor_budget = []
    for layer, block in enumerate(model.model.visual.blocks):
        hidden_size = block.attn.proj.weight.shape[0]
        protected = protected_channels_for_block(
            selection,
            layer=layer,
            hidden_size=hidden_size,
            protection_mapping=protection_mapping,
        )
        modules = {
            "attn.qkv": block.attn.qkv,
            "attn.proj": block.attn.proj,
            "mlp.linear_fc1": block.mlp.linear_fc1,
            "mlp.linear_fc2": block.mlp.linear_fc2,
        }
        for name, module in modules.items():
            shape = tuple(module.weight.shape)
            rows = protected[name]["rows"]
            cols = protected[name]["cols"]
            if any(index < 0 or index >= shape[0] for index in rows):
                raise IndexError(f"protected row out of bounds: layer={layer} module={name}")
            if any(index < 0 or index >= shape[1] for index in cols):
                raise IndexError(f"protected column out of bounds: layer={layer} module={name}")
            tensor_protected = _protected_scalar_count(shape, rows, cols)
            total_scalars += module.weight.numel()
            protected_scalars += tensor_protected
            tensor_budget.append({
                "layer": layer,
                "module": name,
                "shape": list(shape),
                "protected_rows": len(rows),
                "protected_cols": len(cols),
                "protected_scalars": tensor_protected,
            })

    low_scalars = total_scalars - protected_scalars
    effective_bits = (
        low_scalars * low_bits + protected_scalars * high_bits
    ) / total_scalars
    return {
        "protection_mapping": protection_mapping,
        "low_bits": low_bits,
        "high_bits": high_bits,
        "total_scalars": total_scalars,
        "protected_scalars": protected_scalars,
        "protected_fraction": protected_scalars / total_scalars,
        "effective_bits_per_quantized_weight": effective_bits,
        "packed_weight_bytes_without_index_overhead": (
            low_scalars * low_bits + protected_scalars * high_bits
        ) / 8,
        "tensor_budget": tensor_budget,
    }


def assert_matched_protection_budget(
    model: torch.nn.Module,
    selection: dict[str, dict[int, list[int]]],
    template: dict[str, dict[int, list[int]]],
    *,
    protection_mapping: str,
    low_bits: int,
    high_bits: int = 16,
) -> None:
    """Require random and VVN to retain exactly the same number of BF16 scalars."""
    candidate = protection_budget(
        model,
        selection,
        protection_mapping=protection_mapping,
        low_bits=low_bits,
        high_bits=high_bits,
    )
    reference = protection_budget(
        model,
        template,
        protection_mapping=protection_mapping,
        low_bits=low_bits,
        high_bits=high_bits,
    )
    budget_fields = (
        "total_scalars",
        "protected_scalars",
        "effective_bits_per_quantized_weight",
        "tensor_budget",
    )
    mismatches = [field for field in budget_fields if candidate[field] != reference[field]]
    if mismatches:
        raise ValueError(
            "selection does not match the VVN BF16 scalar budget for fields: "
            + ", ".join(mismatches)
        )


def apply_vision_quantization(
    model: torch.nn.Module,
    selection: dict[str, dict[int, list[int]]],
    *,
    low_bits: int,
    group_size: int,
    high_bits: int = 16,
    protection_mapping: str = "producer_only",
    quant_scheme: str = "symmetric",
) -> dict[str, Any]:
    quantizers = {
        "symmetric": groupwise_symmetric_fake_quantize,
        "affine": groupwise_affine_fake_quantize,
    }
    if quant_scheme not in quantizers:
        raise ValueError(f"unsupported quantization scheme: {quant_scheme}")
    budget = protection_budget(
        model,
        selection,
        protection_mapping=protection_mapping,
        low_bits=low_bits,
        high_bits=high_bits,
    )
    squared_error = 0.0
    original_squared = 0.0

    with torch.no_grad():
        for layer, block in enumerate(model.model.visual.blocks):
            hidden_size = block.attn.proj.weight.shape[0]
            protected = protected_channels_for_block(
                selection,
                layer=layer,
                hidden_size=hidden_size,
                protection_mapping=protection_mapping,
            )
            modules = {
                "attn.qkv": block.attn.qkv,
                "attn.proj": block.attn.proj,
                "mlp.linear_fc1": block.mlp.linear_fc1,
                "mlp.linear_fc2": block.mlp.linear_fc2,
            }
            for name, module in modules.items():
                original = module.weight.detach().clone()
                quantized = quantizers[quant_scheme](
                    original, bits=low_bits, group_size=group_size
                )
                rows = protected[name]["rows"]
                cols = protected[name]["cols"]
                if rows:
                    row_index = torch.tensor(rows, dtype=torch.long, device=quantized.device)
                    quantized[row_index, :] = original[row_index, :]
                if cols:
                    col_index = torch.tensor(cols, dtype=torch.long, device=quantized.device)
                    quantized[:, col_index] = original[:, col_index]
                module.weight.copy_(quantized)

                error = quantized.float() - original.float()
                squared_error += float(error.square().sum())
                original_squared += float(original.float().square().sum())
    return {
        "scheme": f"{quant_scheme}_weight_only_groupwise_fake_quantization",
        "scope": "Qwen3.5 native vision attention and MLP linear weights",
        "group_size": group_size,
        "quantized_tensors": len(budget["tensor_budget"]),
        "relative_weight_mse": squared_error / original_squared,
        **budget,
    }
