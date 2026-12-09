"""Gradient masking for LLaVA-1.5 CLIP-ViT channel fine-tuning."""

from __future__ import annotations

import json
import re
from typing import Any

import torch


LAYER_RE = re.compile(r"vision_tower\.encoder\.layers\.(\d+)\.")
SITE_BIND = {
    "clipvit_attn_q": ("self_attn.q_proj", "rows"),
    "clipvit_attn_k": ("self_attn.k_proj", "rows"),
    "clipvit_attn_v": ("self_attn.v_proj", "rows"),
    "clipvit_attn_out": ("self_attn.out_proj", "cols"),
    "clipvit_mlp_fc1": ("mlp.fc1", "rows"),
    "clipvit_mlp_fc2": ("mlp.fc2", "rows"),
}


def load_selection(path: str) -> dict[str, dict[int, list[int]]]:
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)["selected"]
    return {
        site: {int(layer): sorted({int(i) for i in indices}) for layer, indices in layers.items()}
        for site, layers in raw.items()
    }


def selection_count(selection: dict[str, dict[int, list[int]]]) -> int:
    return sum(len(indices) for layers in selection.values() for indices in layers.values())


def _keep_mask(length: int, indices: list[int], device: torch.device) -> torch.Tensor:
    mask = torch.zeros(length, dtype=torch.bool, device=device)
    if indices:
        idx = torch.tensor(indices, dtype=torch.long, device=device)
        idx = idx[(idx >= 0) & (idx < length)]
        mask[idx] = True
    return mask


def mask_clipvit_gradients(
    model: torch.nn.Module,
    selection: dict[str, dict[int, list[int]]],
    *,
    strict: bool = False,
) -> dict[str, Any]:
    bindings: dict[tuple[int, str], tuple[str, list[int]]] = {}
    for site, layers in selection.items():
        if site not in SITE_BIND:
            raise ValueError(f"Unsupported LLaVA selection site: {site}")
        leaf, axis = SITE_BIND[site]
        for layer, indices in layers.items():
            bindings[(layer, leaf)] = (axis, indices)

    seen: set[tuple[int, str]] = set()
    masked = 0
    zeroed_other = 0
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        match = LAYER_RE.search(name)
        if not match:
            continue
        layer = int(match.group(1))
        suffix = name.split(f"vision_tower.encoder.layers.{layer}.", 1)[1]
        leaf = suffix.rsplit(".", 1)[0]
        binding = bindings.get((layer, leaf))
        if binding is None:
            parameter.grad.zero_()
            zeroed_other += 1
            continue

        axis, indices = binding
        seen.add((layer, leaf))
        grad = parameter.grad
        if grad.ndim == 1:
            if axis == "cols":
                grad.zero_()
            else:
                grad[~_keep_mask(grad.shape[0], indices, grad.device)] = 0
        elif axis == "rows":
            grad[~_keep_mask(grad.shape[0], indices, grad.device), :] = 0
        else:
            grad[:, ~_keep_mask(grad.shape[1], indices, grad.device)] = 0
        masked += 1

    missing = set(bindings) - seen
    if strict and missing:
        raise RuntimeError(f"CLIP-ViT gradient bindings not found: {sorted(missing)[:8]}")
    return {
        "masked_parameters": masked,
        "zeroed_unselected_parameters": zeroed_other,
        "seen_bindings": len(seen),
        "expected_bindings": len(bindings),
        "missing_bindings": len(missing),
    }
