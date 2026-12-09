"""Gradient-mask helper for ViT-keystone-only SFT.

Mirrors `eval_qwen3vl_ablation.apply_qwen3vit_ablation` (weight ablation
convention) — but instead of zeroing weights, it zeros the **non-keystone**
gradient rows/cols after backward, so only the keystone channels can update.

Detect JSON schema is the same one produced by `repro/detect_qwen3vl_vit.py`:

    {
      "selected": {
        "qwen3vit_attn_q":   {"<layer_idx>": [channel_idx, ...]},
        "qwen3vit_attn_k":   {...},
        "qwen3vit_attn_v":   {...},
        "qwen3vit_attn_out": {...},
        "qwen3vit_mlp_fc1":  {...},
        "qwen3vit_mlp_fc2":  {...}
      }
    }

For Qwen3-VL / Qwen3.5 (multimodal) ViT block layout:
    block.attn.qkv          Linear hidden -> 3*hidden     (packed q,k,v in row dim 0)
    block.attn.proj         Linear hidden -> hidden       (attn_out: col dim 1)
    block.mlp.linear_fc1    Linear hidden -> intermediate (mlp_fc1: row dim 0)
    block.mlp.linear_fc2    Linear intermediate -> hidden (mlp_fc2: row dim 0)
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

import torch


VISUAL_BLOCK_RE = re.compile(r"visual\.blocks\.(\d+)\.")


def load_keystone_json(path: str) -> Dict[str, Dict[int, List[int]]]:
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    sel = d["selected"]
    out: Dict[str, Dict[int, List[int]]] = {}
    for site, layers in sel.items():
        out[site] = {int(k): sorted(set(int(x) for x in v)) for k, v in layers.items()}
    return out


def _bool_mask_keep(dim_len: int, keep_idx: List[int], device, dtype=torch.bool) -> torch.Tensor:
    mask = torch.zeros(dim_len, dtype=dtype, device=device)
    if keep_idx:
        idx = torch.as_tensor(keep_idx, dtype=torch.long, device=device)
        idx = idx[(idx >= 0) & (idx < dim_len)]
        mask[idx] = True
    return mask


def _zero_rows_except(t: torch.Tensor, keep_idx: List[int]) -> None:
    keep_mask = _bool_mask_keep(t.shape[0], keep_idx, t.device)
    t.data[~keep_mask] = 0


def _zero_cols_except(t: torch.Tensor, keep_idx: List[int]) -> None:
    keep_mask = _bool_mask_keep(t.shape[1], keep_idx, t.device)
    t.data[:, ~keep_mask] = 0


def _zero_packed_qkv_segment(qkv_grad: torch.Tensor, third: int, segment: int, keep_idx: List[int]) -> None:
    """Zero the rows of the q/k/v segment that are NOT in keep_idx.

    segment: 0=q, 1=k, 2=v. Other segments are untouched.
    qkv weight rows: [0..third) = q, [third..2*third) = k, [2*third..3*third) = v.
    """
    start = segment * third
    end = (segment + 1) * third
    seg = qkv_grad[start:end]
    keep_mask = _bool_mask_keep(seg.shape[0], keep_idx, seg.device)
    seg[~keep_mask] = 0


def _zero_packed_qkv_bias_segment(qkv_bias: torch.Tensor, third: int, segment: int, keep_idx: List[int]) -> None:
    start = segment * third
    end = (segment + 1) * third
    seg = qkv_bias[start:end]
    keep_mask = _bool_mask_keep(seg.shape[0], keep_idx, seg.device)
    seg[~keep_mask] = 0


SITE_PARAM_BIND = {
    "qwen3vit_attn_q":   ("attn.qkv",         "qkv_segment", 0),
    "qwen3vit_attn_k":   ("attn.qkv",         "qkv_segment", 1),
    "qwen3vit_attn_v":   ("attn.qkv",         "qkv_segment", 2),
    "qwen3vit_attn_out": ("attn.proj",        "cols",        None),
    "qwen3vit_mlp_fc1":  ("mlp.linear_fc1",   "rows",        None),
    "qwen3vit_mlp_fc2":  ("mlp.linear_fc2",   "rows",        None),
}


def _per_layer_per_param_keep(
    keystone: Dict[str, Dict[int, List[int]]],
) -> Dict[Tuple[int, str], Dict[str, Any]]:
    """Group keystone indices by (layer_idx, leaf_param_path).

    Returns {(layer, leaf_path): {kind: ..., per_segment: {0/1/2: keep_idx}, keep: keep_idx}}.
    """
    bind: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for site, layers in keystone.items():
        if site not in SITE_PARAM_BIND:
            raise ValueError(f"unknown site {site}")
        leaf, kind, seg = SITE_PARAM_BIND[site]
        for layer_idx, idxs in layers.items():
            key = (layer_idx, leaf)
            entry = bind.setdefault(key, {"kind": kind, "per_segment": {}, "keep": []})
            if kind == "qkv_segment":
                entry["per_segment"][seg] = idxs
                entry["kind"] = "qkv_segment"
            else:
                entry["keep"] = idxs
                entry["kind"] = kind
    return bind


def mask_gradients_vit(
    model: torch.nn.Module,
    keystone: Dict[str, Dict[int, List[int]]],
    *,
    strict: bool = True,
) -> Dict[str, Any]:
    """Zero non-keystone gradient rows/cols on Qwen3-VL ViT block parameters.

    For every parameter whose name matches `...visual.blocks.<layer>.<leaf>.weight`
    (or `.bias`), keep gradient only at the keystone rows/cols/segments for that
    (layer, leaf); everything else gets zeroed.

    Parameters outside ViT blocks (LM, projector, ViT pre/post norms, patch
    embed) are LEFT WITH ZERO GRADIENT — they should already have
    requires_grad=False before training starts (the caller is responsible).

    Returns a small stats dict for sanity logging.
    """
    bind = _per_layer_per_param_keep(keystone)
    matched_params = 0
    seen_layer_leafs: set = set()
    zeroed_block_params = 0
    skipped_no_grad = 0

    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        m = VISUAL_BLOCK_RE.search(name)
        if not m:
            continue
        layer_idx = int(m.group(1))
        # name is like ..visual.blocks.<L>.<leaf>.<weight|bias>
        suffix = name.split(f"visual.blocks.{layer_idx}.", 1)[1]
        if suffix.endswith(".weight"):
            leaf = suffix[: -len(".weight")]
            is_bias = False
        elif suffix.endswith(".bias"):
            leaf = suffix[: -len(".bias")]
            is_bias = True
        else:
            continue

        key = (layer_idx, leaf)
        entry = bind.get(key)
        if entry is None:
            # ViT block param without a keystone binding (e.g. norms) -> zero all grad
            param.grad.zero_()
            zeroed_block_params += 1
            continue

        matched_params += 1
        seen_layer_leafs.add(key)

        if entry["kind"] == "qkv_segment":
            assert param.grad.dim() in (1, 2)
            third = param.grad.shape[0] // 3
            for seg in (0, 1, 2):
                keep = entry["per_segment"].get(seg, [])
                if is_bias:
                    _zero_packed_qkv_bias_segment(param.grad, third, seg, keep)
                else:
                    _zero_packed_qkv_segment(param.grad, third, seg, keep)
        elif entry["kind"] == "rows":
            if is_bias:
                keep_mask = _bool_mask_keep(param.grad.shape[0], entry["keep"], param.grad.device)
                param.grad[~keep_mask] = 0
            else:
                _zero_rows_except(param.grad, entry["keep"])
        elif entry["kind"] == "cols":
            if is_bias:
                # proj.bias is per-output-row, not a column dim — full bias zero (col-keystone)
                param.grad.zero_()
            else:
                _zero_cols_except(param.grad, entry["keep"])
        else:
            raise RuntimeError(f"unknown kind {entry['kind']}")

    if strict:
        expected = set(bind.keys())
        missing = expected - seen_layer_leafs
        if missing:
            raise RuntimeError(
                f"mask_gradients_vit: keystone bindings did not appear in named_parameters: {sorted(missing)[:8]}..."
            )

    return {
        "matched_block_params": matched_params,
        "zeroed_block_params_without_keystone": zeroed_block_params,
        "skipped_no_grad": skipped_no_grad,
        "unique_layer_leaf_pairs": len(seen_layer_leafs),
        "keystone_layer_leaf_pairs": len(bind),
    }


def keystone_total_count(keystone: Dict[str, Dict[int, List[int]]]) -> int:
    return sum(len(idxs) for layers in keystone.values() for idxs in layers.values())
