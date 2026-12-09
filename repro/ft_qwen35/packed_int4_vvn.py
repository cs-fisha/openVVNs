#!/usr/bin/env python3
"""Packed INT4 Qwen3.5 linear layers with sparse BF16 VVN correction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torchao.quantization.linear_quant_modules import linear_forward_int4
from torchao.quantization.utils import (
    groupwise_affine_dequantize_tensor,
    groupwise_affine_quantize_tensor,
)

try:
    from .quantize_qwen35_vision import load_selection, protected_channels_for_block
except ImportError:  # Direct script execution from repro/ft_qwen35.
    from quantize_qwen35_vision import load_selection, protected_channels_for_block


MODULE_PATHS = ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2")


def get_child(root: torch.nn.Module, path: str) -> torch.nn.Module:
    child = root
    for part in path.split("."):
        child = getattr(child, part)
    return child


def set_child(root: torch.nn.Module, path: str, value: torch.nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], value)


class PackedInt4VVNLinear(torch.nn.Module):
    """Run packed INT4 GEMM with sparse BF16 row/column corrections."""

    def __init__(
        self,
        *,
        in_features: int,
        packed_in_features: int,
        out_features: int,
        group_size: int,
        inner_k_tiles: int,
        packed_weight: torch.Tensor,
        scales_and_zeros: torch.Tensor,
        bias: torch.Tensor,
        protected_indices: torch.Tensor,
        residual_weight: torch.Tensor,
        protected_columns: torch.Tensor,
        column_residual_weight: torch.Tensor,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.packed_in_features = packed_in_features
        self.out_features = out_features
        self.group_size = group_size
        self.inner_k_tiles = inner_k_tiles
        self.register_buffer("packed_weight", packed_weight)
        self.register_buffer("scales_and_zeros", scales_and_zeros)
        self.register_buffer("bias", bias)
        self.register_buffer("protected_indices", protected_indices)
        self.register_buffer("residual_weight", residual_weight)
        self.register_buffer("protected_columns", protected_columns)
        self.register_buffer("column_residual_weight", column_residual_weight)

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: torch.nn.Linear,
        protected_indices: list[int],
        protected_columns: list[int],
        *,
        group_size: int = 128,
        inner_k_tiles: int = 8,
    ) -> "PackedInt4VVNLinear":
        if linear.out_features % 8:
            raise ValueError(f"unsupported INT4 output dimension: {linear.out_features}")

        weight = linear.weight.detach().to(torch.bfloat16)
        alignment = max(group_size, inner_k_tiles * 16)
        padded_width = ((linear.in_features + alignment - 1) // alignment) * alignment
        if padded_width != linear.in_features:
            weight = F.pad(weight, (0, padded_width - linear.in_features))
        quantized, scales_and_zeros = groupwise_affine_quantize_tensor(
            weight, 4, group_size, torch.bfloat16
        )
        packed = torch.ops.aten._convert_weight_to_int4pack(quantized, inner_k_tiles)
        dequantized = groupwise_affine_dequantize_tensor(
            quantized, scales_and_zeros, 4, group_size
        )
        index = torch.tensor(sorted(set(protected_indices)), dtype=torch.long, device=weight.device)
        columns = torch.tensor(sorted(set(protected_columns)), dtype=torch.long, device=weight.device)
        weight_error = weight - dequantized
        residual = weight_error[index] if len(index) else weight.new_empty((0, weight.shape[1]))
        column_residual = (
            weight_error[:, columns].clone()
            if len(columns) else weight.new_empty((weight.shape[0], 0))
        )
        # Row correction already restores intersections of protected rows and columns.
        if len(index) and len(columns):
            column_residual[index] = 0
        bias = (
            linear.bias.detach().to(torch.bfloat16)
            if linear.bias is not None else weight.new_empty((0,))
        )
        return cls(
            in_features=linear.in_features,
            packed_in_features=padded_width,
            out_features=linear.out_features,
            group_size=group_size,
            inner_k_tiles=inner_k_tiles,
            packed_weight=packed,
            scales_and_zeros=scales_and_zeros,
            bias=bias,
            protected_indices=index,
            residual_weight=residual,
            protected_columns=columns,
            column_residual_weight=column_residual,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        packed_inputs = inputs
        if self.packed_in_features != self.in_features:
            packed_inputs = F.pad(inputs, (0, self.packed_in_features - self.in_features))
        output = linear_forward_int4(
            packed_inputs,
            self.packed_weight,
            self.scales_and_zeros,
            self.out_features,
            self.group_size,
            precision=torch.bfloat16,
            scales_precision=torch.bfloat16,
        )
        if self.bias.numel():
            output = output + self.bias
        if self.protected_indices.numel():
            correction = F.linear(packed_inputs.to(torch.bfloat16), self.residual_weight)
            output.index_add_(-1, self.protected_indices, correction.to(output.dtype))
        if self.protected_columns.numel():
            correction = F.linear(
                inputs[..., self.protected_columns].to(torch.bfloat16),
                self.column_residual_weight,
            )
            output = output + correction.to(output.dtype)
        return output

    def storage_bytes(self) -> dict[str, int]:
        fields = {
            name: tensor.numel() * tensor.element_size()
            for name, tensor in self.named_buffers()
        }
        fields["total"] = sum(fields.values())
        return fields


@torch.no_grad()
def convert_qwen35_vision_to_packed_int4(
    model: torch.nn.Module,
    *,
    selection_path: str = "",
    group_size: int = 128,
    inner_k_tiles: int = 8,
    protection_mapping: str = "producer_consumer",
) -> dict[str, Any]:
    selection = load_selection(selection_path)
    layers = []
    bf16_weight_bytes = 0
    packed_runtime_bytes = 0
    for layer, block in enumerate(model.model.visual.blocks):
        hidden_size = block.attn.proj.out_features
        protected = protected_channels_for_block(
            selection,
            layer=layer,
            hidden_size=hidden_size,
            protection_mapping=protection_mapping,
        )
        for module_path in MODULE_PATHS:
            linear = get_child(block, module_path)
            if not isinstance(linear, torch.nn.Linear):
                raise TypeError(f"expected Linear at layer {layer} {module_path}, got {type(linear)}")
            bf16_weight_bytes += linear.weight.numel() * 2
            packed = PackedInt4VVNLinear.from_linear(
                linear,
                protected[module_path]["rows"],
                protected[module_path]["cols"],
                group_size=group_size,
                inner_k_tiles=inner_k_tiles,
            )
            module_bytes = packed.storage_bytes()
            packed_runtime_bytes += module_bytes["total"]
            set_child(block, module_path, packed)
            layers.append({
                "scope": "vision",
                "full_path": f"model.visual.blocks.{layer}.{module_path}",
                "layer": layer,
                "module": module_path,
                "in_features": packed.in_features,
                "packed_in_features": packed.packed_in_features,
                "out_features": packed.out_features,
                "protected_rows": int(packed.protected_indices.numel()),
                "protected_columns": int(packed.protected_columns.numel()),
                "storage_bytes": module_bytes,
            })
    return {
        "format": "qwen35_packed_int4_vvn_v2",
        "selection": selection_path or None,
        "protection_mapping": protection_mapping,
        "group_size": group_size,
        "inner_k_tiles": inner_k_tiles,
        "quantized_modules": len(layers),
        "bf16_linear_weight_bytes": bf16_weight_bytes,
        "packed_runtime_bytes_including_bias_and_residual": packed_runtime_bytes,
        "runtime_compression_ratio": packed_runtime_bytes / bf16_weight_bytes,
        "layers": layers,
    }


@torch.no_grad()
def convert_qwen35_vision_and_llm_to_packed_int4(
    model: torch.nn.Module,
    *,
    selection_path: str = "",
    group_size: int = 128,
    inner_k_tiles: int = 8,
    protection_mapping: str = "producer_consumer",
) -> dict[str, Any]:
    """Quantize vision blocks and every decoder Linear while keeping tied embeddings BF16."""
    metadata = convert_qwen35_vision_to_packed_int4(
        model,
        selection_path=selection_path,
        group_size=group_size,
        inner_k_tiles=inner_k_tiles,
        protection_mapping=protection_mapping,
    )
    vision_layers = metadata["layers"]
    llm_root = model.model.language_model.layers
    llm_linears = [
        (name, module)
        for name, module in llm_root.named_modules()
        if name and isinstance(module, torch.nn.Linear)
    ]
    llm_layers = []
    llm_bf16_weight_bytes = 0
    llm_packed_runtime_bytes = 0
    for module_path, linear in llm_linears:
        llm_bf16_weight_bytes += linear.weight.numel() * 2
        packed = PackedInt4VVNLinear.from_linear(
            linear,
            [],
            [],
            group_size=group_size,
            inner_k_tiles=inner_k_tiles,
        )
        module_bytes = packed.storage_bytes()
        llm_packed_runtime_bytes += module_bytes["total"]
        set_child(llm_root, module_path, packed)
        llm_layers.append({
            "scope": "llm_decoder",
            "full_path": f"model.language_model.layers.{module_path}",
            "module": module_path,
            "in_features": packed.in_features,
            "packed_in_features": packed.packed_in_features,
            "out_features": packed.out_features,
            "protected_rows": 0,
            "protected_columns": 0,
            "storage_bytes": module_bytes,
        })

    vision_bf16 = metadata["bf16_linear_weight_bytes"]
    vision_packed = metadata["packed_runtime_bytes_including_bias_and_residual"]
    total_bf16 = vision_bf16 + llm_bf16_weight_bytes
    total_packed = vision_packed + llm_packed_runtime_bytes
    metadata.update({
        "format": "qwen35_packed_int4_vision_llm_v1",
        "quantized_scope": "vision_attention_mlp_and_llm_decoder_linears",
        "excluded_from_quantization": [
            "model.language_model.embed_tokens (lookup table)",
            "lm_head (weight-tied to embed_tokens)",
            "vision patch embedding, merger, norms, and convolution state",
        ],
        "layers": vision_layers + llm_layers,
        "vision_quantized_modules": len(vision_layers),
        "llm_quantized_modules": len(llm_layers),
        "quantized_modules": len(vision_layers) + len(llm_layers),
        "vision_bf16_linear_weight_bytes": vision_bf16,
        "vision_packed_runtime_bytes": vision_packed,
        "llm_bf16_linear_weight_bytes": llm_bf16_weight_bytes,
        "llm_packed_runtime_bytes": llm_packed_runtime_bytes,
        "bf16_linear_weight_bytes": total_bf16,
        "packed_runtime_bytes_including_bias_and_residual": total_packed,
        "runtime_compression_ratio": total_packed / total_bf16,
        "artifact_filename": "model_int4.safetensors",
    })
    return metadata


def packed_state_dict(
    model: torch.nn.Module, metadata: dict[str, Any] | None = None
) -> dict[str, torch.Tensor]:
    state = {}
    entries = metadata["layers"] if metadata else None
    if entries is None:
        entries = [
            {
                "full_path": f"model.visual.blocks.{layer}.{module_path}",
                "state_prefix": f"layers.{layer}.{module_path}",
            }
            for layer in range(len(model.model.visual.blocks))
            for module_path in MODULE_PATHS
        ]
    for index, entry in enumerate(entries):
        module = get_child(model, entry["full_path"])
        if not isinstance(module, PackedInt4VVNLinear):
            raise TypeError(f"module is not packed: {entry['full_path']}")
        prefix = entry.get("state_prefix", f"modules.{index}")
        entry["state_prefix"] = prefix
        for name, tensor in module.named_buffers():
            state[f"{prefix}.{name}"] = tensor.detach().cpu().contiguous()
    return state


def save_packed_artifact(model: torch.nn.Module, output_dir: Path, metadata: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = metadata.get("artifact_filename", "vision_int4.safetensors")
    save_file(packed_state_dict(model, metadata), output_dir / filename)
    (output_dir / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_packed_artifact(model: torch.nn.Module, artifact_dir: Path, device: str) -> dict[str, Any]:
    metadata = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
    filename = metadata.get("artifact_filename", "vision_int4.safetensors")
    state = load_file(artifact_dir / filename, device=device)
    for index, entry in enumerate(metadata["layers"]):
        prefix = entry.get("state_prefix")
        if prefix is None:
            prefix = f"layers.{entry['layer']}.{entry['module']}"
        protected_columns = state.get(f"{prefix}.protected_columns")
        column_residual_weight = state.get(f"{prefix}.column_residual_weight")
        if protected_columns is None:
            protected_columns = torch.empty(0, dtype=torch.long, device=device)
            column_residual_weight = torch.empty(
                entry["out_features"], 0, dtype=torch.bfloat16, device=device
            )
        module = PackedInt4VVNLinear(
            in_features=entry["in_features"],
            packed_in_features=entry.get("packed_in_features", entry["in_features"]),
            out_features=entry["out_features"],
            group_size=metadata["group_size"],
            inner_k_tiles=metadata["inner_k_tiles"],
            packed_weight=state[f"{prefix}.packed_weight"],
            scales_and_zeros=state[f"{prefix}.scales_and_zeros"],
            bias=state[f"{prefix}.bias"],
            protected_indices=state[f"{prefix}.protected_indices"],
            residual_weight=state[f"{prefix}.residual_weight"],
            protected_columns=protected_columns,
            column_residual_weight=column_residual_weight,
        )
        if "full_path" in entry:
            set_child(model, entry["full_path"], module)
        else:
            set_child(model.model.visual.blocks[entry["layer"]], entry["module"], module)
    return metadata
