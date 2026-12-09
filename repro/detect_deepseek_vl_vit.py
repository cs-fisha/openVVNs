#!/usr/bin/env python3
"""Detect DeepSeek-VL hybrid vision channels with real_abs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoModelForCausalLM

from deepseek_vl_compat import import_deepseek_vl


SITES = {
    "deepseek_high_attn_q": 768,
    "deepseek_high_attn_k": 768,
    "deepseek_high_attn_v": 768,
    "deepseek_high_attn_out": 768,
    "deepseek_high_mlp_hidden": 3072,
    "deepseek_high_mlp_out": 768,
    "deepseek_low_attn_q": 1024,
    "deepseek_low_attn_k": 1024,
    "deepseek_low_attn_v": 1024,
    "deepseek_low_attn_out": 1024,
    "deepseek_low_mlp_hidden": 4096,
    "deepseek_low_mlp_out": 1024,
}


def save_json(path: str, data: Any) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


class DeepSeekVLRecorder:
    def __init__(self, model, high_layers: list[int], low_layers: list[int]):
        vision = model.vision_model
        self.high_blocks = vision.vision_tower_high.vision_tower.blocks
        self.low_blocks = vision.vision_tower_low.vision_tower.blocks
        self.high_layers = high_layers
        self.low_layers = low_layers
        self.handles: list[Any] = []
        self.records: dict[str, dict[int, torch.Tensor]] = {}

    def install(self) -> None:
        for layer_idx in self.high_layers:
            block = self.high_blocks[layer_idx]
            self.handles.append(block.attn.qkv.register_forward_hook(self._qkv_hook("deepseek_high", layer_idx)))
            self.handles.append(block.attn.proj.register_forward_pre_hook(self._in_hook("deepseek_high_attn_out", layer_idx)))
            self.handles.append(block.mlp.lin2.register_forward_pre_hook(self._in_hook("deepseek_high_mlp_hidden", layer_idx)))
            self.handles.append(block.mlp.lin2.register_forward_hook(self._out_hook("deepseek_high_mlp_out", layer_idx)))
        for layer_idx in self.low_layers:
            block = self.low_blocks[layer_idx]
            self.handles.append(block.attn.qkv.register_forward_hook(self._qkv_hook("deepseek_low", layer_idx)))
            self.handles.append(block.attn.proj.register_forward_pre_hook(self._in_hook("deepseek_low_attn_out", layer_idx)))
            self.handles.append(block.mlp.fc2.register_forward_pre_hook(self._in_hook("deepseek_low_mlp_hidden", layer_idx)))
            self.handles.append(block.mlp.fc2.register_forward_hook(self._out_hook("deepseek_low_mlp_out", layer_idx)))

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def reset(self) -> None:
        self.records = {}

    def _store(self, site: str, layer_idx: int, tensor: torch.Tensor) -> None:
        self.records.setdefault(site, {})[layer_idx] = tensor.detach().to(torch.float32).cpu()

    def _out_hook(self, site: str, layer_idx: int):
        def hook(_module, _inputs, output):
            self._store(site, layer_idx, output)
        return hook

    def _in_hook(self, site: str, layer_idx: int):
        def hook(_module, inputs):
            self._store(site, layer_idx, inputs[0])
        return hook

    def _qkv_hook(self, prefix: str, layer_idx: int):
        def hook(module, _inputs, output):
            values = output.detach().to(torch.float32).cpu()
            third = module.out_features // 3
            self._store(f"{prefix}_attn_q", layer_idx, values[..., :third])
            self._store(f"{prefix}_attn_k", layer_idx, values[..., third:2 * third])
            self._store(f"{prefix}_attn_v", layer_idx, values[..., 2 * third:])
        return hook


def reduce_abs(tensor: torch.Tensor) -> list[float]:
    values = tensor.abs()
    while values.ndim > 1:
        values = values.mean(dim=0)
    return values.tolist()


def top_indices(values: list[float], alpha: float) -> list[int]:
    k = max(1, int(round(alpha * len(values))))
    paired = sorted(enumerate(values), key=lambda item: item[1], reverse=True)
    return sorted(int(i) for i, _ in paired[:k])


def layer_list(spec: str, n_layers: int) -> list[int]:
    if spec == "all":
        return list(range(n_layers))
    layers = sorted({int(x) for x in spec.split(",") if x.strip()})
    for layer in layers:
        if not 0 <= layer < n_layers:
            raise SystemExit(f"invalid layer {layer} for n_layers={n_layers}")
    return layers


def build_conversation(question: str, image_path: str) -> list[dict[str, Any]]:
    prompt = (
        f"<image_placeholder>Question: {question}\n"
        "Reply with only the short answer in 1-3 words. Do not include any explanation."
    )
    return [{"role": "User", "content": prompt, "images": [image_path]}, {"role": "Assistant", "content": ""}]


def forward_one(model, processor, image: Image.Image, question: str, image_path: str) -> None:
    prepare = processor(conversations=build_conversation(question, image_path), images=[image], force_batchify=True).to(model.device)
    model.prepare_inputs_embeds(**prepare)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/path/to/models/deepseek-vl-7b-chat")
    parser.add_argument("--probe_config", required=True)
    parser.add_argument("--num_probes", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.004)
    parser.add_argument("--layers", default="all")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--score_mode", choices=["real_abs"], default="real_abs")
    args = parser.parse_args()

    cfg = json.load(open(args.probe_config, "r", encoding="utf-8"))
    probes = cfg["probes"][:args.num_probes]
    if not probes:
        raise SystemExit("no probes found")

    print(f"[detect-deepseek-vl] loading {args.model_path}", flush=True)
    processor_cls, _model_cls = import_deepseek_vl()
    processor = processor_cls.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(torch.device(args.device))
    model.eval()

    high_layers = layer_list(args.layers, len(model.vision_model.vision_tower_high.vision_tower.blocks))
    low_layers = layer_list(args.layers, len(model.vision_model.vision_tower_low.vision_tower.blocks))
    recorder = DeepSeekVLRecorder(model, high_layers, low_layers)
    recorder.install()
    per_probe_top: dict[str, dict[int, list[list[int]]]] = {}
    per_probe_summary: list[dict[str, Any]] = []

    with torch.no_grad():
        for probe_idx, probe in enumerate(probes):
            question = probe.get("source_question") or probe["prompt"]
            image = Image.open(probe["image_path"]).convert("RGB")
            recorder.reset()
            forward_one(model, processor, image, question, probe["image_path"])
            probe_summary: dict[str, Any] = {"name": probe["name"], "image_path": probe["image_path"]}
            for site, layer_records in recorder.records.items():
                for layer_idx, tensor in layer_records.items():
                    scores = reduce_abs(tensor)
                    top = top_indices(scores, args.alpha)
                    per_probe_top.setdefault(site, {}).setdefault(layer_idx, []).append(top)
                    probe_summary.setdefault(site, {})[str(layer_idx)] = {"k": len(top), "max_real_abs": max(scores) if scores else 0.0}
            per_probe_summary.append(probe_summary)
            print(f"[detect-deepseek-vl] probe {probe_idx + 1}/{len(probes)} done", flush=True)
    recorder.remove()

    selected, selected_counts = {}, {}
    for site, layer_topsets in per_probe_top.items():
        selected[site], selected_counts[site] = {}, {}
        for layer_idx, topsets in layer_topsets.items():
            inter = set(topsets[0])
            for top in topsets[1:]:
                inter &= set(top)
            indices = sorted(int(i) for i in inter)
            selected[site][str(layer_idx)] = indices
            selected_counts[site][str(layer_idx)] = len(indices)

    summary = {
        "model_path": args.model_path,
        "config": "deepseek-vl hybrid vision real_abs intersection",
        "score_mode": "real_abs",
        "layers": {"high": high_layers, "low": low_layers},
        "alpha": args.alpha,
        "num_probes": len(probes),
        "site_dims": SITES,
        "selected": selected,
        "selected_counts": selected_counts,
        "total_selected": int(sum(sum(layer_counts.values()) for layer_counts in selected_counts.values())),
        "per_probe_summary": per_probe_summary,
    }
    save_json(args.output_json, summary)
    print(f"[detect-deepseek-vl] wrote {args.output_json} total_selected={summary['total_selected']}")


if __name__ == "__main__":
    main()
