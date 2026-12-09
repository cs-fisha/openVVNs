#!/usr/bin/env python3
"""Detect LLaVA-1.5 CLIP-ViT channels with the main-table real_abs score."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration


def save_json(path: str, data: Any) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


class CLIPViTRecorder:
    def __init__(self, model: LlavaForConditionalGeneration, layers: list[int]):
        self.blocks = model.model.vision_tower.encoder.layers
        self.layers = layers
        self.handles: list[Any] = []
        self.records: dict[str, dict[int, torch.Tensor]] = {}

    def install(self) -> None:
        for layer_idx in self.layers:
            block = self.blocks[layer_idx]
            self.handles.append(block.self_attn.q_proj.register_forward_hook(self._out_hook("clipvit_attn_q", layer_idx)))
            self.handles.append(block.self_attn.k_proj.register_forward_hook(self._out_hook("clipvit_attn_k", layer_idx)))
            self.handles.append(block.self_attn.v_proj.register_forward_hook(self._out_hook("clipvit_attn_v", layer_idx)))
            self.handles.append(block.self_attn.out_proj.register_forward_pre_hook(self._in_hook("clipvit_attn_out", layer_idx)))
            self.handles.append(block.mlp.fc2.register_forward_pre_hook(self._in_hook("clipvit_mlp_fc1", layer_idx)))
            self.handles.append(block.mlp.fc2.register_forward_hook(self._out_hook("clipvit_mlp_fc2", layer_idx)))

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


def reduce_abs(real: torch.Tensor) -> list[float]:
    values = real.abs()
    while values.ndim > 1:
        values = values.mean(dim=0)
    return values.tolist()


def top_indices(values: list[float], alpha: float) -> list[int]:
    if not values:
        return []
    k = max(1, int(round(alpha * len(values))))
    paired = sorted(enumerate(values), key=lambda item: item[1], reverse=True)
    return sorted(int(i) for i, _ in paired[:k])


def llava_prompt(question: str) -> str:
    return f"USER: <image>\nQuestion: {question}\nASSISTANT:"


def forward_once(model, processor, image: Image.Image, question: str, device: str) -> None:
    inputs = processor(text=llava_prompt(question), images=image, return_tensors="pt")
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=model.dtype)
    _ = model(**inputs, use_cache=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/path/to/models/llava-1.5-7b-hf")
    parser.add_argument("--probe_config", required=True)
    parser.add_argument("--num_probes", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.004)
    parser.add_argument("--layers", default="all")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--score_dump_json", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--score_mode", choices=["real_abs"], default="real_abs")
    args = parser.parse_args()

    with open(args.probe_config, "r", encoding="utf-8") as handle:
        cfg = json.load(handle)
    probes = cfg["probes"][:args.num_probes]
    if not probes:
        raise SystemExit("no probes found")

    print(f"[detect-llava15] loading {args.model_path}", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path)
    model = LlavaForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    ).to(torch.device(args.device))
    model.eval()

    n_layers = len(model.model.vision_tower.encoder.layers)
    if args.layers == "all":
        layers = list(range(n_layers))
    else:
        layers = sorted({int(x) for x in args.layers.split(",") if x.strip()})
        for layer in layers:
            if not 0 <= layer < n_layers:
                raise SystemExit(f"invalid layer {layer}")

    recorder = CLIPViTRecorder(model, layers)
    recorder.install()
    per_probe_top: dict[str, dict[int, list[list[int]]]] = {}
    per_probe_summary: list[dict[str, Any]] = []
    score_dump_probes: list[dict[str, Any]] = []

    with torch.no_grad():
        for probe_idx, probe in enumerate(probes):
            question = probe.get("source_question") or probe["prompt"]
            image = Image.open(probe["image_path"]).convert("RGB")
            recorder.reset()
            forward_once(model, processor, image, question, args.device)
            probe_summary: dict[str, Any] = {"name": probe["name"], "image_path": probe["image_path"]}
            score_dump_probe: dict[str, Any] = {
                "name": probe["name"],
                "image_path": probe["image_path"],
                "source_question": question,
                "scores": {},
            }
            for site, layer_records in recorder.records.items():
                for layer_idx, tensor in layer_records.items():
                    scores = reduce_abs(tensor)
                    top = top_indices(scores, args.alpha)
                    per_probe_top.setdefault(site, {}).setdefault(layer_idx, []).append(top)
                    score_dump_probe["scores"].setdefault(site, {})[str(layer_idx)] = scores
                    probe_summary.setdefault(site, {})[str(layer_idx)] = {
                        "k": len(top),
                        "max_real_abs": max(scores) if scores else 0.0,
                    }
            per_probe_summary.append(probe_summary)
            score_dump_probes.append(score_dump_probe)
            print(f"[detect-llava15] probe {probe_idx + 1}/{len(probes)} done", flush=True)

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
        "config": "llava-1.5 clipvit real_abs intersection",
        "score_mode": "real_abs",
        "layers": layers,
        "alpha": args.alpha,
        "num_probes": len(probes),
        "selected": selected,
        "selected_counts": selected_counts,
        "total_selected": int(sum(sum(layer_counts.values()) for layer_counts in selected_counts.values())),
        "per_probe_summary": per_probe_summary,
    }
    save_json(args.output_json, summary)
    if args.score_dump_json:
        save_json(
            args.score_dump_json,
            {
                "model_path": args.model_path,
                "config": "llava-1.5 clipvit real_abs score dump",
                "score_mode": "real_abs",
                "layers": layers,
                "probe_config": args.probe_config,
                "probes": score_dump_probes,
            },
        )
    print(f"[detect-llava15] wrote {args.output_json} total_selected={summary['total_selected']}")


if __name__ == "__main__":
    main()
