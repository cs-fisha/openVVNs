#!/usr/bin/env python3
"""Detect MiniCPM-V-4.6 vision channels with real_abs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


SITES = {
    "minicpmvit_attn_q": 1152,
    "minicpmvit_attn_k": 1152,
    "minicpmvit_attn_v": 1152,
    "minicpmvit_attn_out": 1152,
    "minicpmvit_mlp_fc1": 4304,
    "minicpmvit_mlp_fc2": 1152,
}


def save_json(path: str, data: Any) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def maybe_shrink(image: Image.Image, max_pixels: int) -> Image.Image:
    if max_pixels <= 0 or image.width * image.height <= max_pixels:
        return image
    scale = math.sqrt(max_pixels / float(image.width * image.height))
    return image.resize((max(28, int(image.width * scale)), max(28, int(image.height * scale))), Image.BICUBIC)


class MiniCPMViTRecorder:
    def __init__(self, model, layers: list[int]):
        self.blocks = model.model.vision_tower.encoder.layers
        self.layers = layers
        self.handles: list[Any] = []
        self.records: dict[str, dict[int, torch.Tensor]] = {}

    def install(self) -> None:
        for layer_idx in self.layers:
            block = self.blocks[layer_idx]
            self.handles.append(block.self_attn.q_proj.register_forward_hook(self._out_hook("minicpmvit_attn_q", layer_idx)))
            self.handles.append(block.self_attn.k_proj.register_forward_hook(self._out_hook("minicpmvit_attn_k", layer_idx)))
            self.handles.append(block.self_attn.v_proj.register_forward_hook(self._out_hook("minicpmvit_attn_v", layer_idx)))
            self.handles.append(block.self_attn.out_proj.register_forward_pre_hook(self._in_hook("minicpmvit_attn_out", layer_idx)))
            self.handles.append(block.mlp.fc2.register_forward_pre_hook(self._in_hook("minicpmvit_mlp_fc1", layer_idx)))
            self.handles.append(block.mlp.fc2.register_forward_hook(self._out_hook("minicpmvit_mlp_fc2", layer_idx)))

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


def reduce_abs(tensor: torch.Tensor) -> list[float]:
    values = tensor.abs()
    while values.ndim > 1:
        values = values.mean(dim=0)
    return values.tolist()


def top_indices(values: list[float], alpha: float) -> list[int]:
    k = max(1, int(round(alpha * len(values))))
    paired = sorted(enumerate(values), key=lambda item: item[1], reverse=True)
    return sorted(int(i) for i, _ in paired[:k])


def forward_one(model, processor, image: Image.Image, question: str, device: torch.device) -> None:
    prompt = (
        f"Question: {question}\n"
        "Reply with only the short answer in 1-3 words. Do not include any explanation."
    )
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    batch = processor(text=[text], images=[image], return_tensors="pt")
    batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}
    model(**batch, use_cache=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/path/to/models/MiniCPM-V-4.6")
    parser.add_argument("--probe_config", required=True)
    parser.add_argument("--num_probes", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.004)
    parser.add_argument("--layers", default="all")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--score_dump_json", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max_image_pixels", type=int, default=0)
    parser.add_argument("--score_mode", choices=["real_abs"], default="real_abs")
    args = parser.parse_args()

    cfg = json.load(open(args.probe_config, "r", encoding="utf-8"))
    probes = cfg["probes"][:args.num_probes]
    if not probes:
        raise SystemExit("no probes found")

    print(f"[detect-minicpm] loading {args.model_path}", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).to(torch.device(args.device))
    model.eval()

    n_layers = len(model.model.vision_tower.encoder.layers)
    layers = list(range(n_layers)) if args.layers == "all" else sorted({int(x) for x in args.layers.split(",") if x.strip()})
    for layer in layers:
        if not 0 <= layer < n_layers:
            raise SystemExit(f"invalid layer {layer}")

    recorder = MiniCPMViTRecorder(model, layers)
    recorder.install()
    per_probe_top: dict[str, dict[int, list[list[int]]]] = {}
    per_probe_summary: list[dict[str, Any]] = []
    score_dump_probes: list[dict[str, Any]] = []

    with torch.no_grad():
        for probe_idx, probe in enumerate(probes):
            question = probe.get("source_question") or probe["prompt"]
            image = maybe_shrink(Image.open(probe["image_path"]).convert("RGB"), args.max_image_pixels)
            recorder.reset()
            forward_one(model, processor, image, question, torch.device(args.device))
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
                    probe_summary.setdefault(site, {})[str(layer_idx)] = {"k": len(top), "max_real_abs": max(scores) if scores else 0.0}
            per_probe_summary.append(probe_summary)
            score_dump_probes.append(score_dump_probe)
            print(f"[detect-minicpm] probe {probe_idx + 1}/{len(probes)} done", flush=True)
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
        "config": "minicpm-v-4.6 real_abs intersection",
        "score_mode": "real_abs",
        "layers": layers,
        "alpha": args.alpha,
        "num_probes": len(probes),
        "site_dims": SITES,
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
                "config": "minicpm-v-4.6 real_abs score dump",
                "score_mode": "real_abs",
                "layers": layers,
                "probe_config": args.probe_config,
                "max_image_pixels": args.max_image_pixels,
                "probes": score_dump_probes,
            },
        )
    print(f"[detect-minicpm] wrote {args.output_json} total_selected={summary['total_selected']}")


if __name__ == "__main__":
    main()
