#!/usr/bin/env python3
"""Detect Qwen2.5-VL ViT channels with real_abs or legacy diff scores."""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


ACT_TYPES = (
    "vit_attn_q",
    "vit_attn_k",
    "vit_attn_v",
    "vit_attn_out",
    "vit_mlp_gate",
    "vit_mlp_up",
    "vit_mlp_hidden",
    "vit_mlp_out",
)


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(data: Any, path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def _blank_like(image: Image.Image) -> Image.Image:
    return Image.new("RGB", image.size, color=(0, 0, 0))


def _move_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}


def _parse_layers(spec: str, depth: int) -> List[int]:
    if spec == "all":
        return list(range(depth))
    layers = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            layers.extend(range(int(start_s), int(end_s) + 1))
        else:
            layers.append(int(part))
    layers = sorted(set(layers))
    bad = [x for x in layers if x < 0 or x >= depth]
    if bad:
        raise ValueError(f"layer indices out of range: {bad}")
    return layers


class ViTRecorder:
    def __init__(self, model, layers: List[int]):
        self.model = model
        self.layers = layers
        self.handles = []
        self.current: Dict[str, Dict[str, List[float]]] = {act: {} for act in ACT_TYPES}

    def install(self) -> None:
        blocks = self.model.model.visual.blocks
        for layer_idx in self.layers:
            block = blocks[layer_idx]
            self.handles.append(
                block.attn.qkv.register_forward_hook(self._qkv_hook(layer_idx))
            )
            self.handles.append(
                block.attn.proj.register_forward_hook(self._out_hook("vit_attn_out", layer_idx))
            )
            self.handles.append(
                block.mlp.gate_proj.register_forward_hook(self._out_hook("vit_mlp_gate", layer_idx))
            )
            self.handles.append(
                block.mlp.up_proj.register_forward_hook(self._out_hook("vit_mlp_up", layer_idx))
            )
            self.handles.append(
                block.mlp.down_proj.register_forward_pre_hook(self._in_hook("vit_mlp_hidden", layer_idx))
            )
            self.handles.append(
                block.mlp.down_proj.register_forward_hook(self._out_hook("vit_mlp_out", layer_idx))
            )

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def reset(self) -> None:
        self.current = {act: {} for act in ACT_TYPES}

    def _detach(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.detach().float().cpu()

    def _reduce(self, tensor: torch.Tensor) -> List[float]:
        if tensor.ndim == 1:
            selected = tensor
        else:
            selected = tensor.detach().abs().mean(dim=tuple(range(tensor.ndim - 1)))
        return selected.float().cpu().tolist()

    def _out_hook(self, key: str, layer_idx: int):
        def hook(_module, _inputs, output):
            values = output[0] if isinstance(output, tuple) else output
            self.current[key][str(layer_idx)] = self._detach(values)

        return hook

    def _in_hook(self, key: str, layer_idx: int):
        def hook(_module, inputs):
            self.current[key][str(layer_idx)] = self._detach(inputs[0])

        return hook

    def _qkv_hook(self, layer_idx: int):
        def hook(module, _inputs, output):
            values = output[0] if isinstance(output, tuple) else output
            q, k, v = values.split(module.out_features // 3, dim=-1)
            layer_key = str(layer_idx)
            self.current["vit_attn_q"][layer_key] = self._detach(q)
            self.current["vit_attn_k"][layer_key] = self._detach(k)
            self.current["vit_attn_v"][layer_key] = self._detach(v)

        return hook


def _build_inputs(processor, prompt: str, image: Image.Image, device: torch.device) -> Dict[str, Any]:
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[text], images=[image], return_tensors="pt")
    return _move_to_device(dict(batch), device)


def _run_one(model, processor, recorder: ViTRecorder, prompt: str, image: Image.Image, device: torch.device):
    inputs = _build_inputs(processor, prompt, image, device)
    recorder.reset()
    with torch.no_grad():
        _ = model(**inputs, use_cache=False, logits_to_keep=1)
    return {
        act_type: {layer: value.clone() for layer, value in layers.items()}
        for act_type, layers in recorder.current.items()
    }


def _top_indices(values: List[float], alpha: float) -> List[int]:
    arr = np.asarray(values, dtype=np.float32)
    n = max(1, int(arr.size * alpha))
    if n >= arr.size:
        idx = np.arange(arr.size)
    else:
        idx = np.argpartition(np.abs(arr), -n)[-n:]
    return sorted(int(i) for i in idx)


def _reduce_diff(real: torch.Tensor, blank: torch.Tensor) -> List[float]:
    diff = real - blank
    if diff.ndim == 1:
        reduced = diff.abs()
    else:
        reduced = diff.abs().mean(dim=tuple(range(diff.ndim - 1)))
    return reduced.float().cpu().tolist()


def _reduce_max(real: torch.Tensor) -> List[float]:
    # Directly rank channels by mean(|activation|) on the real image.
    if real.ndim == 1:
        reduced = real.abs()
    else:
        reduced = real.abs().mean(dim=tuple(range(real.ndim - 1)))
    return reduced.float().cpu().tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="repro/phase1_qwen25vl_textvqa20_promptonly.json")
    parser.add_argument("--model_path", default="/path/to/models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--layers", default="all")
    parser.add_argument("--alpha", type=float, default=0.005)
    parser.add_argument("--min_count", type=int, default=0, help="default: all probes")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--raw_output_json", default="")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument(
        "--mode",
        choices=("diff", "max"),
        default="diff",
        help="legacy alias. diff: mean(abs(real-blank)); max: mean(abs(real)) and skips blank forward",
    )
    parser.add_argument(
        "--score_mode",
        choices=("diff", "real_abs"),
        default=None,
        help="main-table name for detection score. real_abs is equivalent to legacy --mode max.",
    )
    args = parser.parse_args()
    if args.score_mode is not None:
        args.mode = "max" if args.score_mode == "real_abs" else "diff"
    score_mode = "real_abs" if args.mode == "max" else "diff"

    cfg = _load_json(args.config)
    probes = cfg["probes"][: args.limit]
    device = torch.device(args.device)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=True,
    ).to(device)
    model.eval()

    layers = _parse_layers(args.layers, len(model.model.visual.blocks))
    recorder = ViTRecorder(model, layers)
    recorder.install()
    top_counts = {act: {str(layer): Counter() for layer in layers} for act in ACT_TYPES}
    per_probe = []

    try:
        for probe in probes:
            image = _load_image(probe["image_path"])
            real = _run_one(model, processor, recorder, probe["prompt"], image, device)
            if args.mode == "diff":
                blank = _blank_like(image)
                blank_acts = _run_one(model, processor, recorder, probe["prompt"], blank, device)
            diff = {act: {} for act in ACT_TYPES}
            for act_type in ACT_TYPES:
                for layer in layers:
                    layer_key = str(layer)
                    if args.mode == "diff":
                        values = _reduce_diff(real[act_type][layer_key], blank_acts[act_type][layer_key])
                    else:
                        values = _reduce_max(real[act_type][layer_key])
                    diff[act_type][layer_key] = values
                    for idx in _top_indices(values, args.alpha):
                        top_counts[act_type][layer_key][idx] += 1
            per_probe.append({
                "name": probe["name"],
                "question_id": probe.get("question_id"),
                "diff": diff,
            })
            print(f"[vit-detect] {probe['name']} done (score_mode={score_mode}, mode={args.mode})")
    finally:
        recorder.remove()

    threshold = args.min_count or len(probes)
    selected = {act: {} for act in ACT_TYPES}
    selected_counts = {act: {} for act in ACT_TYPES}
    frequency_histogram = {act: {} for act in ACT_TYPES}
    for act_type in ACT_TYPES:
        for layer in layers:
            layer_key = str(layer)
            counts = top_counts[act_type][layer_key]
            selected[act_type][layer_key] = [
                idx for idx, count in sorted(counts.items()) if count >= threshold
            ]
            selected_counts[act_type][layer_key] = len(selected[act_type][layer_key])
            frequency_histogram[act_type][layer_key] = {
                str(k): v for k, v in sorted(Counter(counts.values()).items())
            }

    summary = {
        "model_path": args.model_path,
        "config": args.config,
        "layers": layers,
        "alpha": args.alpha,
        "mode": args.mode,
        "score_mode": score_mode,
        "num_probes": len(probes),
        "threshold": threshold,
        "selected": selected,
        "selected_counts": selected_counts,
        "total_selected": int(sum(sum(x.values()) for x in selected_counts.values())),
        "frequency_histogram": frequency_histogram,
    }
    _save_json(summary, args.output_json)
    if args.raw_output_json:
        _save_json({"probes": per_probe}, args.raw_output_json)
    print(f"[vit-detect] wrote {args.output_json}")
    print({"total_selected": summary["total_selected"], "selected_counts": selected_counts})


if __name__ == "__main__":
    main()
