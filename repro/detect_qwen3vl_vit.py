#!/usr/bin/env python3
"""Detect Qwen3-VL ViT channels with real-vs-blank or real-only scores.

Qwen3-VL Vision (e.g. Qwen3-VL-8B-Instruct) has 27 transformer blocks with:
    - block.attn.qkv  (Linear hidden -> 3*hidden, hidden=1152)
    - block.attn.proj (Linear hidden -> hidden)
    - block.mlp.linear_fc1 (Linear hidden -> intermediate=4304)
    - block.mlp.linear_fc2 (Linear intermediate -> hidden)

Sites recorded:
    qwen3vit_attn_q / k / v       (head_dim=72, 16 heads -> 1152)
    qwen3vit_attn_out             (input dim of proj, 1152)
    qwen3vit_mlp_fc1              (post-GELU intermediate = input of linear_fc2, 4304)
    qwen3vit_mlp_fc2              (output of linear_fc2, 1152)

    Note: `qwen3vit_mlp_fc1` captures the post-activation intermediate (fc2 input)
    rather than the pre-activation fc1 output. This matches the methodology of
    Qwen2.5-VL's `vit_mlp_hidden` site, which captures `SiLU(gate)*up` (the signal
    that actually flows into the down projection). Capturing pre-GELU values would
    select different top-alpha indices because GELU asymmetrically suppresses
    negative pre-activations. Ablation still zeros linear_fc1 rows + bias, which
    fully cuts the channel because fc1 bias=0 -> GELU(0)=0 -> fc2 reads 0.

Detection: per-site score s_i is either mean_tokens(|a_i(real) - a_i(blank)|)
or mean_tokens(|a_i(real)|), top-alpha per (layer, module), then intersect
across probe images (plan §3.2).
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


def _save_json(data: Any, path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _blank_like(image: Image.Image) -> Image.Image:
    return Image.new("RGB", image.size, color=(0, 0, 0))


def _maybe_shrink_image(image: Image.Image, max_pixels: int) -> Image.Image:
    if max_pixels <= 0:
        return image
    width, height = image.size
    if width * height <= max_pixels:
        return image
    scale = math.sqrt(max_pixels / float(width * height))
    return image.resize((max(28, int(width * scale)), max(28, int(height * scale))), Image.BICUBIC)


class Qwen3VLViTRecorder:
    def __init__(self, visual_model, layers: List[int]):
        self.visual_model = visual_model
        self.layers = layers
        self.handles: List[Any] = []
        self.records: Dict[str, Dict[int, torch.Tensor]] = {}

    def install(self) -> None:
        blocks = self.visual_model.blocks
        for layer_idx in self.layers:
            block = blocks[layer_idx]
            self.handles.append(block.attn.qkv.register_forward_hook(self._qkv_hook(layer_idx)))
            self.handles.append(block.attn.proj.register_forward_pre_hook(self._in_hook("qwen3vit_attn_out", layer_idx)))
            self.handles.append(block.mlp.linear_fc2.register_forward_pre_hook(self._in_hook("qwen3vit_mlp_fc1", layer_idx)))
            self.handles.append(block.mlp.linear_fc2.register_forward_hook(self._out_hook("qwen3vit_mlp_fc2", layer_idx)))

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    def reset(self) -> None:
        self.records = {}

    @staticmethod
    def _detach(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.detach().to(torch.float32).cpu()

    def _store(self, key: str, layer_idx: int, tensor: torch.Tensor) -> None:
        self.records.setdefault(key, {})[layer_idx] = tensor

    def _out_hook(self, key: str, layer_idx: int):
        def hook(_module, _inputs, output):
            self._store(key, layer_idx, self._detach(output))
        return hook

    def _in_hook(self, key: str, layer_idx: int):
        def hook(_module, inputs):
            self._store(key, layer_idx, self._detach(inputs[0]))
        return hook

    def _qkv_hook(self, layer_idx: int):
        def hook(module, _inputs, output):
            values = self._detach(output)
            third = module.out_features // 3
            self._store("qwen3vit_attn_q", layer_idx, values[..., :third])
            self._store("qwen3vit_attn_k", layer_idx, values[..., third:2 * third])
            self._store("qwen3vit_attn_v", layer_idx, values[..., 2 * third:])
        return hook


def _reduce_diff(real: torch.Tensor, blank: torch.Tensor) -> List[float]:
    diff = (real - blank).abs()
    while diff.ndim > 1:
        diff = diff.mean(dim=0)
    return diff.tolist()


def _reduce_abs(real: torch.Tensor) -> List[float]:
    values = real.abs()
    while values.ndim > 1:
        values = values.mean(dim=0)
    return values.tolist()


def _top_indices(values: List[float], alpha: float) -> List[int]:
    if not values:
        return []
    k = max(1, int(round(alpha * len(values))))
    paired = sorted(enumerate(values), key=lambda x: x[1], reverse=True)
    return sorted(int(i) for i, _ in paired[:k])


def _forward_one(model, processor, image: Image.Image, prompt: str, device):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[text], images=[image], return_tensors="pt")
    batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}
    model(**batch)


def _get_visual_model(model):
    if hasattr(model, "visual"):
        return model.visual
    nested = getattr(model, "model", None)
    if nested is not None and hasattr(nested, "visual"):
        return nested.visual
    raise AttributeError("Qwen3-VL model has no visual module at .visual or .model.visual")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/path/to/models/Qwen3-VL-8B-Instruct")
    parser.add_argument("--probe_config", required=True)
    parser.add_argument("--num_probes", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.005)
    parser.add_argument("--layers", default="all")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max_image_pixels", type=int, default=0)
    parser.add_argument("--score_mode", choices=["diff", "real_abs"], default="diff",
                        help="diff uses mean(abs(real-blank)); real_abs uses mean(abs(real)) without a blank pass.")
    parser.add_argument("--score_dump_json", default="",
                        help="Optional output path for full per-probe per-site scores, used for offline alpha/subset sweeps.")
    args = parser.parse_args()

    with open(args.probe_config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    probes = cfg["probes"][:args.num_probes]
    assert probes

    print(f"[detect-qwen3vl] loading {args.model_path}", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).to(torch.device(args.device))
    model.eval()

    visual_model = _get_visual_model(model)
    n_layers = len(visual_model.blocks)
    hidden_size = int(visual_model.blocks[0].attn.qkv.out_features // 3)
    intermediate_size = int(visual_model.blocks[0].mlp.linear_fc1.out_features)
    if args.layers == "all":
        layers = list(range(n_layers))
    else:
        layers = sorted({int(x) for x in args.layers.split(",") if x.strip()})
        for l in layers:
            assert 0 <= l < n_layers, l

    recorder = Qwen3VLViTRecorder(visual_model, layers)
    recorder.install()

    per_probe_top: Dict[str, Dict[int, List[List[int]]]] = {}
    per_probe_diffs: List[Dict[str, Any]] = []
    score_dump: Dict[str, Any] = {
        "model_path": args.model_path,
        "config": f"qwen3-vl {args.score_mode} full scores",
        "score_mode": args.score_mode,
        "layers": layers,
        "probe_config": args.probe_config,
        "max_image_pixels": args.max_image_pixels,
        "probes": [],
    }

    with torch.no_grad():
        for p_idx, probe in enumerate(probes):
            image_path = probe["image_path"]
            prompt = probe.get("source_question") or probe["prompt"]
            real_img = Image.open(image_path).convert("RGB")
            real_img = _maybe_shrink_image(real_img, args.max_image_pixels)
            blank_img = _blank_like(real_img)

            recorder.reset()
            _forward_one(model, processor, real_img, prompt, torch.device(args.device))
            real_records = {k: dict(v) for k, v in recorder.records.items()}

            blank_records = {}
            if args.score_mode == "diff":
                recorder.reset()
                _forward_one(model, processor, blank_img, prompt, torch.device(args.device))
                blank_records = {k: dict(v) for k, v in recorder.records.items()}

            probe_summary: Dict[str, Any] = {"name": probe["name"], "image_path": image_path}
            probe_scores: Dict[str, Any] = {
                "name": probe["name"],
                "image_path": image_path,
                "source_question": prompt,
                "scores": {},
            }
            for site in real_records:
                if args.score_mode == "diff" and site not in blank_records:
                    continue
                probe_scores["scores"].setdefault(site, {})
                for layer_idx in real_records[site]:
                    if args.score_mode == "diff":
                        scores = _reduce_diff(real_records[site][layer_idx], blank_records[site][layer_idx])
                        score_key = "max_diff"
                    else:
                        scores = _reduce_abs(real_records[site][layer_idx])
                        score_key = "max_real_abs"
                    top = _top_indices(scores, args.alpha)
                    per_probe_top.setdefault(site, {}).setdefault(layer_idx, []).append(top)
                    probe_summary.setdefault(site, {})[str(layer_idx)] = {"k": len(top), score_key: max(scores) if scores else 0.0}
                    probe_scores["scores"][site][str(layer_idx)] = scores
            per_probe_diffs.append(probe_summary)
            score_dump["probes"].append(probe_scores)
            print(f"[detect-qwen3vl] probe {p_idx + 1}/{len(probes)} done")

    recorder.remove()

    selected: Dict[str, Dict[str, List[int]]] = {}
    selected_counts: Dict[str, Dict[str, int]] = {}
    for site, layer_topsets in per_probe_top.items():
        selected[site] = {}
        selected_counts[site] = {}
        for layer_idx, topsets in layer_topsets.items():
            inter = set(topsets[0])
            for t in topsets[1:]:
                inter &= set(t)
            indices = sorted(int(i) for i in inter)
            selected[site][str(layer_idx)] = indices
            selected_counts[site][str(layer_idx)] = len(indices)

    summary = {
        "model_path": args.model_path,
        "config": f"qwen3-vl {args.score_mode} mean intersection",
        "score_mode": args.score_mode,
        "layers": layers,
        "site_dims": {
            "qwen3vit_attn_q": hidden_size,
            "qwen3vit_attn_k": hidden_size,
            "qwen3vit_attn_v": hidden_size,
            "qwen3vit_attn_out": hidden_size,
            "qwen3vit_mlp_fc1": intermediate_size,
            "qwen3vit_mlp_fc2": hidden_size,
        },
        "alpha": args.alpha,
        "num_probes": len(probes),
        "selected": selected,
        "selected_counts": selected_counts,
        "total_selected": int(sum(sum(c.values()) for c in selected_counts.values())),
        "per_probe_summary": per_probe_diffs,
    }
    _save_json(summary, args.output_json)
    print(f"[detect-qwen3vl] wrote {args.output_json} total_selected={summary['total_selected']}")
    if args.score_dump_json:
        _save_json(score_dump, args.score_dump_json)
        print(f"[detect-qwen3vl] wrote score dump {args.score_dump_json}")


if __name__ == "__main__":
    main()
