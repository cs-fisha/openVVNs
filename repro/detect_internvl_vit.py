#!/usr/bin/env python3
"""Detect InternViT channels for cross-family VKC experiments.

InternViT (used by InternVL3.5-8B) has 24 transformer blocks with:
    - attn.qkv  (Linear in_features=hidden, out_features=3*hidden, hidden=1024)
    - attn.proj (Linear hidden -> hidden)
    - mlp.fc1   (Linear hidden -> intermediate=4096)
    - mlp.fc2   (Linear intermediate -> hidden)

Sites we record:
    internvit_attn_q, internvit_attn_k, internvit_attn_v   (head_dim=64, num_heads=16)
    internvit_attn_out                                     (input dim of proj)
    internvit_mlp_fc1                                      (post-GELU intermediate = input of fc2, dim=intermediate)
    internvit_mlp_fc2                                      (output of fc2, dim=hidden)
Main-table detection uses the current `real_abs` score:
mean_visual_tokens(abs(a_i(real))). The legacy diff mode remains available only
as a diagnostic path. For each (site, layer), keep top-alpha channels per probe,
then intersect across probe images.

Note: `internvit_mlp_fc1` captures the *post-activation* intermediate (fc2 input),
not the pre-GELU fc1 output. This matches the methodology of Qwen2.5-VL's
`vit_mlp_hidden`. Ablation still zeros fc1 rows + bias, which fully cuts the
channel because fc1 bias=0 -> GELU(0)=0 -> fc2 reads 0.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _save_json(data: Any, path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _build_transform(input_size: int) -> T.Compose:
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _load_image_pixel_values(image: Image.Image, input_size: int) -> torch.Tensor:
    transform = _build_transform(input_size)
    pixel = transform(image)
    return pixel.unsqueeze(0)


def _blank_like(image: Image.Image) -> Image.Image:
    return Image.new("RGB", image.size, color=(0, 0, 0))


class InternViTRecorder:
    def __init__(self, model, layers: List[int]):
        self.model = model
        self.layers = layers
        self.handles: List[Any] = []
        self.records: Dict[str, Dict[int, torch.Tensor]] = {}

    def install(self) -> None:
        blocks = self.model.vision_model.encoder.layers
        for layer_idx in self.layers:
            block = blocks[layer_idx]
            self.handles.append(
                block.attn.qkv.register_forward_hook(self._qkv_hook(layer_idx))
            )
            self.handles.append(
                block.attn.proj.register_forward_pre_hook(self._in_hook("internvit_attn_out", layer_idx))
            )
            self.handles.append(
                block.mlp.fc2.register_forward_pre_hook(self._in_hook("internvit_mlp_fc1", layer_idx))
            )
            self.handles.append(
                block.mlp.fc2.register_forward_hook(self._out_hook("internvit_mlp_fc2", layer_idx))
            )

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
            q = values[..., :third]
            k = values[..., third:2 * third]
            v = values[..., 2 * third:]
            self._store("internvit_attn_q", layer_idx, q)
            self._store("internvit_attn_k", layer_idx, k)
            self._store("internvit_attn_v", layer_idx, v)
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


def _apply_internvl_chat_inputs(model, tokenizer, image: Image.Image, question: str, input_size: int):
    """Forward one (image, question) pair with model.chat() up to the point a forward
    happens — but we just want a single forward pass, so we use generate with
    max_new_tokens=1."""
    pixel = _load_image_pixel_values(image, input_size).to(model.device).to(model.dtype)
    generation_config = {"max_new_tokens": 1, "do_sample": False}
    _ = model.chat(tokenizer, pixel, question, generation_config)


def _patch_internvl_transformers_compat(model_path: str) -> None:
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

    try:
        internvl_cls = get_class_from_dynamic_module(
            "modeling_internvl_chat.InternVLChatModel",
            model_path,
            local_files_only=True,
        )
        if not hasattr(internvl_cls, "all_tied_weights_keys"):
            internvl_cls.all_tied_weights_keys = {}
    except Exception:
        pass
    Qwen3Config.validate_layer_type = lambda self: None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/path/to/models/InternVL3_5-8B")
    parser.add_argument("--probe_config", required=True,
                        help="phase1-style JSON with probes that include image_path + source_question")
    parser.add_argument("--num_probes", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.005)
    parser.add_argument("--layers", default="all", help="'all' or comma list e.g. '20,21,22,23'")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--score_dump_json", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--input_size", type=int, default=448)
    parser.add_argument("--score_mode", choices=["diff", "real_abs"], default="diff",
                        help="diff uses mean(abs(real-blank)); real_abs uses mean(abs(real)) without a blank pass.")
    args = parser.parse_args()

    with open(args.probe_config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    probes = cfg["probes"][:args.num_probes]
    assert probes, "no probes found"

    print(f"[detect-internvl] loading {args.model_path}", flush=True)
    _patch_internvl_transformers_compat(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, use_fast=False)
    model = AutoModel.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).to(torch.device(args.device))
    model.eval()

    n_layers = model.vision_model.config.num_hidden_layers
    if args.layers == "all":
        layers = list(range(n_layers))
    else:
        layers = sorted({int(x) for x in args.layers.split(",") if x.strip()})
        for l in layers:
            assert 0 <= l < n_layers, l

    recorder = InternViTRecorder(model, layers)
    recorder.install()

    per_probe_top: Dict[str, Dict[int, List[List[int]]]] = {}
    per_probe_diffs: List[Dict[str, Any]] = []
    score_dump_probes: List[Dict[str, Any]] = []

    with torch.no_grad():
        for p_idx, probe in enumerate(probes):
            image_path = probe["image_path"]
            question = probe.get("source_question") or probe["prompt"]
            real_img = Image.open(image_path).convert("RGB")
            recorder.reset()
            _apply_internvl_chat_inputs(model, tokenizer, real_img, question, args.input_size)
            real_records = {k: dict(v) for k, v in recorder.records.items()}

            blank_records = {}
            if args.score_mode == "diff":
                blank_img = _blank_like(real_img)
                recorder.reset()
                _apply_internvl_chat_inputs(model, tokenizer, blank_img, question, args.input_size)
                blank_records = {k: dict(v) for k, v in recorder.records.items()}

            probe_summary: Dict[str, Any] = {"name": probe["name"], "image_path": image_path}
            score_dump_probe: Dict[str, Any] = {
                "name": probe["name"],
                "image_path": image_path,
                "source_question": question,
                "scores": {},
            }
            for site in real_records:
                if args.score_mode == "diff" and site not in blank_records:
                    continue
                for layer_idx in real_records[site]:
                    if args.score_mode == "diff":
                        scores = _reduce_diff(real_records[site][layer_idx], blank_records[site][layer_idx])
                        score_key = "max_diff"
                    else:
                        scores = _reduce_abs(real_records[site][layer_idx])
                        score_key = "max_real_abs"
                    top = _top_indices(scores, args.alpha)
                    per_probe_top.setdefault(site, {}).setdefault(layer_idx, []).append(top)
                    score_dump_probe["scores"].setdefault(site, {})[str(layer_idx)] = scores
                    probe_summary.setdefault(site, {})[str(layer_idx)] = {"k": len(top), score_key: max(scores) if scores else 0.0}
            per_probe_diffs.append(probe_summary)
            score_dump_probes.append(score_dump_probe)
            print(f"[detect-internvl] probe {p_idx + 1}/{len(probes)} done")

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
        "config": f"internvl3.5-8b {args.score_mode} intersection",
        "score_mode": args.score_mode,
        "layers": layers,
        "alpha": args.alpha,
        "num_probes": len(probes),
        "input_size": args.input_size,
        "selected": selected,
        "selected_counts": selected_counts,
        "total_selected": int(sum(sum(layer_counts.values()) for layer_counts in selected_counts.values())),
        "per_probe_summary": per_probe_diffs,
    }
    _save_json(summary, args.output_json)
    if args.score_dump_json:
        _save_json(
            {
                "model_path": args.model_path,
                "config": f"internvl3.5 {args.score_mode} score dump",
                "score_mode": args.score_mode,
                "layers": layers,
                "probe_config": args.probe_config,
                "input_size": args.input_size,
                "probes": score_dump_probes,
            },
            args.score_dump_json,
        )
    print(f"[detect-internvl] wrote {args.output_json} total_selected={summary['total_selected']}")


if __name__ == "__main__":
    main()
