#!/usr/bin/env python3
"""Image-only decoding visualization for Qwen3-VL / Qwen3.5.

For each (model, condition) pair: feed the chat-template-rendered prompt that
contains only `<|vision_start|><|image_pad|><|vision_end|>` (no text token),
run two decoders:

  1. Empty-prompt generation: greedy generate up to --max_new_tokens.
  2. Logit lens: for each image-token position in input_ids, take the final
     hidden state, pass through the LM's final RMSNorm, then through lm_head,
     and record top-k vocab entries.

Conditions:
  - base          : original weights, original image
  - keystone_off  : zero out keystone ViT channels (--vit_json), original image
  - blank         : original weights, image replaced by an all-black image

Outputs under --output_dir/<dataset>/<sample_name>/:
  meta.json                       (image path, image_token_count, grid_thw)
  generate__<cond>.json           (input chat string, generated text)
  logit_lens__<cond>.json         (per-image-token top-k tokens + logits)
  logit_lens__<cond>.png          (top-1 token grid, if grid <= 32x32)

All three conditions for the SAME model+sample go to the same sample dir.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_qwen3vl_ablation import (  # type: ignore
    _blank_like,
    _load_image,
    _maybe_shrink_image,
    apply_qwen3vit_ablation,
)


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _get_final_norm(model):
    # Verified for Qwen3-VL-2B-Instruct and Qwen3.5-2B: model.model.language_model.norm
    return model.model.language_model.norm


def _build_empty_prompt_inputs(processor, image: Image.Image, device):
    messages = [{"role": "user", "content": [{"type": "image"}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[text], images=[image], return_tensors="pt")
    moved = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}
    return moved, text


def _decode_token(tokenizer, token_id: int) -> str:
    return tokenizer.convert_ids_to_tokens(int(token_id))


def _logit_lens(model, processor, inputs: Dict[str, Any], image_token_id: int,
                topk: int) -> Dict[str, Any]:
    with torch.no_grad():
        out = model(
            **{k: v for k, v in inputs.items() if k != "labels"},
            output_hidden_states=True,
            return_dict=True,
            use_cache=False,
        )
    last_h = out.hidden_states[-1][0]  # [seq, hidden]
    input_ids = inputs["input_ids"][0]
    mask = (input_ids == image_token_id)
    n_img = int(mask.sum().item())
    if n_img == 0:
        return {"image_token_count": 0, "topk_per_token": []}
    h_img = last_h[mask]
    h_img = _get_final_norm(model)(h_img)
    logits = model.lm_head(h_img.to(model.lm_head.weight.dtype))  # [n_img, vocab]
    vals, idx = logits.topk(k=topk, dim=-1)
    vals = vals.float().cpu().tolist()
    idx = idx.cpu().tolist()
    entries = []
    for pos in range(n_img):
        tokens = [_decode_token(processor.tokenizer, t) for t in idx[pos]]
        entries.append({"pos": pos, "tokens": tokens, "logits": vals[pos]})
    return {"image_token_count": n_img, "topk_per_token": entries}


def _draw_top1_grid(entries: List[Dict[str, Any]], grid_h: int, grid_w: int,
                    out_path: Path, cell: int = 48) -> bool:
    if grid_h * grid_w != len(entries):
        return False
    if grid_h > 32 or grid_w > 32:
        return False
    img = Image.new("RGB", (cell * grid_w, cell * grid_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 10)
    except Exception:
        font = ImageFont.load_default()
    for i, e in enumerate(entries):
        r, c = divmod(i, grid_w)
        x0, y0 = c * cell, r * cell
        draw.rectangle([x0, y0, x0 + cell, y0 + cell], outline=(200, 200, 200))
        tok = e["tokens"][0]
        # strip the Qwen SentencePiece prefix Ġ (BPE space marker) for readability
        display = tok.replace("Ġ", " ").replace("Ċ", "↵")[:8]
        draw.text((x0 + 2, y0 + 2), display, fill=(0, 0, 0), font=font)
    img.save(out_path)
    return True


def _extract_grid_thw(inputs: Dict[str, Any]) -> Optional[List[List[int]]]:
    g = inputs.get("image_grid_thw")
    if g is None:
        return None
    return g.cpu().tolist()


def _make_image(sample_image_path: str, condition: str, max_image_pixels: int = 0) -> Image.Image:
    img = _load_image(sample_image_path)
    if max_image_pixels > 0:
        img = _maybe_shrink_image(img, max_image_pixels)
    if condition == "blank":
        img = _blank_like(img)
    return img


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_key", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--samples_json", required=True)
    parser.add_argument("--condition", required=True, choices=["base", "keystone_off", "blank"])
    parser.add_argument("--vit_json", default="",
                        help="required when --condition keystone_off")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--max_image_pixels", type=int, default=1024 * 1024,
                        help="cap input image to this many pixels to keep logit-lens memory bounded; 0 disables")
    parser.add_argument("--attn_implementation", default="sdpa", choices=["sdpa", "eager"])
    parser.add_argument("--draw_grid", action="store_true", default=True)
    parser.add_argument("--limit", type=int, default=0, help="0 = all samples")
    args = parser.parse_args()

    if args.condition == "keystone_off" and not args.vit_json:
        parser.error("--vit_json is required when --condition keystone_off")

    print(f"[viz] loading {args.model_path}", flush=True)
    cfg = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    image_token_id = int(cfg.image_token_id)
    print(f"[viz] image_token_id={image_token_id}", flush=True)

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).to(torch.device(args.device))
    model.eval()

    ablated_count = 0
    if args.condition == "keystone_off":
        vit = _load_json(args.vit_json)
        ablated_count = apply_qwen3vit_ablation(model, vit)
        print(f"[viz] applied keystone-off ablation, channels={ablated_count}", flush=True)

    samples = _load_json(args.samples_json)["samples"]
    if args.limit > 0:
        samples = samples[: args.limit]

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for sidx, s in enumerate(samples):
        sample_dir = out_root / s["dataset"] / s["name"]
        sample_dir.mkdir(parents=True, exist_ok=True)

        image = _make_image(s["image_path"], args.condition, args.max_image_pixels)
        inputs, chat_text = _build_empty_prompt_inputs(processor, image, model.device)

        grid_thw = _extract_grid_thw(inputs)
        input_len = int(inputs["input_ids"].shape[1])
        n_img_tokens = int((inputs["input_ids"][0] == image_token_id).sum().item())

        # meta is condition-independent except for image_token_count which
        # actually is condition-independent too (same image -> same n tokens).
        # Write meta once per sample (only on first condition we see).
        meta_path = sample_dir / "meta.json"
        if not meta_path.exists():
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump({
                    "dataset": s["dataset"],
                    "name": s["name"],
                    "source_image_path": s["image_path"],
                    "source_question": s.get("source_question", ""),
                    "image_token_count": n_img_tokens,
                    "image_grid_thw": grid_thw,
                    "chat_template_text": chat_text,
                    "input_len_tokens": input_len,
                }, f, ensure_ascii=False, indent=2)

        # --- 1. empty-prompt generation ---
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=processor.tokenizer.eos_token_id,
            )
        new_tokens = gen[:, input_len:]
        generated_text = processor.tokenizer.batch_decode(
            new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        gen_record = {
            "model_key": args.model_key,
            "condition": args.condition,
            "ablated_count": ablated_count,
            "max_new_tokens": args.max_new_tokens,
            "input_len_tokens": input_len,
            "image_token_count": n_img_tokens,
            "generated": generated_text,
        }
        with open(sample_dir / f"generate__{args.condition}.json", "w", encoding="utf-8") as f:
            json.dump(gen_record, f, ensure_ascii=False, indent=2)

        # --- 2. logit lens ---
        lens = _logit_lens(model, processor, inputs, image_token_id, args.topk)
        lens_record = {
            "model_key": args.model_key,
            "condition": args.condition,
            "ablated_count": ablated_count,
            "topk": args.topk,
            "image_grid_thw": grid_thw,
            **lens,
        }
        with open(sample_dir / f"logit_lens__{args.condition}.json", "w", encoding="utf-8") as f:
            json.dump(lens_record, f, ensure_ascii=False, indent=2)

        drew = False
        if args.draw_grid and grid_thw is not None and len(grid_thw) >= 1:
            t, h, w = grid_thw[0]
            # account for spatial_merge_size=2: merged grid is (h/2, w/2)
            merge = 2
            gh, gw = h // merge, w // merge
            drew = _draw_top1_grid(
                lens["topk_per_token"], gh, gw,
                sample_dir / f"logit_lens__{args.condition}.png",
            )
        print(f"[viz] [{sidx+1}/{len(samples)}] {s['dataset']}/{s['name']} cond={args.condition} "
              f"n_img={n_img_tokens} gen={generated_text[:60]!r} grid_drawn={drew}",
              flush=True)

        summary_rows.append({
            "dataset": s["dataset"], "name": s["name"], "condition": args.condition,
            "image_token_count": n_img_tokens, "generated": generated_text,
        })

        del inputs, gen, new_tokens
        if torch.cuda.is_available() and str(model.device).startswith("cuda"):
            torch.cuda.empty_cache()

    summary_path = out_root / f"_summary__{args.condition}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"model_key": args.model_key, "condition": args.condition,
                   "n_samples": len(summary_rows), "rows": summary_rows},
                  f, ensure_ascii=False, indent=2)
    print(f"[viz] wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
