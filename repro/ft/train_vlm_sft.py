#!/usr/bin/env python3
"""SFT entry for Qwen3.5/Qwen3-VL multimodal models on TextVQA-10k.

Supports FT methods:
  full                    — Full FT (ViT + projector + LM all trainable)
  lora                    — LoRA r=16 on LM + ViT + projector standard Linear modules
  keystone_only           — Only ViT keystone channels receive gradient (mask_gradients_vit)
  random_matched          — Only ViT random-matched channels receive gradient (same mask_gradients_vit
                            but loaded from the matched-random JSON)
  vit_only                — Only the ViT tower is trainable; LM + projector are frozen
  full_vit_keystone       — Full FT except ViT blocks are masked to keystone channels
  full_vit_random_matched — Full FT except ViT blocks are masked to matched-random channels
  full_vit_frozen         — Full FT except ViT tower is frozen; projector/LM trainable

Detect/random JSON is reused from `repro/outputs/main_table_v1/<model>/detect/`.
After backward, a TrainerCallback runs mask_gradients_vit between accelerator.backward
and optimizer.step. For LoRA, we merge_and_unload before save so detect/eval can read
a plain HF checkpoint.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from repro.ft.mask_grad_vit import (  # noqa: E402
    keystone_total_count,
    load_keystone_json,
    mask_gradients_vit,
)


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def _maybe_shrink(image: Image.Image, max_pixels: int) -> Image.Image:
    if max_pixels <= 0:
        return image
    w, h = image.size
    if w * h <= max_pixels:
        return image
    import math
    scale = math.sqrt(max_pixels / float(w * h))
    return image.resize((max(28, int(w * scale)), max(28, int(h * scale))), Image.BICUBIC)


class TextVQASFTDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], processor, max_pixels: int, max_length: int):
        self.rows = rows
        self.processor = processor
        self.max_pixels = max_pixels
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.rows[idx]


class VLCollator:
    """Build (pixel_values, input_ids, attention_mask, labels) for Qwen3-VL family.

    Labels mask everything up to the assistant turn so loss only fires on the
    short answer. The assistant text is `<gold_answer>`, kept short to match
    TextVQA convention.

    Qwen3-VL ViT flattens pixel_values to (sum_image_tokens, patch_dim) so
    batching is processor-native: we let the processor build a full batched
    dict, then we override labels.
    """

    def __init__(self, processor, max_pixels: int, max_length: int):
        self.processor = processor
        self.max_pixels = max_pixels
        self.max_length = max_length

    def __call__(self, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        images = []
        full_texts = []
        prompt_texts = []
        for row in rows:
            image = Image.open(row["image_path"]).convert("RGB")
            image = _maybe_shrink(image, self.max_pixels)
            question = row["question"]
            gold = row["gold_answer"]
            prompt_messages = [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}
            ]
            full_messages = prompt_messages + [
                {"role": "assistant", "content": [{"type": "text", "text": gold}]}
            ]
            prompt_text = self.processor.apply_chat_template(
                prompt_messages, tokenize=False, add_generation_prompt=True
            )
            full_text = self.processor.apply_chat_template(
                full_messages, tokenize=False, add_generation_prompt=False
            )
            images.append(image)
            full_texts.append(full_text)
            prompt_texts.append(prompt_text)

        batch = self.processor(
            text=full_texts, images=images, return_tensors="pt", padding=True
        )
        prompt_batch = self.processor(
            text=prompt_texts, images=images, return_tensors="pt", padding=True
        )

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        for i in range(input_ids.shape[0]):
            row_attn = prompt_batch["attention_mask"][i]
            prompt_len = int(row_attn.sum().item())
            labels[i, :prompt_len] = -100

        if input_ids.shape[1] > self.max_length:
            input_ids = input_ids[:, : self.max_length]
            attention_mask = attention_mask[:, : self.max_length]
            labels = labels[:, : self.max_length]
            if "mm_token_type_ids" in batch:
                batch["mm_token_type_ids"] = batch["mm_token_type_ids"][:, : self.max_length]

        out = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        if "mm_token_type_ids" in batch:
            out["mm_token_type_ids"] = batch["mm_token_type_ids"]
        if "pixel_values" in batch:
            out["pixel_values"] = batch["pixel_values"]
        if "image_grid_thw" in batch:
            out["image_grid_thw"] = batch["image_grid_thw"]
        return out


def _vit_block_param_names(model) -> List[str]:
    return [n for n, _ in model.named_parameters() if "visual.blocks." in n]


def _set_requires_grad_keystone_only(model) -> Dict[str, int]:
    """Freeze everything except ViT block parameters.

    The actual fine-grained gradient mask is applied by mask_gradients_vit after
    backward. Here we just keep the visual.blocks.* params trainable; everything
    else (LM, projector, patch_embed, vit norms outside blocks, lm_head) is frozen
    via requires_grad=False so they consume no grad memory.
    """
    n_trainable, n_frozen = 0, 0
    for n, p in model.named_parameters():
        if "visual.blocks." in n:
            p.requires_grad = True
            n_trainable += 1
        else:
            p.requires_grad = False
            n_frozen += 1
    return {"trainable_params": n_trainable, "frozen_params": n_frozen}


def _set_requires_grad_vit_only(model) -> Dict[str, int]:
    """Train the visual tower while freezing LM and visual-language projector."""
    n_trainable, n_frozen = 0, 0
    visual_trainable, visual_frozen = 0, 0
    for n, p in model.named_parameters():
        is_visual = n.startswith("visual.") or ".visual." in n
        is_projector = n.startswith("visual.merger.") or ".visual.merger." in n
        if is_visual and not is_projector:
            p.requires_grad = True
            n_trainable += 1
            visual_trainable += 1
        else:
            p.requires_grad = False
            n_frozen += 1
            if is_visual:
                visual_frozen += 1
    return {
        "trainable_params": n_trainable,
        "frozen_params": n_frozen,
        "visual_trainable_params": visual_trainable,
        "visual_frozen_params": visual_frozen,
    }


def _set_requires_grad_full(model) -> Dict[str, int]:
    n_trainable = 0
    for _, p in model.named_parameters():
        p.requires_grad = True
        n_trainable += 1
    return {"trainable_params": n_trainable, "frozen_params": 0}


def _set_requires_grad_full_vit_masked(model) -> Dict[str, int]:
    """Train all parameters; a callback later masks only visual.blocks.* grads."""
    stats = _set_requires_grad_full(model)
    stats["vit_block_params_masked"] = len(_vit_block_param_names(model))
    return stats


def _set_requires_grad_full_vit_frozen(model) -> Dict[str, int]:
    """Train LM + projector while freezing the ViT tower.

    For Qwen3-VL-family models, `visual.merger.*` is the visual-to-language
    projector. We keep it trainable and freeze the rest of `visual.*`.
    """
    n_trainable, n_frozen = 0, 0
    visual_trainable, visual_frozen = 0, 0
    for n, p in model.named_parameters():
        is_visual = n.startswith("visual.") or ".visual." in n
        is_projector = n.startswith("visual.merger.") or ".visual.merger." in n
        if is_visual and not is_projector:
            p.requires_grad = False
            n_frozen += 1
            visual_frozen += 1
        else:
            p.requires_grad = True
            n_trainable += 1
            if is_visual:
                visual_trainable += 1
    return {
        "trainable_params": n_trainable,
        "frozen_params": n_frozen,
        "visual_trainable_params": visual_trainable,
        "visual_frozen_params": visual_frozen,
    }


class ViTKeystoneGradMaskCallback(TrainerCallback):
    """Calls mask_gradients_vit at on_pre_optimizer_step.

    HF Trainer fires on_pre_optimizer_step after backward and after grad
    accumulation, before the optimizer step. This is the safe spot to mask
    gradients.
    """

    def __init__(self, keystone: Dict[str, Dict[int, List[int]]]):
        self.keystone = keystone
        self.calls = 0

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        model = kwargs.get("model")
        if model is None:
            return
        stats = mask_gradients_vit(model, self.keystone, strict=False)
        self.calls += 1
        if self.calls == 1:
            print(f"[mask_vit] first call stats: {stats}", flush=True)


def _build_lora_model(model, target_scope: str):
    from peft import LoraConfig, get_peft_model

    patterns: List[str] = []
    if target_scope in ("lm_only", "lm_vit_projector"):
        patterns += [
            r"language_model\.layers\.\d+\.self_attn\.q_proj",
            r"language_model\.layers\.\d+\.self_attn\.k_proj",
            r"language_model\.layers\.\d+\.self_attn\.v_proj",
            r"language_model\.layers\.\d+\.self_attn\.o_proj",
            r"language_model\.layers\.\d+\.mlp\.gate_proj",
            r"language_model\.layers\.\d+\.mlp\.up_proj",
            r"language_model\.layers\.\d+\.mlp\.down_proj",
        ]
    if target_scope in ("lm_vit_projector", "vit_only"):
        patterns += [
            r"visual\.blocks\.\d+\.attn\.qkv",
            r"visual\.blocks\.\d+\.attn\.proj",
            r"visual\.blocks\.\d+\.mlp\.linear_fc1",
            r"visual\.blocks\.\d+\.mlp\.linear_fc2",
        ]
    if target_scope == "lm_vit_projector":
        patterns += [
            r"visual\.merger\.linear_fc1",
            r"visual\.merger\.linear_fc2",
        ]
    combined = r"^(?:.*\.)?(?:" + "|".join(patterns) + r")$"
    cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=combined,
    )
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument(
        "--ft_method",
        choices=[
            "full",
            "lora",
            "vit_only",
            "keystone_only",
            "random_matched",
            "full_vit_keystone",
            "full_vit_random_matched",
            "full_vit_frozen",
        ],
        required=True,
    )
    parser.add_argument("--neuron_json", default="")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--per_device_batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--lora_target_scope", choices=["lm_only", "lm_vit_projector", "vit_only"], default="lm_vit_projector")
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--max_image_pixels", type=int, default=512 * 512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit_samples", type=int, default=0)
    parser.add_argument("--save_total_limit", type=int, default=1)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    args = parser.parse_args()

    vit_mask_methods = (
        "keystone_only",
        "random_matched",
        "full_vit_keystone",
        "full_vit_random_matched",
    )
    if args.ft_method in vit_mask_methods and not args.neuron_json:
        parser.error(f"--neuron_json required when ft_method={args.ft_method}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"[train_vlm_sft] loading processor + model from {args.base_model}", flush=True)
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16 if args.bf16 else torch.float32,
        attn_implementation="eager",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )

    if args.ft_method == "full":
        stats = _set_requires_grad_full(model)
    elif args.ft_method == "lora":
        # LoRA wraps base model AFTER we freeze base
        for p in model.parameters():
            p.requires_grad = False
        model = _build_lora_model(model, args.lora_target_scope)
        stats = {"lora_target_scope": args.lora_target_scope}
    elif args.ft_method == "vit_only":
        stats = _set_requires_grad_vit_only(model)
    elif args.ft_method in ("keystone_only", "random_matched"):
        stats = _set_requires_grad_keystone_only(model)
        keystone = load_keystone_json(args.neuron_json)
        stats["keystone_total_count"] = keystone_total_count(keystone)
    elif args.ft_method in ("full_vit_keystone", "full_vit_random_matched"):
        stats = _set_requires_grad_full_vit_masked(model)
        keystone = load_keystone_json(args.neuron_json)
        stats["keystone_total_count"] = keystone_total_count(keystone)
    elif args.ft_method == "full_vit_frozen":
        stats = _set_requires_grad_full_vit_frozen(model)
    else:
        raise ValueError(args.ft_method)
    print(f"[train_vlm_sft] ft_method={args.ft_method} stats={stats}", flush=True)

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    rows = _read_jsonl(args.data_path)
    if args.limit_samples > 0:
        rows = rows[: args.limit_samples]
    print(f"[train_vlm_sft] dataset rows = {len(rows)}", flush=True)
    dataset = TextVQASFTDataset(rows, processor, args.max_image_pixels, args.max_length)
    collator = VLCollator(processor, args.max_image_pixels, args.max_length)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_strategy="epoch",
        save_total_limit=args.save_total_limit,
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=2,
        seed=args.seed,
        max_grad_norm=1.0,
    )

    callbacks: List[TrainerCallback] = []
    if args.ft_method in vit_mask_methods:
        callbacks.append(ViTKeystoneGradMaskCallback(keystone))

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        callbacks=callbacks,
    )

    trainer.train()

    if args.ft_method == "lora":
        merged = trainer.model.merge_and_unload()
        save_dir = Path(args.output_dir) / "merged"
        save_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(save_dir)
        processor.save_pretrained(save_dir)
        print(f"[train_vlm_sft] merged LoRA saved to {save_dir}", flush=True)
    else:
        final_dir = Path(args.output_dir) / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        trainer.model.save_pretrained(final_dir)
        processor.save_pretrained(final_dir)
        print(f"[train_vlm_sft] full model saved to {final_dir}", flush=True)

    meta = {
        "base_model": args.base_model,
        "ft_method": args.ft_method,
        "neuron_json": args.neuron_json,
        "data_path": args.data_path,
        "rows": len(rows),
        "epochs": args.epochs,
        "lora_target_scope": args.lora_target_scope if args.ft_method == "lora" else None,
        "ft_stats": stats,
    }
    (Path(args.output_dir) / "ft_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
