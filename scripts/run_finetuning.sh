#!/usr/bin/env bash
# Reproduce Fine-Tuning Boundary (Table 7, TextVQA-10K SFT)
set -euo pipefail
MODEL_PATH=${MODEL_PATH:?Set MODEL_PATH=/path/to/Qwen3.5-0.8B}
DATA_JSONL=${DATA_JSONL:-datasets/textvqa_sft/train_10k_seed42.jsonl}
FT_METHOD=${FT_METHOD:-full_vit_keystone}
NEURON_JSON=${NEURON_JSON:-selections/main/004_detect_textvqa2_alpha0002.json}
OUT_DIR=${OUT_DIR:-outputs/finetuning/qwen35_08b_${FT_METHOD}}

python repro/ft/train_vlm_sft.py \
  --base_model "$MODEL_PATH" \
  --data_path "$DATA_JSONL" \
  --ft_method "$FT_METHOD" \
  --neuron_json "$NEURON_JSON" \
  --output_dir "$OUT_DIR" \
  --epochs 1 --per_device_batch_size 4 --grad_accum 4 \
  --learning_rate 1e-5 --max_image_pixels 200704 --max_length 1024 --seed 42
