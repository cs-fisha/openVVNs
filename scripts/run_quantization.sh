#!/usr/bin/env bash
# Reproduce Unified Main-Table-Protocol Quantization (Tables 5, 6, 9, 10, 11)
set -euo pipefail
MODEL_PATH=${MODEL_PATH:?Set MODEL_PATH=/path/to/Qwen3.5-0.8B}
OUT_DIR=${OUT_DIR:-outputs/quantization/qwen35_08b}
DEVICE=${DEVICE:-cuda:0}

python repro/ft_qwen35/eval_textvqa_quant.py \
  --model_path "$MODEL_PATH" \
  --selection_json selections/quantization/qwen35_08b_textvqa2_alpha0002.json \
  --random_json selections/quantization/qwen35_08b_textvqa2_alpha0002_random_seed0.json \
  --config_json configs/main/000_phase1_qwen25vl_textvqa_eval500_excl_uniqueB5.json \
  --device "$DEVICE" \
  --output_dir "$OUT_DIR"
