#!/usr/bin/env bash
# Reproduce Main Table 1 & Cross-Family Appendix Tables (Tables 1, 12, 13)
set -euo pipefail
PATHS_JSON=${PATHS_JSON:-configs/paths.local.json}
MODELS=${MODELS:-qwen35_08b,qwen35_2b,qwen35_9b,qwen3vl_8b,qwen25vl_7b,llava15_7b,llava_ov_8b,minicpm_v46}
DEVICE=${DEVICE:-cuda:0}
OUT_ROOT=${OUT_ROOT:-outputs/main_table}

python repro/run_paper_main_table.py \
  --model_paths_json "$PATHS_JSON" \
  --models "$MODELS" \
  --device "$DEVICE" \
  --output_root "$OUT_ROOT"

python repro/score_paper_main_table.py --output_root "$OUT_ROOT"
