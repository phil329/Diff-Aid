#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/common.sh"

MODEL_NAME="${MODEL_NAME:-./pretrained_models/stable-diffusion-3.5-large}"
DATA_ROOT="${DATA_ROOT:-./data/HPDv3}"
JSON_NAME="${JSON_NAME:-all.json}"
OUTPUT_DIRNAME="${OUTPUT_DIRNAME:-prompt_embeds_sd35}"
PROMPT_KEY="${PROMPT_KEY:-prompt}"
FILENAME_KEY1="${FILENAME_KEY1:-path1}"
FILENAME_KEY2="${FILENAME_KEY2:-path2}"
MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-256}"
MIXED_PRECISION="${MIXED_PRECISION:-fp16}"

python src/tools/precache_sd35_prompt_embeds_hpdv3.py \
  --pretrained_model_name_or_path "${MODEL_NAME}" \
  --data_root "${DATA_ROOT}" \
  --json_name "${JSON_NAME}" \
  --output_dirname "${OUTPUT_DIRNAME}" \
  --prompt_key "${PROMPT_KEY}" \
  --filename_key1 "${FILENAME_KEY1}" \
  --filename_key2 "${FILENAME_KEY2}" \
  --max_sequence_length "${MAX_SEQUENCE_LENGTH}" \
  --mixed_precision "${MIXED_PRECISION}" \
  "$@"
