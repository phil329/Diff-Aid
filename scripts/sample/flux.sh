#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/common.sh"

MODEL_NAME="${MODEL_NAME:-./pretrained_models/FLUX.1-dev}"
PROMPTS_FILE="${PROMPTS_FILE:-./data/hpdv3_test_sample_20.json}"
PROMPT_KEY="${PROMPT_KEY:-prompt}"
OUTPUT_DIR="${OUTPUT_DIR:-./results/flux_diffaid/sampled_images}"
OUTPUT_JSON="${OUTPUT_JSON:-./results/flux_diffaid/metadata.json}"
MODULATOR_MODEL_PATH="${MODULATOR_MODEL_PATH:-}"
MODULATOR_NAME="${MODULATOR_NAME:-Modulator_GatedTanh}"
MODULATOR_MLP_HIDDEN="${MODULATOR_MLP_HIDDEN:-2048}"
MODULATOR_GATED_MODE="${MODULATOR_GATED_MODE:-token-wise}"
NUM_PROCESSES="${NUM_PROCESSES:-8}"
TOTAL_SAMPLING_STEPS="${TOTAL_SAMPLING_STEPS:-28}"
IMAGE_SIZE="${IMAGE_SIZE:-1024}"
SEED="${SEED:-42}"

cmd=(
  torchrun --standalone --nnodes=1 --nproc-per-node="${NUM_PROCESSES}" src/sample/sample_flux.py
  --pretrained_model_name_or_path "${MODEL_NAME}"
  --prompts_file "${PROMPTS_FILE}"
  --prompt_key "${PROMPT_KEY}"
  --output_dir "${OUTPUT_DIR}"
  --output_json "${OUTPUT_JSON}"
  --modulator_name "${MODULATOR_NAME}"
  --modulator_mlp_hidden "${MODULATOR_MLP_HIDDEN}"
  --modulator_gated_mode "${MODULATOR_GATED_MODE}"
  --total_sampling_steps "${TOTAL_SAMPLING_STEPS}"
  --image_size "${IMAGE_SIZE}"
  --seed "${SEED}"
)

if [[ -n "${MODULATOR_MODEL_PATH}" ]]; then
  cmd+=(--modulator_model_path "${MODULATOR_MODEL_PATH}")
fi

if [[ -n "${LORA_MODEL_PATH:-}" ]]; then
  cmd+=(--lora_model_path "${LORA_MODEL_PATH}")
fi

if [[ -n "${TRIGGER_WORD:-}" ]]; then
  cmd+=(--trigger_word "${TRIGGER_WORD}")
fi

if [[ "${STORE_ALPHA_BETAS:-0}" == "1" ]]; then
  cmd+=(--store_alpha_betas)
fi

"${cmd[@]}" "$@"
