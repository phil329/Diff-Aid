#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/common.sh"

export MODEL_NAME="${MODEL_NAME:-./pretrained_models/FLUX.1-dev}"
export TRAIN_JSON="${TRAIN_JSON:-./data/HPDv3/t2i_train_highly_filtered_conf0.99_len77252_dpo.json}"
export DATA_ROOT="${DATA_ROOT:-./data/HPDv3/images}"
export PROMPT_EMBEDS_PATH="${PROMPT_EMBEDS_PATH:-./data/HPDv3/prompt_embeds}"

NUM_PROCESSES="${NUM_PROCESSES:-8}"
OUTPUT_DIR="${OUTPUT_DIR:-./exp_out}"
RUN_NAME="${RUN_NAME:-flux_diffaid}"
REPORT_TO="${REPORT_TO:-wandb}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-2}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-16}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-4000}"
CHECKPOINTING_STEPS="${CHECKPOINTING_STEPS:-200}"
VALIDATION_STEPS="${VALIDATION_STEPS:-200}"
EVALUATION_STEPS="${EVALUATION_STEPS:-200}"
EVALUATION_PROMPT_FILE="${EVALUATION_PROMPT_FILE:-./data/hpdv3_test_sample_20.json}"
MODULATOR_NAME="${MODULATOR_NAME:-Modulator_GatedTanh}"
MODULATOR_MLP_HIDDEN="${MODULATOR_MLP_HIDDEN:-2048}"
MODULATOR_GATED_MODE="${MODULATOR_GATED_MODE:-token-wise}"
MODULATOR_DROPOUT_PROB="${MODULATOR_DROPOUT_PROB:-0.2}"
MODULATOR_LAMBDA_REG="${MODULATOR_LAMBDA_REG:-0.1}"
DPO_BETA="${DPO_BETA:-0.1}"
DPO_LOSS_WEIGHT="${DPO_LOSS_WEIGHT:-1.0}"
OPTIMIZER="${OPTIMIZER:-prodigy}"
LEARNING_RATE="${LEARNING_RATE:-1.0}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-1.0}"

accelerate launch --num_processes "${NUM_PROCESSES}" src/train_flux_blockwise.py \
  --objective dpo \
  --modulator_sharing "${MODULATOR_SHARING:-per_block}" \
  --pretrained_model_name_or_path "${MODEL_NAME}" \
  --output_dir "${OUTPUT_DIR}" \
  --logging_experiment_name "${RUN_NAME}" \
  --json_path "${TRAIN_JSON}" \
  --data_root "${DATA_ROOT}" \
  --prompt_embeds_path "${PROMPT_EMBEDS_PATH}" \
  --mixed_precision "${MIXED_PRECISION}" \
  --resolution 512 \
  --random_flip \
  --train_batch_size "${TRAIN_BATCH_SIZE}" \
  --dataloader_num_workers "${DATALOADER_NUM_WORKERS:-8}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --max_train_steps "${MAX_TRAIN_STEPS}" \
  --checkpointing_steps "${CHECKPOINTING_STEPS}" \
  --validation_steps "${VALIDATION_STEPS}" \
  --evaluation_prompt_file "${EVALUATION_PROMPT_FILE}" \
  --evaluation_steps "${EVALUATION_STEPS}" \
  --modulator_name "${MODULATOR_NAME}" \
  --modulator_mlp_hidden "${MODULATOR_MLP_HIDDEN}" \
  --modulator_gated_mode "${MODULATOR_GATED_MODE}" \
  --modulator_dropout_prob "${MODULATOR_DROPOUT_PROB}" \
  --modulator_lambda_reg "${MODULATOR_LAMBDA_REG}" \
  --dpo_beta "${DPO_BETA}" \
  --dpo_loss_weight "${DPO_LOSS_WEIGHT}" \
  --optimizer "${OPTIMIZER}" \
  --learning_rate "${LEARNING_RATE}" \
  --guidance_scale "${GUIDANCE_SCALE}" \
  --lr_scheduler constant \
  --lr_warmup_steps 0 \
  --report_to "${REPORT_TO}" \
  --validation_prompt \
    "A photo of eight airplanes" \
    "An astronaut playing chess with a robot on the surface of Mars at sunset, Earth visible in the sky." \
    "A watercolor painting of a robot painter creating an oil painting of a human." \
    "A cat looking into a mirror and seeing a tiger reflected, in a realistic photography style." \
  "$@"
