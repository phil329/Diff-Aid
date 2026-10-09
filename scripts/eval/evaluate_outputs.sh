#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/common.sh"

RESULT_ROOT="${RESULT_ROOT:-./results}"
BATCH_SIZE="${BATCH_SIZE:-4}"
TOTAL_GPUS="${TOTAL_GPUS:-1}"
MAX_JOBS="${MAX_JOBS:-1}"
METRICS="${METRICS:-clip_text,aesthetic,hpsv2,hpsv3,imagereward}"

wait_for_slot() {
  while [[ "$(jobs -rp | wc -l)" -ge "${MAX_JOBS}" ]]; do
    wait -n
  done
}

run_metric() {
  local metric="$1"
  local folder="$2"
  local gpu_id="$3"
  local tool_dir="$4"
  local output_name="$5"
  local entrypoint="${6:-inference_folder_singlefolder.py}"

  if [[ -z "${tool_dir}" ]]; then
    echo "Skipping ${metric}: tool directory is not configured."
    return
  fi
  if [[ ! -d "${tool_dir}" ]]; then
    echo "Skipping ${metric}: ${tool_dir} does not exist."
    return
  fi
  if [[ -f "${folder}/${output_name}" ]]; then
    return
  fi

  echo "Launching ${metric} for ${folder} on GPU ${gpu_id}"
  wait_for_slot
  (
    cd "${tool_dir}"
    CUDA_VISIBLE_DEVICES="${gpu_id}" python "${entrypoint}" \
      --image_dir "${folder}" \
      --batch_size "${BATCH_SIZE}"
  ) &
}

IFS=',' read -r -a metric_list <<< "${METRICS}"
mapfile -t folders < <(find "${RESULT_ROOT}" -type d | sort)

idx=0
for folder in "${folders[@]}"; do
  if [[ ! -d "${folder}/sampled_images" || ! -f "${folder}/metadata.json" ]]; then
    continue
  fi

  for metric in "${metric_list[@]}"; do
    gpu_id=$((idx % TOTAL_GPUS))
    case "${metric}" in
      clip_text)
        run_metric "${metric}" "${folder}" "${gpu_id}" "${DINO_CLIP_DIR:-}" "clip_text_results.json"
        ;;
      aesthetic)
        run_metric "${metric}" "${folder}" "${gpu_id}" "${AESTHETIC_DIR:-}" "aesthetic_results.json"
        ;;
      hpsv2)
        run_metric "${metric}" "${folder}" "${gpu_id}" "${HPSV2_DIR:-}" "hpsv2_results.json"
        ;;
      hpsv3)
        run_metric "${metric}" "${folder}" "${gpu_id}" "${HPSV3_DIR:-}" "hpsv3_results.json"
        ;;
      imagereward)
        run_metric "${metric}" "${folder}" "${gpu_id}" "${IMAGEREWARD_DIR:-}" "imagereward_results.json"
        ;;
      *)
        echo "Unknown metric '${metric}'." >&2
        exit 2
        ;;
    esac
    idx=$((idx + 1))
  done
done

wait
