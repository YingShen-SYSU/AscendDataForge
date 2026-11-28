#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: run_route_a_training.sh \
  --experiment-root PATH --annotations PATH --frame-root PATH \
  --llava-repo PATH --base-model PATH --vision-tower PATH [options]

Options:
  --gpus CSV                 GPU IDs (default: 2,3,4,5)
  --python PATH              Python executable
  --epochs N                 Epochs per stage (default: 1)
  --stage1-lr VALUE          Default: 2e-5
  --stage2-lr VALUE          Default: 1e-5
  --lora-r N                 Default: 16
  --lora-alpha N             Default: 32
  --lora-dropout VALUE       Default: 0.1
  --grad-accum N             Default: 4
  --model-max-length N       Default: 6144
  --media-marker PATH        Optional readiness marker
  --dry-run                  Validate paths and print the derived training plan

Training size is derived from the annotation file. There are no 1k/5k branches.
EOF
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN=/data/wenjt/conda_envs/videoespresso-llava/bin/python
GPU_CSV=2,3,4,5
EPOCHS=1
STAGE1_LR=2e-5
STAGE2_LR=1e-5
LORA_R=16
LORA_ALPHA=32
LORA_DROPOUT=0.1
GRAD_ACCUM=4
MODEL_MAX_LENGTH=6144
EXP_ROOT=
ANNOTATIONS=
FRAME_ROOT=
LLAVA_REPO=
MODEL_PATH=
VISION_TOWER=
MEDIA_MARKER=
DRY_RUN=0

while (( $# )); do
  case "$1" in
    --experiment-root) EXP_ROOT="$2"; shift 2 ;;
    --annotations) ANNOTATIONS="$2"; shift 2 ;;
    --frame-root) FRAME_ROOT="$2"; shift 2 ;;
    --llava-repo) LLAVA_REPO="$2"; shift 2 ;;
    --base-model) MODEL_PATH="$2"; shift 2 ;;
    --vision-tower) VISION_TOWER="$2"; shift 2 ;;
    --gpus) GPU_CSV="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --stage1-lr) STAGE1_LR="$2"; shift 2 ;;
    --stage2-lr) STAGE2_LR="$2"; shift 2 ;;
    --lora-r) LORA_R="$2"; shift 2 ;;
    --lora-alpha) LORA_ALPHA="$2"; shift 2 ;;
    --lora-dropout) LORA_DROPOUT="$2"; shift 2 ;;
    --grad-accum) GRAD_ACCUM="$2"; shift 2 ;;
    --model-max-length) MODEL_MAX_LENGTH="$2"; shift 2 ;;
    --media-marker) MEDIA_MARKER="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

for value_name in EXP_ROOT ANNOTATIONS FRAME_ROOT LLAVA_REPO MODEL_PATH VISION_TOWER; do
  [[ -n "${!value_name}" ]] || { echo "missing required value: ${value_name}" >&2; exit 3; }
done
[[ -z "${MEDIA_MARKER}" || -f "${MEDIA_MARKER}" ]] || { echo "media marker missing: ${MEDIA_MARKER}" >&2; exit 4; }
for path in "${ANNOTATIONS}" "${FRAME_ROOT}" "${LLAVA_REPO}" "${MODEL_PATH}" "${VISION_TOWER}"; do
  [[ -e "${path}" ]] || { echo "missing input: ${path}" >&2; exit 5; }
done

IFS=',' read -r -a GPUS <<< "${GPU_CSV}"
GPU_IDS="$(IFS=,; echo "${GPUS[*]}")"
TRAIN_ROWS="$(${PYTHON_BIN} - "${ANNOTATIONS}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
rows = json.loads(path.read_text(encoding="utf-8")) if path.suffix == ".json" else [
    json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
]
if not isinstance(rows, list) or not rows:
    raise SystemExit("annotations must contain a non-empty list")
print(len(rows))
PY
)"

if (( DRY_RUN )); then
  printf 'rows=%s gpus=%s epochs=%s stage1_lr=%s stage2_lr=%s lora_r=%s lora_alpha=%s grad_accum=%s model_max_length=%s\n' \
    "${TRAIN_ROWS}" "${GPU_IDS}" "${EPOCHS}" "${STAGE1_LR}" "${STAGE2_LR}" \
    "${LORA_R}" "${LORA_ALPHA}" "${GRAD_ACCUM}" "${MODEL_MAX_LENGTH}"
  exit 0
fi

mkdir -p "${EXP_ROOT}/configs/route_a" "${EXP_ROOT}/route_a" "${EXP_ROOT}/generated/train_stage1_shards" "${EXP_ROOT}/logs" "${EXP_ROOT}/audits"
"${PYTHON_BIN}" "${SCRIPT_DIR}/build_training_manifests.py" \
  --annotations "${ANNOTATIONS}" --experiment-root "${EXP_ROOT}" --route a \
  --image-root "${FRAME_ROOT}" \
  --stage stage1 --output-dir "${EXP_ROOT}/configs/route_a"
"${PYTHON_BIN}" "${SCRIPT_DIR}/validate_manifests.py" \
  --experiment-root "${EXP_ROOT}" --stage1 "${EXP_ROOT}/configs/route_a/stage1.json" \
  --expected-rows "${TRAIN_ROWS}"

for gpu in "${GPUS[@]}"; do
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${gpu}")"
  (( used < 500 )) || { echo "GPU ${gpu} not free: ${used} MiB" >&2; exit 6; }
done

run_stage() {
  local name="$1" data_json="$2" output_dir="$3" lr="$4" port="$5"
  [[ ! -e "${output_dir}" ]] || { echo "refusing to overwrite ${output_dir}" >&2; exit 7; }
  EXP_ROOT="${EXP_ROOT}" LLAVA_REPO="${LLAVA_REPO}" MODEL_PATH="${MODEL_PATH}" \
  SIGLIP_PATH="${VISION_TOWER}" IMAGE_ROOT="${FRAME_ROOT}" VIDEOESPRESSO_CODE_ROOT="${SCRIPT_DIR}" \
  DATA_JSON="${data_json}" OUTPUT_DIR="${output_dir}" \
  LEARNING_RATE="${lr}" EPOCHS="${EPOCHS}" MAX_STEPS=-1 MASTER_PORT="${port}" \
  GPU_IDS="${GPU_IDS}" WORLD_SIZE="${#GPUS[@]}" PYTHON_BIN="${PYTHON_BIN}" \
  LORA_R="${LORA_R}" LORA_ALPHA="${LORA_ALPHA}" LORA_DROPOUT="${LORA_DROPOUT}" \
  GRAD_ACCUM="${GRAD_ACCUM}" MODEL_MAX_LENGTH="${MODEL_MAX_LENGTH}" \
  DEEPSPEED_CONFIG="${LLAVA_REPO}/scripts/zero3_param_offload.json" \
    bash "${SCRIPT_DIR}/launch_llava_stage.sh" 2>&1 | tee "${EXP_ROOT}/logs/${name}.log"
}

run_stage route_a_stage1 "${EXP_ROOT}/configs/route_a/stage1.json" \
  "${EXP_ROOT}/route_a/llava-lora-stage1-full" "${STAGE1_LR}" 29723
"${PYTHON_BIN}" "${SCRIPT_DIR}/validate_training_run.py" --run-dir "${EXP_ROOT}/route_a/llava-lora-stage1-full"

pids=()
shard_count="${#GPUS[@]}"
for (( shard=0; shard<shard_count; shard++ )); do
  start=$(( TRAIN_ROWS * shard / shard_count ))
  end=$(( TRAIN_ROWS * (shard + 1) / shard_count ))
  output="${EXP_ROOT}/generated/train_stage1_shards/part_${shard}.jsonl"
  [[ ! -e "${output}" ]] || { echo "refusing to overwrite ${output}" >&2; exit 8; }
  CUDA_VISIBLE_DEVICES="${GPUS[$shard]}" "${PYTHON_BIN}" "${SCRIPT_DIR}/run_llava_two_stage_inference.py" \
    --annotations "${ANNOTATIONS}" --base-model "${MODEL_PATH}" --vision-tower "${VISION_TOWER}" \
    --adapter "${EXP_ROOT}/route_a/llava-lora-stage1-full" --route a --image-root "${FRAME_ROOT}" \
    --mode evidence --start-index "${start}" --end-index "${end}" --output "${output}" \
    > "${EXP_ROOT}/logs/train_stage1_generate_${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "${pid}"; done

"${PYTHON_BIN}" "${SCRIPT_DIR}/merge_prediction_shards.py" \
  --annotations "${ANNOTATIONS}" --shards "${EXP_ROOT}"/generated/train_stage1_shards/part_*.jsonl \
  --output "${EXP_ROOT}/generated/train_stage1_evidence.jsonl"
"${PYTHON_BIN}" "${SCRIPT_DIR}/validate_two_stage_predictions.py" \
  --annotations "${ANNOTATIONS}" --predictions "${EXP_ROOT}/generated/train_stage1_evidence.jsonl" \
  --mode evidence --route a --output "${EXP_ROOT}/audits/train_stage1_generated_evidence.json"

"${PYTHON_BIN}" "${SCRIPT_DIR}/build_training_manifests.py" \
  --annotations "${ANNOTATIONS}" --experiment-root "${EXP_ROOT}" --route a \
  --image-root "${FRAME_ROOT}" \
  --stage stage2 --evidence-predictions "${EXP_ROOT}/generated/train_stage1_evidence.jsonl" \
  --output-dir "${EXP_ROOT}/configs/route_a"
"${PYTHON_BIN}" "${SCRIPT_DIR}/validate_manifests.py" \
  --experiment-root "${EXP_ROOT}" --stage2 "${EXP_ROOT}/configs/route_a/stage2.json" \
  --expected-rows "${TRAIN_ROWS}"

run_stage route_a_stage2 "${EXP_ROOT}/configs/route_a/stage2.json" \
  "${EXP_ROOT}/route_a/llava-lora-stage2-full" "${STAGE2_LR}" 29724
"${PYTHON_BIN}" "${SCRIPT_DIR}/validate_training_run.py" --run-dir "${EXP_ROOT}/route_a/llava-lora-stage2-full"
date -Iseconds > "${EXP_ROOT}/ROUTE_A_TRAINING_COMPLETE"
printf 'Completed Route A training for %s rows\n' "${TRAIN_ROWS}"
