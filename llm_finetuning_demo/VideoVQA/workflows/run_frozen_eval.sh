#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: run_frozen_eval.sh \
  --experiment-root PATH --annotations PATH --image-root PATH \
  --base-model PATH --vision-tower PATH [options]

Options:
  --eval-name NAME              Output namespace (default: frozen_eval)
  --gpus CSV                    GPU IDs (default: 2,3,4,5)
  --python PATH                 Python executable
  --route-a-stage1 PATH         Run Route A evidence with this adapter
  --route-a-stage2 PATH         Run Route A answer with this adapter
  --skip-base                   Do not run the direct Base branch
  --dry-run                     Validate paths and print the derived row/shard plan

The annotation row count is read at runtime. There are no 1k/5k code paths.
EOF
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN=/data/wenjt/conda_envs/videoespresso-llava/bin/python
EVAL_NAME=frozen_eval
GPU_CSV=2,3,4,5
RUN_BASE=1
DRY_RUN=0
EXP_ROOT=
ANNOTATIONS=
IMAGE_ROOT=
MODEL_PATH=
VISION_TOWER=
ROUTE_A_STAGE1=
ROUTE_A_STAGE2=

while (( $# )); do
  case "$1" in
    --experiment-root) EXP_ROOT="$2"; shift 2 ;;
    --annotations) ANNOTATIONS="$2"; shift 2 ;;
    --image-root) IMAGE_ROOT="$2"; shift 2 ;;
    --base-model) MODEL_PATH="$2"; shift 2 ;;
    --vision-tower) VISION_TOWER="$2"; shift 2 ;;
    --eval-name) EVAL_NAME="$2"; shift 2 ;;
    --gpus) GPU_CSV="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --route-a-stage1) ROUTE_A_STAGE1="$2"; shift 2 ;;
    --route-a-stage2) ROUTE_A_STAGE2="$2"; shift 2 ;;
    --skip-base) RUN_BASE=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

for value_name in EXP_ROOT ANNOTATIONS IMAGE_ROOT MODEL_PATH VISION_TOWER; do
  [[ -n "${!value_name}" ]] || { echo "missing required value: ${value_name}" >&2; exit 3; }
done
for path in "${ANNOTATIONS}" "${IMAGE_ROOT}" "${MODEL_PATH}" "${VISION_TOWER}"; do
  [[ -e "${path}" ]] || { echo "missing input: ${path}" >&2; exit 4; }
done
if [[ -n "${ROUTE_A_STAGE1}" || -n "${ROUTE_A_STAGE2}" ]]; then
  [[ -n "${ROUTE_A_STAGE1}" && -n "${ROUTE_A_STAGE2}" ]] || {
    echo "Route A requires both --route-a-stage1 and --route-a-stage2" >&2
    exit 5
  }
  [[ -d "${ROUTE_A_STAGE1}" && -d "${ROUTE_A_STAGE2}" ]] || {
    echo "Route A adapter directory missing" >&2
    exit 6
  }
fi
if (( RUN_BASE == 0 )) && [[ -z "${ROUTE_A_STAGE1}" ]]; then
  echo "nothing to run" >&2
  exit 7
fi

IFS=',' read -r -a GPUS <<< "${GPU_CSV}"
(( ${#GPUS[@]} > 0 )) || { echo "--gpus must not be empty" >&2; exit 8; }
ROW_COUNT="$(${PYTHON_BIN} - "${ANNOTATIONS}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if path.suffix == ".json":
    rows = json.loads(path.read_text(encoding="utf-8"))
else:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
if not isinstance(rows, list) or not rows:
    raise SystemExit("annotations must contain a non-empty list")
print(len(rows))
PY
)"

if (( DRY_RUN )); then
  printf 'rows=%s shards=%s base=%s route_a=%s\n' \
    "${ROW_COUNT}" "${#GPUS[@]}" "${RUN_BASE}" "$([[ -n "${ROUTE_A_STAGE1}" ]] && echo 1 || echo 0)"
  for (( shard=0; shard<${#GPUS[@]}; shard++ )); do
    printf 'shard=%s gpu=%s start=%s end=%s\n' "${shard}" "${GPUS[$shard]}" \
      "$(( ROW_COUNT * shard / ${#GPUS[@]} ))" "$(( ROW_COUNT * (shard + 1) / ${#GPUS[@]} ))"
  done
  exit 0
fi

EVAL_ROOT="${EXP_ROOT}/eval/${EVAL_NAME}"
AUDIT_ROOT="${EXP_ROOT}/audits/${EVAL_NAME}"
LOG_ROOT="${EXP_ROOT}/logs/${EVAL_NAME}"
COMPLETE_MARKER="${EVAL_ROOT}/COMPLETE"
[[ ! -e "${COMPLETE_MARKER}" ]] || { echo "evaluation already complete: ${COMPLETE_MARKER}" >&2; exit 9; }
mkdir -p "${EVAL_ROOT}/shards" "${AUDIT_ROOT}" "${LOG_ROOT}"

for gpu in "${GPUS[@]}"; do
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${gpu}")"
  (( used < 500 )) || { echo "GPU ${gpu} not free: ${used} MiB" >&2; exit 10; }
done

run_sharded() {
  local prefix="$1" mode="$2" adapter="$3" evidence="$4" answer_context="$5"
  local pids=()
  local shard_count="${#GPUS[@]}"
  for (( shard=0; shard<shard_count; shard++ )); do
    local start=$(( ROW_COUNT * shard / shard_count ))
    local end=$(( ROW_COUNT * (shard + 1) / shard_count ))
    local gpu="${GPUS[$shard]}"
    local output="${EVAL_ROOT}/shards/${prefix}_${shard}.jsonl"
    if [[ -s "${output}" ]]; then
      echo "Reusing existing shard: ${output}"
      continue
    fi
    [[ ! -e "${output}" ]] || { echo "refusing to overwrite empty ${output}" >&2; exit 11; }
    local args=(
      --annotations "${ANNOTATIONS}" --base-model "${MODEL_PATH}" --vision-tower "${VISION_TOWER}"
      --route a --image-root "${IMAGE_ROOT}" --mode "${mode}"
      --start-index "${start}" --end-index "${end}" --output "${output}"
    )
    [[ "${adapter}" == none ]] || args+=(--adapter "${adapter}")
    [[ "${evidence}" == none ]] || args+=(--evidence-predictions "${evidence}")
    [[ "${answer_context}" != direct ]] || args+=(--direct-answer)
    CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" "${SCRIPT_DIR}/run_llava_two_stage_inference.py" "${args[@]}" \
      > "${LOG_ROOT}/${prefix}_${shard}.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "${pid}"; done
  "${PYTHON_BIN}" "${SCRIPT_DIR}/merge_prediction_shards.py" \
    --annotations "${ANNOTATIONS}" --shards "${EVAL_ROOT}"/shards/${prefix}_*.jsonl \
    --output "${EVAL_ROOT}/${prefix}.jsonl"
  local validate_args=(
    --annotations "${ANNOTATIONS}" --predictions "${EVAL_ROOT}/${prefix}.jsonl"
    --mode "${mode}" --route a --output "${AUDIT_ROOT}/${prefix}.json"
  )
  [[ "${answer_context}" == none ]] || validate_args+=(--answer-context "${answer_context}")
  "${PYTHON_BIN}" "${SCRIPT_DIR}/validate_two_stage_predictions.py" "${validate_args[@]}"
}

(( RUN_BASE == 0 )) || run_sharded base_direct_answer answer none none direct
if [[ -n "${ROUTE_A_STAGE1}" ]]; then
  run_sharded route_a_evidence evidence "${ROUTE_A_STAGE1}" none none
  run_sharded route_a_answer answer "${ROUTE_A_STAGE2}" "${EVAL_ROOT}/route_a_evidence.jsonl" evidence_assisted
fi

date -Iseconds > "${COMPLETE_MARKER}"
printf 'Completed %s rows in %s\n' "${ROW_COUNT}" "${EVAL_ROOT}"
