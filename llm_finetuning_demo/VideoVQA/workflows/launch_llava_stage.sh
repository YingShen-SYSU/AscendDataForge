#!/usr/bin/env bash
set -euo pipefail

: "${EXP_ROOT:?}"
: "${LLAVA_REPO:?}"
: "${MODEL_PATH:?}"
: "${SIGLIP_PATH:?}"
: "${IMAGE_ROOT:?}"
: "${VIDEOESPRESSO_CODE_ROOT:?}"
: "${DATA_JSON:?}"
: "${OUTPUT_DIR:?}"
: "${LEARNING_RATE:?}"

PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_IDS="${GPU_IDS:-2,3,4,5}"
EPOCHS="${EPOCHS:-1}"
MAX_STEPS="${MAX_STEPS:--1}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
SAVE_STRATEGY="${SAVE_STRATEGY:-epoch}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-scripts/zero3.json}"
WORLD_SIZE="${WORLD_SIZE:-4}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.1}"
MODEL_MAX_LENGTH="${MODEL_MAX_LENGTH:-6144}"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${LLAVA_REPO}:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# LLaVA-NeXT's builder routes every absolute path to CLIP before checking the
# SigLIP family name. Apply the pinned, idempotent local-path routing fix.
"${PYTHON_BIN}" "${VIDEOESPRESSO_CODE_ROOT}/patch_llava_vision_builder.py" \
  --llava-repo "${LLAVA_REPO}"

# The released LLaVA config stores the Hub id for SigLIP. Model construction
# reads it before the CLI vision_tower override, so bind the verified local
# tower in the experiment-local checkpoint config and preserve the upstream file.
"${PYTHON_BIN}" "${VIDEOESPRESSO_CODE_ROOT}/prepare_local_model_config.py" \
  --model-dir "${MODEL_PATH}" \
  --vision-tower "${SIGLIP_PATH}"

cd "${LLAVA_REPO}"
CUDA_VISIBLE_DEVICES="${GPU_IDS}" "${PYTHON_BIN}" -m torch.distributed.run --nproc_per_node="${WORLD_SIZE}" --master_port="${MASTER_PORT:-29621}" \
  llava/train/train_mem.py \
  --deepspeed "${DEEPSPEED_CONFIG}" \
  --model_name_or_path "${MODEL_PATH}" \
  --version qwen_1_5 \
  --data_path "${DATA_JSON}" \
  --image_folder "${IMAGE_ROOT}" \
  --vision_tower "${SIGLIP_PATH}" \
  --mm_tunable_parts mm_language_model \
  --mm_projector_type mlp2x_gelu \
  --mm_vision_select_layer -2 \
  --mm_use_im_start_end False \
  --mm_use_im_patch_token False \
  --image_aspect_ratio pad \
  --mm_patch_merge_type spatial_unpad \
  --lora_enable True \
  --lora_r "${LORA_R}" \
  --lora_alpha "${LORA_ALPHA}" \
  --lora_dropout "${LORA_DROPOUT}" \
  --bf16 True \
  --tf32 True \
  --output_dir "${OUTPUT_DIR}" \
  --num_train_epochs "${EPOCHS}" \
  --max_steps "${MAX_STEPS}" \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps "${GRAD_ACCUM}" \
  --evaluation_strategy no \
  --save_strategy "${SAVE_STRATEGY}" \
  --save_total_limit 1 \
  --learning_rate "${LEARNING_RATE}" \
  --weight_decay 0.02 \
  --warmup_ratio 0.03 \
  --lr_scheduler_type cosine \
  --logging_steps 1 \
  --model_max_length "${MODEL_MAX_LENGTH}" \
  --gradient_checkpointing True \
  --lazy_preprocess True \
  --dataloader_num_workers 4 \
  --report_to none \
  --attn_implementation flash_attention_2
