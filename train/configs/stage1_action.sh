#!/usr/bin/env bash
# Stage 1 skeleton: Instant / Action-BC LoRA (aligned with Lumine 2 §5.1).
# Data path is required as $1; hyperparameters are env-overridable and extra swift args can follow.
set -euo pipefail

DATASET="${1:?Usage: stage1_action.sh <dataset.jsonl> [extra swift sft args...]}"
shift

export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-2048}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

MODEL_DIR="${MODEL_PATH:-/models}"
OUTPUT_DIR="${OUTPUT_DIR:-/runtime/train/outputs/stage1_action}"
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
MAX_LENGTH="${MAX_LENGTH:-8192}"
NUM_EPOCHS="${NUM_EPOCHS:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
FREEZE_VIT="${FREEZE_VIT:-true}"
FREEZE_ALIGNER="${FREEZE_ALIGNER:-false}"

exec /opt/venv/bin/swift sft \
    --model "${MODEL_DIR}" \
    --model_type qwen3_5 \
    --template qwen3_5 \
    --tuner_type lora \
    --dataset "${DATASET}" \
    --torch_dtype bfloat16 \
    --attn_impl flash_attention_2 \
    --add_non_thinking_prefix false \
    --loss_scale default \
    --disable_ignore_empty_think true \
    --freeze_llm false \
    --freeze_vit "${FREEZE_VIT}" \
    --freeze_aligner "${FREEZE_ALIGNER}" \
    --target_modules all-linear \
    --lora_rank "${LORA_RANK}" \
    --lora_alpha "${LORA_ALPHA}" \
    --learning_rate "${LEARNING_RATE}" \
    --lr_scheduler_type constant_with_warmup \
    --warmup_ratio 0.03 \
    --weight_decay 0.01 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --max_grad_norm 1.0 \
    --num_train_epochs "${NUM_EPOCHS}" \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --gradient_checkpointing true \
    --max_length "${MAX_LENGTH}" \
    --dataloader_num_workers 2 \
    --dataset_num_proc 2 \
    --logging_steps 5 \
    --save_steps 100 \
    --save_total_limit 2 \
    --report_to tensorboard \
    --output_dir "${OUTPUT_DIR}" \
    "$@"
