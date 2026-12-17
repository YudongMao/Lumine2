#!/usr/bin/env bash
# Stage 2 skeleton: Adaptive Thinking & SASH-aligned Reasoning LoRA (Lumine 2 §5.2).
# Vision encoder is frozen while aligner and LLM are updated; episodic history turns
# in the dataset JSONL should carry `"loss": false` and recent turns `"loss": true`.
set -euo pipefail

DATASET="${1:?Usage: stage2_reasoning.sh <dataset.jsonl> [extra swift sft args...]}"
shift

export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-2048}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

MODEL_DIR="${MODEL_PATH:-/models}"
OUTPUT_DIR="${OUTPUT_DIR:-/runtime/train/outputs/stage2_reasoning}"
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LEARNING_RATE="${LEARNING_RATE:-5e-5}"
MAX_LENGTH="${MAX_LENGTH:-8192}"
NUM_EPOCHS="${NUM_EPOCHS:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"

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
    --freeze_vit true \
    --freeze_aligner false \
    --target_modules all-linear \
    --lora_rank "${LORA_RANK}" \
    --lora_alpha "${LORA_ALPHA}" \
    --learning_rate "${LEARNING_RATE}" \
    --lr_scheduler_type cosine_with_min_lr \
    --lr_scheduler_kwargs '{"min_lr": 1e-6}' \
    --warmup_ratio 0.05 \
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
