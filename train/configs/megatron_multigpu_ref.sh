#!/usr/bin/env bash
# Reference template for future multi-GPU clusters (4x/8x H100/H20) matching
# Lumine 2 §5.3: Megatron-SWIFT + 128K packing + TP=4 + multimodal 1-layer MTP (loss weight 0.1).
#
# NOT for the single-GPU 67 GiB H20 box. Requires a separate Megatron environment with:
#   ms-swift>=4.6.2, mcore-bridge>=1.7.0, megatron-core>=0.18,<0.21, transformer-engine>=2.3
# Shares the exact same multi-turn JSONL dataset format (with per-turn `"loss": false/true`).
set -euo pipefail

DATASET="${1:?Usage: megatron_multigpu_ref.sh <dataset.jsonl> [extra megatron sft args...]}"
shift

export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-2048}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

NPROC_PER_NODE="${NPROC_PER_NODE:-8}" \
megatron sft \
    --model "${MODEL_PATH:-/models}" \
    --model_type qwen3_5 \
    --template qwen3_5 \
    --dataset "${DATASET}" \
    --add_non_thinking_prefix false \
    --loss_scale default \
    --disable_ignore_empty_think true \
    --tuner_type full \
    --freeze_llm false \
    --freeze_vit true \
    --freeze_aligner false \
    --tensor_model_parallel_size "${TP_SIZE:-4}" \
    --context_parallel_size "${CP_SIZE:-1}" \
    --sequence_parallel true \
    --packing true \
    --max_length "${MAX_LENGTH:-131072}" \
    --micro_batch_size 1 \
    --global_batch_size "${GLOBAL_BATCH_SIZE:-32}" \
    --bf16 true \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --mtp_num_layers auto \
    --mtp_loss_scaling_factor 0.1 \
    --lr 2e-5 \
    --min_lr 1e-6 \
    --lr_decay_style cosine \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --weight_decay 0.01 \
    --clip_grad 1.0 \
    --save "${OUTPUT_DIR:-/runtime/train/outputs/megatron_stage2}" \
    "$@"
