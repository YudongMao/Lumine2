#!/usr/bin/env bash
# End-to-end synthetic dry-run inside the training container:
#   check_template -> 2-step Stage-2 LoRA -> merge_for_sash (+15 mtp.*) -> SASH load_weights -> cleanup
set -euo pipefail

WORK="/runtime/train/dry-run"
cleanup() {
    rm -rf "$WORK"
}
trap cleanup EXIT

rm -rf "$WORK"
mkdir -p "$WORK"

echo "=== [1/5] Template & loss-mask audit ==="
/opt/venv/bin/python /workspace/train/scripts/check_template.py

echo "=== [2/5] Generate 2 synthetic 720p Stage-2 samples ==="
/opt/venv/bin/python /workspace/train/scripts/make_dummy_dataset.py --out "$WORK/data"

echo "=== [3/5] 2-step LoRA SFT (freeze_vit=true, freeze_aligner=false) ==="
OUTPUT_DIR="$WORK/lora" \
LORA_RANK=8 \
LORA_ALPHA=16 \
MAX_LENGTH=4096 \
GRAD_ACCUM=1 \
bash /workspace/train/configs/stage2_reasoning.sh "$WORK/data/dummy.jsonl" \
    --max_steps 2 \
    --save_steps 2 \
    --logging_steps 1 \
    --dataloader_num_workers 0 \
    --dataset_num_proc 1 \
    --report_to none

CKPT_DIR=$(find "$WORK/lora" -maxdepth 2 -type d -name 'checkpoint-*' | sort | tail -n 1)
if [[ -z "$CKPT_DIR" ]]; then
    echo "ERROR: No checkpoint-* directory produced under $WORK/lora" >&2
    exit 1
fi
echo "[dry-run] Found LoRA checkpoint: $CKPT_DIR"

echo "=== [4/5] Merge LoRA to BF16 + restore 15 mtp.* tensors + parity audit ==="
/opt/venv/bin/python /workspace/train/scripts/merge_for_sash.py \
    --base /models \
    --adapter "$CKPT_DIR" \
    --output "$WORK/merged" \
    --force

echo "=== [5/5] Verify SASH SM90 engine loads merged checkpoint ==="
/opt/venv/bin/python /workspace/train/scripts/verify_sash_load.py "$WORK/merged"

echo "DRY_RUN_E2E_PASSED"
