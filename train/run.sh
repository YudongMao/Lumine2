#!/usr/bin/env bash
# Host launcher for the Lumine2 ms-swift training stack (single-GPU H20 SM90).
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
cd "$SCRIPT_DIR"

if [[ -f "$REPO_ROOT/deploy/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$REPO_ROOT/deploy/.env"
    set +a
fi

export L2_UID="${L2_UID:-$(id -u)}"
export L2_GID="${L2_GID:-$(id -g)}"
compose=(docker compose --project-name lumine2-train -f "$SCRIPT_DIR/compose.yaml")

ensure_runtime_dirs() {
    mkdir -p \
        "$REPO_ROOT/.runtime/train/home" \
        "$REPO_ROOT/.runtime/train/logs" \
        "$REPO_ROOT/.runtime/train/outputs" \
        "$REPO_ROOT/.runtime/train/merged" \
        "$REPO_ROOT/.runtime/train/cache/modelscope" \
        "$REPO_ROOT/.runtime/train/cache/huggingface" \
        "$REPO_ROOT/.runtime/train/cache/xdg" \
        "$REPO_ROOT/.runtime/train/cache/torch-extensions" \
        "$REPO_ROOT/.runtime/train/cache/triton" \
        "$REPO_ROOT/.runtime/train/cache/cuda" \
        "$REPO_ROOT/.runtime/train/cache/inductor" \
        "$REPO_ROOT/.runtime/train/cache/tmp"
}

check_host_mem() {
    local avail_kb
    avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
    (( avail_kb >= 32 * 1024 * 1024 )) || {
        echo "Host MemAvailable ($((avail_kb / 1024 / 1024)) GiB) < 32 GiB safety threshold." >&2
        exit 1
    }
}

check_disk_free() {
    local min_gib=$1
    local target=$2
    local avail_b
    avail_b=$(df -B1 --output=avail "$target" | awk 'NR==2 {print $1}')
    (( avail_b >= min_gib * 1024**3 )) || {
        echo "Free disk on $target ($((avail_b / 1024**3)) GiB) < ${min_gib} GiB threshold." >&2
        exit 1
    }
}

check_sash_stopped_and_gpu() {
    if curl -fsS --noproxy '*' --max-time 2 http://127.0.0.1:18100/health >/dev/null 2>&1; then
        echo "Online SASH server is still listening on 127.0.0.1:18100. Run 'bash deploy/run.sh stop' before GPU training." >&2
        exit 1
    fi
    if docker ps --format '{{.Names}}' | grep -qx 'lumine2-server-1'; then
        echo "Container lumine2-server-1 is still running. Run 'bash deploy/run.sh stop' before GPU training." >&2
        exit 1
    fi
    local free_mib
    free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | head -n1 | tr -d '[:space:]')
    local min_mib=${TRAIN_MIN_GPU_FREE_MIB:-$((60 * 1024))}
    (( free_mib >= min_mib )) || {
        echo "GPU 0 free memory (${free_mib} MiB) < ${min_mib} MiB threshold." >&2
        exit 1
    }
}

case "${1:-help}" in
    build)
        check_host_mem
        storage="$(docker info --format '{{.DockerRootDir}}')"
        check_disk_free 25 "$storage"
        docker image inspect "${L2_IMAGE:-lumine2-sash-sm90:v1}" >/dev/null 2>&1 || {
            echo "Base inference image ${L2_IMAGE:-lumine2-sash-sm90:v1} not found. Run 'bash deploy/run.sh build' first." >&2
            exit 1
        }
        "${compose[@]}" build --memory 32g trainer
        ;;
    check-template)
        ensure_runtime_dirs
        "${compose[@]}" run --rm --no-deps -T cpu /workspace/train/scripts/check_template.py
        ;;
    train-stage1)
        shift
        [[ $# -ge 1 ]] || { echo "Usage: bash train/run.sh train-stage1 <dataset_in_runtime_or_workspace> [extra swift args...]" >&2; exit 2; }
        ensure_runtime_dirs
        check_host_mem
        check_disk_free 25 "$REPO_ROOT/.runtime"
        check_sash_stopped_and_gpu
        "${compose[@]}" run --rm --no-deps -T trainer bash /workspace/train/configs/stage1_action.sh "$@"
        ;;
    train-stage2)
        shift
        [[ $# -ge 1 ]] || { echo "Usage: bash train/run.sh train-stage2 <dataset_in_runtime_or_workspace> [extra swift args...]" >&2; exit 2; }
        ensure_runtime_dirs
        check_host_mem
        check_disk_free 25 "$REPO_ROOT/.runtime"
        check_sash_stopped_and_gpu
        "${compose[@]}" run --rm --no-deps -T trainer bash /workspace/train/configs/stage2_reasoning.sh "$@"
        ;;
    merge)
        shift
        [[ $# -ge 2 ]] || { echo "Usage: bash train/run.sh merge <lora_checkpoint_dir> <merged_out_dir>" >&2; exit 2; }
        ensure_runtime_dirs
        check_host_mem
        check_disk_free 40 "$REPO_ROOT/.runtime"
        "${compose[@]}" run --rm --no-deps -T cpu /workspace/train/scripts/merge_for_sash.py --adapter "$1" --output "$2"
        ;;
    verify-merged)
        shift
        [[ $# -ge 1 ]] || { echo "Usage: bash train/run.sh verify-merged <merged_model_dir>" >&2; exit 2; }
        ensure_runtime_dirs
        check_host_mem
        check_sash_stopped_and_gpu
        "${compose[@]}" run --rm --no-deps -T trainer /opt/venv/bin/python /workspace/train/scripts/verify_sash_load.py "$1"
        ;;
    dry-run)
        ensure_runtime_dirs
        check_host_mem
        check_disk_free 45 "$REPO_ROOT/.runtime"
        check_sash_stopped_and_gpu
        "${compose[@]}" run --rm --no-deps -T trainer bash /workspace/train/scripts/dry_run.sh
        ;;
    *)
        echo "Usage: bash train/run.sh {build|check-template|dry-run|train-stage1 <jsonl>|train-stage2 <jsonl>|merge <lora> <out>|verify-merged <dir>}"
        ;;
esac
