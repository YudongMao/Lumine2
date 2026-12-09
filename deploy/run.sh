#!/usr/bin/env bash
# Host launcher for the containerized Lumine2 SASH server (Linux SM90).
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
cd "$SCRIPT_DIR"

if [[ -f "$SCRIPT_DIR/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/.env"
    set +a
fi

export L2_UID="${L2_UID:-$(id -u)}"
export L2_GID="${L2_GID:-$(id -g)}"
compose=(docker compose --project-name lumine2 -f "$SCRIPT_DIR/compose.yaml")

ensure_runtime_dirs() {
    mkdir -p \
        "$REPO_ROOT/models" \
        "$REPO_ROOT/.runtime/home" \
        "$REPO_ROOT/.runtime/logs" \
        "$REPO_ROOT/.runtime/cache/xdg" \
        "$REPO_ROOT/.runtime/cache/huggingface" \
        "$REPO_ROOT/.runtime/cache/torch-extensions" \
        "$REPO_ROOT/.runtime/cache/triton" \
        "$REPO_ROOT/.runtime/cache/cuda" \
        "$REPO_ROOT/.runtime/cache/inductor" \
        "$REPO_ROOT/.runtime/cache/tmp"
}

check_host_mem() {
    local avail_kb
    avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
    (( avail_kb >= 32 * 1024 * 1024 )) || {
        echo "Host MemAvailable ($((avail_kb / 1024 / 1024)) GiB) < 32 GiB safety threshold." >&2
        exit 1
    }
}

check_gpu_free() {
    local min_mib=$1
    local free_mib
    free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | head -n1 | tr -d '[:space:]')
    (( free_mib >= min_mib )) || {
        echo "GPU 0 free memory (${free_mib} MiB) < ${min_mib} MiB safety threshold." >&2
        exit 1
    }
}

case "${1:-help}" in
    status)
        df -h / "$REPO_ROOT" "$(docker info --format '{{.DockerRootDir}}')"
        free -h
        nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv
        "${compose[@]}" ps --all
        ;;
    build)
        check_host_mem
        storage="$(docker info --format '{{.DockerRootDir}}')"
        avail=$(df -B1 --output=avail "$storage" | awk 'NR==2 {print $1}')
        if docker image inspect "${L2_CUDA_IMAGE:-nvidia/cuda:13.0.0-devel-ubuntu24.04}" >/dev/null 2>&1; then
            budget=$((8 * 1024**3))
        else
            budget=$((18 * 1024**3))
        fi
        (( avail >= 20 * 1024**3 + budget )) || {
            echo "Insufficient disk free in $storage to keep 20 GiB reserve during Docker build." >&2
            exit 1
        }
        "${compose[@]}" build --memory 32g server
        ;;
    weights)
        ensure_runtime_dirs
        "${compose[@]}" run --rm --no-deps checkpoint
        ;;
    check-weights)
        ensure_runtime_dirs
        "${compose[@]}" run --rm --no-deps checkpoint --verify
        ;;
    smoke)
        ensure_runtime_dirs
        check_host_mem
        check_gpu_free $((28 * 1024))
        "${compose[@]}" run --rm --no-deps -T server smoke
        ;;
    start)
        ensure_runtime_dirs
        check_host_mem
        check_gpu_free $((42 * 1024))
        "${compose[@]}" up -d --no-build --no-deps server
        ;;
    health)
        curl -fsS --noproxy '*' http://127.0.0.1:18100/health
        echo ""
        ;;
    logs)
        "${compose[@]}" logs --tail=100 server
        ;;
    stop)
        "${compose[@]}" stop server
        ;;
    *)
        echo "Usage: bash deploy/run.sh {status|build|weights|check-weights|smoke|start|health|logs|stop}"
        ;;
esac
