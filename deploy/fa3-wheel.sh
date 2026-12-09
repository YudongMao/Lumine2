#!/usr/bin/env bash
# Offline Hopper FA3 (v2.8.3) wheel builder using the image's native CUDA 13 NVCC.
set -euo pipefail
work=${FA3_WORK:-/tmp/fa3-build}
venv_dir=${VENV_DIR:-/opt/venv}
mkdir -p "$work"
cd "$work"
exec 8>.wheel.lock
flock 8
if [[ -f wheels/SHA256SUMS ]] && (cd wheels && sha256sum --check SHA256SUMS); then exit 0; fi
export HOME="$work/home" TMPDIR="$work/tmp" PATH="$venv_dir/bin:$PATH"
mkdir -p "$HOME" "$TMPDIR" wheels
commit=060c9188beec3a8b62b33a3bfa6d5d2d44975fab
export GIT_HTTP_LOW_SPEED_LIMIT=1024 GIT_HTTP_LOW_SPEED_TIME=45
if [[ -n "${GITHUB_BASE:-}" ]]; then
    export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0="url.${GITHUB_BASE%/}/.insteadOf"
    export GIT_CONFIG_VALUE_0=https://github.com/
fi
if [[ ! -d src/.git ]]; then
    git clone --single-branch --depth 1 --branch v2.8.3 --no-recurse-submodules \
        https://github.com/Dao-AILab/flash-attention.git src
fi
test "$(git -C src rev-parse HEAD)" = "$commit"
git -C src submodule update --init --depth 1 csrc/cutlass
test "$(git -C src/csrc/cutlass rev-parse HEAD)" = "dc4817921edda44a549197ff3a9dcf5df0636e7b"
# On CUDA 13, upstream's automatic nvcc 12.6 download is incompatible with
# its CUDA 13 CCCL headers. Use upstream's offline-build switch and supply
# the real image compiler at its documented vendored tool location.
export FLASH_ATTENTION_OFFLINE_BUILD=TRUE
vendor=src/third_party/nvidia/backend
if [[ -d "$vendor" && ! -f "$vendor/.lumine-native" ]]; then
    test -z "$(git -C src ls-files third_party/nvidia/backend)"
    mv "$vendor" "$(mktemp -d "$TMPDIR/legacy.XXXXXX")/backend"
fi
mkdir -p "$vendor/bin"
printf '#!/bin/sh\nexec /usr/local/cuda/bin/nvcc "$@"\n' > "$vendor/bin/nvcc"
chmod 755 "$vendor/bin/nvcc"
touch "$vendor/.lumine-native"
export MAX_JOBS=${MAX_JOBS:-1} NVCC_THREADS=${NVCC_THREADS:-1} TORCH_CUDA_ARCH_LIST=9.0
export CPATH="/usr/local/cuda/include/cccl${CPATH:+:$CPATH}"
export FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTENTION_DISABLE_BACKWARD=TRUE FLASH_ATTENTION_DISABLE_SM80=TRUE
# The released SASH server calls FA3 with BF16 tensors of head dimension 72
# (rounded up to 96) or 256, without softcap or an FA3 paged block table.
# Keep split, append-KV, grouped-query kernels and the engine's *own* FP8 KV.
export FLASH_ATTENTION_DISABLE_FP16=TRUE FLASH_ATTENTION_DISABLE_SOFTCAP=TRUE FLASH_ATTENTION_DISABLE_PAGEDKV=TRUE
export FLASH_ATTENTION_DISABLE_HDIM64=TRUE FLASH_ATTENTION_DISABLE_HDIM128=TRUE FLASH_ATTENTION_DISABLE_HDIM192=TRUE
python -m pip wheel --no-build-isolation --no-deps --no-cache-dir -v --wheel-dir "$work/wheels" "$work/src/hopper"
cd "$work/wheels"
sha256sum flash_attn_3-*.whl > sha256.tmp
mv sha256.tmp SHA256SUMS
