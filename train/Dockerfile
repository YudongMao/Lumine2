ARG BASE_IMAGE=lumine2-sash-sm90:v1
FROM ${BASE_IMAGE} AS train

ARG PIP_INDEX_URL=https://pypi.org/simple
ARG MS_SWIFT_VERSION=4.6.2

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Lock the already-compiled CUDA/SASH core packages so installing ms-swift
# never overwrites PyTorch cu130, FLA, causal-conv1d, flash-attn, FA3, or transformers.
# Use umask 022 (never recursive chmod over existing /opt/venv) to avoid overlayfs copy-up.
RUN set -eu; \
    umask 022; \
    export PIP_INDEX_URL="${PIP_INDEX_URL}"; \
    /opt/venv/bin/python -m pip list --format=freeze \
      | grep -iE '^(torch|torchvision|triton|transformers|tokenizers|flash[-_]linear[-_]attention|fla[-_]core|causal[-_]conv1d|flash[-_]attn|flash[-_]attn[-_]3|safetensors|pillow|einops|huggingface[-_]hub|nvidia[-_]|cuda[-_])==' \
      > /tmp/sash-core.constraints; \
    cat /tmp/sash-core.constraints; \
    /opt/venv/bin/python -m pip install \
      --constraint /tmp/sash-core.constraints \
      "ms-swift==${MS_SWIFT_VERSION}" \
      "qwen-vl-utils>=0.0.14" \
      "peft>=0.15,<0.23" \
      "accelerate" \
      "datasets>=4.0,<4.8.5" \
      "tensorboard" \
      "tilelang"; \
    /opt/venv/bin/python -m pip check; \
    find /opt/venv -type d ! -perm -o+rx -exec chmod a+rx {} +; \
    find /opt/venv -type f ! -perm -o+r -exec chmod a+r {} +; \
    rm -f /tmp/sash-core.constraints && rm -rf /root/.cache

# Build-time CPU-only import & version-stability check
RUN --mount=type=bind,source=server/sash,target=/tmp/check-sash/sash,readonly \
    PYTHONPATH=/tmp/check-sash ATTENTION_BACKEND=fa3 \
    /opt/venv/bin/python -c 'import torch, transformers, swift, peft, accelerate, qwen_vl_utils, fla, tilelang, causal_conv1d, flash_attn, flash_attn_interface; \
    assert transformers.__version__ == "5.14.1", transformers.__version__; \
    print("TRAIN_ENV_OK:", torch.__version__, transformers.__version__, swift.__version__, peft.__version__, tilelang.__version__)' && \
    PYTHONPATH=/tmp/check-sash ATTENTION_BACKEND=fa3 \
    /opt/venv/bin/python -m sash.check_install --imports-only

WORKDIR /workspace
