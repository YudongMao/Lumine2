ARG CUDA_IMAGE=nvidia/cuda:13.0.0-devel-ubuntu24.04

FROM ${CUDA_IMAGE} AS runtime

ARG UBUNTU_MIRROR=https://archive.ubuntu.com/ubuntu
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG PYTHON_MIRROR=https://github.com/astral-sh/python-build-standalone/releases/download
ARG GITHUB_BASE=https://github.com
ARG USE_CN_CONSTRAINTS=0
ARG MAX_JOBS=2
ARG NVCC_THREADS=1
ARG TORCH_CUDA_ARCH_LIST=9.0
ARG FLASH_ATTN_CUDA_ARCHS=90

ENV CUDA_HOME=/usr/local/cuda \
    VENV_DIR=/opt/venv \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_MANAGED_PYTHON=1 \
    UV_NO_CACHE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:/opt/bootstrap/bin:/usr/local/cuda/bin:${PATH}"

# 1. System build tools + uv bootstrap
RUN set -eu; \
    sed -Ei "s#https?://(archive|security).ubuntu.com/ubuntu/?#${UBUNTU_MIRROR%/}/#g" /etc/apt/sources.list.d/ubuntu.sources; \
    rm -f /etc/apt/sources.list.d/cuda-ubuntu*.list; \
    apt-get -o Acquire::Retries=2 update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      build-essential ca-certificates curl git pkg-config python3-venv python3-pil; \
    python3 -m venv /opt/bootstrap; \
    /opt/bootstrap/bin/pip install --no-cache-dir --index-url "${PIP_INDEX_URL}" uv==0.9.18; \
    rm -rf /var/lib/apt/lists/*

# 2. Standalone Python 3.13 virtual environment baked into /opt/venv
RUN set -eu; \
    UV_PYTHON_INSTALL_MIRROR="${PYTHON_MIRROR}" \
    UV_DEFAULT_INDEX="${PIP_INDEX_URL}" \
    /opt/bootstrap/bin/uv venv --python 3.13 --seed /opt/venv; \
    /opt/venv/bin/python -c 'import sys; assert sys.version_info[:2] == (3, 13)'

# 3. Install PyTorch cu130 + server/pyproject.toml dependencies + Hopper FA3.
#    Optional prebuilt wheels in deploy/wheelhouse/ are bind-mounted (no extra image layer).
COPY server/pyproject.toml /tmp/build/pyproject.toml
COPY deploy/cu130-cn.constraints deploy/fa3-wheel.sh /tmp/build/

RUN --mount=type=bind,source=deploy/wheelhouse,target=/tmp/wheelhouse,readonly \
    set -eu; \
    export PIP_INDEX_URL="${PIP_INDEX_URL}"; \
    export MAX_JOBS="${MAX_JOBS}" NVCC_THREADS="${NVCC_THREADS}"; \
    export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS}"; \
    export FLASH_ATTENTION_DISABLE_BACKWARD=TRUE FLASH_ATTENTION_DISABLE_SM80=TRUE; \
    /opt/venv/bin/python -m pip install --upgrade pip setuptools wheel packaging ninja; \
    if [ "${USE_CN_CONSTRAINTS}" = "1" ]; then \
      PIP_CONSTRAINT=/tmp/build/cu130-cn.constraints \
        /opt/venv/bin/python -m pip install 'torch==2.12.0+cu130' 'torchvision==0.27.0+cu130'; \
    else \
      /opt/venv/bin/python -m pip install 'torch==2.12.0' 'torchvision==0.27.0' \
        --index-url https://download.pytorch.org/whl/cu130; \
    fi; \
    /opt/venv/bin/python -c 'import tomllib; d=tomllib.load(open("/tmp/build/pyproject.toml","rb"))["project"]["dependencies"]; print("\n".join(x for x in d if not x.startswith(("torch==", "torchvision=="))))' > /tmp/build/reqs.txt; \
    /opt/venv/bin/python -m pip install --no-build-isolation --find-links /tmp/wheelhouse -r /tmp/build/reqs.txt; \
    if ls /tmp/wheelhouse/flash_attn_3-*.whl >/dev/null 2>&1; then \
      if [ -f /tmp/wheelhouse/SHA256SUMS ]; then \
        (cd /tmp/wheelhouse && sha256sum --check SHA256SUMS); \
      fi; \
      /opt/venv/bin/python -m pip install --no-deps /tmp/wheelhouse/flash_attn_3-*.whl; \
    else \
      GITHUB_BASE="${GITHUB_BASE}" FA3_WORK=/tmp/fa3-build bash /tmp/build/fa3-wheel.sh; \
      /opt/venv/bin/python -m pip install --no-deps /tmp/fa3-build/wheels/flash_attn_3-*.whl; \
      rm -rf /tmp/fa3-build; \
    fi; \
    /opt/venv/bin/python -m pip check; \
    chmod -R a+rX /opt/venv /opt/python /opt/bootstrap; \
    rm -rf /tmp/build /root/.cache

# 4. Build-time import verification (no GPU required)
RUN --mount=type=bind,source=server/sash,target=/tmp/check-sash/sash,readonly \
    PYTHONPATH=/tmp/check-sash ATTENTION_BACKEND=fa3 \
    /opt/venv/bin/python -m sash.check_install --imports-only

WORKDIR /workspace

FROM runtime AS release
COPY server /workspace/server
COPY deploy /workspace/deploy
RUN /opt/venv/bin/python -m pip install --no-deps --no-build-isolation /workspace/server && \
    chmod -R a+rX /workspace /opt/venv
