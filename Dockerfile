# syntax=docker/dockerfile:1.7
#
# Runpod Load-Balanced serverless image for splifft inference.
#
# Models are baked from a HOST CACHE via a named BuildKit build-context, so the
# build never touches the network for model artifacts. The base image already
# ships torch + torchaudio, which is why we install splifft's pyproject extras
# with their torch>=... constraint already satisfied (pip leaves it alone).
#
# Build:
#   docker buildx build \
#     --build-context hostcache=$HOME/.cache/splifft \
#     --build-arg SPLIFFT_MODEL_IDS=bs_roformer-unwa-hyperace_v2_vocals \
#     -t splifft-runpod .

FROM pytorch/pytorch:2.10.0-cuda12.6-cudnn9-runtime

ARG SPLIFFT_MODEL_IDS
# PyPI mirror used by every pip invocation. Defaults to an Aliyun mirror for
# faster pulls in CN/APAC networks; override with
# --build-arg PIP_INDEX_URL=https://pypi.org/simple/ to go back to canonical
# PyPI, or point at any other PEP 503-compatible mirror.
ARG PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    PIP_INDEX_URL=${PIP_INDEX_URL} \
    SPLIFFT_BAKED_ROOT=/opt/splifft/models \
    SPLIFFT_BAKED_MANIFEST=/opt/splifft/baked.json \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN apt-get update && \
    apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/

# torchcodec binds to torch's ABI; pin minor (known good with torch 2.10).
# We use the CPU-variant wheel from PyPI (no --index-url) deliberately: the
# cu126 wheel hard-dlopens libnppicc.so.12 at import time, which ships only
# in the CUDA -devel base image, not the -runtime one we use. splifft uses
# torchcodec for AUDIO only; audio codec work runs on CPU via FFmpeg either
# way, so the CPU wheel is functionally equivalent here and keeps the image
# small. Torch itself stays CUDA-enabled. Installing first means splifft's
# looser `torchcodec>=0.5` sees it already satisfied.
RUN pip install --break-system-packages "torchcodec==0.10.*" \
    && pip install --break-system-packages ".[config,inference,server]"

COPY scripts/bake_manifest.py /opt/splifft/bake_manifest.py

# Bind-mount the host cache for the bake step only: contents never enter an
# image layer, so the final image is minimal.
RUN --mount=type=bind,from=hostcache,target=/hostcache,readonly \
    python /opt/splifft/bake_manifest.py \
    --ids "${SPLIFFT_MODEL_IDS}" \
    --src /hostcache \
    --dst "${SPLIFFT_BAKED_ROOT}" \
    --manifest "${SPLIFFT_BAKED_MANIFEST}"

EXPOSE 8000
# We intentionally do NOT set --limit-concurrency: that flag causes uvicorn
# to 503 excess requests immediately instead of queueing them, which stomps
# lightweight endpoints like /ping and /v1/models. Serialization of the
# GPU-bound /v1/infer path is handled inside the app by `EnginePool.use`.
CMD ["uvicorn", "splifft.server:app", \
    "--host", "0.0.0.0", "--port", "8000"]
