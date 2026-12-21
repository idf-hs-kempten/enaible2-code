# enaible2 inference: x86 workstation image (NVIDIA GPU, CUDA 12.8 wheels).
#
# Build (online, once):   docker build --build-context core=../core \
#                             --build-arg STATION_VERSION=1.0.0 -t enaible2-inference:1.0.0 .
#                         (or: STATION_VERSION=1.0.0 docker compose build)
# Run   (offline):        see docs/DEPLOYMENT.md; nothing is fetched at runtime.
#
# Everything is pinned: the base image by tag, uv by version, every Python package by
# uv.lock (`uv sync --frozen`), torch/torchvision 2.8.0/0.23.0 from the cu128 index as
# recorded in the lock. The torch wheels bundle their CUDA runtime, so the base image only
# has to carry the driver interface; the host provides the driver (nvidia-container-toolkit).

FROM nvidia/cuda:12.8.1-base-ubuntu24.04

ARG STATION_VERSION=dev
ARG UID=10001
ARG GID=10001

LABEL org.opencontainers.image.title="enaible2-inference" \
      org.opencontainers.image.version="${STATION_VERSION}" \
      org.opencontainers.image.description="enaible2 station inference: SAM3 + classifier + evidence pool"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PYTHON=/usr/bin/python3.12 \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv ca-certificates libgomp1 git \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12.1 /uv /bin/uv

# The core sits next to the app at the path uv.lock records for it (../core). The SAM3
# source is not part of it: fetch_sam3.sh clones facebookresearch/sam3 at the commit the
# core is tested with (enaible2_core.sam3.source.PINNED_COMMIT). SAM3 is licensed by Meta
# under the SAM License. Model weights are never part of the image.
COPY --from=core pyproject.toml README.md /core/
COPY --from=core src /core/src
COPY --from=core scripts/fetch_sam3.sh /core/scripts/
RUN /core/scripts/fetch_sam3.sh /core/third_party/sam3 && rm -rf /core/third_party/sam3/.git
ENV ENAIBLE2_SAM3_SRC=/core/third_party/sam3

WORKDIR /app
# Dependencies first (cached layer), then the project itself.
COPY pyproject.toml uv.lock README.md /app/
RUN uv sync --frozen --no-dev --extra local --no-install-project
COPY inference/ /app/inference/
COPY app/ /app/app/
COPY scripts/ /app/scripts/
RUN uv sync --frozen --no-dev --extra local \
    && /app/.venv/bin/python -c "import torch, torchvision, enaible2_core.sam3, cv2; \
from inference.detector import resolve_bpe_path; print('torch', torch.__version__, 'bpe', resolve_bpe_path())"

# Runtime: never online. TORCH_HOME points at an empty directory inside the image; the
# classifier is built with weights=None and SAM3 with load_from_HF=False, so nothing
# would be downloaded anyway; these make any attempt fail loudly instead of hanging.
ENV PATH="/app/.venv/bin:${PATH}" \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    TORCH_HOME=/app/.torch \
    HF_HOME=/app/.hf \
    PROD_STATION_ROOT=/station \
    PROD_STATION_VERSION=${STATION_VERSION}

RUN groupadd --gid ${GID} station \
    && useradd --uid ${UID} --gid ${GID} --no-create-home --home-dir /app --shell /usr/sbin/nologin station \
    && mkdir -p /app/.torch /app/.hf /station/config /station/models /station/data \
    && chown -R ${UID}:${GID} /app/.torch /app/.hf /station
USER station

VOLUME ["/station/config", "/station/models", "/station/data"]
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=4)" || exit 1

CMD ["uvicorn", "--factory", "app.server:app_factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
