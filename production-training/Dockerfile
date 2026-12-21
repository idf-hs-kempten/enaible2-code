# production-training: x86 workstation with an NVIDIA GPU.
#
#   C=$(git rev-parse HEAD)
#   docker build -t enaible2-training:dev \
#       --build-context core=../core --build-context train=../train \
#       --build-arg ENAIBLE_CODE_COMMIT=$C --build-arg PTRAIN_CODE_COMMIT=$C \
#       --build-arg ENAIBLE_CORE_COMMIT=$C .
#
# The three commits end up in every candidate bundle (`code_commits`: train,
# production-training, core).
#
# Two environments in one image, both from their locks at build time:
#
# - /opt/train/.venv: the ML pipeline (`train`: torch, Lightning, Hydra, SAM3 runtime).
#   Every stage runs in it as a subprocess.
# - /opt/production-training/.venv: the service (FastAPI). It does not load torch.
#
# Both use the core as the path dependency `../core`, so it lives in /opt/core. The SAM3
# source is cloned at the commit the core is tested with (enaible2_core.sam3.source);
# SAM3 is licensed by Meta under the SAM License. Model weights and datasets are not part
# of the image; datasets live in /station/datasets.

FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ARG STATION_VERSION=dev
ARG ENAIBLE_CODE_COMMIT=unknown
ARG PTRAIN_CODE_COMMIT=unknown
ARG ENAIBLE_CORE_COMMIT=unknown

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/bin/python3.12

# tini as PID 1 reaps orphaned grandchildren of stage processes; libgl/glib/xcb for OpenCV.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv ca-certificates git tini libgl1 libglib2.0-0t64 libxcb1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12.1 /uv /uvx /usr/local/bin/

# -- core and SAM3 source -----------------------------------------------------------------
COPY --from=core pyproject.toml README.md /opt/core/
COPY --from=core src /opt/core/src
COPY --from=core scripts/fetch_sam3.sh /opt/core/scripts/
RUN /opt/core/scripts/fetch_sam3.sh /opt/core/third_party/sam3 && rm -rf /opt/core/third_party/sam3/.git
ENV ENAIBLE2_SAM3_SRC=/opt/core/third_party/sam3

# -- ML pipeline (train) ------------------------------------------------------------------
WORKDIR /opt/train
COPY --from=train pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project
COPY --from=train README.md ./
COPY --from=train src ./src
COPY --from=train conf ./conf
RUN uv sync --frozen --no-dev
# The pipeline resolves paths relative to its root: the datasets volume and an output
# directory in the work volume.
RUN ln -s /station/datasets /opt/train/datasets \
    && ln -s /station/work/stage-outputs /opt/train/outputs

# -- service ------------------------------------------------------------------------------
WORKDIR /opt/production-training
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY training ./training
COPY app ./app
RUN uv sync --frozen --no-dev \
    && .venv/bin/python -c "import app.server, training.runner; print('service ok')"
# Every module a stage starts or imports, in the stage interpreter: a missing one fails
# the build, not a job.
RUN PYTHONPATH=/opt/production-training /opt/train/.venv/bin/python -c \
        "import importlib, torch; from training.commands import STAGE_MODULES; [importlib.import_module(m) for m in STAGE_MODULES]; print('stages ok', torch.__version__)"

RUN groupadd --gid 10001 station \
    && useradd --uid 10001 --gid 10001 --home-dir /home/station --create-home --shell /usr/sbin/nologin station

ENV PTRAIN_STATION_ROOT=/station \
    PTRAIN_STAGE_ROOT=/opt/train \
    PTRAIN_STAGE_PYTHON=/opt/train/.venv/bin/python \
    ENAIBLE_CODE_COMMIT=${ENAIBLE_CODE_COMMIT} \
    PTRAIN_CODE_COMMIT=${PTRAIN_CODE_COMMIT} \
    ENAIBLE_CORE_COMMIT=${ENAIBLE_CORE_COMMIT} \
    STATION_VERSION=${STATION_VERSION} \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    TORCH_HOME=/station/cache/torch \
    HF_HOME=/station/cache/huggingface \
    MPLCONFIGDIR=/station/cache/matplotlib \
    HOME=/home/station \
    PATH=/opt/production-training/.venv/bin:$PATH

LABEL org.opencontainers.image.title="enaible2-training" \
      org.opencontainers.image.version="${STATION_VERSION}" \
      org.opencontainers.image.revision="${PTRAIN_CODE_COMMIT}" \
      org.opencontainers.image.licenses="GPL-3.0-only"

USER 10001:10001
EXPOSE 8100

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=4 \
    CMD ["python3", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8100/health/live', timeout=3)"]

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python", "-m", "app.server"]
