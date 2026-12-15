# syntax=docker/dockerfile:1.7
#
# Production multi-stage Dockerfile for Conversation Intelligence Engine (CPU baseline).
# See docs/design/T13-deploy.md and deploy/README.md for tradeoffs, GPU variant
# (deploy/Dockerfile.gpu), and open human decisions (D1-D11).
#
# Build targets:
#   - runtime-base : Fast, no-ML target for offline API/prompts/tldextract/privacy checks.
#   - runtime-cpu  : (default) Full production CPU image with baked pinned Sentiment, Whisper,
#                    spaCy, and Intent bundle, verified as non-root `convintel` in the final
#                    stage via `deploy/scripts/verify_models.py` (#64).
#
# Required BuildKit context for `runtime-cpu` (C1):
#   docker build -f deploy/Dockerfile \
#     --build-context intent-bundle=/path/to/exported/intent/bundle \
#     -t convintel:cpu .
#
# NOTE (H5): Pin PYTHON_IMAGE and UV_IMAGE by immutable `@sha256:<digest>` (via
# `docker buildx imagetools inspect`) before merging the CI image-publishing PR (PR-4).

ARG PYTHON_IMAGE=python:3.12-slim-bookworm
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.7

# ---------------------------------------------------------------------------
# Stage 0: uv binary source
# ---------------------------------------------------------------------------
FROM ${UV_IMAGE} AS uv-bin

# ---------------------------------------------------------------------------
# Stage 1: Minimal runtime OS base + hardened non-root user + offline defaults
# ---------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH="/app/.venv/bin:${PATH}" \
    # Offline & privacy defaults enforced inside every runtime container:
    HF_HOME="/opt/convintel/hf-cache" \
    HF_HUB_OFFLINE="1" \
    TRANSFORMERS_OFFLINE="1" \
    HF_HUB_DISABLE_TELEMETRY="1" \
    # Issue #47: disable tldextract runtime HTTP fetches & disk cache writes
    TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS="" \
    TLDEXTRACT_CACHE="" \
    # Issue #54 (F13): fail-closed OpenInference payload hiding in production.
    # NOTE: openinference TraceConfig._cast_value ONLY accepts "true"/"false", never "1".
    OPENINFERENCE_HIDE_INPUTS="true" \
    OPENINFERENCE_HIDE_OUTPUTS="true" \
    # Respect Cloud Run's 10s SIGTERM grace window so lifespan teardown flushes spans
    UVICORN_GRACEFUL_SHUTDOWN_S="8" \
    PORT="8080"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 --system convintel \
    && useradd --uid 10001 --gid 10001 --system --home-dir /app --shell /usr/sbin/nologin convintel

WORKDIR /app

# ---------------------------------------------------------------------------
# Stage 2: Base dependencies (lockfile-only layer — cached across src/ edits)
# ---------------------------------------------------------------------------
FROM base AS deps-base

COPY --from=uv-bin /uv /uvx /usr/local/bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1

COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-group ml --no-install-project

# ---------------------------------------------------------------------------
# Stage 3: Base app assembly (editable workspace install for prompts.py:18)
# ---------------------------------------------------------------------------
FROM deps-base AS builder-base

COPY src ./src
COPY prompts ./prompts
COPY deploy/scripts/verify_models.py ./deploy/scripts/verify_models.py

# Editable workspace install keeps `convintel/llm/prompts.py` (`parents[3] / "prompts"`)
# resolving to `/app/prompts` until Lane D adds a PROMPTS_DIR setting.
# Normalize read-only permissions BEFORE COPY --from into runtime to avoid OverlayFS copy-up.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-group ml --offline \
    && chmod -R a+rX,a-w /app/.venv /app/src /app/prompts /app/deploy

# ---------------------------------------------------------------------------
# Stage 4: Fast verifiable target (no ML weights; validates offline API & invariants)
# ---------------------------------------------------------------------------
FROM base AS runtime-base

COPY --from=builder-base --chown=root:convintel /app/.venv /app/.venv
COPY --from=builder-base --chown=root:convintel /app/src /app/src
COPY --from=builder-base --chown=root:convintel /app/prompts /app/prompts
COPY --from=builder-base --chown=root:convintel /app/deploy/scripts/verify_models.py /app/deploy/scripts/verify_models.py

RUN mkdir -p /app/var/spool/audio \
    && chown -R convintel:convintel /app/var/spool \
    && chmod 0700 /app/var/spool/audio

USER convintel

# Build-time verification as non-root `convintel`: prompts, offline tldextract (#47), privacy (#54)
RUN python /app/deploy/scripts/verify_models.py \
        --skip-whisper \
        --skip-sentiment \
        --check-prompts \
        --check-offline-tldextract \
        --check-privacy-env \
        --json

EXPOSE 8080

CMD ["sh", "-c", "exec uvicorn convintel.api.main:create_production_app --factory --host 0.0.0.0 --port ${PORT:-8080} --workers 1 --timeout-graceful-shutdown ${UVICORN_GRACEFUL_SHUTDOWN_S:-8} --no-server-header --no-access-log"]

# ---------------------------------------------------------------------------
# Stage 5: ML dependencies (lockfile-only layer — NEVER busted by src/ edits)
# ---------------------------------------------------------------------------
FROM base AS deps-ml

COPY --from=uv-bin /uv /uvx /usr/local/bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1

COPY pyproject.toml uv.lock README.md ./

# NOTE (ADR-0005 / Decision D2):
# On Linux, `uv.lock` currently pins `torch` to `pytorch-cu128`, pulling ~3.5 GB of CUDA wheels
# even for CPU images. Once the human adds a CPU `ml-runtime` group in pyproject.toml (PR-2),
# replace `--group ml` below with `--group ml-runtime`.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --group ml --no-install-project

# ---------------------------------------------------------------------------
# Stage 6: Model provisioning (isolated from src/ edits; cached across code changes)
# ---------------------------------------------------------------------------
FROM deps-ml AS models

ARG INCLUDE_WHISPER=true

# Provisioning runs online ONLY in this isolated build stage; runtime stages keep HF_HUB_OFFLINE=1.
ENV HF_HUB_OFFLINE=0 \
    TRANSFORMERS_OFFLINE=0

# 1. Provision pinned Sentiment model (commit 3216a57f...; PR #45)
RUN mkdir -p /opt/convintel/hf-cache /opt/convintel/models/intent/bundle \
    && hf download cardiffnlp/twitter-roberta-base-sentiment-latest \
        config.json merges.txt pytorch_model.bin special_tokens_map.json vocab.json \
        --revision 3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7

# 2. Provision pinned Whisper small model (commit 536b0662...; PR #63)
RUN if [ "${INCLUDE_WHISPER}" = "true" ]; then \
        hf download Systran/faster-whisper-small \
            config.json model.bin tokenizer.json vocabulary.txt \
            --revision 536b0662742c02347bc0e980a01041f333bce120; \
    fi

# 3. Copy exported champion Intent DistilBERT bundle from BuildKit named context
#    (`--build-context intent-bundle=/path/to/bundle`). Eliminates runtime MLflow dependency & race (#20).
COPY --from=intent-bundle . /opt/convintel/models/intent/bundle

# Normalize read-only permissions BEFORE COPY --from into runtime-cpu (zero OverlayFS copy-up).
RUN chmod -R a+rX,a-w /opt/convintel

# ---------------------------------------------------------------------------
# Stage 7: App assembly on top of ML dependencies
# ---------------------------------------------------------------------------
FROM deps-ml AS builder-ml

COPY src ./src
COPY prompts ./prompts
COPY deploy/scripts/verify_models.py ./deploy/scripts/verify_models.py

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --group ml --offline \
    && chmod -R a+rX,a-w /app/.venv /app/src /app/prompts /app/deploy

# ---------------------------------------------------------------------------
# Stage 8: Final production CPU runtime image (default target)
# ---------------------------------------------------------------------------
FROM base AS runtime-cpu

ARG INCLUDE_WHISPER=true

COPY --from=builder-ml --chown=root:convintel /app/.venv /app/.venv
COPY --from=builder-ml --chown=root:convintel /app/src /app/src
COPY --from=builder-ml --chown=root:convintel /app/prompts /app/prompts
COPY --from=builder-ml --chown=root:convintel /app/deploy/scripts/verify_models.py /app/deploy/scripts/verify_models.py
COPY --from=models --chown=root:convintel /opt/convintel /opt/convintel

RUN mkdir -p /app/var/spool/audio \
    && chown -R convintel:convintel /app/var/spool \
    && chmod 0700 /app/var/spool/audio

USER convintel

# Mandatory build-time verification as non-root `convintel` with HF_HUB_OFFLINE=1:
# verifies Whisper #64 model.bin sha256, Sentiment #45 snapshot, Intent bundle metadata & labels,
# spaCy wheel, YAML prompts, offline tldextract (#47), and OpenInference privacy env (#54).
RUN python /app/deploy/scripts/verify_models.py \
        --hf-home /opt/convintel/hf-cache \
        --intent-bundle /opt/convintel/models/intent/bundle \
        $(if [ "${INCLUDE_WHISPER}" != "true" ]; then echo "--skip-whisper"; fi) \
        --check-spacy \
        --check-prompts \
        --check-offline-tldextract \
        --check-privacy-env \
        --json

EXPOSE 8080

# Single worker per container: local ML operators serialize inference behind locks; scale horizontally
# with Cloud Run instances rather than multiplying model RAM across uvicorn workers.
CMD ["sh", "-c", "exec uvicorn convintel.api.main:create_production_app --factory --host 0.0.0.0 --port ${PORT:-8080} --workers 1 --timeout-graceful-shutdown ${UVICORN_GRACEFUL_SHUTDOWN_S:-8} --no-server-header --no-access-log"]
