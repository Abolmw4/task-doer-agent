# syntax=docker/dockerfile:1.7

# ---------------------------------------------------------------------------
# 1. Build the Python virtual environment
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        libpq-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv "$VIRTUAL_ENV"

COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

# ---------------------------------------------------------------------------
# 2. Static Docker CLI
#    The agent runs generated code with `docker run` against the host daemon
#    (socket is mounted by Compose), so the CLI must exist in the image.
# ---------------------------------------------------------------------------
ARG DOCKER_CLI_IMAGE=docker:27-cli
FROM ${DOCKER_CLI_IMAGE} AS dockercli

# ---------------------------------------------------------------------------
# 3. Runtime image
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    MPLBACKEND=Agg

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libpq5 \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=dockercli /usr/local/bin/docker /usr/local/bin/docker
COPY --from=builder /opt/venv /opt/venv

# Non-root user. Docker socket group is added at runtime via Compose
# (`group_add`) so the agent can talk to the host Docker daemon.
RUN useradd --create-home --uid 1000 --shell /bin/bash appuser

WORKDIR /app

COPY --chown=appuser:appuser main.py ./
COPY --chown=appuser:appuser app ./app

USER appuser

# Default: interactive agent. Override in compose if needed.
CMD ["python", "main.py"]
