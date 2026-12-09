# syntax=docker/dockerfile:1.7
FROM python:3.12-slim-bookworm AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

FROM base AS build
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev
# Bake the weights in: the pod needs no internet and no volume.
RUN /app/.venv/bin/python -c "import gigaam; gigaam.load_model('v4_rnnt', device='cpu', download_root='/models'); gigaam.load_model('vad', device='cpu', download_root='/models')"

FROM base
COPY --from=build /app /app
COPY --from=build /models /models
ENV PATH=/app/.venv/bin:$PATH STT_MODEL_DIR=/models STT_PORT=8000 \
    OMP_NUM_THREADS=1 HOME=/tmp
USER 1000:1000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["stt"]
