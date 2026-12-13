# syntax=docker/dockerfile:1
# CPU-only, headless. Cache pip downloads without embedding the cache in the image.
FROM python:3.11-slim-bookworm AS dependencies
ENV VIRTUAL_ENV=/opt/venv PATH="/opt/venv/bin:$PATH" PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
COPY requirements-cpu.txt /tmp/requirements-cpu.txt
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    pip install --no-compile -r /tmp/requirements-cpu.txt
COPY requirements-runtime.txt requirements-docker.lock /tmp/
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    pip install --no-compile -c /tmp/requirements-docker.lock \
    -c /tmp/requirements-cpu.txt -r /tmp/requirements-runtime.txt && pip check

FROM python:3.11-slim-bookworm AS runtime
ENV VIRTUAL_ENV=/opt/venv PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/app/data/cache/huggingface TOKENIZERS_PARALLELISM=false \
    YOLO_AUTOINSTALL=false RESOURCE_MODE=auto
WORKDIR /app
# Headless OpenCV does not require Qt/X11/libGL; only media runtime remains.
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0
COPY --from=dependencies /opt/venv /opt/venv
COPY src/ ./src/
COPY scripts/seed_demo_data.py ./scripts/seed_demo_data.py
RUN mkdir -p /app/data/cache/huggingface
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-keep-alive", "5"]
