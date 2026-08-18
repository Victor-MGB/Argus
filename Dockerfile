# ==============================================================================
# Argus — Surveillance Camera Pipeline
# Multi-stage Dockerfile (CPU runtime)
# ==============================================================================

# ---- Stage 1: builder ----
FROM python:3.12-slim AS builder

WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

# ---- Stage 2: runtime ----
FROM python:3.12-slim AS runtime

LABEL maintainer="az" \
      version="1.0.0" \
      description="Argus surveillance pipeline — face detection, embedding, watchlist matching, alerting"

WORKDIR /app

# System deps for OpenCV headless
RUN apt-get update && \
    apt-get install -y --no-install-recommends libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# Python deps (cached layer)
COPY --from=builder /install /usr/local

# Application code
COPY argus/ argus/
COPY requirements.txt .

# Model cache directory — mount a volume here for persistence
ENV ARGUS_MODEL_DIR=/root/.cache/argus/models
ENV ARGUS_WATCHLIST_DIR=/root/.cache/argus/watchlist
ENV ARGUS_LOG_DIR=/app/logs

RUN mkdir -p /root/.cache/argus/models /root/.cache/argus/watchlist /app/logs

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "argus.api:app", "--host", "0.0.0.0", "--port", "8000"]
