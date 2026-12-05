FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    FOVEA_ADAPTER=hectormh/fovea-2.6b

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates git && \
    rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /app
COPY pyproject.toml uv.lock README.md MODEL_CARD.md LICENSE calibration.json ./
COPY src/ ./src/
COPY weights/ ./weights/

RUN uv sync --frozen --no-dev

EXPOSE 8088

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8088/health || exit 1

CMD ["sh", "-c", "uv run fovea serve --host 0.0.0.0 --port 8088 --fp8 --adapter \"${FOVEA_ADAPTER}\" ${FOVEA_REVISION:+--revision \"$FOVEA_REVISION\"}"]
