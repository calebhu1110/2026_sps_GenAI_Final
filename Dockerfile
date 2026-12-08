# Fire station scheduling demo API (FastAPI + OR-Tools). Multi-arch: amd64 and arm64.
FROM python:3.13-slim

# uv installs the exact versions from uv.lock (pure-Python or multi-arch wheels).
COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /usr/local/bin/uv

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --group demo --no-install-project && rm -rf /root/.cache

COPY core ./core
COPY app ./app
COPY docker/download_model.py ./docker/download_model.py

# Non-root user; /data/demo (session + audit log) and /models are volume mount points.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /data/demo /models \
    && chown -R appuser:appuser /data /models
USER appuser

ENV DEMO_DATA_DIR=/data/demo \
    PARSER_MODE=live \
    DEMO_SOLVE_SECONDS=10

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=5 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
