FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.6.6 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    TELCO_SERVING_DIR=/app/artifacts/serving \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Create non-root user
RUN groupadd --system appuser && useradd --system --gid appuser appuser

# Install locked dependencies first for layer caching
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

# Copy application code and frozen serving bundle
COPY src ./src
COPY artifacts/serving ./artifacts/serving
RUN uv sync --locked --no-dev --no-editable

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD [".venv/bin/uvicorn", "telco_churn.api:app", "--host", "0.0.0.0", "--port", "8000"]