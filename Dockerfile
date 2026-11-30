FROM ghcr.io/astral-sh/uv:0.13.10 AS uv

FROM python:3.12-slim

COPY --from=uv /uv /uvx /bin/
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY artifacts ./artifacts
COPY data/sample ./data/sample
COPY reports ./reports
RUN uv sync --frozen --no-dev

EXPOSE 8000 8501
CMD ["uvicorn", "reviewlens.api:app", "--host", "0.0.0.0", "--port", "8000"]
