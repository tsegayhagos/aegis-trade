FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Create unprivileged runtime user (Zero-Trust container hardening)
RUN groupadd --system aegis && useradd --system --gid aegis aegis

COPY requirements.txt .
RUN grep -v "MetaTrader5" requirements.txt > requirements-cloud.txt \
    && pip install --no-cache-dir -r requirements-cloud.txt

COPY packages/ ./packages/
COPY services/ ./services/
COPY apps/ ./apps/
COPY bridges/ ./bridges/
COPY pyproject.toml .

RUN chown -R aegis:aegis /app
USER aegis

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')" || exit 1

CMD ["uvicorn", "services.api_gateway.app:app", "--host", "0.0.0.0", "--port", "8000"]
