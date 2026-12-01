FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System deps: libmagic for MIME sniffing, build tools for a couple of wheels
# that don't ship manylinux binaries for every platform (e.g. some
# sentence-transformers deps).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libmagic1 \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# CPU-only torch wheel keeps the image several GB smaller than the default
# CUDA build -- this project only needs the cross-encoder reranker on CPU.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.4.1 \
    && pip install -r requirements.txt

COPY . .

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /data/uploads /home/appuser/.ssh \
    && chmod 0700 /home/appuser/.ssh \
    && chown -R appuser:appuser /app /data /home/appuser/.ssh
USER appuser

EXPOSE 8000

# Render performs the web-service readiness check through healthCheckPath.
# A Docker HEALTHCHECK would be incorrect for the Celery worker container.

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
