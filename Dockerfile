# Multi-stage production Dockerfile for LearnLift
FROM python:3.12-slim AS builder

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.12-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/sh appuser

COPY --from=builder /install /usr/local
COPY pyproject.toml gunicorn.conf.py app.py train.py ./
COPY learnlift ./learnlift
COPY templates ./templates
COPY Static ./Static
COPY artifacts ./artifacts
COPY Datasets/vle_summary.csv.gz ./Datasets/vle_summary.csv.gz

# Pre-warm matplotlib font cache and build compact demo artifacts before dropping privileges
RUN python -c "import matplotlib.pyplot" \
    && python train.py --prod-only \
    && chown -R appuser:appuser /app

USER appuser

ENV PORT=5000 \
    FLASK_DEBUG=false \
    LL_DEV=0 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLCONFIGDIR=/tmp/mplconfig

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"5000\")}/health', timeout=3)" || exit 1

CMD ["gunicorn", "--config", "gunicorn.conf.py", "app:app"]
