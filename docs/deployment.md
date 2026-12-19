# Deployment Guide

## 1. Local Docker & Docker Compose (Recommended)

```bash
cp .env.example .env
docker compose up --build
# App listens on http://127.0.0.1:5000 (health check at /health)
```

Or build and run directly with Docker:

```bash
docker build -t learnlift-ml .
docker run --rm -p 5000:5000 learnlift-ml
```

The Docker image runs as non-root user `appuser` using `gunicorn --config gunicorn.conf.py app:app`, pre-warms Matplotlib fonts and compact demo pipelines (`artifacts/*.joblib`) during `docker build`, and exposes a container `HEALTHCHECK` against `GET /health`.

## 2. Environment Variables (`.env.example`)

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `5000` | HTTP listen port |
| `FLASK_DEBUG` | `false` | Never enable in production |
| `LL_DEV` | `0` | Enables template auto-reload & `no-cache` static files during local development |
| `LOG_LEVEL` | `INFO` | Structured request-ID logger level |
| `MAX_CONTENT_LENGTH` | `2097152` | Request payload size limit (`2 MB`) |
| `LL_BATCH_ROW_CAP` | `2000` | Max student records per `POST /api/batch-predict` |
| `RATELIMIT_ENABLED` | `true` | Enables `Flask-Limiter` protections |
| `RATELIMIT_STORAGE_URI` | `memory://` | Rate-limiter storage backend (`memory://` or Redis URL e.g. `redis://localhost:6379`) |
| `LL_RATE_LIMIT_DEFAULT` | `120 per minute` | General route rate limit |
| `LL_RATE_LIMIT_TRAIN` | `20 per minute` | Training/batch endpoints rate limit |
| `LL_MAX_TRAINING` | `2` | Bounded semaphore for concurrent training requests |
| `LL_TRAINING_TIMEOUT` | `60` | Wall-clock timeout in seconds for guarded training jobs |
| `LL_CSP_MODE` | `enforce` | `enforce` or `report-only` for `Content-Security-Policy` |
| `LL_DEMO_MODE` | `0` | Forces `1,200`-row demo dataset even if raw CSVs exist locally |
| `GUNICORN_WORKERS` | `1` | Gunicorn worker processes |
| `GUNICORN_THREADS` | `4` | Threads per worker (`gthread`) |
| `GUNICORN_TIMEOUT` | `180` | Worker request timeout (seconds) |

> [!NOTE]
> **Rate-limiter storage & workers:** `Flask-Limiter` defaults to in-memory storage (`memory://`). Keep `GUNICORN_WORKERS=1` (as configured by default) unless `RATELIMIT_STORAGE_URI` is pointed to a shared Redis backend; otherwise each worker maintains separate counters.

## 3. Cloud Platforms

- **Render:** Included [`render.yaml`](../render.yaml) configures a Docker web service with `healthCheckPath: /health` and production defaults.
- **Hugging Face Spaces (Docker SDK):** Create a Space selecting the **Docker** SDK and point it to this repository (`EXPOSE 5000` / set `PORT=7860` env variable in Space settings).
- **Quick local sharing:** Temporary tunneling tools (such as Cloudflare Quick Tunnels or ngrok) should be used for short development previews only — never for persistent production hosting.
