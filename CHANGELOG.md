# Changelog

All notable changes to LearnLift are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-04

### Added
- Modular Flask application factory (`learnlift/web/create_app`) with `pages` and `api` blueprints.
- Environment-driven production configuration (`.env.example`), `gunicorn.conf.py`, `docker-compose.yml`, and `render.yaml`.
- Hardened HTTP middleware: enforced `Content-Security-Policy` (`script-src 'self'`), `X-Content-Type-Options`, `Referrer-Policy`, `Permissions-Policy`, request ID tracing (`X-Request-ID`), gzip compression with `Vary: Accept-Encoding`, and cache headers.
- `Flask-Limiter` endpoint rate limiting (`429` + `Retry-After`) and bounded training concurrency guard (`LL_MAX_TRAINING` semaphore -> `503` + `Retry-After`).
- Batch CSV size/row-cap guards (`2 MB` payload limit, `2,000` row cap) and strict finite numeric validation.
- Styled `404` and `500` error pages, SVG favicon, Open Graph tags with social preview image, and `/about` methodology & OULAD citation page.
- Unified token-driven UI across 13 pages (paired light/dark themes, Apache ECharts with lazy Matplotlib fallback, shared `.ll-state-panel`, Simulator v2 counterfactual delta engine, and TreeSHAP risk attributions).
- Full test suite: unit, leakage-control, DOM-ID contract, endpoint contract, security/hardening (`>= 80%` coverage on `learnlift/web`), static-asset case verification, Playwright E2E smoke tests, and GitHub Actions CI.
- Reproducible benchmark generator (`scripts/render_benchmarks.py --check`) and structured documentation suite (`docs/`).

### Changed
- Fixed `/batch` JSON serialization where missing numeric values (`NaN`) could break client JSON parsing.
- Moved `/analytics` initial page load from synchronous 24-model training (~91 s) to reading `artifacts/metrics.json` (< 200 ms) with explicit on-demand live evaluation via `POST /api/analytics-live`.
- Split runtime dependencies (`requirements.txt`) from dev/QA dependencies (`requirements-dev.txt`).
