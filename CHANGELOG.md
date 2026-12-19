# Changelog

All notable changes to LearnLift are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-12-19

### Added
- Interactive `/how-it-works` 10-stage pipeline walkthrough (`learnlift/web/content/pipeline_stages.py`, `templates/how_it_works.html`, `Static/js/how_it_works.js`) computing counts, metrics, feature lists, and `Datasets/vle_summary.csv.gz` size directly from `artifacts/metrics.json` and model registries, with verified leakage-guard highlighting, Stage 8 ECharts benchmark chart, mobile bottom sheet, and URL `#stage-N` hash sync.
- Read-only `GET /api/pipeline/student?seed=N` endpoint and `inspect_row_split_role` / `summarize_pipeline_student` helpers returning anonymized sample student traces (raw fields, engineered Day-60/VLE features, default `GroupShuffleSplit` fold side, and top 3 TreeSHAP drivers).
- Prepared `v1.1.0` development baseline on `develop` under GitHub Flow (`develop` -> PR to `main`), automated CSP inline-script/handler hygiene tests, HSTS HTTPS verification, sanitized CSV export filename tests (`tests/test_security_and_hardening.py`), `pip-audit` CI job (`.github/workflows/ci.yml`), and `/how-it-works` contract/rate-limit tests (`tests/test_how_it_works.py`).

### Changed
- Bumped package version to `1.1.0` across `pyproject.toml`, `learnlift/web`, `CITATION.cff`, `SECURITY.md`, and API documentation; documented rate-limiter in-memory worker constraint (`GUNICORN_WORKERS=1` unless `RATELIMIT_STORAGE_URI` uses Redis) in `docs/deployment.md`.
- Updated `Study simulator` third metric card label and comparison copy from "Dropout risk" to "Risk of not passing" (`100% - pass_probability`) with explanatory tooltip while preserving API JSON keys.
- Added explicit `Demo sample` framing to Overview chart headers and stat subtitles in demo mode; updated `README.md` live demo link, wording (`zero-leakage` -> `leakage-controlled`, `counterfactual delta engine` -> `what-if estimator`), Dependabot `matplotlib` ignore rule, and `.gitattributes` linguist rules.
- Standardized project author/copyright attribution to `P. Chaithanya Raj` across `LICENSE`, `CITATION.cff`, `README.md`, and `pyproject.toml` while preserving the OULAD CC BY 4.0 dataset citation.
- Upgraded and verified pinned packages within strict metric tolerances: `pandas` (`3.0.5 -> 3.1.2`), `scikit-learn` (`1.9.0 -> 1.9.1`), `joblib` (`1.5.3 -> 1.6.0`), `matplotlib` (`3.11.1 -> 3.11.2`), and `umap-learn` (`0.5.12 -> 0.6.0`).

### Fixed
- Fixed Risk Predictor (`/predict`) auto-scoring loop: page now starts cleanly idle, validates required inputs before enabling **Run assessment**, submits on button click or Enter with `AbortController` + request-ID protection, and dims existing scores with an `"Inputs changed, run again"` notice whenever inputs change.
- Fixed accessibility role violation (`aria-allowed-role`) on `/how-it-works` tabpanel container so axe reports zero violations in light and dark modes.

## [1.0.0] - 2026-12-04

### Added
- Modular Flask application factory (`learnlift/web/create_app`) with `pages` and `api` blueprints.
- Environment-driven production configuration (`.env.example`), `gunicorn.conf.py`, `docker-compose.yml`, and `render.yaml`.
- Hardened HTTP middleware: enforced `Content-Security-Policy` (`script-src 'self'`), `X-Content-Type-Options`, `Referrer-Policy`, `Permissions-Policy`, request ID tracing (`X-Request-ID`), gzip compression with `Vary: Accept-Encoding`, and cache headers.
- `Flask-Limiter` endpoint rate limiting (`429` + `Retry-After`) and bounded training concurrency guard (`LL_MAX_TRAINING` semaphore -> `503` + `Retry-After`).
- Batch CSV size/row-cap guards (`2 MB` payload limit, `2,000` row cap) and strict finite numeric validation.
- Styled `404` and `500` error pages, SVG favicon, Open Graph tags with social preview image, and `/about` methodology & OULAD citation page.
- Unified token-driven UI across 13 pages (paired light/dark themes, Apache ECharts with lazy Matplotlib fallback, shared `.ll-state-panel`, Simulator v2 what-if estimator, and TreeSHAP risk attributions).
- Full test suite: unit, leakage-control, DOM-ID contract, endpoint contract, security/hardening (`>= 80%` coverage on `learnlift/web`), static-asset case verification, Playwright E2E smoke tests, and GitHub Actions CI.
- Reproducible benchmark generator (`scripts/render_benchmarks.py --check`) and structured documentation suite (`docs/`).

### Changed
- Fixed `/batch` JSON serialization where missing numeric values (`NaN`) could break client JSON parsing.
- Moved `/analytics` initial page load from synchronous 24-model training (~91 s) to reading `artifacts/metrics.json` (< 200 ms) with explicit on-demand live evaluation via `POST /api/analytics-live`.
- Split runtime dependencies (`requirements.txt`) from dev/QA dependencies (`requirements-dev.txt`).
