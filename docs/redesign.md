# LearnLift UI & Engineering Redesign Report

Comparison between the **Original course version (Before, port 5060)** and the **Hardened Open-Source Release (After v1.0.0, port 5071)** running on the same mounted OULAD dataset.

## 1. Key Changes

- **Replaced bespoke legacy stylesheet and inline handlers with a token-driven UI system:** Modular `tokens.css`, `shell.css`, `components.css`, and `pages.css` with paired light/dark palettes, local `@font-face` Open Sans fonts, SVG favicon, and Lucide inline SVG icons replacing UI emojis.
- **Eliminated blocking 91-second leaderboard reloads:** `/analytics` dropped from **91,194 ms** synchronous 24-model training on GET to reading precomputed `artifacts/metrics.json` in **~190 ms**, with optional live evaluation via `POST /api/analytics-live`.
- **Replaced static server-rendered PNG charts with client-side Apache ECharts:** Interactive hover tooltips, theme-reactive palettes, hidden screen-reader tables, and PNG export (with lazy Matplotlib fallback only on `?fallback=1` or chart failure).
- **Unified asynchronous state panels and enforced Content Security Policy:** Explicit `.ll-state-panel[data-state]` containers (`idle | loading | success | error`), `AbortController` stale-response guards, externalized JS modules satisfying strict `script-src 'self'` CSP, and fixed `NaN` JSON serialization in `/batch`.
- **Eliminated accessibility and responsive overflow defects:** Resolved all color-contrast, heading-order, ARIA tablist, focusable scroll-region, and 390 px overflow issues — reaching **0 axe violations** across all 12 audited pages and **100 Accessibility / 100 Best Practices** in Lighthouse desktop audits.
- **Added Study Simulator v2, TreeSHAP Risk Predictor, `/about`, and production guardrails:** Added baseline-vs-simulated delta breakdown cards, response curves, TreeSHAP prediction drivers, rate limiting, bounded training concurrency semaphores, and non-root Gunicorn Docker deployment.

## 2. Measured Per-Page Metrics (Before vs. After)

| Page | Route | DCL (Before / After) | Load (Before / After) | LCP (Before / After) | Requests (Before / After) | Transferred KB (Before / After) | Console Errors (Before / After) | axe Violations (Before / After) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Overview | `/` | 1587 ms / 1806 ms | 1609 ms / 1811 ms | 2348 ms / 1520 ms | 4 / 14 | 43.7 / 1171.7 | 1 / 0 | 1 / 0 |
| Dataset | `/dataset` | 551 ms / 433 ms | 662 ms / 483 ms | 588 ms / 520 ms | 4 / 12 | 26.0 / 6.1 | 0 / 0 | 3 / 0 |
| Preprocessing | `/preprocessing` | 221 ms / 171 ms | 221 ms / 198 ms | 280 ms / 228 ms | 5 / 11 | 12.3 / 4.7 | 0 / 0 | 1 / 0 |
| EDA | `/eda` | 302 ms / 479 ms | 303 ms / 480 ms | 340 ms / 536 ms | 5 / 14 | 12.7 / 4.1 | 0 / 0 | 2 / 0 |
| Visualization | `/visualization` | 2110 ms / 732 ms | 2110 ms / 736 ms | 2184 ms / 912 ms | 5 / 14 | 434.0 / 9.6 | 0 / 0 | 2 / 0 |
| Supervised | `/supervised` | 309 ms / 405 ms | 310 ms / 437 ms | 424 ms / 544 ms | 6 / 13 | 28.8 / 26.5 | 0 / 0 | 2 / 0 |
| Unsupervised | `/unsupervised` | 370 ms / 208 ms | 370 ms / 221 ms | 464 ms / 240 ms | 5 / 15 | 30.5 / 128.9 | 0 / 0 | 1 / 0 |
| Playground | `/playground` | 293 ms / 158 ms | 298 ms / 180 ms | 364 ms / 204 ms | 6 / 14 | 21.2 / 15.0 | 0 / 0 | 2 / 0 |
| Simulator | `/simulator` | 295 ms / 158 ms | 297 ms / 180 ms | 424 ms / 224 ms | 6 / 15 | 23.0 / 32.0 | 0 / 0 | 2 / 0 |
| Predict | `/predict` | 288 ms / 117 ms | 291 ms / 127 ms | 544 ms / 148 ms | 6 / 13 | 17.7 / 11.8 | 0 / 0 | 2 / 0 |
| Batch | `/batch` | 285 ms / 214 ms | 287 ms / 223 ms | 332 ms / 216 ms | 6 / 15 | 26.6 / 48.3 | 1 / 0 | 1 / 0 |
| Analytics | `/analytics` | 91194 ms / 168 ms | 91194 ms / 190 ms | 91240 ms / 260 ms | 5 / 12 | 24.9 / 20.4 | 0 / 0 | 1 / 0 |

## 3. Lighthouse Desktop Audits

| Route | Version | Performance | Accessibility | Best Practices |
|---|---|---:|---:|---:|
| `/` | Before (Original) | 98 | 92 | 96 |
| `/` | After (v1.0.0) | 88 | 100 | 100 |
| `/supervised` | Before (Original) | 91 | 92 | 96 |
| `/supervised` | After (v1.0.0) | 100 | 100 | 100 |
| `/simulator` | Before (Original) | 99 | 85 | 96 |
| `/simulator` | After (v1.0.0) | 100 | 100 | 100 |
| `/analytics` | Before (Original) | 0 | 0 | 0 |
| `/analytics` | After (v1.0.0) | 82 | 100 | 100 |

## 4. Visual Before / After Comparisons

### Overview (`/`)
![Overview Before and After](assets/before-after/overview.webp)

### Dataset (`/dataset`)
![Dataset Before and After](assets/before-after/dataset.webp)

### Preprocessing (`/preprocessing`)
![Preprocessing Before and After](assets/before-after/preprocessing.webp)

### EDA (`/eda`)
![EDA Before and After](assets/before-after/eda.webp)

### Visualization (`/visualization`)
![Visualization Before and After](assets/before-after/visualization.webp)

### Supervised (`/supervised`)
![Supervised Before and After](assets/before-after/supervised.webp)

### Unsupervised (`/unsupervised`)
![Unsupervised Before and After](assets/before-after/unsupervised.webp)

### Playground (`/playground`)
![Playground Before and After](assets/before-after/playground.webp)

### Simulator (`/simulator`)
![Simulator Before and After](assets/before-after/simulator.webp)

### Predict (`/predict`)
![Predict Before and After](assets/before-after/predict.webp)

### Batch (`/batch`)
![Batch Before and After](assets/before-after/batch.webp)

### Analytics (`/analytics`)
![Analytics Before and After](assets/before-after/analytics.webp)
