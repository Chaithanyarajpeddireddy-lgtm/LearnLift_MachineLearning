<div align="center">

# LearnLift — Open University Learning Analytics & Predictive ML Studio

**An open-source, leakage-controlled Machine Learning workbench turning 10.65M+ student clickstream logs and assessment records into early dropout warnings, grade forecasts, cohort clusters, and counterfactual study simulations.**

[![CI](https://github.com/Chaithanyarajpeddireddy-lgtm/LearnLift_MachineLearning/actions/workflows/ci.yml/badge.svg)](https://github.com/Chaithanyarajpeddireddy-lgtm/LearnLift_MachineLearning/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-Gunicorn%20Ready-2496ED?logo=docker&logoColor=white)](Dockerfile)

Live demo: https://learnlift-oulad-studio.onrender.com (free hosting, the first load can take about a minute; the demo runs on a 1,200-row sample, and the benchmark numbers come from the full dataset)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/dark/overview.webp" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/screenshots/light/overview.webp" />
  <img src="docs/assets/screenshots/light/overview.webp" alt="LearnLift Overview Dashboard" width="94%" />
</picture>

</div>

---

## Why LearnLift?

Across **32,593 student-module enrollments** in the [Open University Learning Analytics Dataset (OULAD)](https://analyse.kmi.open.ac.uk/open_dataset), only **47.2%** finish with `Pass` or `Distinction`, while **52.8%** end in `Withdrawn` or `Fail`.

LearnLift pairs leak-free tabular ML modeling with a hardened Flask web workstation:

- **Leakage-Controlled Validation:** Composite `(code_module, code_presentation, id_student)` joins, train-only `ColumnTransformer` preprocessing pipelines, zero target-conditioned score imputation, and student-grouped splitting (`GroupShuffleSplit` and 5-fold `GroupKFold`) preventing repeat students from spanning train/test splits.
- **10.65M-Row Clickstream Compression:** Aggregates `432.8 MiB` (`453.8 MB` decimal) of raw `studentVle.csv` telemetry into a `353.7 KB` gzipped behavioral matrix (`Datasets/vle_summary.csv.gz`), raising LightGBM 5-fold CV accuracy from `87.11%` to **`90.48%`** (`96.02%` ROC-AUC).
- **Pre-Cutoff Day-60 Early Warning:** Restricts features strictly to `date <= 60` submissions and engagement, reaching **`88.28%`** ROC-AUC classification and **`R² = 0.6944`** grade forecasting months before final exams.
- **30 Models + Decision Tooling:** Interactive evaluation across `12` classifiers, `12` regressors, and `6` unsupervised algorithms (`K-Means`, `Hierarchical`, `DBSCAN`, `PCA`, `t-SNE`, `UMAP`), paired with a Study Simulator, TreeSHAP Risk Predictor, Hyperparameter Lab, and Batch Cohort Analyzer.
- **Production-Hardened Web Stack:** Modular Flask app factory (`learnlift/web/`), enforced `Content-Security-Policy` (`script-src 'self'`), `Flask-Limiter` rate limiting, bounded training concurrency (`LL_MAX_TRAINING`), request-ID structured logging, and non-root Gunicorn Docker packaging.

---

## Verified Benchmarks

<!-- BENCHMARKS_START -->
All metrics below are computed from [`artifacts/metrics.json`](artifacts/metrics.json) under student-grouped splits (`32,593` classification rows; `25,820` regression rows with graded submissions).

### 5-Fold `GroupKFold` Cross-Validation Summary

| Task & Feature Regime | Best Model | 5-Fold CV Primary Score | Secondary Metrics |
|---|---|---:|---:|
| Classification — No VLE | LightGBM | `87.11% ± 0.41%` Acc | `86.75%` F1 · `93.97%` ROC-AUC |
| Classification — With VLE | LightGBM | `90.48% ± 0.3%` Acc | `90.46%` F1 · `96.02%` ROC-AUC |
| Classification — Day-60 Cutoff | LightGBM | `80.24% ± 0.62%` Acc | `80.41%` F1 · `88.28%` ROC-AUC |
| Regression — No VLE | XGBoost Reg. | `R² = 0.2170 ± 0.0085` | `RMSE = 15.09%` · `MAE = 11.63%` |
| Regression — With VLE | XGBoost Reg. | `R² = 0.2724 ± 0.0041` | `RMSE = 14.55%` · `MAE = 11.11%` |
| Regression — Day-60 Cutoff | XGBoost Reg. | `R² = 0.6944 ± 0.0061` | `RMSE = 9.43%` · `MAE = 6.94%` |

<details>
<summary><strong>Full 24-Model Holdout Leaderboards (Classification N_test=6,471, Regression N_test=5,170)</strong></summary>

#### Classification Holdout Results

| Model | No VLE Acc / AUC | With VLE Acc / AUC | With VLE F1 | Day-60 Acc / AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 77.93% / 85.07% | 88.22% / 94.12% | 87.71% | 78.07% / 86.3% |
| Entropy Decision Tree (Full Depth) | 81.73% / 81.92% | 86.2% / 86.12% | 85.32% | 72.0% / 71.93% |
| Entropy Decision Tree (Max Depth=10) | 86.11% / 91.66% | 89.89% / 93.81% | 89.95% | 78.29% / 85.44% |
| CART Decision Tree (Gini Impurity, Depth=10) | 86.14% / 91.38% | 89.09% / 93.67% | 88.88% | 77.7% / 84.6% |
| Random Forest Classifier (Bagging) | 84.04% / 91.11% | 89.54% / 95.39% | 89.58% | 79.51% / 87.77% |
| Extra Trees Classifier (Extremely Randomized) | 83.09% / 90.08% | 89.14% / 94.85% | 88.9% | 77.99% / 86.84% |
| AdaBoost Classifier (50 Stumps) | 81.3% / 89.9% | 87.56% / 93.49% | 87.59% | 78.33% / 87.08% |
| Gradient Boosting Classifier (100 Trees) | 86.88% / 93.36% | 90.09% / 95.69% | 90.04% | 79.79% / 88.07% |
| XGBoost Classifier | 87.14% / 93.45% | 89.89% / 95.55% | 89.94% | 79.8% / 88.17% |
| LightGBM Classifier | 87.03% / 93.44% | 89.88% / 95.63% | 89.89% | 79.66% / 88.13% |
| K-Nearest Neighbors (KNN, k=7) | 79.0% / 86.33% | 87.65% / 93.02% | 87.35% | 77.22% / 84.15% |
| Multi-Layer Perceptron (MLP Neural Network) | 85.54% / 92.25% | 88.39% / 94.39% | 87.99% | 76.59% / 84.89% |

#### Regression Holdout Results

| Model | No VLE R² / RMSE | With VLE R² / RMSE | Day-60 R² / RMSE / MAE |
|---|---:|---:|---:|
| Simple Linear Regression | 0.0611 / 16.46% | 0.0611 / 16.46% | 0.0051 / 16.95% / 13.32% |
| Multiple Linear Regression | 0.1834 / 15.35% | 0.2432 / 14.78% | 0.6657 / 9.82% / 7.22% |
| Ridge Regression (L2 Regularization) | 0.1834 / 15.35% | 0.2432 / 14.78% | 0.6657 / 9.82% / 7.22% |
| Lasso Regression (L1 Regularization) | 0.1837 / 15.35% | 0.2433 / 14.78% | 0.6654 / 9.83% / 7.22% |
| ElasticNet Regression (L1 + L2) | 0.1767 / 15.42% | 0.2338 / 14.87% | 0.6597 / 9.91% / 7.31% |
| Decision Tree Regressor (Depth=6) | 0.1891 / 15.3% | 0.2151 / 15.05% | 0.6627 / 9.87% / 7.26% |
| Random Forest Regressor (Bagging) | 0.2069 / 15.13% | 0.2745 / 14.47% | 0.681 / 9.6% / 7.01% |
| Extra Trees Regressor | 0.2027 / 15.17% | 0.2753 / 14.46% | 0.6773 / 9.65% / 7.03% |
| AdaBoost Regressor (50 Estimators) | 0.1316 / 15.83% | 0.1665 / 15.51% | 0.4026 / 13.13% / 11.01% |
| Gradient Boosting Regressor (100 Trees) | 0.2192 / 15.01% | 0.2723 / 14.49% | 0.6855 / 9.53% / 7.0% |
| XGBoost Regressor | 0.2194 / 15.01% | 0.2746 / 14.47% | 0.6857 / 9.53% / 7.0% |
| K-Nearest Neighbors Regressor (k=7) | 0.092 / 16.19% | 0.1761 / 15.42% | 0.5815 / 10.99% / 8.38% |

</details>
<!-- BENCHMARKS_END -->

---

## Run in 60 Seconds

### Option A: Docker Compose (Zero Setup)

```bash
cp .env.example .env
docker compose up --build
# Open http://127.0.0.1:5000  (health check at /health)
```

### Option B: Local Python Virtual Environment

```bash
git clone https://github.com/Chaithanyarajpeddireddy-lgtm/LearnLift_MachineLearning.git
cd LearnLift_MachineLearning
python -m venv .venv
```

```powershell
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
.\scripts\dev.ps1 dev
```

```bash
# macOS / Linux
source .venv/bin/activate
pip install -r requirements-dev.txt
make dev
```

*(Optional — run against the full OULAD dataset instead of the built-in 1,200-row sample:)*

```bash
python scripts/download_oulad.py
python scripts/build_vle_features.py
python train.py
```

---

## Interactive Screenshots & Redesign Evidence

![LearnLift Interactive Walkthrough](docs/assets/demo.gif)

| Supervised Studio (Light) | Study Simulator (Dark) |
|---|---|
| ![Supervised Studio Light](docs/assets/screenshots/light/supervised.webp) | ![Study Simulator Dark](docs/assets/screenshots/dark/simulator.webp) |

| Risk Predictor (Light) | Analytics Leaderboard (Dark) |
|---|---|
| ![Risk Predictor Light](docs/assets/screenshots/light/predict.webp) | ![Analytics Leaderboard Dark](docs/assets/screenshots/dark/analytics.webp) |

### How It Works (`/how-it-works`)

Explore an interactive 10-stage walkthrough of LearnLift's ingestion, cleaning, Day-60 feature building, student-grouped splitting, model training, TreeSHAP explanation, and planned drift monitoring—complete with verified leakage-guard highlighting and a read-only **Follow one student** trace (`/api/pipeline/student`).

| How It Works (Light) | How It Works (Dark) |
|---|---|
| ![How It Works Light](docs/assets/screenshots/light/how-it-works.webp) | ![How It Works Dark](docs/assets/screenshots/dark/how-it-works.webp) |

Read [docs/redesign.md](docs/redesign.md) for side-by-side Before/After screenshots, Lighthouse/axe accessibility scores, and page load measurements (including reducing `/analytics` GET latency from `91.2 s` to sub-second benchmark lookups).

---

## System Architecture

```mermaid
flowchart LR
    A[Raw OULAD CSVs / Demo Sample] --> B[learnlift/data.py: Composite Joins & Day-60 Cutoff]
    V[Datasets/vle_summary.csv.gz] --> B
    B --> C[GroupShuffleSplit & 5-Fold GroupKFold]
    C --> D[ColumnTransformer Pipelines + train.py]
    D --> E[artifacts/clf.joblib, reg.joblib & metrics.json]
    E --> F[learnlift/web/: App Factory, CSP, Limiter & Guarded APIs]
```

See [docs/architecture.md](docs/architecture.md) and [docs/model-card.md](docs/model-card.md) for full details.

---

## Project Structure

```text
├── app.py                        # Thin WSGI entry point exposing `app`
├── train.py                      # Offline CLI trainer -> artifacts/*.joblib & metrics.json
├── gunicorn.conf.py              # Gunicorn worker/thread config reading env vars
├── pyproject.toml                # Single-source version (1.1.0), Ruff & pytest config
├── Dockerfile & docker-compose.yml
├── learnlift/                    # Core ML modules (data, models, unsupervised, inference, plots)
│   └── web/                      # Flask factory, config, security hooks, limiter & blueprints
├── templates/ & Static/          # 13 Jinja2 views (+404/500), CSS tokens, ECharts, JS controllers
├── scripts/                      # OULAD downloader, VLE aggregator, dev.ps1, benchmark renderer
├── tests/                        # Unit, leakage, DOM-ID contract, security & Playwright E2E suites
├── docs/                         # Architecture, API, Model Card, Data, Deployment, Redesign & Launch
├── artifacts/metrics.json        # Committed full-OULAD evaluation metrics
└── Datasets/vle_summary.csv.gz   # Compact VLE behavioral features
```

---

## API Overview

LearnLift exposes JSON and CSV endpoints under `/api/*` alongside `/health`:

- `GET /health` — Health, version (`1.1.0`), active data mode, and loaded artifact status
- `POST /api/predict` — Real-time grade prediction, pass probability, and TreeSHAP attributions
- `POST /api/simulate-impact` & `POST /api/simulate-curve` — Counterfactual What-If deltas and lever curves
- `POST /api/batch-predict` — Cohort scoring with server-side row cap (`2,000`) and XSS-safe client rendering
- `POST /api/run-supervised` & `POST /api/run-unsupervised` — On-demand execution across 30 ML models
- `POST /api/tune` & `POST /api/tune-sweep` — Hyperparameter playground and validation curve sweeps

Full request/response schemas and examples are documented in [docs/api.md](docs/api.md).

---

## Honest Data & Privacy Notes

- **Demo vs. Full OULAD:** The Docker image and fresh clones without local OULAD CSVs run on a deterministic **1,200-row synthetic sample** (`learnlift/demo_data.py`). Full benchmark metrics displayed on `/analytics` and in the tables above come strictly from the mounted **32,593-enrollment** OULAD dataset stored in `artifacts/metrics.json`. Raw OULAD CSVs are never committed (`Datasets/Datasets/*.csv` is gitignored); see [docs/data.md](docs/data.md).
- **Student Data Privacy:** Form predictions and CSV uploads execute **in memory only** and are never written to logs or disk (see [SECURITY.md](SECURITY.md)).

---

## Known Limitations & Roadmap

- **Limitations:** Predictions and simulator shifts capture statistical correlations from historical OULAD cohorts rather than causal intervention effects; not intended for automated high-stakes academic decisions ([docs/model-card.md](docs/model-card.md)).
- **Roadmap:** Per-module model retraining triggers, subgroup calibration audit view, and optional PostgreSQL telemetry persistence.

---

## Contributing, Citation & License

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

If you reference the underlying dataset, cite OULAD ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)):

> Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data*, 4, Article 170171. https://doi.org/10.1038/sdata.2017.171

Released under the [MIT License](LICENSE). Author: P. Chaithanya Raj (`CITATION.cff`).
