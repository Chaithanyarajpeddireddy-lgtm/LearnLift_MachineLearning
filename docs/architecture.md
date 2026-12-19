# LearnLift Architecture

## System Overview

LearnLift separates leak-free tabular ML modeling (`learnlift/`) from its hardened Flask web delivery layer (`learnlift/web/`).

```mermaid
flowchart LR
    CSV["Raw OULAD CSVs / Demo Generator"] --> DATA["learnlift/data.py\nComposite Joins + Weighted Scores + Day-60 Cutoff"]
    VLE["Datasets/vle_summary.csv.gz"] --> DATA
    DATA --> ML["learnlift/models.py & unsupervised.py\nGroupShuffleSplit + 5-Fold GroupKFold + Pipelines"]
    ML --> ART["artifacts/clf.joblib, reg.joblib, metrics.json"]
    ART --> WEB["learnlift/web/\ncreate_app() + Blueprints (pages, api)"]
    ML --> WEB
    WEB --> SEC["Security & Guards\nCSP, Flask-Limiter, Training Semaphore, Gzip"]
```

## Directory Responsibilities

- `learnlift/data.py`: Relational merging on `(code_module, code_presentation, id_student)`, 1:1 registration deduplication, weighted grading (`sum(weight * score) / sum(weight)`), Day-60 cutoff filtering (`date <= 60`), and VLE clickstream merging.
- `learnlift/demo_data.py`: Generates a deterministic `1,200`-row OULAD-schema sample when raw CSVs are absent or `LL_DEMO_MODE=1`.
- `learnlift/models.py`: 12 classification pipelines, 12 regression pipelines, student-grouped splitting (`GroupShuffleSplit`, `GroupKFold`), hyperparameter tuning, and sweep curves.
- `learnlift/unsupervised.py`: K-Means, Hierarchical Ward clustering, DBSCAN outlier screening, PCA, t-SNE, and UMAP (with Isomap fallback).
- `learnlift/inference.py`: Single-student inference, TreeSHAP feature attributions, batch scoring, counterfactual What-If deltas, and lever response curves.
- `learnlift/web/`:
  - `config.py`: Environment-driven `Config` and single-source package version from `pyproject.toml`.
  - `services.py`: In-memory dataset caching, artifact loading, metrics cache, asset-version hashing, and strict finite numeric/payload validation.
  - `extensions.py`: `Flask-Limiter` setup and `BoundedSemaphore(LL_MAX_TRAINING)` concurrency guard with wall-clock timeout.
  - `security.py`: Request ID tracing (`X-Request-ID`), security headers (`Content-Security-Policy`, `nosniff`, `Referrer-Policy`, `Permissions-Policy`), caching rules, and gzip compression.
  - `blueprints/pages.py` & `blueprints/api.py`: Interactive HTML routes (`14` workspace pages + `404`/`500`) and JSON/CSV endpoints.
  - `content/pipeline_stages.py`: Runtime-computed 10-stage workflow metadata for `/how-it-works`, combining `artifacts/metrics.json`, model registries, feature definitions, and `Datasets/vle_summary.csv.gz` size with verified leakage guards and anonymized student traces (`GET /api/pipeline/student`).
- `Static/`: Token-driven modular CSS (`tokens.css`, `shell.css`, `components.css`, `pages.css`), CSP-compliant vanilla JS controllers (`script-src 'self'`), bundled Apache ECharts & Papa Parse, local Open Sans `.woff2` fonts, SVG favicon, and social preview image.
