# LearnLift REST API Reference

All JSON endpoints accept `application/json` (max request body size `2 MB`, configurable via `MAX_CONTENT_LENGTH`) and return structured errors on invalid inputs:

```json
{
  "status": "error",
  "message": "Field 'studied_credits' must be >= 0.0, got -50.0"
}
```

Training endpoints (`/api/run-supervised`, `/api/run-unsupervised`, `/api/tune`, `/api/tune-sweep`, `/api/analytics-live`, `/api/batch-predict`) enforce rate limiting (`429` + `Retry-After`) and bounded training concurrency (`503` + `Retry-After`).

---

## Health & Metadata

### `GET /health`
Returns server status, version from `pyproject.toml`, data mode, and pre-trained artifact status.

```json
{
  "artifacts_loaded": true,
  "demo_mode": false,
  "status": "ok",
  "version": "1.1.0"
}
```

### `GET /api/modules`
Lists available OULAD module filters (`ALL`, `AAA`–`GGG`).

### `GET /api/eda-charts?module=ALL&fallback=0`
Returns ECharts payloads (`histogram`, `outcomes`, `scatter`, `heatmap`) and cohort EDA statistics (`eda`). Pass `fallback=1` to include base64 Matplotlib PNG fallbacks.

### `GET /api/pipeline/student?seed=0&module=ALL`
Returns a single anonymized sample student (`id_student` stripped) traced across pipeline stages: raw background profile, engineered full-course & Day-60 features, default 80/20 `GroupShuffleSplit` fold assignment, and predicted outcome with the top 3 TreeSHAP drivers.

---

### `GET /api/export-preprocessed?module=ALL&early_warning=0`
Streams the preprocessed tabular feature matrix as a CSV attachment.

---

## Inference & Counterfactual Simulation

### `POST /api/predict`
Scores weighted assessment grade, pass probability, risk of not passing (`dropout_risk_probability`, equal to `100% - pass_probability`), and TreeSHAP prediction drivers for one student record. Student data is processed strictly in memory and never stored or logged.

**Request:**
```json
{
  "code_module": "BBB",
  "gender": "M",
  "highest_education": "A Level or Equivalent",
  "imd_band": "50-60%",
  "age_band": "0-35",
  "disability": "N",
  "studied_credits": 60,
  "num_of_prev_attempts": 0,
  "assessments_submitted": 4,
  "registration_lead_time": 45
}
```

**Response (`200`):**
```json
{
  "status": "success",
  "predicted_grade": 70.1,
  "predicted_grade_formatted": "70.1%",
  "pass_probability": 40.2,
  "dropout_risk_probability": 59.8,
  "is_pass": false,
  "explanations": [
    {"direction": "negative", "feature": "Assessments Submitted (4.0)", "impact": -0.908},
    {"direction": "positive", "feature": "Vle Active Days", "impact": 0.65}
  ]
}
```

### `POST /api/simulate-impact` & `POST /api/simulate`
Compares a student's editable baseline against simulated engagement levers. `/api/simulate-impact` requires explicit `code_module`, `base_*`, and `sim_*` fields and also returns per-lever isolated deltas (`delta_dropout` represents the percentage-point change in risk of not passing, `100% - pass_probability`).

**Request:**
```json
{
  "code_module": "BBB",
  "base_submitted": 3,
  "base_credits": 120,
  "base_lead_time": 10,
  "sim_submitted": 6,
  "sim_credits": 60,
  "sim_lead_time": 60
}
```

**Response (`200` excerpt):**
```json
{
  "status": "success",
  "best_single_lever": "submitted",
  "delta_grade": 0.7,
  "delta_pass_prob": 34.9,
  "delta_dropout": -34.9,
  "improved": true
}
```

### `POST /api/simulate-curve`
Evaluates predicted pass probability across the range of one lever (`submitted`, `credits`, or `lead_time`).

### `POST /api/batch-predict`
Scores a list of student objects (`students`, capped at `LL_BATCH_ROW_CAP`, default `2000`) and returns risk tiers (`success`, `warning`, `danger`) sorted by risk.

---

## Supervised, Unsupervised & Tuning

### `POST /api/run-supervised`
Trains and evaluates one classifier (`12` models) or regressor (`12` models) on a student-grouped holdout split (`test_size` in `[0.05, 0.5]`, optional `early_warning: true`).

**Request:**
```json
{
  "type": "classification",
  "model": "lr",
  "test_size": 0.2,
  "early_warning": false
}
```

**Response (`200`):**
```json
{
  "status": "success",
  "result": {
    "key": "lr",
    "name": "Logistic Regression",
    "acc": 88.22,
    "f1": 87.71,
    "auc": 94.12,
    "prec": 86.93,
    "rec": 88.51,
    "spec": 87.96,
    "train_samples": 26122,
    "test_samples": 6471,
    "fit_time_ms": 296.13
  }
}
```

### `POST /api/run-unsupervised`
Runs `kmeans`, `hierarchical`, `dbscan`, `pca`, `tsne`, or `umap` and returns cluster summaries plus downsampled interactive 2D coordinates.

### `POST /api/tune` & `POST /api/tune-sweep`
Fits `dt`, `rf`, `gb`, `knn`, or `lr` with custom hyperparameters (`200` with `train_acc`, `test_acc`, `gap`, `diagnosis`, `confusion_matrix`) or evaluates a full validation curve sweep.

### `POST /api/analytics-live`
Runs all `24` supervised models dynamically against the currently mounted dataset and module filter.
