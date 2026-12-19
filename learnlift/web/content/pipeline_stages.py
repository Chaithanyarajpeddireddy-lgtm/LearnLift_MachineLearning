"""
Runtime-computed definitions for LearnLift's 10-stage interactive ML workflow (/how-it-works).

All dataset counts, benchmark numbers, model registry counts, feature lists,
and compressed file sizes are computed directly from repository modules and
artifacts/metrics.json rather than hard-coded.
"""

from __future__ import annotations

import os
from typing import Any

from learnlift import CLASSIFICATION_REGISTRY, REGRESSION_REGISTRY
from learnlift.models import (
    BASE_NUM_FEATURES,
    CAT_FEATURES,
    EARLY_NUM_FEATURES,
    VLE_D60_FEATURES,
    VLE_FULL_FEATURES,
)
from learnlift.unsupervised import CANDIDATE_UNSUP_FEATURES
from learnlift.web.config import APP_ROOT
from learnlift.web.services import load_benchmark_metrics

GITHUB_REPO_URL = os.getenv(
    "LL_GITHUB_REPO_URL",
    "https://github.com/Chaithanyarajpeddireddy-lgtm/LearnLift_MachineLearning",
).rstrip("/")
GITHUB_REF = os.getenv("LL_GITHUB_REF", "develop").strip() or "develop"
GITHUB_BLOB_BASE = f"{GITHUB_REPO_URL}/blob/{GITHUB_REF}"

# Source: docs/data.md — raw uncompressed studentVle.csv row count (file is gitignored).
RAW_CLICKSTREAM_ROWS = 10_655_280


def _code_link(label: str, rel_path: str) -> dict[str, str]:
    target = APP_ROOT / rel_path
    exists = target.is_file()
    return {
        "label": label,
        "path": rel_path,
        "url": f"{GITHUB_BLOB_BASE}/{rel_path}" if exists else GITHUB_REPO_URL,
    }


def _vle_summary_size_label() -> str:
    vle_path = APP_ROOT / "Datasets" / "vle_summary.csv.gz"
    if vle_path.is_file():
        return f"{vle_path.stat().st_size / 1024:.1f} KB"
    return "unavailable"


def _fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "--"


def build_pipeline_stages_payload(module_count: int = 7, batch_row_cap: int = 2000) -> dict[str, Any]:
    """Assemble the 10 workflow stages and benchmark comparison chart from live project state."""
    metrics = load_benchmark_metrics()
    cv = metrics.get("group_cv_5fold", {})

    clf_no_vle = cv.get("clf_no_vle_cv5", {})
    clf_with_vle = cv.get("clf_with_vle_cv5", {})
    clf_day60 = cv.get("clf_day60_cv5", {})
    reg_day60 = cv.get("reg_day60_cv5", {})

    cls_holdout = metrics.get("classification_with_vle", [])
    sample_holdout = cls_holdout[0] if cls_holdout else {}

    dataset_rows = int(metrics.get("dataset_rows", 0) or 0)
    regression_rows = int(metrics.get("regression_rows", 0) or 0)
    n_splits = int(clf_with_vle.get("n_splits", 5) or 5)
    holdout_train = sample_holdout.get("train_samples", 0)
    holdout_test = sample_holdout.get("test_samples", 0)

    cls_count = len(CLASSIFICATION_REGISTRY)
    reg_count = len(REGRESSION_REGISTRY)
    unsup_count = 6
    total_models = cls_count + reg_count + unsup_count

    full_feature_count = len(BASE_NUM_FEATURES) + len(VLE_FULL_FEATURES) + len(CAT_FEATURES)
    early_feature_count = len(EARLY_NUM_FEATURES) + len(VLE_D60_FEATURES) + len(CAT_FEATURES)
    vle_size = _vle_summary_size_label()

    stages = [
        {
            "id": 1,
            "anchor": "stage-1",
            "title": "Frame the problem",
            "status": "built",
            "status_label": "Implemented",
            "student_focus": "profile",
            "what_happens": "Define dual prediction targets (pass/fail completion and weighted grade 0–100%) alongside an early-warning cutoff.",
            "in_learnlift": (
                "LearnLift models student retention in two complementary views: binary completion classification "
                "(Pass or Distinction vs. Fail or Withdrawn) and continuous weighted assessment forecasting. "
                "To support actionable interventions mid-semester, models can also run strictly in Day-60 early-warning mode."
            ),
            "facts": [
                {"label": "Prediction tasks", "value": "Binary + Grade R²", "note": "Classification and regression"},
                {"label": "Full OULAD cohort", "value": _fmt_int(dataset_rows), "note": "Classification enrollments"},
                {"label": "Graded regression rows", "value": _fmt_int(regression_rows), "note": "Rows with scored submissions"},
            ],
            "leakage_guards": [],
            "app_links": [
                {"label": "Overview", "href": "/"},
                {"label": "About methodology", "href": "/about"},
            ],
            "code_links": [
                _code_link("learnlift/models.py", "learnlift/models.py"),
            ],
        },
        {
            "id": 2,
            "anchor": "stage-2",
            "title": "Ingest the data",
            "status": "built",
            "status_label": "Implemented",
            "student_focus": "raw",
            "what_happens": "Load relational student tables and pre-aggregated clickstream telemetry across course presentations.",
            "in_learnlift": (
                f"Course enrollments across {module_count} OULAD modules are joined with assessment records, registration lead times, "
                f"and pre-aggregated VLE telemetry stored in Datasets/vle_summary.csv.gz ({vle_size}, compressed from "
                f"{RAW_CLICKSTREAM_ROWS:,} raw clickstream rows documented in docs/data.md). When raw CSVs are unmounted, "
                "learnlift.demo_data generates a deterministic OULAD-compatible demo sample."
            ),
            "facts": [
                {"label": "Course modules", "value": str(module_count), "note": "AAA through GGG"},
                {"label": "VLE feature archive", "value": vle_size, "note": "Datasets/vle_summary.csv.gz"},
                {"label": "Raw VLE log rows", "value": f"{RAW_CLICKSTREAM_ROWS:,}", "note": "Source: docs/data.md"},
            ],
            "leakage_guards": [],
            "app_links": [
                {"label": "Dataset explorer", "href": "/dataset"},
            ],
            "code_links": [
                _code_link("learnlift/data.py", "learnlift/data.py"),
                _code_link("scripts/build_vle_features.py", "scripts/build_vle_features.py"),
            ],
        },
        {
            "id": 3,
            "anchor": "stage-3",
            "title": "Clean and validate",
            "status": "built",
            "status_label": "Implemented",
            "student_focus": "raw",
            "what_happens": "Enforce relational 1:1 joins, compute weighted assessment scores, and block target leakage from missing scores.",
            "in_learnlift": (
                "Relational tables merge on the composite key (code_module, code_presentation, id_student) with registration rows "
                "deduplicated 1:1 so repeat students never fan out rows. Unsubmitted assessment averages stay NaN instead of being "
                "filled from final_result, and regression drops ungraded targets cleanly."
            ),
            "facts": [
                {"label": "Join key arity", "value": "3 columns", "note": "Module + presentation + student"},
                {"label": "Missing score policy", "value": "Keep NaN", "note": "Zero final_result leakage"},
                {"label": "Validation rules", "value": "Finite checks", "note": "API payload clamping"},
            ],
            "leakage_guards": [
                {
                    "label": "Composite 1:1 join integrity",
                    "detail": "Verified in tests/test_data_and_leakage.py so multi-module students never duplicate rows.",
                },
                {
                    "label": "No target-conditioned imputation",
                    "detail": "Missing avg_assessment_score rows remain NaN and are excluded from classification features.",
                },
            ],
            "app_links": [
                {"label": "Dataset explorer", "href": "/dataset"},
                {"label": "Pre-processing", "href": "/preprocessing"},
            ],
            "code_links": [
                _code_link("learnlift/data.py", "learnlift/data.py"),
                _code_link("tests/test_data_and_leakage.py", "tests/test_data_and_leakage.py"),
            ],
        },
        {
            "id": 4,
            "anchor": "stage-4",
            "title": "Explore",
            "status": "built",
            "status_label": "Implemented",
            "student_focus": "raw",
            "what_happens": "Inspect class balance, grade histograms, education subgroup pass rates, and numeric feature correlations.",
            "in_learnlift": (
                "Exploratory views compute completion rates, education and age bracket differences, and interactive ECharts "
                "histograms, scatters, and correlation heatmaps across modules."
            ),
            "facts": [
                {"label": "Interactive plots", "value": "4 ECharts views", "note": "With Matplotlib fallback"},
                {"label": "Unsupervised features", "value": str(len(CANDIDATE_UNSUP_FEATURES)), "note": "Numeric engagement signals"},
                {"label": "Subgroup cuts", "value": "Edu + Age", "note": "Pass rates and mean grades"},
            ],
            "leakage_guards": [],
            "app_links": [
                {"label": "EDA analytics", "href": "/eda"},
                {"label": "Visualizations", "href": "/visualization"},
            ],
            "code_links": [
                _code_link("learnlift/plots.py", "learnlift/plots.py"),
                _code_link("learnlift/data.py", "learnlift/data.py"),
            ],
        },
        {
            "id": 5,
            "anchor": "stage-5",
            "title": "Build features",
            "status": "built",
            "status_label": "Implemented",
            "student_focus": "features",
            "what_happens": "Assemble numeric engagement signals, categorical attributes, and strict Day-60 cutoff windows.",
            "in_learnlift": (
                "Full-course models consume credit load, previous attempts, submissions, lead time, VLE activity summaries, "
                "and six categorical context columns. Enabling early-warning mode swaps full-term counts for strict date <= 60 "
                "submission and clickstream aggregates."
            ),
            "facts": [
                {"label": "Full-course inputs", "value": f"{full_feature_count} columns", "note": f"{len(BASE_NUM_FEATURES) + len(VLE_FULL_FEATURES)} num + {len(CAT_FEATURES)} cat"},
                {"label": "Day-60 inputs", "value": f"{early_feature_count} columns", "note": f"{len(EARLY_NUM_FEATURES) + len(VLE_D60_FEATURES)} num + {len(CAT_FEATURES)} cat"},
                {"label": "Activity cutoff", "value": "Day <= 60", "note": "Excludes late-term signals"},
            ],
            "leakage_guards": [
                {
                    "label": "Temporal Day-60 cutoff",
                    "detail": "Early-warning runs drop full-course assessments_submitted and vle_total_clicks, keeping only date <= 60 signals.",
                },
            ],
            "app_links": [
                {"label": "Pre-processing", "href": "/preprocessing"},
                {"label": "Day-60 supervised view", "href": "/supervised?early_warning=1"},
            ],
            "code_links": [
                _code_link("learnlift/data.py", "learnlift/data.py"),
                _code_link("learnlift/models.py", "learnlift/models.py"),
            ],
        },
        {
            "id": 6,
            "anchor": "stage-6",
            "title": "Split the data",
            "status": "built",
            "status_label": "Implemented",
            "student_focus": "split",
            "what_happens": "Partition students with grouped splits so repeat enrollees never cross train and test boundaries.",
            "in_learnlift": (
                f"Both default 80/20 holdouts and {n_splits}-fold GroupKFold benchmarks group strictly by id_student. "
                "Median numeric imputation, mode categorical imputation, standardization, and one-hot encoding live inside "
                "scikit-learn ColumnTransformer pipelines fitted only on training folds."
            ),
            "facts": [
                {"label": "Group key", "value": "id_student", "note": "Zero student overlap across folds"},
                {"label": "Holdout train / test", "value": f"{_fmt_int(holdout_train)} / {_fmt_int(holdout_test)}", "note": "Default 80/20 full OULAD split"},
                {"label": "Cross-validation", "value": f"{n_splits}-fold GroupKFold", "note": "Full-benchmark protocol"},
            ],
            "leakage_guards": [
                {
                    "label": "Student-grouped GroupShuffleSplit & GroupKFold",
                    "detail": "Same id_student across multiple modules always stays on one side of every split.",
                },
                {
                    "label": "Train-fold-only preprocessing",
                    "detail": "ColumnTransformer SimpleImputer medians and StandardScaler means are fit strictly inside each training fold.",
                },
            ],
            "app_links": [
                {"label": "Supervised studio", "href": "/supervised"},
            ],
            "code_links": [
                _code_link("learnlift/models.py", "learnlift/models.py"),
                _code_link("tests/test_data_and_leakage.py", "tests/test_data_and_leakage.py"),
            ],
        },
        {
            "id": 7,
            "anchor": "stage-7",
            "title": "Train and tune",
            "status": "built",
            "status_label": "Implemented",
            "student_focus": "split",
            "what_happens": "Fit classifiers, regressors, clustering/manifold algorithms, and hyperparameter sweeps with bounded guards.",
            "in_learnlift": (
                f"The registries expose {cls_count} classifiers, {reg_count} regressors, and {unsup_count} unsupervised methods "
                "with production serialization of LightGBM (classifier) and XGBoost (regressor). Users can sweep parameters interactively."
            ),
            "facts": [
                {"label": "Total registered models", "value": str(total_models), "note": f"{cls_count} cls · {reg_count} reg · {unsup_count} unsup"},
                {"label": "Production pipelines", "value": "LightGBM + XGBoost", "note": "Saved to artifacts/*.joblib"},
                {"label": "Tuning sweeps", "value": "5 model families", "note": "Train vs. test curves"},
            ],
            "leakage_guards": [],
            "app_links": [
                {"label": "Supervised studio", "href": "/supervised"},
                {"label": "Unsupervised", "href": "/unsupervised"},
                {"label": "Tuning playground", "href": "/playground"},
            ],
            "code_links": [
                _code_link("learnlift/models.py", "learnlift/models.py"),
                _code_link("learnlift/unsupervised.py", "learnlift/unsupervised.py"),
            ],
        },
        {
            "id": 8,
            "anchor": "stage-8",
            "title": "Evaluate and explain",
            "status": "built",
            "status_label": "Implemented",
            "student_focus": "prediction",
            "has_chart": True,
            "what_happens": "Compare no-clickstream vs. clickstream CV accuracy and Day-60 performance, and explain predictions with TreeSHAP.",
            "in_learnlift": (
                "Full OULAD benchmarks stored in artifacts/metrics.json quantify the gain from adding VLE behavioral telemetry "
                "and show Day-60 early-warning accuracy and grade R². Per-student risk scores include native LightGBM TreeSHAP drivers."
            ),
            "facts": [
                {"label": "No VLE vs With VLE Acc", "value": f"{clf_no_vle.get('cv_acc_mean', '--')}% -> {clf_with_vle.get('cv_acc_mean', '--')}%", "note": f"{n_splits}-fold CV LightGBM"},
                {"label": "Day-60 ROC-AUC", "value": f"{clf_day60.get('cv_auc_mean', '--')}%", "note": "LightGBM early warning"},
                {"label": "Day-60 Grade R²", "value": str(reg_day60.get("cv_r2_mean", "--")), "note": "XGBoost regressor CV"},
            ],
            "leakage_guards": [
                {
                    "label": "Post-fit local TreeSHAP attribution",
                    "detail": "compute_local_explanations inspects only the predicted sample's active transformed features via pred_contrib=True.",
                },
            ],
            "app_links": [
                {"label": "Leaderboard", "href": "/analytics"},
                {"label": "Risk predictor", "href": "/predict"},
            ],
            "code_links": [
                _code_link("train.py", "train.py"),
                _code_link("learnlift/inference.py", "learnlift/inference.py"),
            ],
        },
        {
            "id": 9,
            "anchor": "stage-9",
            "title": "Deploy and use",
            "status": "built",
            "status_label": "Implemented",
            "student_focus": "prediction",
            "what_happens": "Deliver interactive advisor workflows through a hardened Flask app factory and non-root Gunicorn container.",
            "in_learnlift": (
                "Pre-trained pipelines serve live student predictions, Study Simulator delta sweeps, and in-memory batch CSV cohort "
                "screening behind strict script-src 'self' CSP, Flask-Limiter rate controls, and bounded training concurrency."
            ),
            "facts": [
                {"label": "Runtime architecture", "value": "Flask + Gunicorn", "note": "Non-root appuser container"},
                {"label": "Student privacy", "value": "In-memory only", "note": "Inputs never written to disk"},
                {"label": "Batch row cap", "value": f"{batch_row_cap:,} rows", "note": "Configurable via LL_BATCH_ROW_CAP"},
            ],
            "leakage_guards": [],
            "app_links": [
                {"label": "Study simulator", "href": "/simulator"},
                {"label": "Risk predictor", "href": "/predict"},
                {"label": "Cohort analyzer", "href": "/batch"},
            ],
            "code_links": [
                _code_link("learnlift/web/__init__.py", "learnlift/web/__init__.py"),
                _code_link("Dockerfile", "Dockerfile"),
            ],
        },
        {
            "id": 10,
            "anchor": "stage-10",
            "title": "Monitor",
            "status": "planned",
            "status_label": "Not built yet",
            "student_focus": "prediction",
            "what_happens": "Track ongoing feature distribution drift, subgroup calibration, and outcome shifts across new cohorts.",
            "in_learnlift": (
                "Not built yet. Feature-drift monitoring (comparing incoming cohort distributions against OULAD training baselines), "
                "scheduled calibration audits across modules, and automated retrain triggers are planned for future releases."
            ),
            "facts": [
                {"label": "Implementation status", "value": "Not built yet", "note": "Planned roadmap item"},
                {"label": "Planned checks", "value": "Feature drift", "note": "PSI / KS distribution check"},
                {"label": "Health probe today", "value": "GET /health", "note": "Liveness + artifact check only"},
            ],
            "leakage_guards": [],
            "app_links": [
                {"label": "About & roadmap", "href": "/about"},
            ],
            "code_links": [
                _code_link("docs/model-card.md", "docs/model-card.md"),
            ],
        },
    ]

    chart_data = {
        "labels": [
            "No VLE\nCV Accuracy",
            "With VLE\nCV Accuracy",
            "With VLE\nROC-AUC",
            "Day-60\nROC-AUC",
        ],
        "values": [
            clf_no_vle.get("cv_acc_mean", 0),
            clf_with_vle.get("cv_acc_mean", 0),
            clf_with_vle.get("cv_auc_mean", 0),
            clf_day60.get("cv_auc_mean", 0),
        ],
        "n_splits": n_splits,
    }

    return {
        "stages": stages,
        "chart": chart_data,
        "dataset_rows": dataset_rows,
        "total_models": total_models,
        "vle_size": vle_size,
    }
