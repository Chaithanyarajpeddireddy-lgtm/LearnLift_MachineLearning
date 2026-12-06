"""
train.py — Offline CLI training & evaluation script for LearnLift.
Fits production classification & regression pipelines on OULAD using student-grouped
GroupShuffleSplit and 5-fold GroupKFold CV, serializing artifacts/clf.joblib,
artifacts/reg.joblib, and artifacts/metrics.json.
"""

import argparse
import json
import os
import time

import joblib

from learnlift.data import load_and_merge_oulad
from learnlift.models import (
    CLASSIFICATION_REGISTRY,
    REGRESSION_REGISTRY,
    evaluate_group_cv,
    run_single_classification_model,
    run_single_regression_model,
)


def train_and_export(artifacts_dir: str = "artifacts", include_cv: bool = True, prod_only: bool = False) -> dict:
    os.makedirs(artifacts_dir, exist_ok=True)
    t0 = time.time()

    df_vle = load_and_merge_oulad("ALL", include_vle=True)

    # 1. Production models (Full-course with VLE clickstreams)
    clf_prod = run_single_classification_model(df_vle, "lightgbm", force_retrain=True, early_warning=False, include_vle=True)
    reg_prod = run_single_regression_model(df_vle, "xgb_reg", force_retrain=True, early_warning=False, include_vle=True)

    clf_path = os.path.join(artifacts_dir, "clf.joblib")
    reg_path = os.path.join(artifacts_dir, "reg.joblib")
    joblib.dump(clf_prod["pipeline"], clf_path, compress=3)
    joblib.dump(reg_prod["pipeline"], reg_path, compress=3)

    if prod_only:
        elapsed = round(time.time() - t0, 2)
        print(f"Saved production artifacts {clf_path} and {reg_path} in {elapsed}s")
        return {"clf_path": clf_path, "reg_path": reg_path, "total_train_seconds": elapsed}

    df_no_vle = load_and_merge_oulad("ALL", include_vle=False)

    # 2. Benchmark suite across modes:
    #    (a) Without VLE, (b) With VLE, (c) Early-Warning Pre-Cutoff Day 60
    cls_no_vle = [
        {k: v for k, v in run_single_classification_model(df_no_vle, key, force_retrain=True, early_warning=False, include_vle=False).items() if k != "pipeline"}
        for key in CLASSIFICATION_REGISTRY
    ]
    reg_no_vle = [
        {k: v for k, v in run_single_regression_model(df_no_vle, key, force_retrain=True, early_warning=False, include_vle=False).items() if k != "pipeline"}
        for key in REGRESSION_REGISTRY
    ]

    cls_with_vle = [
        {k: v for k, v in run_single_classification_model(df_vle, key, force_retrain=True, early_warning=False, include_vle=True).items() if k != "pipeline"}
        for key in CLASSIFICATION_REGISTRY
    ]
    reg_with_vle = [
        {k: v for k, v in run_single_regression_model(df_vle, key, force_retrain=True, early_warning=False, include_vle=True).items() if k != "pipeline"}
        for key in REGRESSION_REGISTRY
    ]

    cls_day60 = [
        {k: v for k, v in run_single_classification_model(df_vle, key, force_retrain=True, early_warning=True, include_vle=True).items() if k != "pipeline"}
        for key in CLASSIFICATION_REGISTRY
    ]
    reg_day60 = [
        {k: v for k, v in run_single_regression_model(df_vle, key, force_retrain=True, early_warning=True, include_vle=True).items() if k != "pipeline"}
        for key in REGRESSION_REGISTRY
    ]

    cv_results = {}
    if include_cv:
        cv_results = {
            "clf_no_vle_cv5": evaluate_group_cv(df_no_vle, "classification", "lightgbm", n_splits=5, early_warning=False, include_vle=False),
            "clf_with_vle_cv5": evaluate_group_cv(df_vle, "classification", "lightgbm", n_splits=5, early_warning=False, include_vle=True),
            "clf_day60_cv5": evaluate_group_cv(df_vle, "classification", "lightgbm", n_splits=5, early_warning=True, include_vle=True),
            "reg_no_vle_cv5": evaluate_group_cv(df_no_vle, "regression", "xgb_reg", n_splits=5, early_warning=False, include_vle=False),
            "reg_with_vle_cv5": evaluate_group_cv(df_vle, "regression", "xgb_reg", n_splits=5, early_warning=False, include_vle=True),
            "reg_day60_cv5": evaluate_group_cv(df_vle, "regression", "xgb_reg", n_splits=5, early_warning=True, include_vle=True),
        }

    metrics = {
        "dataset_rows": int(len(df_vle)),
        "regression_rows": int(df_vle["avg_assessment_score"].notna().sum()),
        "total_train_seconds": round(time.time() - t0, 2),
        "artifacts": {
            "clf_path": clf_path,
            "reg_path": reg_path,
            "clf_model": "lightgbm",
            "reg_model": "xgb_reg",
        },
        "classification_no_vle": cls_no_vle,
        "regression_no_vle": reg_no_vle,
        "classification_with_vle": cls_with_vle,
        "regression_with_vle": reg_with_vle,
        "classification_day60": cls_day60,
        "regression_day60": reg_day60,
        "group_cv_5fold": cv_results,
    }

    metrics_path = os.path.join(artifacts_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)

    print(f"Saved {clf_path}, {reg_path}, and {metrics_path} in {metrics['total_train_seconds']}s")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and persist LearnLift production artifacts")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--skip-cv", action="store_true")
    parser.add_argument("--prod-only", action="store_true")
    args = parser.parse_args()
    train_and_export(artifacts_dir=args.artifacts_dir, include_cv=not args.skip_cv, prod_only=args.prod_only)
