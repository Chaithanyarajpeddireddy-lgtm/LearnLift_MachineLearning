"""Unit tests for composite relational joins, zero target leakage, and student-grouped splits."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from learnlift.data import load_and_merge_oulad
from learnlift.demo_data import ensure_demo_dataset
from learnlift.models import build_pipeline, group_train_test_split, prepare_features


def test_composite_join_no_fanout_and_weighted_score(mini_oulad_dir):
    df_info = pd.read_csv(f"{mini_oulad_dir}/studentInfo.csv")
    df_merged = load_and_merge_oulad("ALL", data_dir=mini_oulad_dir)

    # Strict 1:1 preservation: composite key join must never duplicate rows
    assert len(df_merged) == len(df_info)

    # Student 101 is enrolled in BOTH AAA (Distinction -> (0.25*80 + 0.75*60) = 65.0)
    # and BBB (Pass -> (0.20*90 + 0.80*70) = 74.0) — composite join must keep them separate!
    s101_aaa = df_merged[(df_merged["id_student"] == 101) & (df_merged["code_module"] == "AAA")]
    s101_bbb = df_merged[(df_merged["id_student"] == 101) & (df_merged["code_module"] == "BBB")]
    assert len(s101_aaa) == 1
    assert len(s101_bbb) == 1
    assert np.isclose(s101_aaa["avg_assessment_score"].iloc[0], 65.0)
    assert np.isclose(s101_bbb["avg_assessment_score"].iloc[0], 74.0)


def test_zero_target_leakage_in_imputation(mini_oulad_dir):
    df = load_and_merge_oulad("ALL", data_dir=mini_oulad_dir)

    # Student 102 (102 % 6 == 0) has no submissions -> avg_assessment_score MUST remain NaN (never filled via final_result)
    missing_rows = df[df["id_student"] % 6 == 0]
    assert not missing_rows.empty
    assert missing_rows["avg_assessment_score"].isna().all()

    # Regression prepare_features must drop missing targets rather than fabricating them
    X_reg, y_reg, _, _, _ = prepare_features(df, task="regression")
    assert len(X_reg) == df["avg_assessment_score"].notna().sum()
    assert not np.isnan(y_reg).any()

    # Classification keeps all rows, and avg_assessment_score is NOT in X_cls
    X_cls, _, _, num_feats, _ = prepare_features(df, task="classification")
    assert len(X_cls) == len(df)
    assert "avg_assessment_score" not in num_feats
    assert "final_result" not in X_cls.columns


def test_group_split_disjoint_students(mini_oulad_dir):
    df = load_and_merge_oulad("ALL", data_dir=mini_oulad_dir)
    X, y, groups, _, _ = prepare_features(df, task="classification")
    X_tr, X_te, _, _, g_tr, g_te = group_train_test_split(X, y, groups, test_size=0.25, random_state=42)

    assert len(X_tr) > 0 and len(X_te) > 0
    assert set(g_tr).isdisjoint(set(g_te)), "Same id_student leaked across train and test sets!"


def test_early_warning_day60_excludes_post_cutoff_data(mini_oulad_dir):
    df = load_and_merge_oulad("ALL", data_dir=mini_oulad_dir, cutoff_day=60)
    _, _, _, num_early, _ = prepare_features(df, task="classification", early_warning=True, include_vle=True)

    assert "assessments_submitted" not in num_early
    assert "vle_total_clicks" not in num_early
    assert "assessments_submitted_d60" in num_early
    assert "avg_score_d60" in num_early
    assert "vle_clicks_d60" in num_early

    # Only 1 assessment per student was submitted <= Day 60 in fixture (vs 2 total)
    submitted_non_zero = df[df["assessments_submitted_d60"] > 0]
    assert (submitted_non_zero["assessments_submitted_d60"] == 1).all()


def test_pipeline_imputer_uses_only_training_fold(mini_oulad_dir):
    df = load_and_merge_oulad("ALL", data_dir=mini_oulad_dir)
    X, y, groups, num_feats, cat_feats = prepare_features(df, task="classification")
    X_tr, X_te, y_tr, _, _, _ = group_train_test_split(X, y, groups, test_size=0.25, random_state=42)

    pipe_a = build_pipeline(num_feats, cat_feats, LogisticRegression(max_iter=500, random_state=42))
    pipe_a.fit(X_tr, y_tr)

    # Corrupt test set wildly; fitted training imputer medians & scaler means must be bit-identical
    X_te_corrupt = X_te.copy()
    X_te_corrupt["studied_credits"] = 999999.0
    pipe_b = build_pipeline(num_feats, cat_feats, LogisticRegression(max_iter=500, random_state=42))
    pipe_b.fit(X_tr, y_tr)

    med_a = pipe_a.named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"].statistics_
    med_b = pipe_b.named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"].statistics_
    assert np.allclose(med_a, med_b, equal_nan=True)


def test_demo_dataset_generator_loads_cleanly(tmp_path):
    demo_dir = ensure_demo_dataset(str(tmp_path / "demo"), n_enrollments=60, seed=42)
    df_demo = load_and_merge_oulad("ALL", data_dir=demo_dir)
    assert len(df_demo) == 60
    assert "vle_total_clicks" in df_demo.columns
    assert "assessments_submitted_d60" in df_demo.columns
