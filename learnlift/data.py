"""
learnlift/data.py — Relational OULAD ingestion, composite-key merging,
weighted assessment scoring, Day-60 early-warning signals, and VLE integration.
Zero target leakage: never imputes missing assessment scores from final_result.
"""

import os
from functools import lru_cache

import numpy as np
import pandas as pd

from learnlift.demo_data import ensure_demo_dataset

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(PACKAGE_DIR)
COMPOSITE_KEY = ["code_module", "code_presentation", "id_student"]

MODULE_TITLES = {
    "AAA": "Module AAA",
    "BBB": "Module BBB",
    "CCC": "Module CCC",
    "DDD": "Module DDD",
    "EEE": "Module EEE",
    "FFF": "Module FFF",
    "GGG": "Module GGG",
}

VLE_COLS = [
    "vle_total_clicks",
    "vle_active_days",
    "vle_unique_resources",
    "vle_clicks_d60",
    "vle_active_days_d60",
    "vle_resources_d60",
]


def _force_demo_env() -> bool:
    return os.getenv("LL_DEMO_MODE", "0").strip().lower() in {"1", "true", "yes", "on"}


def resolve_data_dir(data_dir: str | None = None) -> str:
    """Resolve OULAD CSV directory cleanly, falling back to zero-setup demo dataset when raw CSVs are absent."""
    if data_dir:
        return data_dir
    if not _force_demo_env():
        nested = os.path.join(ROOT_DIR, "Datasets", "Datasets")
        if os.path.exists(os.path.join(nested, "studentInfo.csv")):
            return nested
        flat = os.path.join(ROOT_DIR, "Datasets")
        if os.path.exists(os.path.join(flat, "studentInfo.csv")):
            return flat
    demo_dir = os.path.join(ROOT_DIR, "Datasets", "demo")
    return ensure_demo_dataset(demo_dir)


def is_demo_mode(data_dir: str | None = None) -> bool:
    """Return True when running on the compact fallback demo dataset instead of full OULAD."""
    if data_dir:
        return False
    if _force_demo_env():
        return True
    nested = os.path.join(ROOT_DIR, "Datasets", "Datasets", "studentInfo.csv")
    flat = os.path.join(ROOT_DIR, "Datasets", "studentInfo.csv")
    return not (os.path.exists(nested) or os.path.exists(flat))


def _find_vle_summary(data_dir: str) -> str | None:
    """Locate pre-aggregated VLE summary file if present."""
    candidates = [
        os.path.join(data_dir, "vle_summary.csv.gz"),
        os.path.join(data_dir, "vle_summary.csv"),
        os.path.join(os.path.dirname(data_dir), "vle_summary.csv.gz"),
        os.path.join(ROOT_DIR, "Datasets", "vle_summary.csv.gz"),
    ]
    return next((p for p in candidates if os.path.exists(p)), None)


def get_available_modules(data_dir: str | None = None) -> list[dict]:
    """Discover available course modules in OULAD."""
    resolved = resolve_data_dir(data_dir)
    info_path = os.path.join(resolved, "studentInfo.csv")
    if not os.path.exists(info_path):
        return [{"id": "ALL", "name": "All Open University Modules Combined"}]

    try:
        df_info = pd.read_csv(info_path, usecols=["code_module"])
        mods = sorted(df_info["code_module"].dropna().unique().tolist())
        modules = [{"id": "ALL", "name": "All Open University Modules Combined"}]
        for m in mods:
            modules.append({"id": m, "name": MODULE_TITLES.get(m, f"Module {m}")})
        return modules
    except Exception:
        return [{"id": "ALL", "name": "All Open University Modules Combined"}]


def _weighted_assessment_agg(df_sa_merged: pd.DataFrame, score_col_name: str, count_col_name: str, lag_col_name: str | None = None) -> pd.DataFrame:
    """
    Compute weighted assessment score (sum(w_i * score_i) / sum(w_i)) grouped by
    composite key (code_module, code_presentation, id_student).
    Falls back to unweighted mean when total submitted weight is zero.
    """
    valid = df_sa_merged[df_sa_merged["score"].notna()].copy()
    if valid.empty:
        cols = COMPOSITE_KEY + [score_col_name, count_col_name]
        if lag_col_name:
            cols.append(lag_col_name)
        return pd.DataFrame(columns=cols)

    valid["_w"] = pd.to_numeric(valid["weight"], errors="coerce").fillna(0.0).clip(lower=0.0)
    valid["_wx"] = valid["score"] * valid["_w"]

    agg_spec = {
        "_wx_sum": ("_wx", "sum"),
        "_w_sum": ("_w", "sum"),
        "_unweighted_mean": ("score", "mean"),
        count_col_name: ("score", "count"),
    }
    if lag_col_name:
        agg_spec[lag_col_name] = ("submission_lag", "mean")

    grp = valid.groupby(COMPOSITE_KEY, as_index=False).agg(**agg_spec)
    grp[score_col_name] = np.where(
        grp["_w_sum"] > 0,
        grp["_wx_sum"] / grp["_w_sum"],
        grp["_unweighted_mean"],
    )
    keep_cols = COMPOSITE_KEY + [score_col_name, count_col_name]
    if lag_col_name:
        keep_cols.append(lag_col_name)
    return grp[keep_cols]


@lru_cache(maxsize=32)
def _load_and_merge_cached(code_module: str, resolved_dir: str, include_vle: bool, cutoff_day: int) -> pd.DataFrame:
    info_path = os.path.join(resolved_dir, "studentInfo.csv")
    assess_path = os.path.join(resolved_dir, "assessments.csv")
    student_assess_path = os.path.join(resolved_dir, "studentAssessment.csv")
    reg_path = os.path.join(resolved_dir, "studentRegistration.csv")

    df_info = pd.read_csv(info_path, low_memory=False)
    if code_module and code_module != "ALL":
        df_info = df_info[df_info["code_module"] == code_module].copy()

    df_info.replace("?", np.nan, inplace=True)

    # 1. Composite-Key Assessment Aggregation (Weighted + Pre-Cutoff Day T)
    if os.path.exists(student_assess_path) and os.path.exists(assess_path):
        df_sa = pd.read_csv(student_assess_path, low_memory=False)
        df_sa.replace("?", np.nan, inplace=True)
        df_sa["score"] = pd.to_numeric(df_sa["score"], errors="coerce")
        df_sa["date_submitted"] = pd.to_numeric(df_sa["date_submitted"], errors="coerce")

        df_assess = pd.read_csv(assess_path, low_memory=False)
        df_assess.replace("?", np.nan, inplace=True)
        df_assess["weight"] = pd.to_numeric(df_assess["weight"], errors="coerce").fillna(0.0)
        df_assess["date"] = pd.to_numeric(df_assess["date"], errors="coerce")

        df_sa_merged = pd.merge(
            df_sa,
            df_assess[["id_assessment", "code_module", "code_presentation", "weight", "date", "assessment_type"]],
            on="id_assessment",
            how="left",
        )
        df_sa_merged["submission_lag"] = df_sa_merged["date_submitted"] - df_sa_merged["date"]

        full_perf = _weighted_assessment_agg(
            df_sa_merged,
            score_col_name="avg_assessment_score",
            count_col_name="assessments_submitted",
            lag_col_name="avg_submission_lag",
        )
        df_merged = pd.merge(df_info, full_perf, on=COMPOSITE_KEY, how="left")

        df_d60 = df_sa_merged[df_sa_merged["date_submitted"] <= cutoff_day]
        d60_perf = _weighted_assessment_agg(
            df_d60,
            score_col_name="avg_score_d60",
            count_col_name="assessments_submitted_d60",
            lag_col_name=None,
        )
        df_merged = pd.merge(df_merged, d60_perf, on=COMPOSITE_KEY, how="left")
        df_merged["assessments_submitted_d60"] = df_merged["assessments_submitted_d60"].fillna(0.0)
    else:
        df_merged = df_info.copy()
        df_merged["avg_assessment_score"] = np.nan
        df_merged["assessments_submitted"] = np.nan
        df_merged["avg_submission_lag"] = np.nan
        df_merged["avg_score_d60"] = np.nan
        df_merged["assessments_submitted_d60"] = 0.0

    # 2. Composite-Key Registration Merge (deduplicated to guarantee 1:1 join)
    if os.path.exists(reg_path):
        df_reg = pd.read_csv(reg_path, low_memory=False)
        df_reg.replace("?", np.nan, inplace=True)
        df_reg["date_registration"] = pd.to_numeric(df_reg["date_registration"], errors="coerce")
        df_reg["registration_lead_time"] = df_reg["date_registration"].abs()
        df_reg = df_reg[COMPOSITE_KEY + ["registration_lead_time"]].drop_duplicates(subset=COMPOSITE_KEY)
        df_merged = pd.merge(df_merged, df_reg, on=COMPOSITE_KEY, how="left")
    else:
        df_merged["registration_lead_time"] = np.nan

    # 3. Optional Pre-Aggregated VLE Clickstream Features
    if include_vle:
        vle_path = _find_vle_summary(resolved_dir)
        if vle_path:
            df_vle = pd.read_csv(vle_path)
            if code_module and code_module != "ALL":
                df_vle = df_vle[df_vle["code_module"] == code_module]
            df_vle = df_vle.drop_duplicates(subset=COMPOSITE_KEY)
            df_merged = pd.merge(df_merged, df_vle, on=COMPOSITE_KEY, how="left")
            for col in VLE_COLS:
                if col in df_merged.columns:
                    df_merged[col] = pd.to_numeric(df_merged[col], errors="coerce").fillna(0.0)

    # 4. Numeric Type Coercion & Clean Categorical Missing Marker
    num_cols = [
        "studied_credits",
        "num_of_prev_attempts",
        "avg_assessment_score",
        "assessments_submitted",
        "avg_submission_lag",
        "registration_lead_time",
        "avg_score_d60",
        "assessments_submitted_d60",
    ] + VLE_COLS
    for col in num_cols:
        if col in df_merged.columns:
            df_merged[col] = pd.to_numeric(df_merged[col], errors="coerce")

    if "imd_band" in df_merged.columns:
        df_merged["imd_band"] = df_merged["imd_band"].fillna("Missing / Unknown")

    # 5. Target Encoding (NO leakage: avg_assessment_score is NEVER filled using final_result)
    if "final_result" in df_merged.columns:
        df_merged["target_pass"] = df_merged["final_result"].apply(
            lambda x: np.nan if pd.isna(x) else (1 if str(x).strip() in ["Pass", "Distinction"] else 0)
        )

    return df_merged


def load_and_merge_oulad(
    code_module: str = "ALL",
    data_dir: str | None = None,
    include_vle: bool = True,
    cutoff_day: int = 60,
) -> pd.DataFrame:
    """
    Load and join OULAD tables using composite key (code_module, code_presentation, id_student).
    Returns a copy of the cached DataFrame.
    """
    resolved = resolve_data_dir(data_dir)
    return _load_and_merge_cached(str(code_module), str(resolved), bool(include_vle), int(cutoff_day)).copy()


def get_dataset_info(df: pd.DataFrame) -> dict:
    """Detailed dataset structure, column data types, missing counts, and preview."""
    cols_info = []
    for col in df.columns:
        non_null = int(df[col].notna().sum())
        null_count = int(df[col].isna().sum())
        dtype = str(df[col].dtype)
        unique_cnt = int(df[col].nunique())
        sample_val = str(df[col].dropna().iloc[0]) if non_null > 0 else "N/A"
        cols_info.append({
            "name": col,
            "dtype": dtype,
            "non_null": non_null,
            "null_count": null_count,
            "null_pct": round(null_count / max(1, len(df)) * 100, 1),
            "unique_count": unique_cnt,
            "sample": sample_val,
        })

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "columns_info": cols_info,
        "head_records": df.head(8).to_dict(orient="records"),
        "tail_records": df.tail(5).to_dict(orient="records"),
        "numeric_summary": df.describe().round(2).to_dict(),
    }


def get_preprocessing_info(df: pd.DataFrame, early_warning: bool = False) -> dict:
    """Preprocessing workflow summary: steps, imputations, scalers, and encoding."""
    if early_warning:
        num_cols = ["studied_credits", "num_of_prev_attempts", "registration_lead_time", "assessments_submitted_d60", "avg_score_d60"]
        vle_cols = ["vle_clicks_d60", "vle_active_days_d60", "vle_resources_d60"]
    else:
        num_cols = ["studied_credits", "num_of_prev_attempts", "assessments_submitted", "registration_lead_time"]
        vle_cols = ["vle_total_clicks", "vle_active_days", "vle_unique_resources"]

    num_cols = [c for c in num_cols + vle_cols if c in df.columns]
    cat_cols = [c for c in ["code_module", "gender", "highest_education", "imd_band", "age_band", "disability"] if c in df.columns]

    return {
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
        "missing_strategy": {
            "numerical": "Train-Fold Median Imputation via SimpleImputer(strategy='median') inside Pipeline",
            "categorical": "Train-Fold Mode Imputation via SimpleImputer(strategy='most_frequent')",
        },
        "scaling_strategy": "StandardScaler (Zero mean, unit variance fitted strictly on training fold)",
        "encoding_strategy": "OneHotEncoder (handle_unknown='ignore', sparse_output=False)",
        "train_test_split": "80% Training / 20% Test via GroupShuffleSplit(groups=id_student) — Zero Student Overlap",
        "sample_scaled_preview": df[num_cols].head(5).round(2).to_dict(orient="records") if num_cols else [],
    }


def get_preprocessed_dataframe(df: pd.DataFrame, early_warning: bool = False) -> pd.DataFrame:
    """Return clean feature/target DataFrame for CSV export without target-based imputation."""
    prep = get_preprocessing_info(df, early_warning=early_warning)
    num_cols = prep["numeric_columns"]
    cat_cols = prep["categorical_columns"]
    target_cols = [c for c in ["target_pass", "avg_assessment_score", "final_result"] if c in df.columns]
    id_cols = [c for c in COMPOSITE_KEY if c in df.columns]
    keep = list(dict.fromkeys(id_cols + num_cols + cat_cols + target_cols))
    return df[keep].copy()


def get_eda_info(df: pd.DataFrame) -> dict:
    """Exploratory Data Analysis insights, pass rates, and demographic distributions."""
    outcome_counts = df["final_result"].value_counts().to_dict() if "final_result" in df.columns else {}
    total = len(df)

    edu_stats = []
    if "highest_education" in df.columns:
        for edu, grp in df.groupby("highest_education"):
            if len(grp) > 10:
                p_rate = round(float(grp["target_pass"].mean() * 100), 1)
                avg_sc = round(float(grp["avg_assessment_score"].mean()), 1) if grp["avg_assessment_score"].notna().any() else 0.0
                edu_stats.append({"education": str(edu), "count": len(grp), "pass_rate": p_rate, "avg_score": avg_sc})
        edu_stats = sorted(edu_stats, key=lambda x: x["pass_rate"], reverse=True)

    age_stats = []
    if "age_band" in df.columns:
        for age, grp in df.groupby("age_band"):
            p_rate = round(float(grp["target_pass"].mean() * 100), 1)
            age_stats.append({"age": str(age), "count": len(grp), "pass_rate": p_rate})

    valid_scores = df["avg_assessment_score"].dropna()
    return {
        "total_students": total,
        "pass_rate": round(float(df["target_pass"].mean() * 100), 1) if "target_pass" in df.columns else 0.0,
        "mean_score": round(float(valid_scores.mean()), 1) if len(valid_scores) else 0.0,
        "median_score": round(float(valid_scores.median()), 1) if len(valid_scores) else 0.0,
        "outcome_counts": outcome_counts,
        "edu_stats": edu_stats,
        "age_stats": age_stats,
    }
