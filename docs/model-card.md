# Model Card: LearnLift OULAD Retention & Grade Predictors

## Overview

LearnLift evaluates **24 supervised algorithms** (`12` classifiers predicting `Pass / Distinction` vs `Fail / Withdrawn`, `12` regressors predicting weighted assessment score) and serializes two default production pipelines (`artifacts/clf.joblib` using LightGBM, `artifacts/reg.joblib` using XGBoost Regressor) for real-time inference, batch screening, and scenario simulation.

## Training Data & Leakage Controls

- **Source:** Open University Learning Analytics Dataset (OULAD), covering `32,593` student-module enrollments across `7` modules (`AAA`–`GGG`) and aggregated clickstream logs from `10,655,280` `studentVle.csv` records.
- **Composite-Key Integrity:** Relational joins use `(code_module, code_presentation, id_student)` with 1:1 registration deduplication to prevent Cartesian row fan-out.
- **Student-Grouped Splits:** `GroupShuffleSplit` (`80/20`) and 5-fold `GroupKFold` group strictly by `id_student`, ensuring repeat students spanning multiple modules never appear in both training and evaluation partitions.
- **Train-Only Preprocessing:** Median numeric imputation, mode categorical imputation, `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore")` are encapsulated inside `sklearn.pipeline.Pipeline` fit strictly on training folds. Missing assessment scores (`NaN`) are **never** imputed from `final_result`.
- **Day-60 Early Warning Mode:** Restricts all engagement and assessment inputs to `date <= 60` (`early_warning=True`) to avoid post-cutoff temporal leakage.

## Benchmark Performance (`artifacts/metrics.json`)

| Regime | Best Model | 5-Fold `GroupKFold` Metric | Secondary Metrics |
|---|---|---:|---:|
| Classification — Full Course + VLE | LightGBM | `90.48% ± 0.30%` Acc | `90.46%` F1 · `96.02%` ROC-AUC |
| Classification — Day-60 Cutoff | LightGBM | `80.24% ± 0.62%` Acc | `80.41%` F1 · `88.28%` ROC-AUC |
| Regression — Full Course + VLE (`N=25,820`) | XGBoost Regressor | `R² = 0.2724 ± 0.0041` | `RMSE = 14.55%` · `MAE = 11.11%` |
| Regression — Day-60 Mastery (`N=25,820`) | XGBoost Regressor | `R² = 0.6944 ± 0.0061` | `RMSE = 9.43%` · `MAE = 6.94%` |

*(Note: Containerized demo builds train production inference pipelines on the built-in `1,200`-row synthetic dataset when raw OULAD CSVs are omitted, while benchmark leaderboards always reflect full OULAD runs in `artifacts/metrics.json`.)*

## Intended Use & Out-of-Scope Applications

- **Intended use:** Educational analytics exploration, advisor triage prototyping, and demonstrating leak-free tabular ML pipelines.
- **Out-of-scope / Prohibited use:** Automated grading, punitive academic standing, financial aid eligibility, admissions screening, or any high-stakes automated decision affecting real students without qualified human oversight.

## Fairness, Causality & Limitations

1. **Non-causal simulation:** Counterfactual Study Simulator deltas and TreeSHAP attributions show conditional model associations trained on observational historical records — **not** causal treatment effects. Increasing assessment submissions in isolation will not mechanically cause a grade gain unless supported by actual learning and mastery.
2. **Demographic features:** `gender`, `age_band`, `imd_band`, `highest_education`, and `disability` act as input features matching the OULAD schema. Before any institutional use, subgroup calibration and error-rate parity audits across protected groups are mandatory.
3. **Domain shift:** OULAD reflects UK Open University distance-learning cohorts (2013–2014). Generalizing to campus courses or different assessment scales requires retraining on local data.
