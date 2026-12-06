# LinkedIn Post Draft

Built and hardened **LearnLift** (`v1.0.0`), an open-source educational ML studio for the Open University Learning Analytics Dataset (OULAD).

Across `32,593` student-module enrollments in OULAD, many student outcome baselines suffer from two pitfalls: student IDs repeating across train/test splits and clickstream logs leaking end-of-term outcomes into early intervention metrics.

What LearnLift implements:
- Student-grouped validation (`GroupShuffleSplit` and 5-fold `GroupKFold` on `id_student`) with train-only `ColumnTransformer` pipelines
- Chunked aggregation of `10.65M+` VLE clickstream rows (`studentVle.csv`) into a compact `353.7 KB` feature table, lifting LightGBM 5-fold CV accuracy from `87.11%` to `90.48%` (`96.02%` ROC-AUC)
- Dedicated Day-60 early-warning cutoff mode (`88.28%` ROC-AUC; `R² = 0.6944` weighted grade forecast)
- Flask application factory (`learnlift/web/`), CSP enforcement (`script-src 'self'`), rate limiting, bounded training concurrency, and single-command Docker Compose deployment (zero-setup `1,200`-row demo fallback when raw CSVs aren't mounted)

Source code, benchmarks, and model card: https://github.com/Chaithanyarajpeddireddy-lgtm/LearnLift_MachineLearning

#MachineLearning #Python #LearningAnalytics #OULAD #MLOps #Flask #OpenSource
