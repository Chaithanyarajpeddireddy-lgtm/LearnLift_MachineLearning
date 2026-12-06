# Reddit Post Draft (r/learnmachinelearning)

**Title:** I built and hardened LearnLift, a leak-free OULAD student retention & grade forecasting workbench (24 supervised + 6 unsupervised models, Day-60 early warning, Flask + ECharts)

**Body:**
I originally built LearnLift as a second-year ML course project around the Open University Learning Analytics Dataset (OULAD — `32,593` enrollments, `10.65M` clickstream log rows), and recently refactored it into an open-source Flask + scikit-learn/LightGBM/XGBoost workbench.

A few engineering decisions that made the biggest difference in real evaluation:

1. **Stopping repeat-student leakage:** Students in OULAD appear across multiple modules. Random `train_test_split` leaks the same `id_student` into both splits. Using `GroupShuffleSplit` and 5-fold `GroupKFold` by `id_student` with all imputers/scalers inside `Pipeline` keeps evaluation honest.
2. **Compressing 10.65M VLE rows:** Aggregating `studentVle.csv` (`432.8 MiB`) by `(code_module, code_presentation, id_student)` produces a `353.7 KB` gzipped behavioral summary (`Datasets/vle_summary.csv.gz`), lifting LightGBM 5-fold CV accuracy from `87.11%` to `90.48%` (`96.02%` ROC-AUC).
3. **Pre-cutoff Day-60 mode:** Restricting features strictly to `date <= 60` gives an early-warning cutoff benchmark (`88.28%` ROC-AUC classification; `R² = 0.6944` XGBoost grade forecast).
4. **Hardening the web app:** Refactored a single script into a Flask app factory + blueprints, added bounded training semaphores (`503` when busy), Flask-Limiter, enforced CSP (`script-src 'self'`), DOM-ID contract tests, and Docker Compose with a built-in `1,200`-row synthetic demo so anyone can run it without downloading 450 MB of CSVs.

Note: simulator deltas and TreeSHAP attributions show model associations, not causal effects. Feedback on the architecture, model card, or test suite is welcome!

Repo: https://github.com/Chaithanyarajpeddireddy-lgtm/LearnLift_MachineLearning
