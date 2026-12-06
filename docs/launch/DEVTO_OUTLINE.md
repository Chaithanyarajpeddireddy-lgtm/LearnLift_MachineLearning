# DEV.to Article Outline: Preventing Data Leakage and Scaling a Student Analytics App from Course Project to v1.0

1. **The Problem with Naive Educational ML:** Why random train/test splits on OULAD (`32,593` rows) overestimate accuracy when repeat students span multiple modules, and why imputing missing exam scores from `final_result` breaks real-world generalization.
2. **Composite Keys & Clickstream Compression:** Merging `studentInfo`, `assessments`, `studentRegistration`, and chunk-aggregating `10,655,280` `studentVle.csv` rows down to `353.7 KB` (`Datasets/vle_summary.csv.gz`) — boosting LightGBM 5-fold `GroupKFold` accuracy (`87.11%` -> `90.48%`).
3. **Day-60 Cutoff Discipline:** Separating full-course telemetry from `date <= 60` early-warning predictors (`88.28%` ROC-AUC, `R² = 0.6944`).
4. **From Synchronous Flask Prototype to Hardened App Factory:**
   - Why loading `/analytics` initially took `91.2s` (training 24 models on GET) and fixing it via `artifacts/metrics.json` (< `200 ms`).
   - Enforcing CSP `script-src 'self'`, `Flask-Limiter`, bounded training concurrency semaphores, and Playwright E2E + DOM ID contract tests.
5. **Reproducible Docs & CI:** Automating README benchmark tables from `artifacts/metrics.json` with `scripts/render_benchmarks.py --check`.
