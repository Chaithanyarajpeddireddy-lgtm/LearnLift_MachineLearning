"""Generate or verify the README.md benchmark tables from artifacts/metrics.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "artifacts" / "metrics.json"
README_PATH = ROOT / "README.md"
START_MARKER = "<!-- BENCHMARKS_START -->"
END_MARKER = "<!-- BENCHMARKS_END -->"


def _index_by_key(rows: list[dict]) -> dict[str, dict]:
    return {row["key"]: row for row in rows}


def build_benchmark_markdown(metrics: dict) -> str:
    cv = metrics.get("group_cv_5fold", {})
    dataset_rows = int(metrics.get("dataset_rows", 0))
    regression_rows = int(metrics.get("regression_rows", 0))

    c_nv = _index_by_key(metrics.get("classification_no_vle", []))
    c_wv = _index_by_key(metrics.get("classification_with_vle", []))
    c_d6 = _index_by_key(metrics.get("classification_day60", []))

    r_nv = _index_by_key(metrics.get("regression_no_vle", []))
    r_wv = _index_by_key(metrics.get("regression_with_vle", []))
    r_d6 = _index_by_key(metrics.get("regression_day60", []))

    n_cls_test = next(iter(c_wv.values()), {}).get("test_samples", 0)
    n_reg_test = next(iter(r_wv.values()), {}).get("test_samples", 0)

    lines: list[str] = [
        f"All metrics below are computed from [`artifacts/metrics.json`](artifacts/metrics.json) under student-grouped splits (`{dataset_rows:,}` classification rows; `{regression_rows:,}` regression rows with graded submissions).",
        "",
        "### 5-Fold `GroupKFold` Cross-Validation Summary",
        "",
        "| Task & Feature Regime | Best Model | 5-Fold CV Primary Score | Secondary Metrics |",
        "|---|---|---:|---:|",
        f"| Classification — No VLE | LightGBM | `{cv['clf_no_vle_cv5']['cv_acc_mean']}% ± {cv['clf_no_vle_cv5']['cv_acc_std']}%` Acc | `{cv['clf_no_vle_cv5']['cv_f1_mean']}%` F1 · `{cv['clf_no_vle_cv5']['cv_auc_mean']}%` ROC-AUC |",
        f"| Classification — With VLE | LightGBM | `{cv['clf_with_vle_cv5']['cv_acc_mean']}% ± {cv['clf_with_vle_cv5']['cv_acc_std']}%` Acc | `{cv['clf_with_vle_cv5']['cv_f1_mean']}%` F1 · `{cv['clf_with_vle_cv5']['cv_auc_mean']}%` ROC-AUC |",
        f"| Classification — Day-60 Cutoff | LightGBM | `{cv['clf_day60_cv5']['cv_acc_mean']}% ± {cv['clf_day60_cv5']['cv_acc_std']}%` Acc | `{cv['clf_day60_cv5']['cv_f1_mean']}%` F1 · `{cv['clf_day60_cv5']['cv_auc_mean']}%` ROC-AUC |",
        f"| Regression — No VLE | XGBoost Reg. | `R² = {cv['reg_no_vle_cv5']['cv_r2_mean']:.4f} ± {cv['reg_no_vle_cv5']['cv_r2_std']:.4f}` | `RMSE = {cv['reg_no_vle_cv5']['cv_rmse_mean']}%` · `MAE = {cv['reg_no_vle_cv5']['cv_mae_mean']}%` |",
        f"| Regression — With VLE | XGBoost Reg. | `R² = {cv['reg_with_vle_cv5']['cv_r2_mean']:.4f} ± {cv['reg_with_vle_cv5']['cv_r2_std']:.4f}` | `RMSE = {cv['reg_with_vle_cv5']['cv_rmse_mean']}%` · `MAE = {cv['reg_with_vle_cv5']['cv_mae_mean']}%` |",
        f"| Regression — Day-60 Cutoff | XGBoost Reg. | `R² = {cv['reg_day60_cv5']['cv_r2_mean']:.4f} ± {cv['reg_day60_cv5']['cv_r2_std']:.4f}` | `RMSE = {cv['reg_day60_cv5']['cv_rmse_mean']}%` · `MAE = {cv['reg_day60_cv5']['cv_mae_mean']}%` |",
        "",
        "<details>",
        f"<summary><strong>Full 24-Model Holdout Leaderboards (Classification N_test={n_cls_test:,}, Regression N_test={n_reg_test:,})</strong></summary>",
        "",
        "#### Classification Holdout Results",
        "",
        "| Model | No VLE Acc / AUC | With VLE Acc / AUC | With VLE F1 | Day-60 Acc / AUC |",
        "|---|---:|---:|---:|---:|",
    ]

    for row in metrics.get("classification_with_vle", []):
        k = row["key"]
        nv = c_nv.get(k, {})
        d6 = c_d6.get(k, {})
        lines.append(
            f"| {row['name']} | {nv.get('acc', '--')}% / {nv.get('auc', '--')}% | "
            f"{row.get('acc', '--')}% / {row.get('auc', '--')}% | {row.get('f1', '--')}% | "
            f"{d6.get('acc', '--')}% / {d6.get('auc', '--')}% |"
        )

    lines.extend([
        "",
        "#### Regression Holdout Results",
        "",
        "| Model | No VLE R² / RMSE | With VLE R² / RMSE | Day-60 R² / RMSE / MAE |",
        "|---|---:|---:|---:|",
    ])

    for row in metrics.get("regression_with_vle", []):
        k = row["key"]
        nv = r_nv.get(k, {})
        d6 = r_d6.get(k, {})
        lines.append(
            f"| {row['name']} | {nv.get('r2', '--')} / {nv.get('rmse', '--')}% | "
            f"{row.get('r2', '--')} / {row.get('rmse', '--')}% | "
            f"{d6.get('r2', '--')} / {d6.get('rmse', '--')}% / {d6.get('mae', '--')}% |"
        )

    lines.extend(["", "</details>"])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render or verify README benchmark tables from artifacts/metrics.json.")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if README.md is out of sync.")
    args = parser.parse_args()

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    rendered = f"{START_MARKER}\n{build_benchmark_markdown(metrics)}\n{END_MARKER}"
    readme = README_PATH.read_text(encoding="utf-8")

    if START_MARKER not in readme or END_MARKER not in readme:
        print("Missing benchmark marker comments in README.md", file=sys.stderr)
        return 1

    start_idx = readme.index(START_MARKER)
    end_idx = readme.index(END_MARKER) + len(END_MARKER)
    current_block = readme[start_idx:end_idx]

    if args.check:
        if current_block != rendered:
            print("README.md benchmark block is out of sync with artifacts/metrics.json. Run: python scripts/render_benchmarks.py", file=sys.stderr)
            return 1
        print("README.md benchmarks verified in sync with artifacts/metrics.json")
        return 0

    updated = readme[:start_idx] + rendered + readme[end_idx:]
    README_PATH.write_text(updated, encoding="utf-8")
    print("Updated README.md benchmark block from artifacts/metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
