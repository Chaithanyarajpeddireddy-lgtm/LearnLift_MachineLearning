# Datasets Directory

Raw Open University Learning Analytics Dataset (OULAD) CSVs are **not** committed to Git due to size (`~443 MiB` combined, including `studentVle.csv`).

- `vle_summary.csv.gz` (`353.7 KB`): Pre-aggregated full-course and Day-60 behavioral telemetry across `29,228` student-module enrollments generated from `10,655,280` clickstream events via `scripts/build_vle_features.py`.
- Zero-setup demo fallback: When local raw CSVs are absent (or `LL_DEMO_MODE=1` is set), `learnlift/demo_data.py` generates a `1,200`-row OULAD-schema sample in `Datasets/demo/`.

See [docs/data.md](../docs/data.md) for download instructions and full OULAD (`CC BY 4.0`) citation details.
