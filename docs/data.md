# Data & OULAD Provenance

## Open University Learning Analytics Dataset (OULAD)

- **Official portal:** <https://analyse.kmi.open.ac.uk/open_dataset>
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Citation:** Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data*, 4, Article 170171. <https://doi.org/10.1038/sdata.2017.171>

## Relational Tables Used

| Table | Role in LearnLift | Approximate Raw Size |
|---|---|---|
| `studentInfo.csv` | Enrollment outcomes (`final_result`), demographics, `studied_credits`, `num_of_prev_attempts` | `3.3 MiB` (`32,593` rows) |
| `assessments.csv` | Assessment weights, types, and Day-60 due dates (`206` definitions) | `8.0 KB` |
| `studentAssessment.csv` | Individual submission dates and scores (`173,912` rows) | `5.4 MiB` |
| `studentRegistration.csv` | Pre-start registration lead days deduplicated 1:1 on composite key | `1.1 MiB` |
| `vle.csv` & `studentVle.csv` | Raw clickstream telemetry (`10,655,280` log rows) aggregated into `Datasets/vle_summary.csv.gz` | `432.8 MiB` (`453.8 MB` decimal) -> `353.7 KB` gzip |

## Demo Mode vs. Full Dataset

Raw OULAD CSV files (`Datasets/Datasets/*.csv`) are gitignored and **not committed** to the repository.

- **Full OULAD mode:** Download via `python scripts/download_oulad.py` and aggregate clickstreams with `python scripts/build_vle_features.py`. All interactive pages and custom model runs operate directly on the `32,593`-enrollment cohort.
- **Zero-setup Demo mode:** When raw CSVs are absent (such as Docker deployments or CI/fresh clones) or when `LL_DEMO_MODE=1` is set, `learnlift/demo_data.py` generates a deterministic `1,200`-row OULAD-schema sample in `Datasets/demo/`. Benchmark leaderboards on `/analytics` still read precomputed full-dataset figures from `artifacts/metrics.json`.
