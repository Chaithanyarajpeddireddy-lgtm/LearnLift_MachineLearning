"""
Offline chunked aggregator for OULAD studentVle.csv (453+ MB -> ~1 MB gzipped CSV).
Produces per-(code_module, code_presentation, id_student) full-course and
pre-cutoff Day-60 behavioral clickstream features.
"""

import argparse
import os
import time

import pandas as pd


def aggregate_student_vle(input_csv: str, output_csv_gz: str, cutoff_day: int = 60, chunksize: int = 500_000) -> str:
    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"studentVle.csv not found at: {input_csv}")

    t0 = time.time()
    key_cols = ["code_module", "code_presentation", "id_student"]

    total_agg_parts = []
    d60_agg_parts = []
    total_rows = 0

    for chunk in pd.read_csv(input_csv, chunksize=chunksize, usecols=key_cols + ["id_site", "date", "sum_click"]):
        total_rows += len(chunk)
        chunk["sum_click"] = pd.to_numeric(chunk["sum_click"], errors="coerce").fillna(0)
        chunk["date"] = pd.to_numeric(chunk["date"], errors="coerce")

        # Full-course chunk partial aggregates
        full_grp = chunk.groupby(key_cols, sort=False).agg(
            vle_total_clicks=("sum_click", "sum"),
            active_dates=("date", lambda s: set(s.dropna().astype(int))),
            sites=("id_site", lambda s: set(s.dropna().astype(int))),
        ).reset_index()
        total_agg_parts.append(full_grp)

        # Pre-cutoff Day-60 chunk partial aggregates
        c60 = chunk[chunk["date"] <= cutoff_day]
        if not c60.empty:
            d60_grp = c60.groupby(key_cols, sort=False).agg(
                vle_clicks_d60=("sum_click", "sum"),
                active_dates_d60=("date", lambda s: set(s.dropna().astype(int))),
                sites_d60=("id_site", lambda s: set(s.dropna().astype(int))),
            ).reset_index()
            d60_agg_parts.append(d60_grp)

    def _merge_sets(series):
        out = set()
        for s in series:
            out.update(s)
        return len(out)

    df_full = pd.concat(total_agg_parts, ignore_index=True)
    df_full = df_full.groupby(key_cols, as_index=False).agg(
        vle_total_clicks=("vle_total_clicks", "sum"),
        vle_active_days=("active_dates", _merge_sets),
        vle_unique_resources=("sites", _merge_sets),
    )

    if d60_agg_parts:
        df_d60 = pd.concat(d60_agg_parts, ignore_index=True)
        df_d60 = df_d60.groupby(key_cols, as_index=False).agg(
            vle_clicks_d60=("vle_clicks_d60", "sum"),
            vle_active_days_d60=("active_dates_d60", _merge_sets),
            vle_resources_d60=("sites_d60", _merge_sets),
        )
        df_out = pd.merge(df_full, df_d60, on=key_cols, how="left")
    else:
        df_out = df_full.copy()
        df_out["vle_clicks_d60"] = 0
        df_out["vle_active_days_d60"] = 0
        df_out["vle_resources_d60"] = 0

    for col in ["vle_total_clicks", "vle_active_days", "vle_unique_resources", "vle_clicks_d60", "vle_active_days_d60", "vle_resources_d60"]:
        df_out[col] = df_out[col].fillna(0).astype("int64")

    os.makedirs(os.path.dirname(os.path.abspath(output_csv_gz)), exist_ok=True)
    df_out.to_csv(output_csv_gz, index=False, compression="gzip")

    elapsed = round(time.time() - t0, 2)
    size_kb = round(os.path.getsize(output_csv_gz) / 1024, 1)
    print(f"Aggregated {total_rows:,} VLE log rows -> {len(df_out):,} student-module rows in {elapsed}s ({size_kb} KB): {output_csv_gz}")
    return output_csv_gz


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aggregate OULAD studentVle.csv into compact gzipped CSV")
    parser.add_argument("--input", default=os.path.join("Datasets", "Datasets", "studentVle.csv"))
    parser.add_argument("--output", default=os.path.join("Datasets", "vle_summary.csv.gz"))
    parser.add_argument("--cutoff-day", type=int, default=60)
    args = parser.parse_args()
    aggregate_student_vle(args.input, args.output, cutoff_day=args.cutoff_day)
