"""learnlift/plots.py — Matplotlib plotting utilities and EDA figure generation."""

import base64
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_chart_data(df) -> dict:
    """Return JSON-serializable chart payloads for client-side ECharts rendering."""
    charts: dict = {}

    if "avg_assessment_score" in df.columns and df["avg_assessment_score"].notna().any():
        scores = df["avg_assessment_score"].dropna().to_numpy(dtype=float)
        counts, edges = np.histogram(scores, bins=20, range=(0.0, 100.0))
        labels = [f"{int(edges[i])}–{int(edges[i + 1])}%" for i in range(len(counts))]
        charts["histogram"] = {
            "labels": labels,
            "counts": [int(c) for c in counts],
            "median": round(float(np.median(scores)), 1),
            "mean": round(float(np.mean(scores)), 1),
            "total": int(len(scores)),
        }

    if "final_result" in df.columns:
        counts = df["final_result"].value_counts()
        order = ["Distinction", "Pass", "Fail", "Withdrawn"]
        ordered_items = []
        for label in order:
            if label in counts.index:
                ordered_items.append({"label": label, "count": int(counts[label])})
        for label, val in counts.items():
            if label not in order:
                ordered_items.append({"label": str(label), "count": int(val)})
        charts["outcomes"] = ordered_items

    if "studied_credits" in df.columns and "avg_assessment_score" in df.columns and "target_pass" in df.columns:
        valid = df.dropna(subset=["studied_credits", "avg_assessment_score", "target_pass"])
        if not valid.empty:
            sample_df = valid.sample(min(1200, len(valid)), random_state=42)
            charts["scatter"] = [
                {
                    "credits": round(float(row["studied_credits"]), 1),
                    "score": round(float(row["avg_assessment_score"]), 1),
                    "passed": int(row["target_pass"]),
                }
                for _, row in sample_df.iterrows()
            ]
        else:
            charts["scatter"] = []

    corr_cols = [
        c
        for c in [
            "avg_assessment_score",
            "assessments_submitted",
            "vle_total_clicks",
            "studied_credits",
            "num_of_prev_attempts",
            "registration_lead_time",
            "target_pass",
        ]
        if c in df.columns
    ]
    if len(corr_cols) >= 3:
        corr_df = df[corr_cols].dropna().corr()
        clean_labels = [
            c.replace("avg_assessment_score", "Score")
            .replace("assessments_submitted", "Assessments")
            .replace("vle_total_clicks", "VLE clicks")
            .replace("studied_credits", "Credits")
            .replace("num_of_prev_attempts", "Attempts")
            .replace("registration_lead_time", "Lead days")
            .replace("target_pass", "Pass rate")
            for c in corr_df.columns
        ]
        charts["heatmap"] = {
            "labels": clean_labels,
            "matrix": [[round(float(corr_df.iloc[i, j]), 2) for j in range(len(corr_df.columns))] for i in range(len(corr_df.index))],
        }

    return charts


def plot_to_base64(fig) -> str:
    """Convert Matplotlib figure to Base64 PNG string safely."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", dpi=100)
    buffer.seek(0)
    img_b64 = base64.b64encode(buffer.read()).decode("utf-8")
    plt.close(fig)
    return img_b64


def generate_all_plots(df) -> dict:
    """Generate high-resolution academic EDA charts."""
    plots = {}

    if "avg_assessment_score" in df.columns and df["avg_assessment_score"].notna().any():
        fig, ax = plt.subplots(figsize=(6.5, 4))
        scores = df["avg_assessment_score"].dropna()
        ax.hist(scores, bins=25, color="#2563eb", edgecolor="#ffffff", alpha=0.85)
        ax.axvline(scores.median(), color="#ea580c", linestyle="--", linewidth=2, label=f"Median: {scores.median():.1f}%")
        ax.set_title("Student Assessment Grade Distribution (%)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Weighted Average Grade Score (%)")
        ax.set_ylabel("Number of Students")
        ax.legend(fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        plots["histogram"] = plot_to_base64(fig)

    if "final_result" in df.columns:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        counts = df["final_result"].value_counts()
        colors = ["#16a34a", "#3b82f6", "#ef4444", "#f59e0b"]
        ax.bar(counts.index, counts.values, color=colors[: len(counts)], edgecolor="white", alpha=0.9)
        ax.set_title("Student Final Course Outcomes", fontsize=11, fontweight="bold")
        ax.set_ylabel("Student Count")
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        for i, v in enumerate(counts.values):
            ax.text(i, v + len(df) * 0.01, f"{v:,}", ha="center", fontweight="bold", fontsize=9)
        plots["outcomes"] = plot_to_base64(fig)

    if "studied_credits" in df.columns and "avg_assessment_score" in df.columns:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        valid = df.dropna(subset=["studied_credits", "avg_assessment_score", "target_pass"])
        if not valid.empty:
            sample_df = valid.sample(min(2000, len(valid)), random_state=42)
            ax.scatter(sample_df["studied_credits"], sample_df["avg_assessment_score"], c=sample_df["target_pass"], cmap="coolwarm", alpha=0.45)
        ax.set_title("Study Credit Load vs. Assessment Score", fontsize=11, fontweight="bold")
        ax.set_xlabel("Enrolled Study Credits")
        ax.set_ylabel("Average Assessment Score (%)")
        ax.grid(True, linestyle="--", alpha=0.3)
        plots["scatter"] = plot_to_base64(fig)

    corr_cols = [
        c
        for c in [
            "avg_assessment_score",
            "assessments_submitted",
            "vle_total_clicks",
            "studied_credits",
            "num_of_prev_attempts",
            "registration_lead_time",
            "target_pass",
        ]
        if c in df.columns
    ]
    if len(corr_cols) >= 3:
        corr_df = df[corr_cols].dropna().corr()
        fig, ax = plt.subplots(figsize=(7.2, 5.2))
        cax = ax.imshow(corr_df, cmap="coolwarm", aspect="auto", vmin=-1, vmax=1)
        fig.colorbar(cax, ax=ax)
        clean_labels = [
            c.replace("avg_assessment_score", "Score")
            .replace("assessments_submitted", "Assessments")
            .replace("vle_total_clicks", "VLE Clicks")
            .replace("studied_credits", "Credits")
            .replace("num_of_prev_attempts", "Attempts")
            .replace("registration_lead_time", "RegDays")
            .replace("target_pass", "PassRate")
            for c in corr_df.columns
        ]
        ax.set_xticks(range(len(corr_df.columns)))
        ax.set_yticks(range(len(corr_df.index)))
        ax.set_xticklabels(clean_labels, rotation=35, ha="right", fontsize=9)
        ax.set_yticklabels(clean_labels, fontsize=9)
        ax.set_title("Feature Correlation Matrix", fontsize=11, fontweight="bold")
        for i in range(len(corr_df.index)):
            for j in range(len(corr_df.columns)):
                val = corr_df.iloc[i, j]
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if abs(val) > 0.45 else "black", fontsize=8)
        plots["heatmap"] = plot_to_base64(fig)

    return plots
