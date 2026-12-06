"""learnlift/unsupervised.py — Clustering (K-Means, Hierarchical, DBSCAN) & Manifolds (PCA, t-SNE, UMAP)."""

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, Isomap
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from learnlift.models import MODEL_CACHE
from learnlift.plots import plot_to_base64

try:
    from scipy.cluster.hierarchy import dendrogram, linkage
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

CANDIDATE_UNSUP_FEATURES = [
    "avg_assessment_score",
    "assessments_submitted",
    "vle_total_clicks",
    "studied_credits",
    "num_of_prev_attempts",
    "registration_lead_time",
]


def _select_clean_numeric(df, max_rows: int):
    numeric = df.select_dtypes(include=["number"]).dropna(axis=1, how="all")
    feats = [c for c in CANDIDATE_UNSUP_FEATURES if c in numeric.columns]
    clean = df[feats].dropna()
    if len(clean) > max_rows:
        clean = clean.sample(max_rows, random_state=42)
    scaled = StandardScaler().fit_transform(clean)
    return clean, scaled, feats


def _sample_points_2d(coords, labels, max_points: int = 2000) -> list[dict]:
    """Return up to max_points 2D coordinates with labels for interactive client plotting."""
    n = len(coords)
    if n == 0:
        return []
    if n > max_points:
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(n, size=max_points, replace=False))
    else:
        idx = np.arange(n)

    points = []
    for i in idx:
        lbl = labels[i]
        if isinstance(lbl, (np.integer, int)):
            lbl_val = int(lbl)
        elif isinstance(lbl, (np.floating, float)):
            lbl_val = round(float(lbl), 2)
        else:
            lbl_val = str(lbl)
        points.append({
            "x": round(float(coords[i, 0]), 4),
            "y": round(float(coords[i, 1]), 4),
            "label": lbl_val,
        })
    return points


def _build_cluster_profiles(clean_data, labels, cluster_ids):
    copy_df = clean_data.copy()
    copy_df["Cluster"] = labels
    profiles = []
    for c_id in cluster_ids:
        grp = copy_df[copy_df["Cluster"] == c_id]
        profiles.append({
            "cluster_id": c_id,
            "student_count": len(grp),
            "pct_of_total": round(len(grp) / max(1, len(clean_data)) * 100, 1),
            "avg_score": round(float(grp["avg_assessment_score"].mean()), 1) if "avg_assessment_score" in grp else 0,
            "avg_assessments": round(float(grp["assessments_submitted"].mean()), 1) if "assessments_submitted" in grp else 0,
            "avg_credits": round(float(grp["studied_credits"].mean()), 1) if "studied_credits" in grp else 0,
            "avg_attempts": round(float(grp["num_of_prev_attempts"].mean()), 2) if "num_of_prev_attempts" in grp else 0,
        })
    return profiles


def run_unsupervised_kmeans(df, n_clusters: int = 3, force_retrain: bool = False):
    cache_key = ("kmeans", len(df), n_clusters)
    if not force_retrain and cache_key in MODEL_CACHE:
        return MODEL_CACHE[cache_key]

    clean_data, scaled_data, cluster_features = _select_clean_numeric(df, 3000)

    k_range = [2, 3, 4, 5, 6]
    elbow_inertias = []
    silhouette_scores = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(scaled_data)
        elbow_inertias.append(round(float(km.inertia_), 1))
        sil = silhouette_score(scaled_data, km.labels_)
        silhouette_scores.append(round(float(sil), 3))

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    t0 = time.time()
    cluster_labels = kmeans.fit_predict(scaled_data)
    fit_time = round((time.time() - t0) * 1000, 2)

    pca = PCA(n_components=2, random_state=42)
    pca_2d = pca.fit_transform(scaled_data)
    centers_2d = pca.transform(kmeans.cluster_centers_)

    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.scatter(pca_2d[:, 0], pca_2d[:, 1], c=cluster_labels, cmap="Set1", alpha=0.6, edgecolors="none", s=25)
    ax.scatter(centers_2d[:, 0], centers_2d[:, 1], c="black", marker="X", s=180, label="Cluster Centroids", edgecolors="white", linewidth=1.5)
    ax.set_title(f"K-Means Student Clusters (k={n_clusters}) in 2D PCA Space", fontsize=11, fontweight="bold")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% Variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% Variance)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.3)

    res = {
        "k": n_clusters,
        "k_range": k_range,
        "elbow_inertias": elbow_inertias,
        "silhouette_scores": silhouette_scores,
        "cluster_plot": plot_to_base64(fig),
        "points": _sample_points_2d(pca_2d, cluster_labels),
        "centers": [{"x": round(float(c[0]), 4), "y": round(float(c[1]), 4)} for c in centers_2d],
        "x_label": f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)",
        "y_label": f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)",
        "profiles": _build_cluster_profiles(clean_data, cluster_labels, range(n_clusters)),
        "fit_time_ms": fit_time,
        "features_used": cluster_features,
    }
    MODEL_CACHE[cache_key] = res
    return res


def run_unsupervised_hierarchical(df, n_clusters: int = 3, linkage_method: str = "ward", force_retrain: bool = False):
    cache_key = ("hierarchical", len(df), n_clusters, linkage_method)
    if not force_retrain and cache_key in MODEL_CACHE:
        return MODEL_CACHE[cache_key]

    clean_data, scaled_data, cluster_features = _select_clean_numeric(df, 2000)
    if linkage_method not in ["ward", "complete", "average"]:
        linkage_method = "ward"

    agg = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage_method)
    t0 = time.time()
    cluster_labels = agg.fit_predict(scaled_data)
    fit_time = round((time.time() - t0) * 1000, 2)
    sil = round(float(silhouette_score(scaled_data, cluster_labels)), 3)

    dendro_plot_b64 = None
    if HAS_SCIPY:
        try:
            Z = linkage(scaled_data[:40], method=linkage_method)
            fig, ax = plt.subplots(figsize=(7.2, 4.4))
            dendrogram(Z, ax=ax, truncate_mode=None, p=12, color_threshold=Z[-(n_clusters - 1), 2] if n_clusters > 1 else 0)
            ax.set_title(f"Hierarchical Tree Dendrogram ({linkage_method.capitalize()} Linkage)", fontsize=11, fontweight="bold")
            ax.set_xlabel("Sampled Student Leaf Node Index")
            ax.set_ylabel("Euclidean Cluster Dissimilarity")
            ax.grid(True, linestyle="--", alpha=0.3)
            dendro_plot_b64 = plot_to_base64(fig)
        except Exception:
            dendro_plot_b64 = None

    pca = PCA(n_components=2, random_state=42)
    pca_2d = pca.fit_transform(scaled_data)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.scatter(pca_2d[:, 0], pca_2d[:, 1], c=cluster_labels, cmap="Accent", alpha=0.65, s=28)
    ax.set_title(f"Hierarchical Student Personas (k={n_clusters}) in 2D PCA Space", fontsize=11, fontweight="bold")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% Variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% Variance)")
    ax.grid(True, linestyle="--", alpha=0.3)

    res = {
        "k": n_clusters,
        "linkage": linkage_method,
        "silhouette_score": sil,
        "fit_time_ms": fit_time,
        "dendrogram_plot": dendro_plot_b64,
        "cluster_plot": plot_to_base64(fig),
        "points": _sample_points_2d(pca_2d, cluster_labels),
        "x_label": f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)",
        "y_label": f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)",
        "profiles": _build_cluster_profiles(clean_data, cluster_labels, range(n_clusters)),
        "features_used": cluster_features,
    }
    MODEL_CACHE[cache_key] = res
    return res


def run_unsupervised_dbscan(df, eps: float = 0.6, min_samples: int = 5, force_retrain: bool = False):
    cache_key = ("dbscan", len(df), float(eps), int(min_samples))
    if not force_retrain and cache_key in MODEL_CACHE:
        return MODEL_CACHE[cache_key]

    clean_data, scaled_data, cluster_features = _select_clean_numeric(df, 2500)
    db = DBSCAN(eps=eps, min_samples=min_samples)
    t0 = time.time()
    labels = db.fit_predict(scaled_data)
    fit_time = round((time.time() - t0) * 1000, 2)

    unique_labels = set(labels)
    n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
    n_noise = int(list(labels).count(-1))
    noise_pct = round(n_noise / max(1, len(labels)) * 100, 1)

    if n_clusters > 1 and len(scaled_data[labels != -1]) > 10:
        sil = round(float(silhouette_score(scaled_data[labels != -1], labels[labels != -1])), 3)
    else:
        sil = "--"

    pca = PCA(n_components=2, random_state=42)
    pca_2d = pca.fit_transform(scaled_data)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    mask_normal = labels != -1
    if np.any(mask_normal):
        ax.scatter(pca_2d[mask_normal, 0], pca_2d[mask_normal, 1], c=labels[mask_normal], cmap="tab10", alpha=0.65, s=26, label="Clustered Profiles")
    mask_noise = labels == -1
    if np.any(mask_noise):
        ax.scatter(pca_2d[mask_noise, 0], pca_2d[mask_noise, 1], c="crimson", marker="x", s=45, alpha=0.85, label=f"Anomalies / Noise ({n_noise})")

    ax.set_title(f"DBSCAN Density Clustering (eps={eps}, min_samples={min_samples})", fontsize=11, fontweight="bold")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% Variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% Variance)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.3)

    copy_df = clean_data.copy()
    copy_df["Cluster"] = labels
    noise_grp = copy_df[copy_df["Cluster"] == -1]
    normal_grp = copy_df[copy_df["Cluster"] != -1]

    anomaly_stats = {
        "noise_count": n_noise,
        "noise_pct": noise_pct,
        "noise_avg_score": round(float(noise_grp["avg_assessment_score"].mean()), 1) if len(noise_grp) else 0,
        "normal_avg_score": round(float(normal_grp["avg_assessment_score"].mean()), 1) if len(normal_grp) else 0,
        "noise_avg_credits": round(float(noise_grp["studied_credits"].mean()), 1) if len(noise_grp) else 0,
        "normal_avg_credits": round(float(normal_grp["studied_credits"].mean()), 1) if len(normal_grp) else 0,
        "noise_avg_assessments": round(float(noise_grp["assessments_submitted"].mean()), 1) if len(noise_grp) else 0,
        "normal_avg_assessments": round(float(normal_grp["assessments_submitted"].mean()), 1) if len(normal_grp) else 0,
    }

    res = {
        "eps": eps,
        "min_samples": min_samples,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_pct": noise_pct,
        "silhouette_score": sil,
        "fit_time_ms": fit_time,
        "dbscan_plot": plot_to_base64(fig),
        "points": _sample_points_2d(pca_2d, labels),
        "x_label": f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)",
        "y_label": f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)",
        "anomaly_stats": anomaly_stats,
        "features_used": cluster_features,
    }
    MODEL_CACHE[cache_key] = res
    return res


def run_unsupervised_tsne(df, perplexity: int = 30, n_iter: int = 1000, force_retrain: bool = False):
    cache_key = ("tsne", len(df), int(perplexity), int(n_iter))
    if not force_retrain and cache_key in MODEL_CACHE:
        return MODEL_CACHE[cache_key]

    clean_data, scaled_data, tsne_features = _select_clean_numeric(df, 1500)
    perp = min(perplexity, max(5, len(clean_data) - 1))
    tsne = TSNE(n_components=2, perplexity=perp, max_iter=n_iter, random_state=42)
    t0 = time.time()
    tsne_2d = tsne.fit_transform(scaled_data)
    fit_time = round((time.time() - t0) * 1000, 2)

    fig, ax = plt.subplots(figsize=(7, 4.8))
    target_colors = df.loc[clean_data.index, "target_pass"].values if "target_pass" in df.columns else np.zeros(len(clean_data))
    scatter = ax.scatter(tsne_2d[:, 0], tsne_2d[:, 1], c=target_colors, cmap="coolwarm", alpha=0.6, s=26)
    ax.set_title(f"t-SNE 2D Manifold Projection (Perplexity={perp})", fontsize=11, fontweight="bold")
    ax.set_xlabel("t-SNE Embedding Dimension 1")
    ax.set_ylabel("t-SNE Embedding Dimension 2")
    ax.grid(True, linestyle="--", alpha=0.3)
    cbar = fig.colorbar(scatter, ax=ax, ticks=[0, 1])
    cbar.set_ticklabels(["At-Risk / Fail", "Pass / Distinction"])

    res = {
        "perplexity": perp,
        "n_samples": len(clean_data),
        "fit_time_ms": fit_time,
        "tsne_plot": plot_to_base64(fig),
        "points": _sample_points_2d(tsne_2d, target_colors),
        "x_label": "t-SNE dimension 1",
        "y_label": "t-SNE dimension 2",
        "features": tsne_features,
    }
    MODEL_CACHE[cache_key] = res
    return res


def run_unsupervised_umap(df, n_neighbors: int = 15, min_dist: float = 0.1, force_retrain: bool = False):
    cache_key = ("umap", len(df), int(n_neighbors), float(min_dist))
    if not force_retrain and cache_key in MODEL_CACHE:
        return MODEL_CACHE[cache_key]

    clean_data, scaled_data, umap_features = _select_clean_numeric(df, 1800)
    is_fallback = False
    t0 = time.time()
    try:
        import umap
        reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, n_components=2, random_state=42)
        umap_2d = reducer.fit_transform(scaled_data)
    except ImportError:
        is_fallback = True
        reducer = Isomap(n_neighbors=n_neighbors, n_components=2)
        umap_2d = reducer.fit_transform(scaled_data)
    fit_time = round((time.time() - t0) * 1000, 2)

    fig, ax = plt.subplots(figsize=(7, 4.8))
    target_scores = df.loc[clean_data.index, "avg_assessment_score"].values if "avg_assessment_score" in df.columns else np.zeros(len(clean_data))
    scatter = ax.scatter(umap_2d[:, 0], umap_2d[:, 1], c=target_scores, cmap="viridis", alpha=0.6, s=26)
    title_str = f"UMAP 2D Manifold Projection (n_neighbors={n_neighbors})" if not is_fallback else f"Non-Linear Manifold Projection (Isomap Fallback, k={n_neighbors})"
    ax.set_title(title_str, fontsize=11, fontweight="bold")
    ax.set_xlabel("UMAP Dimension 1" if not is_fallback else "Manifold Coordinate 1")
    ax.set_ylabel("UMAP Dimension 2" if not is_fallback else "Manifold Coordinate 2")
    ax.grid(True, linestyle="--", alpha=0.3)
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Average Assessment Grade (%)")

    res = {
        "n_neighbors": n_neighbors,
        "min_dist": min_dist,
        "is_fallback": is_fallback,
        "n_samples": len(clean_data),
        "fit_time_ms": fit_time,
        "umap_plot": plot_to_base64(fig),
        "points": _sample_points_2d(umap_2d, target_scores),
        "x_label": "UMAP dimension 1" if not is_fallback else "Manifold coordinate 1",
        "y_label": "UMAP dimension 2" if not is_fallback else "Manifold coordinate 2",
        "features": umap_features,
    }
    MODEL_CACHE[cache_key] = res
    return res


def run_unsupervised_pca(df, n_components: int = 4, force_retrain: bool = False):
    cache_key = ("pca", len(df), int(n_components))
    if not force_retrain and cache_key in MODEL_CACHE:
        return MODEL_CACHE[cache_key]

    clean_num, scaled, pca_features = _select_clean_numeric(df, 3000)
    pca = PCA(n_components=min(n_components, scaled.shape[1]), random_state=42)
    t0 = time.time()
    pca_transformed = pca.fit_transform(scaled)
    fit_time = round((time.time() - t0) * 1000, 2)

    variance_ratios = [round(float(v) * 100, 2) for v in pca.explained_variance_ratio_]
    cumulative_variance = round(float(sum(pca.explained_variance_ratio_)) * 100, 2)

    fig, ax = plt.subplots(figsize=(7, 4.8))
    target_colors = df.loc[clean_num.index, "target_pass"].values if "target_pass" in df.columns else np.zeros(len(clean_num))
    ax.scatter(pca_transformed[:, 0], pca_transformed[:, 1], c=target_colors, cmap="coolwarm", alpha=0.5, s=25)
    ax.set_title("Student PCA 2D Projection (Blue = At-Risk, Red = Pass)", fontsize=11, fontweight="bold")
    ax.set_xlabel(f"PC1 ({variance_ratios[0]}% Variance)")
    ax.set_ylabel(f"PC2 ({variance_ratios[1]}% Variance)")
    ax.grid(True, linestyle="--", alpha=0.3)

    res = {
        "n_components": pca.n_components_,
        "explained_variance": variance_ratios,
        "cumulative_variance": cumulative_variance,
        "fit_time_ms": fit_time,
        "pca_plot": plot_to_base64(fig),
        "points": _sample_points_2d(pca_transformed[:, :2], target_colors),
        "x_label": f"PC1 ({variance_ratios[0]}% variance)",
        "y_label": f"PC2 ({variance_ratios[1]}% variance)",
        "features": pca_features,
    }
    MODEL_CACHE[cache_key] = res
    return res
