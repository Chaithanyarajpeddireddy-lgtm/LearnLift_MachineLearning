"""HTML page routes blueprint."""

import os

from flask import Blueprint, current_app, render_template, request, send_from_directory

from learnlift import (
    CLASSIFICATION_REGISTRY,
    REGRESSION_REGISTRY,
    generate_all_plots,
    generate_chart_data,
    get_dataset_info,
    get_eda_info,
    get_preprocessing_info,
    run_all_models_summary,
    run_single_classification_model,
    run_single_regression_model,
    run_unsupervised_dbscan,
    run_unsupervised_hierarchical,
    run_unsupervised_kmeans,
    run_unsupervised_pca,
    run_unsupervised_tsne,
    run_unsupervised_umap,
)
from learnlift.models import resolve_classification_key
from learnlift.web.content import build_pipeline_stages_payload
from learnlift.web.services import load_benchmark_metrics, parse_bool, parse_float, parse_int, resolve_dataset, resolve_modules

pages_bp = Blueprint("pages", __name__)


@pages_bp.route("/")
def index():
    module_id = request.args.get("module", "ALL")
    df = resolve_dataset(module_id)
    eda = get_eda_info(df)
    dataset_info = get_dataset_info(df)
    chart_data = generate_chart_data(df)
    metrics = load_benchmark_metrics()
    cv = metrics.get("group_cv_5fold", {})
    benchmarks = {
        "dataset_rows": metrics.get("dataset_rows"),
        "regression_rows": metrics.get("regression_rows"),
        "clf_with_vle_cv5": cv.get("clf_with_vle_cv5"),
        "clf_day60_cv5": cv.get("clf_day60_cv5"),
        "reg_day60_cv5": cv.get("reg_day60_cv5"),
        "reg_with_vle_cv5": cv.get("reg_with_vle_cv5"),
    }
    return render_template("index.html", eda=eda, dataset_info=dataset_info, chart_data=chart_data, benchmarks=benchmarks)


@pages_bp.route("/dataset")
def dataset_page():
    module_id = request.args.get("module", "ALL")
    df = resolve_dataset(module_id)
    dataset_info = get_dataset_info(df)
    return render_template("dataset.html", dataset_info=dataset_info)


@pages_bp.route("/preprocessing")
def preprocessing_page():
    module_id = request.args.get("module", "ALL")
    early_warning = parse_bool(request.args.get("early_warning"), False)
    df = resolve_dataset(module_id)
    prep_info = get_preprocessing_info(df, early_warning=early_warning)
    return render_template("preprocessing.html", prep_info=prep_info)


@pages_bp.route("/eda")
def eda_page():
    module_id = request.args.get("module", "ALL")
    df = resolve_dataset(module_id)
    eda = get_eda_info(df)
    return render_template("eda.html", eda=eda)


@pages_bp.route("/visualization")
def visualization_page():
    module_id = request.args.get("module", "ALL")
    df = resolve_dataset(module_id)
    chart_data = generate_chart_data(df)
    fallback_mode = parse_bool(request.args.get("fallback"), False)
    plots = generate_all_plots(df) if fallback_mode else {}
    return render_template("visualization.html", plots=plots, chart_data=chart_data, fallback_mode=fallback_mode)


@pages_bp.route("/supervised")
@pages_bp.route("/models")
def supervised_page():
    module_id = request.args.get("module", "ALL")
    df = resolve_dataset(module_id)

    model_type = request.args.get("type", "classification")
    if model_type not in {"classification", "regression"}:
        model_type = "classification"
    selected_model = request.args.get("model", "lr" if model_type == "classification" else "mlr")
    early_warning = parse_bool(request.args.get("early_warning"), False)
    should_run = request.args.get("run", "0") == "1"

    if model_type == "classification":
        selected_model = resolve_classification_key(selected_model)
    elif selected_model not in REGRESSION_REGISTRY:
        selected_model = "mlr"

    model_result = None
    if should_run:
        if model_type == "classification":
            model_result = run_single_classification_model(df, selected_model, early_warning=early_warning)
        else:
            model_result = run_single_regression_model(df, selected_model, early_warning=early_warning)

    return render_template(
        "models.html",
        model_type=model_type,
        selected_model=selected_model,
        early_warning=early_warning,
        model_result=model_result,
        classification_models=CLASSIFICATION_REGISTRY,
        regression_models=REGRESSION_REGISTRY,
    )


@pages_bp.route("/simulator")
def simulator_page():
    return render_template("simulator.html")


@pages_bp.route("/playground")
def playground_page():
    return render_template("playground.html")


@pages_bp.route("/batch")
def batch_page():
    module_id = request.args.get("module", "ALL")
    df = resolve_dataset(module_id)
    sampled = df.sample(min(12, len(df)), random_state=42)
    sample_records = sampled.astype(object).where(sampled.notna(), None).to_dict(orient="records")
    return render_template("batch.html", sample_records=sample_records)


@pages_bp.route("/unsupervised")
def unsupervised_page():
    module_id = request.args.get("module", "ALL")
    df = resolve_dataset(module_id)

    tab = request.args.get("tab", "kmeans")
    try:
        k = parse_int(request.args, "k", 3, min_val=2, max_val=6)
    except ValueError:
        k = 3
    try:
        eps = parse_float(request.args, "eps", 0.6, min_val=0.1, max_val=5.0)
    except ValueError:
        eps = 0.6
    try:
        min_samples = parse_int(request.args, "min_samples", 5, min_val=2, max_val=50)
    except ValueError:
        min_samples = 5
    try:
        perplexity = parse_int(request.args, "perplexity", 30, min_val=2, max_val=100)
    except ValueError:
        perplexity = 30
    linkage_method = request.args.get("linkage", "ward")
    if linkage_method not in {"ward", "complete", "average", "single"}:
        linkage_method = "ward"
    should_run = request.args.get("run", "0") == "1"

    kmeans_res = hierarchical_res = dbscan_res = pca_res = tsne_res = umap_res = None
    if should_run:
        if tab == "kmeans":
            kmeans_res = run_unsupervised_kmeans(df, n_clusters=k)
        elif tab == "hierarchical":
            hierarchical_res = run_unsupervised_hierarchical(df, n_clusters=k, linkage_method=linkage_method)
        elif tab == "dbscan":
            dbscan_res = run_unsupervised_dbscan(df, eps=eps, min_samples=min_samples)
        elif tab == "pca":
            pca_res = run_unsupervised_pca(df, n_components=4)
        elif tab == "tsne":
            tsne_res = run_unsupervised_tsne(df, perplexity=perplexity)
        elif tab == "umap":
            umap_res = run_unsupervised_umap(df)

    return render_template(
        "unsupervised.html",
        active_tab=tab,
        k=k,
        eps=eps,
        min_samples=min_samples,
        perplexity=perplexity,
        linkage_method=linkage_method,
        kmeans_res=kmeans_res,
        hierarchical_res=hierarchical_res,
        dbscan_res=dbscan_res,
        pca_res=pca_res,
        tsne_res=tsne_res,
        umap_res=umap_res,
    )


@pages_bp.route("/predict", methods=["GET", "POST"])
def predict_page():
    return render_template("predict.html")


@pages_bp.route("/analytics")
def analytics_page():
    module_id = request.args.get("module", "ALL")
    early_warning = parse_bool(request.args.get("early_warning"), False)
    source = request.args.get("source", "benchmark")
    should_run_live = source == "live" and parse_bool(request.args.get("run"), False)

    metrics = load_benchmark_metrics()
    if should_run_live:
        df = resolve_dataset(module_id)
        cls_summary, reg_summary = run_all_models_summary(df, early_warning=early_warning)
    elif early_warning:
        cls_summary = metrics.get("classification_day60", [])
        reg_summary = metrics.get("regression_day60", [])
    else:
        cls_summary = metrics.get("classification_with_vle", [])
        reg_summary = metrics.get("regression_with_vle", [])

    return render_template(
        "analytics.html",
        cls_summary=cls_summary,
        reg_summary=reg_summary,
        early_warning=early_warning,
        source=source if should_run_live else "benchmark",
        cv_metrics=metrics.get("group_cv_5fold", {}),
        benchmark_dataset_rows=metrics.get("dataset_rows"),
        benchmark_regression_rows=metrics.get("regression_rows"),
    )


@pages_bp.route("/about")
def about_page():
    return render_template("about.html")


@pages_bp.route("/how-it-works")
def how_it_works_page():
    mods = resolve_modules()
    mod_count = max(sum(1 for m in mods if m.get("id") != "ALL"), 1)
    pipeline = build_pipeline_stages_payload(
        module_count=mod_count,
        batch_row_cap=int(current_app.config.get("LL_BATCH_ROW_CAP", 2000)),
    )
    return render_template("how_it_works.html", pipeline=pipeline)


@pages_bp.route("/favicon.ico")
def favicon():
    return send_from_directory(
        os.path.join(current_app.config["BASE_DIR"], "Static", "img"),
        "favicon.svg",
        mimetype="image/svg+xml",
    )
