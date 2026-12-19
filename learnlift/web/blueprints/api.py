"""JSON and CSV REST API routes blueprint."""

import io
import uuid

from flask import Blueprint, Response, current_app, jsonify, request
from werkzeug.exceptions import HTTPException

from learnlift import (
    REGRESSION_REGISTRY,
    evaluate_param_sweep,
    generate_all_plots,
    generate_chart_data,
    get_eda_info,
    get_preprocessed_dataframe,
    is_demo_mode,
    predict_student_batch,
    predict_student_outcome,
    run_all_models_summary,
    run_single_classification_model,
    run_single_regression_model,
    run_unsupervised_dbscan,
    run_unsupervised_hierarchical,
    run_unsupervised_kmeans,
    run_unsupervised_pca,
    run_unsupervised_tsne,
    run_unsupervised_umap,
    simulate_study_impact,
    train_custom_model,
)
from learnlift.inference import simulate_lever_curve, simulate_lever_impact, summarize_pipeline_student
from learnlift.models import inspect_row_split_role, resolve_classification_key
from learnlift.web.extensions import (
    guarded_training_endpoint,
    limiter,
    run_with_training_guard,
)
from learnlift.web.services import (
    ARTIFACT_PIPELINES,
    get_inference_pipelines,
    parse_bool,
    parse_float,
    parse_int,
    parse_student_payload,
    resolve_dataset,
    resolve_modules,
)

api_bp = Blueprint("api", __name__)


def _train_limit_str() -> str:
    return current_app.config.get("LL_RATE_LIMIT_TRAIN", "20 per minute")


def _default_limit_str() -> str:
    return current_app.config.get("LL_RATE_LIMIT_DEFAULT", "120 per minute")


def _require_json_object():
    data = request.get_json(force=True, silent=True)
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object")
    return data


def _handle_unexpected(err: Exception):
    error_id = uuid.uuid4().hex[:8]
    current_app.logger.exception("Unhandled API exception [%s]", error_id, exc_info=err)
    return jsonify({"status": "error", "message": f"Internal server error (ref: {error_id})"}), 500


@api_bp.route("/api/eda-charts", methods=["GET"])
def api_eda_charts():
    """Return chart payloads for Overview, EDA, and Visualizations ECharts figures."""
    try:
        module_id = request.args.get("module", "ALL")
        include_fallback = parse_bool(request.args.get("fallback"), False)
        df = resolve_dataset(module_id)
        payload = {
            "status": "success",
            "module": module_id,
            "charts": generate_chart_data(df),
            "eda": get_eda_info(df),
        }
        if include_fallback:
            payload["fallback_plots"] = generate_all_plots(df)
        return jsonify(payload)
    except HTTPException:
        raise
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    except Exception as exc:
        return _handle_unexpected(exc)


@api_bp.route("/api/run-supervised", methods=["POST"])
@limiter.limit(_train_limit_str)
@guarded_training_endpoint
def api_run_supervised():
    """Dynamically train and evaluate one requested supervised algorithm."""
    try:
        data = _require_json_object()
        module_id = str(data.get("module", "ALL"))
        df = resolve_dataset(module_id)

        model_type = str(data.get("type", "classification"))
        if model_type not in {"classification", "regression"}:
            raise ValueError(f"Invalid model type: {model_type}")

        model_key = str(data.get("model", "lr" if model_type == "classification" else "mlr"))
        test_size = parse_float(data, "test_size", 0.2, min_val=0.05, max_val=0.5)
        early_warning = parse_bool(data.get("early_warning"), False)

        if model_type == "classification":
            resolved_key = resolve_classification_key(model_key)
            res = run_with_training_guard(
                run_single_classification_model,
                df,
                resolved_key,
                test_size=test_size,
                force_retrain=True,
                early_warning=early_warning,
            )
        else:
            if model_key not in REGRESSION_REGISTRY:
                model_key = "mlr"
            res = run_with_training_guard(
                run_single_regression_model,
                df,
                model_key,
                test_size=test_size,
                force_retrain=True,
                early_warning=early_warning,
            )

        clean_res = {k: v for k, v in res.items() if k != "pipeline"}
        return jsonify({"status": "success", "result": clean_res})
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    except (KeyboardInterrupt, SystemExit):
        raise


@api_bp.route("/api/simulate", methods=["POST"])
def api_simulate():
    """Real-time What-If simulation API using pre-trained pipelines."""
    try:
        data = _require_json_object()
        module_id = str(data.get("code_module", "ALL"))
        clf_pipe, reg_pipe = get_inference_pipelines("ALL" if module_id == "ALL" else module_id)
        base_input = parse_student_payload(data, prefix="base_")
        mod_input = parse_student_payload(data, prefix="sim_")
        sim_res = simulate_study_impact(reg_pipe, clf_pipe, base_input, mod_input)
        sim_res["status"] = "success"
        return jsonify(sim_res)
    except HTTPException:
        raise
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    except Exception as exc:
        return _handle_unexpected(exc)


@api_bp.route("/api/simulate-impact", methods=["POST"])
def api_simulate_impact():
    """Simulator v2 API returning baseline, simulated, isolated lever deltas, and top lever."""
    try:
        data = _require_json_object()
        required_fields = [
            "code_module",
            "base_submitted",
            "base_credits",
            "base_lead_time",
            "sim_submitted",
            "sim_credits",
            "sim_lead_time",
        ]
        missing = [f for f in required_fields if f not in data or data[f] in (None, "")]
        if missing:
            raise ValueError(f"Missing required fields: {', '.join(missing)}")

        module_id = str(data.get("code_module", "ALL"))
        clf_pipe, reg_pipe = get_inference_pipelines("ALL" if module_id == "ALL" else module_id)
        base_input = parse_student_payload(data, prefix="base_")
        mod_input = parse_student_payload(data, prefix="sim_")
        impact_res = simulate_lever_impact(reg_pipe, clf_pipe, base_input, mod_input)
        impact_res["status"] = "success"
        return jsonify(impact_res)
    except HTTPException:
        raise
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    except Exception as exc:
        return _handle_unexpected(exc)


@api_bp.route("/api/simulate-curve", methods=["POST"])
def api_simulate_curve():
    """Simulator v2 endpoint returning pass-probability sweep curve across one lever."""
    try:
        data = _require_json_object()
        lever_key = str(data.get("lever", "submitted"))
        module_id = str(data.get("code_module", "ALL"))
        clf_pipe, reg_pipe = get_inference_pipelines("ALL" if module_id == "ALL" else module_id)
        base_input = parse_student_payload(data, prefix="base_")
        curve = simulate_lever_curve(reg_pipe, clf_pipe, base_input, lever_key)
        curve["status"] = "success"
        return jsonify(curve)
    except HTTPException:
        raise
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    except Exception as exc:
        return _handle_unexpected(exc)


@api_bp.route("/api/tune", methods=["POST"])
@limiter.limit(_train_limit_str)
@guarded_training_endpoint
def api_tune():
    """Live hyperparameter training API with overfitting diagnosis."""
    try:
        data = _require_json_object()
        module_id = str(data.get("module", "ALL"))
        df = resolve_dataset(module_id)

        model_family = str(data.get("algorithm", "dt"))
        if model_family not in {"dt", "rf", "gb", "knn", "lr"}:
            raise ValueError(f"Unknown tuning algorithm: {model_family}")
        early_warning = parse_bool(data.get("early_warning"), False)

        tune_res = run_with_training_guard(train_custom_model, df, model_family, data, early_warning=early_warning)
        tune_res["status"] = "success"
        return jsonify(tune_res)
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@api_bp.route("/api/tune-sweep", methods=["POST"])
@limiter.limit(_train_limit_str)
@guarded_training_endpoint
def api_tune_sweep():
    """Validation-curve endpoint evaluating train/test accuracy across a parameter sweep."""
    try:
        data = _require_json_object()
        module_id = str(data.get("module", "ALL"))
        df = resolve_dataset(module_id)

        model_family = str(data.get("algorithm", "dt"))
        if model_family not in {"dt", "rf", "gb", "knn", "lr"}:
            raise ValueError(f"Unknown tuning algorithm: {model_family}")
        early_warning = parse_bool(data.get("early_warning"), False)

        sweep = run_with_training_guard(evaluate_param_sweep, df, model_family, data, early_warning=early_warning)
        sweep["status"] = "success"
        return jsonify(sweep)
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@api_bp.route("/api/batch-predict", methods=["POST"])
@limiter.limit(_train_limit_str)
def api_batch_predict():
    """Evaluate batch roster of students in memory with server-side row cap & validation."""
    try:
        data = _require_json_object()
        records = data.get("students", [])
        if not isinstance(records, list):
            raise ValueError("'students' must be a list of records")

        row_cap = int(current_app.config.get("LL_BATCH_ROW_CAP", 2000))
        if len(records) > row_cap:
            raise ValueError(f"Batch exceeds maximum row limit ({row_cap}), got {len(records)}")

        for idx, rec in enumerate(records):
            if not isinstance(rec, dict):
                raise ValueError(f"Student row {idx + 1} must be an object")
            parse_student_payload(rec, prefix="")

        module_id = str(data.get("module", "ALL"))
        if not records:
            df = resolve_dataset(module_id)
            records = df.sample(min(15, len(df)), random_state=42).to_dict(orient="records")

        clf_pipe, reg_pipe = get_inference_pipelines("ALL" if module_id == "ALL" else module_id)
        results = predict_student_batch(reg_pipe, clf_pipe, records)
        return jsonify({"status": "success", "results": results, "total": len(results)})
    except HTTPException:
        raise
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    except Exception as exc:
        return _handle_unexpected(exc)


@api_bp.route("/api/export-preprocessed")
def api_export_preprocessed():
    """Stream cleaned OULAD dataset as a CSV attachment."""
    try:
        module_id = request.args.get("module", "ALL")
        early_warning = parse_bool(request.args.get("early_warning"), False)
        df = resolve_dataset(module_id)
        clean_df = get_preprocessed_dataframe(df, early_warning=early_warning)
        csv_buffer = io.StringIO()
        clean_df.to_csv(csv_buffer, index=False)
        safe_mod = "".join(ch for ch in module_id if ch.isalnum() or ch in ("_", "-")) or "ALL"
        return Response(
            csv_buffer.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": f"attachment; filename=oulad_preprocessed_{safe_mod}.csv"},
        )
    except HTTPException:
        raise
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    except Exception as exc:
        return _handle_unexpected(exc)


@api_bp.route("/api/run-unsupervised", methods=["POST"])
@limiter.limit(_train_limit_str)
@guarded_training_endpoint
def api_run_unsupervised():
    """Dynamically run only the requested unsupervised clustering or manifold algorithm."""
    try:
        data = _require_json_object()
        module_id = str(data.get("module", "ALL"))
        df = resolve_dataset(module_id)
        algo = str(data.get("algorithm", "kmeans"))

        if algo == "kmeans":
            k = parse_int(data, "k", 3, min_val=2, max_val=6)
            res = run_with_training_guard(run_unsupervised_kmeans, df, n_clusters=k, force_retrain=True)
        elif algo == "hierarchical":
            k = parse_int(data, "k", 3, min_val=2, max_val=6)
            linkage_m = str(data.get("linkage", "ward"))
            if linkage_m not in {"ward", "complete", "average", "single"}:
                raise ValueError(f"Unsupported linkage method: {linkage_m}")
            res = run_with_training_guard(
                run_unsupervised_hierarchical, df, n_clusters=k, linkage_method=linkage_m, force_retrain=True
            )
        elif algo == "dbscan":
            eps = parse_float(data, "eps", 0.6, min_val=0.05, max_val=5.0)
            min_samples = parse_int(data, "min_samples", 5, min_val=2, max_val=100)
            res = run_with_training_guard(
                run_unsupervised_dbscan, df, eps=eps, min_samples=min_samples, force_retrain=True
            )
        elif algo == "pca":
            n_comp = parse_int(data, "n_components", 4, min_val=2, max_val=10)
            res = run_with_training_guard(run_unsupervised_pca, df, n_components=n_comp, force_retrain=True)
        elif algo == "tsne":
            perplexity = parse_int(data, "perplexity", 30, min_val=2, max_val=100)
            n_iter = parse_int(data, "n_iter", 500, min_val=250, max_val=2000)
            res = run_with_training_guard(
                run_unsupervised_tsne, df, perplexity=perplexity, n_iter=n_iter, force_retrain=True
            )
        elif algo == "umap":
            n_neighbors = parse_int(data, "n_neighbors", 15, min_val=2, max_val=100)
            min_dist = parse_float(data, "min_dist", 0.1, min_val=0.0, max_val=1.0)
            res = run_with_training_guard(
                run_unsupervised_umap, df, n_neighbors=n_neighbors, min_dist=min_dist, force_retrain=True
            )
        else:
            raise ValueError(f"Unknown unsupervised algorithm: {algo}")

        return jsonify({"status": "success", "algorithm": algo, "result": res})
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@api_bp.route("/api/predict", methods=["POST"])
def api_predict():
    """Real-time single student inference using pre-trained pipelines."""
    try:
        data = _require_json_object()
        input_dict = parse_student_payload(data, prefix="")
        clf_pipe, reg_pipe = get_inference_pipelines("ALL")
        result = predict_student_outcome(reg_pipe, clf_pipe, input_dict)
        result["status"] = "success"
        return jsonify(result)
    except HTTPException:
        raise
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    except Exception as exc:
        return _handle_unexpected(exc)


@api_bp.route("/api/analytics-live", methods=["POST"])
@limiter.limit(_train_limit_str)
@guarded_training_endpoint
def api_analytics_live():
    """Run all 24 supervised models dynamically on the active dataset."""
    try:
        data = _require_json_object()
        module_id = str(data.get("module", "ALL"))
        early_warning = parse_bool(data.get("early_warning"), False)
        df = resolve_dataset(module_id)
        cls_raw, reg_raw = run_with_training_guard(
            run_all_models_summary, df, early_warning=early_warning, force_retrain=True
        )
        cls_summary = [{k: v for k, v in item.items() if k != "pipeline"} for item in cls_raw]
        reg_summary = [{k: v for k, v in item.items() if k != "pipeline"} for item in reg_raw]
        return jsonify({
            "status": "success",
            "early_warning": early_warning,
            "module": module_id,
            "cls_summary": cls_summary,
            "reg_summary": reg_summary,
        })
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@api_bp.route("/api/pipeline/student", methods=["GET"])
@limiter.limit(_default_limit_str)
def api_pipeline_student():
    """Return an anonymized sample student trace across the LearnLift ML workflow stages."""
    try:
        seed = parse_int(request.args, "seed", 0, min_val=0, max_val=1_000_000)
        module_id = request.args.get("module", "ALL")
        df = resolve_dataset(module_id)
        df_valid = df.dropna(subset=["target_pass"]) if "target_pass" in df.columns else df
        if df_valid.empty:
            raise ValueError("Dataset is empty for the requested module filter")

        pos = seed % len(df_valid)
        row_series = df_valid.iloc[pos]
        clean_row = {}
        for col, val in row_series.items():
            if col == "id_student":
                continue
            if val is None or (isinstance(val, float) and val != val):
                clean_row[col] = None
            elif hasattr(val, "item"):
                clean_row[col] = val.item()
            else:
                clean_row[col] = val

        split_info = inspect_row_split_role(df_valid, pos, test_size=0.2, random_state=42)
        clf_pipe, reg_pipe = get_inference_pipelines("ALL" if module_id == "ALL" else module_id)
        pred = summarize_pipeline_student(reg_pipe, clf_pipe, clean_row)

        def _val(key, fallback=None):
            v = clean_row.get(key)
            return fallback if v is None else v

        return jsonify({
            "status": "success",
            "seed": seed,
            "next_seed": (seed + 1) % max(len(df), 1),
            "sample_label": f"Sample student #{seed}",
            "demo_mode": is_demo_mode(),
            "raw_profile": {
                "code_module": _val("code_module", "BBB"),
                "code_presentation": _val("code_presentation", "--"),
                "highest_education": _val("highest_education", "--"),
                "imd_band": _val("imd_band", "--"),
                "age_band": _val("age_band", "--"),
                "studied_credits": _val("studied_credits", "--"),
                "registration_lead_time": _val("registration_lead_time", "--"),
                "actual_result": _val("final_result", "--"),
            },
            "engineered_features": {
                "assessments_submitted": _val("assessments_submitted", 0),
                "vle_total_clicks": _val("vle_total_clicks", 0),
                "vle_active_days": _val("vle_active_days", 0),
                "vle_unique_resources": _val("vle_unique_resources", 0),
                "assessments_submitted_d60": _val("assessments_submitted_d60", 0),
                "avg_score_d60": _val("avg_score_d60", None),
                "vle_clicks_d60": _val("vle_clicks_d60", 0),
            },
            "split": split_info,
            "prediction": {
                "predicted_grade_formatted": pred["predicted_grade_formatted"],
                "pass_probability": pred["pass_probability"],
                "risk_not_passing": pred["dropout_risk_probability"],
                "tier_class": pred["tier_class"],
                "risk_level": pred["risk_level"],
                "explanations": pred["explanations"],
            },
        })
    except HTTPException:
        raise
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    except Exception as exc:
        return _handle_unexpected(exc)


@api_bp.route("/api/modules", methods=["GET"])
def api_modules():
    return jsonify(resolve_modules())


@api_bp.route("/health", methods=["GET"])
def health_check():
    """Container & cloud platform health probe."""
    return jsonify({
        "status": "ok",
        "version": current_app.config.get("APP_VERSION", "1.1.0"),
        "demo_mode": is_demo_mode(),
        "artifacts_loaded": ARTIFACT_PIPELINES["clf"] is not None and ARTIFACT_PIPELINES["reg"] is not None,
    })
