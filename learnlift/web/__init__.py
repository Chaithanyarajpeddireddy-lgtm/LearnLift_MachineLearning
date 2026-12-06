"""Flask application factory for LearnLift."""

import os
import uuid

from flask import Flask, jsonify, render_template, request

from learnlift import CLASSIFICATION_REGISTRY, REGRESSION_REGISTRY, is_demo_mode
from learnlift.web.blueprints.api import api_bp
from learnlift.web.blueprints.pages import pages_bp
from learnlift.web.config import APP_ROOT, Config
from learnlift.web.extensions import init_extensions
from learnlift.web.security import configure_logging, register_security_hooks
from learnlift.web.services import (
    compute_asset_version,
    load_benchmark_metrics,
    resolve_dataset,
    resolve_modules,
    resolve_startup_artifacts,
)


def create_app(test_config: dict | None = None) -> Flask:
    """Create and configure the hardened LearnLift Flask application."""
    app = Flask(
        __name__,
        static_folder=os.path.join(str(APP_ROOT), "Static"),
        static_url_path="/Static",
        template_folder=os.path.join(str(APP_ROOT), "templates"),
    )
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    configure_logging(app)
    init_extensions(app)
    register_security_hooks(app)

    asset_version = compute_asset_version()

    @app.context_processor
    def inject_global_data():
        selected_module = request.args.get("module", "ALL")
        try:
            total_rows = int(len(resolve_dataset("ALL")))
        except Exception:
            total_rows = 0

        metrics = load_benchmark_metrics()
        benchmark_rows = int(metrics.get("dataset_rows", total_rows or 0))
        cls_count = len(CLASSIFICATION_REGISTRY)
        reg_count = len(REGRESSION_REGISTRY)
        unsup_count = 6

        ver = compute_asset_version() if app.config.get("LL_DEV") else asset_version
        return {
            "available_modules": resolve_modules(),
            "selected_module": selected_module,
            "demo_mode": is_demo_mode(),
            "dataset_row_count": total_rows,
            "dataset_row_count_fmt": f"{total_rows:,}",
            "benchmark_rows": benchmark_rows,
            "benchmark_rows_fmt": f"{benchmark_rows:,}",
            "classification_count": cls_count,
            "regression_count": reg_count,
            "unsupervised_count": unsup_count,
            "total_models_count": cls_count + reg_count + unsup_count,
            "asset_v": ver,
            "app_version": app.config.get("APP_VERSION", "1.0.0"),
        }

    app.register_blueprint(pages_bp)
    app.register_blueprint(api_bp)

    @app.errorhandler(404)
    def handle_404(_err):
        if request.path.startswith("/api/"):
            return jsonify({"status": "error", "message": "Endpoint not found"}), 404
        return render_template("404.html"), 404

    @app.errorhandler(413)
    def handle_413(_err):
        return jsonify({"status": "error", "message": "Request payload exceeds maximum allowed size."}), 413

    @app.errorhandler(429)
    def handle_429(err):
        resp = jsonify({"status": "error", "message": "Rate limit exceeded. Please wait before retrying."})
        resp.status_code = 429
        retry_after = getattr(err, "retry_after", None)
        resp.headers["Retry-After"] = str(int(retry_after)) if retry_after else "60"
        return resp

    @app.errorhandler(500)
    def handle_500(err):
        error_id = uuid.uuid4().hex[:8]
        app.logger.exception("Unhandled error [%s]", error_id, exc_info=err)
        if request.path.startswith("/api/"):
            return jsonify({"status": "error", "message": f"Internal server error (ref: {error_id})"}), 500
        return render_template("500.html", error_id=error_id), 500

    resolve_startup_artifacts()
    return app
