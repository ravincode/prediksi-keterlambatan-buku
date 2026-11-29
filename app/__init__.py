"""Flask Application Factory untuk Sistem Informasi Perpustakaan AI."""
from typing import Any

from flask import Flask, jsonify

from app.config import Config
from app.db.repository import LogRepository
from app.ml.predictor import BookDelayPredictor
from app.routes.api import api_bp
from app.routes.web import web_bp


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.from_object(Config)

    if test_config:
        app.config.update(test_config)

    repository = LogRepository(app.config["DB_PATH"])
    repository.init_db()

    predictor = BookDelayPredictor(
        model_path=app.config["MODEL_PATH"],
        metadata_path=app.config.get("MODEL_METADATA_PATH"),
        default_threshold=float(app.config.get("PREDICTION_THRESHOLD", 0.5)),
        default_version=str(app.config.get("MODEL_VERSION", "mlp_perpustakaan_v1.0")),
    )

    app.extensions["repository"] = repository
    app.extensions["predictor"] = predictor

    app.register_blueprint(web_bp)
    app.register_blueprint(api_bp)

    @app.errorhandler(400)
    def handle_bad_request(err):
        desc = getattr(err, "description", "Permintaan tidak valid.")
        return jsonify({"error": str(desc)}), 400

    @app.errorhandler(401)
    def handle_unauthorized(err):
        desc = getattr(err, "description", "Autentikasi dibutuhkan.")
        return jsonify({"error": str(desc)}), 401

    @app.errorhandler(404)
    def handle_not_found(_err):
        return jsonify({"error": "Endpoint atau sumber daya tidak ditemukan."}), 404

    @app.errorhandler(405)
    def handle_method_not_allowed(_err):
        return jsonify({"error": "Metode HTTP tidak diizinkan untuk endpoint ini."}), 405

    @app.errorhandler(500)
    def handle_internal_error(_err):
        return jsonify({"error": "Terjadi kesalahan internal pada server."}), 500

    @app.errorhandler(503)
    def handle_service_unavailable(err):
        desc = getattr(err, "description", "Layanan sedang tidak tersedia.")
        return jsonify({"error": str(desc)}), 503

    return app
