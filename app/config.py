"""Konfigurasi aplikasi berbasis environment (.env)."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def _parse_float(raw_value: str, default: float) -> float:
    try:
        val = float(raw_value)
        if 0.0 < val < 1.0:
            return val
    except (TypeError, ValueError):
        pass
    return default


class Config:
    BASE_DIR = BASE_DIR
    FLASK_ENV = os.getenv("FLASK_ENV", "development")
    DEBUG = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    PORT = int(os.getenv("PORT", "5000"))

    DB_PATH = _resolve_path(os.getenv("DB_PATH", "instance/log_prediksi.db"))
    MODEL_PATH = _resolve_path(os.getenv("MODEL_PATH", "models/model_perpustakaan.joblib"))
    MODEL_METADATA_PATH = _resolve_path(
        os.getenv("MODEL_METADATA_PATH", "models/model_metadata.json")
    )

    API_KEY = os.getenv("API_KEY", "").strip()
    PREDICTION_THRESHOLD = _parse_float(os.getenv("PREDICTION_THRESHOLD", "0.5"), default=0.5)
    MODEL_VERSION = os.getenv("MODEL_VERSION", "mlp_perpustakaan_v1.0")
