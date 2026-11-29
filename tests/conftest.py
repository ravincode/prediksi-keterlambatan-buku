"""Fixture pytest untuk aplikasi Flask dan database SQLite terisolasi."""
from pathlib import Path
import pytest

from app import create_app


@pytest.fixture()
def app(tmp_path: Path):
    db_file = tmp_path / "test_log_prediksi.db"
    application = create_app(
        {
            "TESTING": True,
            "DB_PATH": db_file,
            "API_KEY": "",
        }
    )
    return application


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture()
def secured_client(tmp_path: Path):
    db_file = tmp_path / "secured_log.db"
    application = create_app(
        {
            "TESTING": True,
            "DB_PATH": db_file,
            "API_KEY": "test-secret-api-key",
        }
    )
    return application.test_client()


@pytest.fixture()
def down_client(tmp_path: Path):
    db_file = tmp_path / "down_log.db"
    application = create_app(
        {
            "TESTING": True,
            "DB_PATH": db_file,
            "MODEL_PATH": tmp_path / "tidak_ada.joblib",
            "API_KEY": "",
        }
    )
    return application.test_client()
