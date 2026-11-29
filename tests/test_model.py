"""Unit test untuk pipeline model terserialisasi dan perilaku decision threshold."""
from pathlib import Path
import pytest

from app.config import Config
from app.ml.predictor import BookDelayPredictor, ModelNotReadyError


def test_model_and_metadata_loaded():
    predictor = BookDelayPredictor(
        model_path=Config.MODEL_PATH,
        metadata_path=Config.MODEL_METADATA_PATH,
    )
    assert predictor.is_loaded is True
    assert predictor.load_error is None
    assert predictor.model_version == "perpustakaan_v2.0"
    assert 0.30 <= predictor.threshold <= 0.70
    assert "confusion_matrix" in predictor.metadata
    assert "model_comparison" in predictor.metadata


def test_prediction_probability_bounds_and_consistency():
    predictor = BookDelayPredictor(
        model_path=Config.MODEL_PATH,
        metadata_path=Config.MODEL_METADATA_PATH,
    )
    high_risk = predictor.predict(jumlah_buku=9, rata_lama_pinjam=18.5, jenis_anggota=0)
    low_risk = predictor.predict(jumlah_buku=1, rata_lama_pinjam=3.0, jenis_anggota=1)

    for res in (high_risk, low_risk):
        assert res["prediksi"] in (0, 1)
        assert 0.0 <= res["probabilitas"] <= 1.0
        assert 0.0 <= res["probabilitas_terlambat"] <= 1.0
        assert res["label"] in ("Terlambat", "Tepat Waktu")
        assert isinstance(res["rekomendasi"], str) and len(res["rekomendasi"]) > 0

    assert high_risk["probabilitas_terlambat"] > low_risk["probabilitas_terlambat"]
    assert high_risk["prediksi"] == 1
    assert low_risk["prediksi"] == 0


def test_decision_threshold_behavior():
    predictor = BookDelayPredictor(
        model_path=Config.MODEL_PATH,
        metadata_path=Config.MODEL_METADATA_PATH,
    )
    # Kasus menengah untuk menguji pengaruh perubahan threshold secara deterministik
    base = predictor.predict(jumlah_buku=5, rata_lama_pinjam=11.0, jenis_anggota=0)
    p_late = base["probabilitas_terlambat"]

    predictor.threshold = max(0.01, round(p_late - 0.05, 3))
    res_low_thr = predictor.predict(jumlah_buku=5, rata_lama_pinjam=11.0, jenis_anggota=0)
    assert res_low_thr["prediksi"] == 1

    predictor.threshold = min(0.99, round(p_late + 0.05, 3))
    res_high_thr = predictor.predict(jumlah_buku=5, rata_lama_pinjam=11.0, jenis_anggota=0)
    assert res_high_thr["prediksi"] == 0


def test_missing_model_raises_not_ready(tmp_path: Path):
    predictor = BookDelayPredictor(model_path=tmp_path / "missing.joblib")
    assert predictor.is_loaded is False
    with pytest.raises(ModelNotReadyError):
        predictor.predict(jumlah_buku=3, rata_lama_pinjam=7.0, jenis_anggota=0)
