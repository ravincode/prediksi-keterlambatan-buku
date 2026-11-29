"""Loader model terserialisasi (.joblib) dan layanan inferensi."""
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np


class ModelNotReadyError(RuntimeError):
    """Exception ketika artefak model belum dimuat atau tidak tersedia."""


class BookDelayPredictor:
    """Membungkus pipeline scikit-learn terserialisasi dan metadata model."""

    def __init__(
        self,
        model_path: Path | str,
        metadata_path: Path | str | None = None,
        default_threshold: float = 0.5,
        default_version: str = "mlp_perpustakaan_v1.0",
    ):
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path) if metadata_path else None
        self.threshold = default_threshold
        self.model_version = default_version
        self.model: Any = None
        self.metadata: dict[str, Any] = {}
        self.load_error: str | None = None
        self.load()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        self.model = None
        self.load_error = None

        if self.metadata_path and self.metadata_path.exists():
            try:
                self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
                if "model_version" in self.metadata:
                    self.model_version = str(self.metadata["model_version"])
                if "threshold" in self.metadata:
                    meta_thr = float(self.metadata["threshold"])
                    if 0.0 < meta_thr < 1.0:
                        self.threshold = meta_thr
            except (OSError, ValueError, TypeError):
                self.metadata = {}

        if not self.model_path.exists():
            self.load_error = f"Berkas model tidak ditemukan: {self.model_path}"
            return

        try:
            self.model = joblib.load(self.model_path)
        except Exception as exc:
            self.load_error = f"Gagal memuat model: {exc}"
            self.model = None

    def predict(
        self,
        *,
        jumlah_buku: int,
        rata_lama_pinjam: float,
        jenis_anggota: int,
    ) -> dict[str, Any]:
        if not self.is_loaded:
            raise ModelNotReadyError(self.load_error or "Model AI belum siap.")

        fitur = np.array([[jumlah_buku, rata_lama_pinjam, jenis_anggota]], dtype=float)
        proba = self.model.predict_proba(fitur)[0]
        prob_ontime = float(proba[0])
        prob_late = float(proba[1])

        prediksi = 1 if prob_late >= self.threshold else 0
        probabilitas = prob_late if prediksi == 1 else prob_ontime
        label = "Terlambat" if prediksi == 1 else "Tepat Waktu"
        rekomendasi = (
            "Kirim pengingat dini pengembalian buku (H-2 sebelum jatuh tempo)."
            if prediksi == 1
            else "Pemantauan standar; risiko keterlambatan tergolong rendah."
        )

        return {
            "prediksi": prediksi,
            "label": label,
            "probabilitas": round(probabilitas, 3),
            "probabilitas_terlambat": round(prob_late, 3),
            "threshold": round(self.threshold, 3),
            "rekomendasi": rekomendasi,
            "model_version": self.model_version,
        }
