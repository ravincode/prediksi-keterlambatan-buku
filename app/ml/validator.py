"""Validasi ketat dan sanitasi input fitur prediksi keterlambatan buku."""
import math
from typing import Any

JUMLAH_BUKU_MIN = 1
JUMLAH_BUKU_MAX = 20
RATA_LAMA_MIN = 0.0
RATA_LAMA_MAX = 90.0
JENIS_ANGGOTA_ALLOWED = (0, 1)


class ValidationError(ValueError):
    """Exception untuk kesalahan validasi payload input (HTTP 400)."""

    def __init__(self, message: str, field: str | None = None):
        super().__init__(message)
        self.message = message
        self.field = field


def _extract_field(data: dict[str, Any], primary: str, aliases: tuple[str, ...] = ()) -> Any:
    for key in (primary, *aliases):
        if key in data and data[key] is not None:
            return data[key]
    alias_hint = f" (atau {', '.join(aliases)})" if aliases else ""
    raise ValidationError(f"Field wajib tidak ditemukan: '{primary}'{alias_hint}.", field=primary)


def _parse_strict_int(raw: Any, field: str) -> int:
    if isinstance(raw, bool):
        raise ValidationError(f"Field '{field}' harus berupa bilangan bulat, bukan boolean.", field=field)
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            raise ValidationError(f"Field '{field}' harus berupa bilangan bulat yang valid.", field=field)
        return int(raw)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValidationError(f"Field '{field}' tidak boleh kosong.", field=field)
        try:
            return int(text)
        except ValueError as exc:
            raise ValidationError(f"Field '{field}' harus berupa bilangan bulat yang valid.", field=field) from exc
    raise ValidationError(f"Format nilai '{field}' tidak valid.", field=field)


def _parse_strict_float(raw: Any, field: str) -> float:
    if isinstance(raw, bool):
        raise ValidationError(f"Field '{field}' harus berupa angka, bukan boolean.", field=field)
    if isinstance(raw, str) and not raw.strip():
        raise ValidationError(f"Field '{field}' tidak boleh kosong.", field=field)
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Field '{field}' harus berupa angka yang valid.", field=field) from exc

    if not math.isfinite(value):
        raise ValidationError(f"Field '{field}' tidak boleh NaN atau Infinity.", field=field)
    return value


def validate_prediction_payload(payload: Any) -> dict[str, Any]:
    """Memvalidasi payload JSON prediksi dan mengembalikan fitur yang telah disanitasi.

    Mendukung nama field standar (`jumlah_buku`, `rata_lama_pinjam`, `jenis_anggota`)
    sekaligus alias konseptual Modul 6 (`jumlah_buku_dipinjam`, `lama_rata_peminjaman`).
    """
    if not isinstance(payload, dict):
        raise ValidationError("Payload permintaan harus berupa objek JSON yang valid.")

    raw_buku = _extract_field(payload, "jumlah_buku", aliases=("jumlah_buku_dipinjam",))
    raw_lama = _extract_field(payload, "rata_lama_pinjam", aliases=("lama_rata_peminjaman",))
    raw_anggota = _extract_field(payload, "jenis_anggota")

    jumlah_buku = _parse_strict_int(raw_buku, "jumlah_buku")
    rata_lama_pinjam = _parse_strict_float(raw_lama, "rata_lama_pinjam")
    jenis_anggota = _parse_strict_int(raw_anggota, "jenis_anggota")

    if not (JUMLAH_BUKU_MIN <= jumlah_buku <= JUMLAH_BUKU_MAX):
        raise ValidationError(
            f"Nilai 'jumlah_buku' di luar rentang valid ({JUMLAH_BUKU_MIN}..{JUMLAH_BUKU_MAX}).",
            field="jumlah_buku",
        )

    if not (RATA_LAMA_MIN <= rata_lama_pinjam <= RATA_LAMA_MAX):
        raise ValidationError(
            f"Nilai 'rata_lama_pinjam' di luar rentang valid ({RATA_LAMA_MIN}..{RATA_LAMA_MAX} hari).",
            field="rata_lama_pinjam",
        )

    if jenis_anggota not in JENIS_ANGGOTA_ALLOWED:
        raise ValidationError(
            "Nilai 'jenis_anggota' harus 0 (Mahasiswa) atau 1 (Dosen/Tendik).",
            field="jenis_anggota",
        )

    return {
        "jumlah_buku": jumlah_buku,
        "rata_lama_pinjam": round(rata_lama_pinjam, 2),
        "jenis_anggota": jenis_anggota,
    }
