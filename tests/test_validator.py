"""Unit test untuk validasi dan sanitasi input (app/ml/validator.py)."""
import math
import pytest

from app.ml.validator import ValidationError, validate_prediction_payload


def test_valid_standard_payload():
    res = validate_prediction_payload(
        {"jumlah_buku": 5, "rata_lama_pinjam": 12.345, "jenis_anggota": 0}
    )
    assert res == {"jumlah_buku": 5, "rata_lama_pinjam": 12.35, "jenis_anggota": 0}


def test_valid_modul6_alias_fields():
    res = validate_prediction_payload(
        {"jumlah_buku_dipinjam": "3", "lama_rata_peminjaman": "7.5", "jenis_anggota": "1"}
    )
    assert res == {"jumlah_buku": 3, "rata_lama_pinjam": 7.5, "jenis_anggota": 1}


@pytest.mark.parametrize(
    "payload,missing_field",
    [
        ({"rata_lama_pinjam": 7.0, "jenis_anggota": 0}, "jumlah_buku"),
        ({"jumlah_buku": 3, "jenis_anggota": 0}, "rata_lama_pinjam"),
        ({"jumlah_buku": 3, "rata_lama_pinjam": 7.0}, "jenis_anggota"),
    ],
)
def test_missing_required_fields(payload, missing_field):
    with pytest.raises(ValidationError) as exc_info:
        validate_prediction_payload(payload)
    assert exc_info.value.field == missing_field


@pytest.mark.parametrize(
    "payload",
    [
        {"jumlah_buku": 0, "rata_lama_pinjam": 5.0, "jenis_anggota": 0},
        {"jumlah_buku": 21, "rata_lama_pinjam": 5.0, "jenis_anggota": 0},
        {"jumlah_buku": 3, "rata_lama_pinjam": -0.1, "jenis_anggota": 0},
        {"jumlah_buku": 3, "rata_lama_pinjam": 90.5, "jenis_anggota": 0},
        {"jumlah_buku": 3, "rata_lama_pinjam": 5.0, "jenis_anggota": 2},
    ],
)
def test_out_of_range_values(payload):
    with pytest.raises(ValidationError):
        validate_prediction_payload(payload)


@pytest.mark.parametrize(
    "payload",
    [
        {"jumlah_buku": True, "rata_lama_pinjam": 5.0, "jenis_anggota": 0},
        {"jumlah_buku": 3.5, "rata_lama_pinjam": 5.0, "jenis_anggota": 0},
        {"jumlah_buku": "abc", "rata_lama_pinjam": 5.0, "jenis_anggota": 0},
        {"jumlah_buku": 3, "rata_lama_pinjam": False, "jenis_anggota": 0},
        {"jumlah_buku": 3, "rata_lama_pinjam": "NaN", "jenis_anggota": 0},
        {"jumlah_buku": 3, "rata_lama_pinjam": "Infinity", "jenis_anggota": 0},
        {"jumlah_buku": 3, "rata_lama_pinjam": math.nan, "jenis_anggota": 0},
        {"jumlah_buku": 3, "rata_lama_pinjam": math.inf, "jenis_anggota": 0},
        {"jumlah_buku": 3, "rata_lama_pinjam": 5.0, "jenis_anggota": True},
        "bukan_dict",
    ],
)
def test_invalid_types_and_non_finite(payload):
    with pytest.raises(ValidationError):
        validate_prediction_payload(payload)
