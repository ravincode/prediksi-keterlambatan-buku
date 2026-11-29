"""Integration test untuk seluruh REST API, SQLite logging, CSV export, dan X-API-Key."""
import csv
import io


def test_home_page_renders_with_static_assets(client):
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "/static/css/style.css" in html
    assert "/static/js/main.js" in html
    assert "Port 5001" not in html


def test_health_endpoint_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["db_connected"] is True
    assert data["model_version"] == "perpustakaan_v2.0"


def test_predict_single_and_alias_endpoint(client):
    r1 = client.post(
        "/api/predict",
        json={"jumlah_buku": 8, "rata_lama_pinjam": 17.0, "jenis_anggota": 0},
    )
    assert r1.status_code == 200
    d1 = r1.get_json()
    for key in (
        "prediksi",
        "label",
        "probabilitas",
        "probabilitas_terlambat",
        "threshold",
        "rekomendasi",
        "model_version",
        "log_id",
    ):
        assert key in d1

    # Backward-compatible alias /predict + field alias Modul 6
    r2 = client.post(
        "/predict",
        json={"jumlah_buku_dipinjam": 2, "lama_rata_peminjaman": 4.0, "jenis_anggota": 1},
    )
    assert r2.status_code == 200
    assert r2.get_json()["log_id"] == d1["log_id"] + 1


def test_predict_invalid_returns_400(client):
    r_empty = client.post("/api/predict", data="bukan json", content_type="text/plain")
    assert r_empty.status_code == 400

    r_bad = client.post(
        "/api/predict",
        json={"jumlah_buku": 30, "rata_lama_pinjam": 5.0, "jenis_anggota": 0},
    )
    assert r_bad.status_code == 400
    assert "error" in r_bad.get_json()


def test_predict_batch_valid_and_limits(client):
    items = [
        {"jumlah_buku": 2, "rata_lama_pinjam": 4.0, "jenis_anggota": 1},
        {"jumlah_buku": 8, "rata_lama_pinjam": 18.0, "jenis_anggota": 0},
        {"jumlah_buku": 4, "rata_lama_pinjam": 10.0, "jenis_anggota": 0},
    ]
    resp = client.post("/api/predict/batch", json={"items": items})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["total"] == 3
    assert data["terlambat"] + data["tepat_waktu"] == 3
    assert len(data["results"]) == 3
    assert all("log_id" in r for r in data["results"])

    # Kosong -> 400
    assert client.post("/api/predict/batch", json={"items": []}).status_code == 400

    # > 50 item -> 400
    over = [{"jumlah_buku": 2, "rata_lama_pinjam": 5.0, "jenis_anggota": 0}] * 51
    assert client.post("/api/predict/batch", json={"items": over}).status_code == 400

    # Item invalid -> 400 dengan item_index
    bad_batch = client.post(
        "/api/predict/batch",
        json={
            "items": [
                {"jumlah_buku": 2, "rata_lama_pinjam": 5.0, "jenis_anggota": 0},
                {"jumlah_buku": 0, "rata_lama_pinjam": 5.0, "jenis_anggota": 0},
            ]
        },
    )
    assert bad_batch.status_code == 400
    assert bad_batch.get_json()["item_index"] == 1


def test_logs_filter_pagination_and_csv_export(client):
    client.post(
        "/api/predict/batch",
        json={
            "items": [
                {"jumlah_buku": 1, "rata_lama_pinjam": 3.0, "jenis_anggota": 1},
                {"jumlah_buku": 9, "rata_lama_pinjam": 19.0, "jenis_anggota": 0},
                {"jumlah_buku": 8, "rata_lama_pinjam": 17.0, "jenis_anggota": 0},
            ]
        },
    )

    r_all = client.get("/api/logs?limit=2&offset=0")
    assert r_all.status_code == 200
    payload = r_all.get_json()
    assert payload["total"] == 3
    assert len(payload["items"]) == 2

    bulan = payload["items"][0]["bulan"]
    r_filt = client.get(f"/api/logs?bulan={bulan}&prediksi=1&jenis_anggota=0")
    assert r_filt.status_code == 200
    assert r_filt.get_json()["total"] == 2

    assert client.get("/api/logs?bulan=2026-13").status_code == 400
    assert client.get("/api/logs?prediksi=9").status_code == 400

    r_csv = client.get("/api/logs?format=csv")
    assert r_csv.status_code == 200
    assert "text/csv" in r_csv.content_type
    assert "attachment" in r_csv.headers.get("Content-Disposition", "")
    rows = list(csv.DictReader(io.StringIO(r_csv.get_data(as_text=True))))
    assert len(rows) == 3


def test_monthly_stats_and_alias(client):
    client.post(
        "/api/predict",
        json={"jumlah_buku": 8, "rata_lama_pinjam": 17.0, "jenis_anggota": 0},
    )
    r1 = client.get("/api/stats/monthly?limit=12")
    assert r1.status_code == 200
    stats = r1.get_json()
    assert len(stats) == 1
    for field in (
        "bulan",
        "total_permintaan",
        "diprediksi_terlambat",
        "diprediksi_tepat_waktu",
        "rasio_terlambat_persen",
        "rata_probabilitas_terlambat",
    ):
        assert field in stats[0]

    assert client.get("/stats/bulanan").status_code == 200
    assert client.get("/api/stats/monthly?limit=0").status_code == 400


def test_model_info_endpoint(client):
    resp = client.get("/api/model-info")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["model_loaded"] is True
    assert data["model_version"] == "perpustakaan_v2.0"
    assert "test_metrics" in data
    assert "confusion_matrix" in data
    assert len(data["model_comparison"]) == 4


def test_optional_api_key_guard(secured_client):
    payload = {"jumlah_buku": 3, "rata_lama_pinjam": 8.0, "jenis_anggota": 0}
    assert secured_client.post("/api/predict", json=payload).status_code == 401
    assert (
        secured_client.post(
            "/api/predict", json=payload, headers={"X-API-Key": "salah"}
        ).status_code
        == 401
    )
    assert (
        secured_client.post(
            "/api/predict", json=payload, headers={"X-API-Key": "test-secret-api-key"}
        ).status_code
        == 200
    )
    assert (
        secured_client.post(
            "/api/predict", json=payload, headers={"Sec-Fetch-Site": "same-origin"}
        ).status_code
        == 200
    )


def test_model_unavailable_returns_503(down_client):
    assert down_client.get("/health").status_code == 503
    assert (
        down_client.post(
            "/api/predict",
            json={"jumlah_buku": 3, "rata_lama_pinjam": 8.0, "jenis_anggota": 0},
        ).status_code
        == 503
    )
    assert down_client.get("/api/model-info").status_code == 503


def test_global_json_error_handlers(client):
    r404 = client.get("/api/endpoint-tidak-ada")
    assert r404.status_code == 404
    assert "error" in r404.get_json()

    r405 = client.delete("/api/predict")
    assert r405.status_code == 405
    assert "error" in r405.get_json()

