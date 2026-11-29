"""Blueprint REST API untuk prediksi, batch, riwayat log, statistik bulanan, & info model."""
import csv
from functools import wraps
import hmac
import io
import re
from typing import Any

from flask import Blueprint, Response, current_app, jsonify, request

from app.ml.predictor import ModelNotReadyError
from app.ml.validator import ValidationError, validate_prediction_payload

api_bp = Blueprint("api", __name__)

BULAN_PATTERN = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
MAX_BATCH_ITEMS = 50
CSV_COLUMNS = [
    "id",
    "waktu",
    "bulan",
    "jumlah_buku",
    "rata_lama_pinjam",
    "jenis_anggota",
    "prediksi",
    "label",
    "probabilitas",
    "probabilitas_terlambat",
    "threshold_used",
    "status",
    "model_version",
]


def _get_predictor():
    return current_app.extensions["predictor"]


def _get_repository():
    return current_app.extensions["repository"]


def require_optional_api_key(func):
    """Proteksi opsional X-API-Key untuk endpoint POST /api/*.

    - Jika API_KEY pada konfigurasi (.env) kosong, endpoint terbuka (mode lokal).
    - Jika API_KEY diisi, permintaan eksternal wajib menyertakan header X-API-Key.
    - Permintaan same-origin dari Web UI browser (Sec-Fetch-Site: same-origin) tetap diizinkan.
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        expected_key = str(current_app.config.get("API_KEY", "") or "").strip()
        if not expected_key:
            return func(*args, **kwargs)

        if request.headers.get("Sec-Fetch-Site") == "same-origin":
            return func(*args, **kwargs)

        provided_key = request.headers.get("X-API-Key", "")
        if not provided_key or not hmac.compare_digest(provided_key, expected_key):
            return jsonify({"error": "Autentikasi gagal: header 'X-API-Key' tidak valid atau tidak disertakan."}), 401

        return func(*args, **kwargs)

    return wrapper


@api_bp.route("/health", methods=["GET"])
def health():
    predictor = _get_predictor()
    repository = _get_repository()

    model_loaded = predictor.is_loaded
    db_connected = repository.check_connection()
    healthy = model_loaded and db_connected

    payload: dict[str, Any] = {
        "status": "ok" if healthy else "degraded",
        "model_loaded": model_loaded,
        "db_connected": db_connected,
        "model_version": predictor.model_version,
        "threshold": round(predictor.threshold, 3),
    }
    if not model_loaded and predictor.load_error:
        payload["model_error"] = predictor.load_error

    return jsonify(payload), (200 if healthy else 503)


@api_bp.route("/api/predict", methods=["POST"])
@api_bp.route("/predict", methods=["POST"])
@require_optional_api_key
def predict():
    raw_payload = request.get_json(silent=True)
    if raw_payload is None:
        return jsonify({"error": "Body permintaan harus berupa JSON valid (Content-Type: application/json)."}), 400

    try:
        features = validate_prediction_payload(raw_payload)
    except ValidationError as exc:
        body: dict[str, Any] = {"error": exc.message}
        if exc.field:
            body["field"] = exc.field
        return jsonify(body), 400

    predictor = _get_predictor()
    repository = _get_repository()

    try:
        result = predictor.predict(**features)
    except ModelNotReadyError as exc:
        return jsonify({"error": f"Layanan model AI sedang tidak tersedia: {exc}"}), 503

    log_id = repository.insert_log(
        jumlah_buku=features["jumlah_buku"],
        rata_lama_pinjam=features["rata_lama_pinjam"],
        jenis_anggota=features["jenis_anggota"],
        prediksi=result["prediksi"],
        label=result["label"],
        probabilitas=result["probabilitas"],
        probabilitas_terlambat=result["probabilitas_terlambat"],
        threshold_used=result["threshold"],
        model_version=result["model_version"],
    )

    return jsonify({**result, "log_id": log_id}), 200


@api_bp.route("/api/predict/batch", methods=["POST"])
@require_optional_api_key
def predict_batch():
    raw_payload = request.get_json(silent=True)
    if not isinstance(raw_payload, dict) or "items" not in raw_payload:
        return jsonify({"error": "Body permintaan harus berupa JSON dengan field 'items' berupa array."}), 400

    items = raw_payload.get("items")
    if not isinstance(items, list) or len(items) == 0:
        return jsonify({"error": "Field 'items' harus berupa array tidak kosong."}), 400

    if len(items) > MAX_BATCH_ITEMS:
        return jsonify({"error": f"Maksimal {MAX_BATCH_ITEMS} item per permintaan batch."}), 400

    validated_items: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        try:
            validated_items.append(validate_prediction_payload(item))
        except ValidationError as exc:
            body: dict[str, Any] = {
                "error": f"Item indeks {idx} tidak valid: {exc.message}",
                "item_index": idx,
            }
            if exc.field:
                body["field"] = exc.field
            return jsonify(body), 400

    predictor = _get_predictor()
    repository = _get_repository()

    results: list[dict[str, Any]] = []
    db_records: list[dict[str, Any]] = []

    try:
        for features in validated_items:
            res = predictor.predict(**features)
            results.append({**res, "input": features})
            db_records.append(
                {
                    "jumlah_buku": features["jumlah_buku"],
                    "rata_lama_pinjam": features["rata_lama_pinjam"],
                    "jenis_anggota": features["jenis_anggota"],
                    "prediksi": res["prediksi"],
                    "label": res["label"],
                    "probabilitas": res["probabilitas"],
                    "probabilitas_terlambat": res["probabilitas_terlambat"],
                    "threshold_used": res["threshold"],
                    "model_version": res["model_version"],
                }
            )
    except ModelNotReadyError as exc:
        return jsonify({"error": f"Layanan model AI sedang tidak tersedia: {exc}"}), 503

    log_ids = repository.insert_logs_batch(db_records)
    for res, log_id in zip(results, log_ids):
        res["log_id"] = log_id

    total_late = sum(1 for r in results if r["prediksi"] == 1)
    total_ontime = len(results) - total_late

    return jsonify(
        {
            "total": len(results),
            "terlambat": total_late,
            "tepat_waktu": total_ontime,
            "model_version": predictor.model_version,
            "threshold": round(predictor.threshold, 3),
            "results": results,
        }
    ), 200


@api_bp.route("/api/logs", methods=["GET"])
def get_logs():
    bulan = request.args.get("bulan", "").strip() or None
    if bulan is not None and not BULAN_PATTERN.match(bulan):
        return jsonify({"error": "Parameter 'bulan' harus berformat YYYY-MM (contoh: 2026-11)."}), 400

    prediksi_raw = request.args.get("prediksi", "").strip()
    prediksi: int | None = None
    if prediksi_raw != "":
        if prediksi_raw not in ("0", "1"):
            return jsonify({"error": "Parameter 'prediksi' harus 0 atau 1."}), 400
        prediksi = int(prediksi_raw)

    anggota_raw = request.args.get("jenis_anggota", "").strip()
    jenis_anggota: int | None = None
    if anggota_raw != "":
        if anggota_raw not in ("0", "1"):
            return jsonify({"error": "Parameter 'jenis_anggota' harus 0 atau 1."}), 400
        jenis_anggota = int(anggota_raw)

    fmt = request.args.get("format", "json").strip().lower()
    if fmt not in ("json", "csv"):
        return jsonify({"error": "Parameter 'format' harus 'json' atau 'csv'."}), 400

    try:
        limit = int(request.args.get("limit", "50"))
        offset = int(request.args.get("offset", "0"))
        if not (1 <= limit <= 500) or offset < 0:
            raise ValueError
    except ValueError:
        return jsonify({"error": "Parameter 'limit' harus 1..500 dan 'offset' >= 0."}), 400

    repository = _get_repository()

    if fmt == "csv":
        data = repository.query_logs(
            bulan=bulan,
            prediksi=prediksi,
            jenis_anggota=jenis_anggota,
            paginate=False,
        )
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in data["items"]:
            writer.writerow({col: row.get(col, "") for col in CSV_COLUMNS})

        filename = f"log_prediksi_{bulan}.csv" if bulan else "log_prediksi.csv"
        return Response(
            output.getvalue(),
            mimetype="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    result = repository.query_logs(
        bulan=bulan,
        prediksi=prediksi,
        jenis_anggota=jenis_anggota,
        limit=limit,
        offset=offset,
        paginate=True,
    )
    return jsonify(result), 200


@api_bp.route("/api/stats/monthly", methods=["GET"])
@api_bp.route("/stats/bulanan", methods=["GET"])
def stats_monthly():
    limit_raw = request.args.get("limit")
    limit = None
    if limit_raw is not None and limit_raw != "":
        try:
            limit = int(limit_raw)
            if limit < 1 or limit > 120:
                raise ValueError
        except ValueError:
            return jsonify({"error": "Parameter 'limit' harus bilangan bulat antara 1 hingga 120."}), 400

    repository = _get_repository()
    stats = repository.get_monthly_stats(limit=limit)
    return jsonify(stats), 200


@api_bp.route("/api/model-info", methods=["GET"])
def model_info():
    predictor = _get_predictor()
    if not predictor.is_loaded:
        return jsonify(
            {
                "error": predictor.load_error or "Model AI belum dimuat.",
                "model_loaded": False,
            }
        ), 503

    meta = dict(predictor.metadata)
    response_body = {
        "model_loaded": True,
        "model_version": predictor.model_version,
        "threshold": round(predictor.threshold, 3),
        **meta,
    }
    return jsonify(response_body), 200
