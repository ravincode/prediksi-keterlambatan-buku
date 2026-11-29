# Kontrak REST API — Sistem Informasi Perpustakaan AI

Dokumen ini mendefinisikan spesifikasi seluruh endpoint REST API pada proyek **Prediksi Keterlambatan Pengembalian Buku Perpustakaan**.

- **Base URL (Lokal):** `http://localhost:5000`
- **Format Pertukaran Data:** `application/json` (dan `text/csv` untuk ekspor log)
- **Autentikasi Opsional:** Jika `API_KEY` diset pada berkas `.env`, seluruh endpoint `POST /api/*` (dan `POST /predict`) mewajibkan header `X-API-Key: <API_KEY>` bagi klien eksternal. Jika `API_KEY` kosong, mode terbuka lokal aktif.

---

## Ringkasan Endpoint

| Method | Endpoint | Deskripsi |
| :--- | :--- | :--- |
| `GET` | `/health` | Status kesehatan layanan, model AI, dan koneksi SQLite |
| `POST` | `/api/predict` *(alias: `/predict`)* | Prediksi keterlambatan tunggal + simpan log ke SQLite |
| `POST` | `/api/predict/batch` | Prediksi batch (1–50 transaksi) + simpan log atomik |
| `GET` | `/api/logs` | Daftar riwayat log dengan filter, paginasi, & ekspor CSV |
| `GET` | `/api/stats/monthly` *(alias: `/stats/bulanan`)* | Agregasi statistik prediksi per bulan |
| `GET` | `/api/model-info` | Metadata model aktif, threshold, dan metrik evaluasi |

---

## 1. `GET /health`
Memeriksa kesiapan model `.joblib` dan koneksi basis data SQLite.

**Contoh cURL:**
```bash
curl -s http://localhost:5000/health
```

**Respons `200 OK`:**
```json
{
  "status": "ok",
  "model_loaded": true,
  "db_connected": true,
  "model_version": "perpustakaan_v2.0",
  "threshold": 0.4
}
```

**Respons `503 Service Unavailable`** (jika model tidak ditemukan atau DB gagal):
```json
{
  "status": "degraded",
  "model_loaded": false,
  "db_connected": true,
  "model_version": "mlp_perpustakaan_v1.0",
  "threshold": 0.5,
  "model_error": "Berkas model tidak ditemukan: ..."
}
```

---

## 2. `POST /api/predict` *(Alias: `POST /predict`)*
Memprediksi risiko keterlambatan pengembalian buku untuk satu transaksi peminjaman.

**Field Payload:**
- `jumlah_buku` *(alias: `jumlah_buku_dipinjam`)*: integer (`1`–`20`)
- `rata_lama_pinjam` *(alias: `lama_rata_peminjaman`)*: float (`0.0`–`90.0` hari)
- `jenis_anggota`: integer (`0` = Mahasiswa, `1` = Dosen/Tendik)

**Contoh cURL:**
```bash
curl -s -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: rahasia-anda" \
  -d '{"jumlah_buku": 7, "rata_lama_pinjam": 16.0, "jenis_anggota": 0}'
```

**Respons `200 OK`:**
```json
{
  "prediksi": 1,
  "label": "Terlambat",
  "probabilitas": 0.894,
  "probabilitas_terlambat": 0.894,
  "threshold": 0.4,
  "rekomendasi": "Kirim pengingat dini pengembalian buku (H-2 sebelum jatuh tempo).",
  "model_version": "perpustakaan_v2.0",
  "log_id": 1
}
```

**Respons `400 Bad Request`:**
```json
{
  "error": "Nilai 'jumlah_buku' di luar rentang valid (1..20).",
  "field": "jumlah_buku"
}
```

---

## 3. `POST /api/predict/batch`
Memprediksi 1 hingga 50 transaksi sekaligus dan menyimpannya ke SQLite dalam satu transaksi.

**Contoh cURL:**
```bash
curl -s -X POST http://localhost:5000/api/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "items": [
      {"jumlah_buku": 2, "rata_lama_pinjam": 4.5, "jenis_anggota": 1},
      {"jumlah_buku": 7, "rata_lama_pinjam": 16.0, "jenis_anggota": 0}
    ]
  }'
```

**Respons `200 OK`:**
```json
{
  "total": 2,
  "terlambat": 1,
  "tepat_waktu": 1,
  "model_version": "perpustakaan_v2.0",
  "threshold": 0.4,
  "results": [
    {
      "prediksi": 0,
      "label": "Tepat Waktu",
      "probabilitas": 0.99,
      "probabilitas_terlambat": 0.01,
      "threshold": 0.4,
      "rekomendasi": "Pemantauan standar; risiko keterlambatan tergolong rendah.",
      "model_version": "perpustakaan_v2.0",
      "input": {"jumlah_buku": 2, "rata_lama_pinjam": 4.5, "jenis_anggota": 1},
      "log_id": 2
    },
    {
      "prediksi": 1,
      "label": "Terlambat",
      "probabilitas": 0.894,
      "probabilitas_terlambat": 0.894,
      "threshold": 0.4,
      "rekomendasi": "Kirim pengingat dini pengembalian buku (H-2 sebelum jatuh tempo).",
      "model_version": "perpustakaan_v2.0",
      "input": {"jumlah_buku": 7, "rata_lama_pinjam": 16.0, "jenis_anggota": 0},
      "log_id": 3
    }
  ]
}
```

**Respons `400 Bad Request` (lebih dari 50 item atau item tidak valid):**
```json
{
  "error": "Maksimal 50 item per permintaan batch."
}
```

---

## 4. `GET /api/logs`
Mengambil riwayat log prediksi dengan dukungan filter, paginasi, dan ekspor CSV.

**Query Parameters (semua opsional):**
- `bulan`: format `YYYY-MM` (mis. `2026-11`)
- `prediksi`: `0` (Tepat Waktu) atau `1` (Terlambat)
- `jenis_anggota`: `0` (Mahasiswa) atau `1` (Dosen/Tendik)
- `limit`: `1`–`500` (default `50`)
- `offset`: `>= 0` (default `0`)
- `format`: `json` (default) atau `csv`

**Contoh cURL (JSON):**
```bash
curl -s "http://localhost:5000/api/logs?bulan=2026-11&prediksi=1&limit=10&offset=0"
```

**Respons `200 OK` (JSON):**
```json
{
  "items": [
    {
      "id": 3,
      "waktu": "2026-11-29T07:25:00",
      "bulan": "2026-11",
      "jumlah_buku": 7,
      "rata_lama_pinjam": 16.0,
      "jenis_anggota": 0,
      "prediksi": 1,
      "label": "Terlambat",
      "probabilitas": 0.894,
      "probabilitas_terlambat": 0.894,
      "threshold_used": 0.4,
      "status": "recorded",
      "model_version": "perpustakaan_v2.0"
    }
  ],
  "total": 1,
  "limit": 10,
  "offset": 0
}
```

**Contoh cURL (Unduh CSV):**
```bash
curl -s -o log_prediksi.csv "http://localhost:5000/api/logs?format=csv"
```
Header respons: `Content-Type: text/csv; charset=utf-8` dan `Content-Disposition: attachment; filename="log_prediksi.csv"`.

---

## 5. `GET /api/stats/monthly` *(Alias: `GET /stats/bulanan`)*
Mengembalikan agregasi statistik prediksi per bulan (diurutkan dari bulan terbaru).

**Query Parameters:**
- `limit` *(opsional)*: `1`–`120` (mis. `?limit=12`)

**Contoh cURL:**
```bash
curl -s "http://localhost:5000/api/stats/monthly?limit=12"
```

**Respons `200 OK`:**
```json
[
  {
    "bulan": "2026-11",
    "total_permintaan": 3,
    "diprediksi_terlambat": 2,
    "diprediksi_tepat_waktu": 1,
    "rasio_terlambat_persen": 66.67,
    "rata_probabilitas": 0.926,
    "rata_probabilitas_terlambat": 0.600
  }
]
```

---

## 6. `GET /api/model-info`
Mengembalikan metadata model aktif, parameter terbaik, *threshold*, ringkasan 5-Fold CV, metrik test set, confusion matrix, dan tabel perbandingan model.

**Contoh cURL:**
```bash
curl -s http://localhost:5000/api/model-info
```

**Respons `200 OK` (ringkasan):**
```json
{
  "model_loaded": true,
  "model_version": "perpustakaan_v2.0",
  "selected_model": "MLPClassifier (Tuned)",
  "threshold": 0.4,
  "cv_folds": 5,
  "test_metrics": {
    "accuracy": 0.7857,
    "precision": 0.7273,
    "recall": 0.7273,
    "f1": 0.7273,
    "roc_auc": 0.8412
  },
  "confusion_matrix": {"tn": 56, "fp": 12, "fn": 12, "tp": 32}
}
```

---

## Kode Status HTTP Standar
| Kode | Makna |
| :---: | :--- |
| `200` | Permintaan berhasil diproses |
| `400` | Payload JSON atau parameter query tidak valid |
| `401` | Header `X-API-Key` tidak valid/hilang (saat `API_KEY` aktif) |
| `404` | Endpoint tidak ditemukan |
| `405` | Metode HTTP tidak diizinkan |
| `500` | Kesalahan internal server |
| `503` | Layanan model AI tidak tersedia / belum dimuat |
