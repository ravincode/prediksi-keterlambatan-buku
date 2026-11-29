# Sistem Informasi Perpustakaan — Prediksi Keterlambatan Pengembalian Buku

![Python](https://img.shields.io/badge/Python-3.11%2B-2A694B?style=flat-square)
![Flask](https://img.shields.io/badge/Flask-REST%20API-2A694B?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-MLP%20Pipeline-2A694B?style=flat-square)
![SQLite](https://img.shields.io/badge/SQLite-Logging%20%26%20Analytics-2A694B?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-pytest-2A694B?style=flat-square)

Layanan *Machine Learning* terpisah (*Model as a Service*) untuk memprediksi potensi keterlambatan pengembalian buku pada Sistem Informasi Perpustakaan kampus. Dibangun dengan arsitektur modular 4 lapis berbasis **Flask Application Factory**, **Pipeline `StandardScaler` + `MLPClassifier`**, basis data **SQLite** untuk *logging* & agregasi bulanan, serta antarmuka web 3 tab bertema **Google Pixel OS (Material You — Pixel Sage Green)**.

> **Batasan Etis & Operasional:** Dataset pada proyek ini bersifat sintetis untuk keperluan demonstrasi akademik. Hasil prediksi berperan sebagai **sistem pendukung keputusan pengingat dini** bagi pustakawan, bukan dasar penjatuhan sanksi atau penolakan peminjaman secara otomatis.

---

## 1. Fitur Utama
- **Prediksi Tunggal & Batch:** Endpoint `POST /api/predict` (dengan alias kompatibilitas `POST /predict`) dan `POST /api/predict/batch` (maks. 50 transaksi atomik).
- **Validasi Input Ketat:** Mendukung field standar (`jumlah_buku`, `rata_lama_pinjam`, `jenis_anggota`) sekaligus alias Modul 6 (`jumlah_buku_dipinjam`, `lama_rata_peminjaman`), menolak `bool`/`NaN`/`Infinity`, serta memvalidasi rentang nilai (`1..20`, `0.0..90.0`, `0|1`).
- **Riwayat Log, Statistik Bulanan, & Ekspor CSV:** Pencatatan otomatis ke SQLite (`instance/log_prediksi.db`) dengan filter `bulan`, `prediksi`, `jenis_anggota`, paginasi, agregasi bulanan (`GET /api/stats/monthly`), dan unduhan CSV (`GET /api/logs?format=csv`).
- **Transparansi Model AI & Health Check:** Endpoint `GET /api/model-info` (menyajikan metadata, *threshold* aktif, CV, & perbandingan model) dan `GET /health` untuk pemantauan status layanan.
- **Proteksi Opsional `X-API-Key`:** Dapat diaktifkan melalui variabel `API_KEY` pada `.env` untuk klien eksternal sambil tetap mengizinkan akses Web UI *same-origin*.
- **Antarmuka Web 3 Tab (Google Pixel OS — Pixel Sage Green):** Tab **Prediksi**, **Dashboard & Riwayat**, dan **Info Model AI** yang responsif.

---

## 2. Arsitektur Sistem (4 Lapisan)
Sistem memisahkan fase *training* (offline) dari fase *serving* (online) sesuai prinsip *decoupling* pada Modul 6:
1. **Application Layer:** Web UI 3 tab (`app/templates/index.html`, `app/static/css/style.css`, `app/static/js/main.js`) dan klien eksternal SIM Perpustakaan.
2. **API & Service Layer:** Flask App Factory (`app/__init__.py`), Blueprint REST API (`app/routes/api.py`), validasi input (`app/ml/validator.py`), dan *optional API Key guard*.
3. **ML Pipeline Layer:** Skrip eksperimen offline (`scripts/train_and_evaluate.py`) yang menserialisasi *pipeline* terbaik ke `models/model_perpustakaan.joblib` beserta `models/model_metadata.json`, lalu dimuat sekali saat *startup* oleh `app/ml/predictor.py`.
4. **Data Layer:** SQLite runtime (`instance/log_prediksi.db`) melalui `app/db/repository.py` serta dataset sintetis (`data/dataset_perpustakaan.csv`).

![Arsitektur 4 Lapisan Perpustakaan](outputs/arsitektur_perpustakaan.png)

---

## 3. Dataset, Fitur Input, & Hasil Evaluasi Model

### 3.1 Dataset & Fitur
Dataset sintetis `data/dataset_perpustakaan.csv` dibangkitkan secara reproduktif (`random_state=42`) sebanyak **560 baris** (`0: Tepat Waktu = 340` / `60,71%`, `1: Terlambat = 220` / `39,29%`), dibagi secara terstratifikasi sebelum prapemrosesan: **448 data latih (80%)** dan **112 data uji (20%)**.

| Fitur | Alias Modul 6 | Tipe & Rentang | Deskripsi |
| :--- | :--- | :---: | :--- |
| `jumlah_buku` | `jumlah_buku_dipinjam` | `int` (`1`–`20`) | Jumlah buku yang dipinjam dalam satu transaksi |
| `rata_lama_pinjam` | `lama_rata_peminjaman` | `float` (`0.0`–`90.0`) | Rata-rata durasi peminjaman historis anggota (hari) |
| `jenis_anggota` | `jenis_anggota` | `int` (`0` / `1`) | `0` = Mahasiswa, `1` = Dosen / Tendik |
| **Target (`terlambat`)** | — | Biner | **Kelas Positif (`1`) = Terlambat**, `0` = Tepat Waktu |

### 3.2 Perbandingan 4 Model (Stratified 5-Fold CV pada Data Latih)
| Model | Accuracy (CV) | Precision (CV) | Recall (CV) | F1-score (CV) | ROC-AUC (CV) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (`Dummy most_frequent`) | 60,71% (±0,41%) | 0,00% | 0,00% | 0,00% | 0,5000 |
| **Logistic Regression** | 80,56% (±4,47%) | 76,79% | 72,71% | 74,63% | 0,8726 |
| **MLPClassifier (Tuned)** *(Terpilih)* | **80,12% (±4,80%)** | **74,88%** | **74,46%** | **74,61%** | **0,8661** |
| **Random Forest (Tuned)** | 79,45% (±4,07%) | 76,49% | 69,89% | 72,71% | 0,8550 |

### 3.3 Evaluasi Hold-out Test Set (112 Baris) & Decision Threshold
Ambang keputusan optimal **`threshold = 0.40`** dipilih murni dari probabilitas *out-of-fold* (OOF) data latih (*zero data leakage*) untuk menekan *False Negative* (FN) tanpa mengorbankan *Precision*:

| Konfigurasi `MLPClassifier (Tuned)` | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Default Threshold (`0.50`) | 74,11% | 74,19% | 52,27% | 61,33% | 0,8412 |
| **Optimal Threshold (`0.40`)** | **78,57%** | **72,73%** | **72,73%** | **72,73%** | **0,8412** |

- **Confusion Matrix (Test Set = 112):** `TN = 56`, `FP = 12`, `FN = 12`, `TP = 32`.
- **Interpretasi Risiko FP vs FN:** *False Negative* (`FN = 12`) berarti peminjam yang berisiko terlambat luput dari pengingat dini sehingga mengganggu sirkulasi koleksi, sedangkan *False Positive* (`FP = 12`) hanya memicu notifikasi pengingat tambahan berbiaya rendah. Karena itu, optimalisasi *threshold* ke `0.40` berhasil meningkatkan **Recall (+20,46 poin)** dan **F1-score (+11,40 poin)** dibanding ambang default `0.50`.

![Confusion Matrix Perpustakaan](outputs/cm_perpustakaan.png)

![Perbandingan 4 Model Stratified 5-Fold CV](outputs/cmp_perpustakaan.png)

![Kurva Analisis Decision Threshold](outputs/threshold_curve.png)

---

## 4. Struktur Direktori

```text
a_prediksi_keterlambatan_buku/
├── app/
│   ├── __init__.py                 # Flask Application Factory (create_app)
│   ├── config.py                   # Konfigurasi berbasis .env
│   ├── db/repository.py            # Repository SQLite (log, filter, agregasi bulanan)
│   ├── ml/
│   │   ├── predictor.py            # Loader .joblib + model_metadata.json & inferensi
│   │   └── validator.py            # Validasi ketat fitur & alias Modul 6
│   ├── routes/
│   │   ├── web.py                  # Route UI utama (/)
│   │   └── api.py                  # Blueprint REST API (/api/* & /health)
│   ├── static/
│   │   ├── css/style.css           # Tema Google Pixel OS (Pixel Sage Green)
│   │   └── js/main.js              # Logika 3 tab UI, fetch API, filter, & CSV
│   └── templates/index.html        # Template HTML 3 tab
├── data/dataset_perpustakaan.csv   # Dataset sintetis 560 baris
├── models/
│   ├── model_perpustakaan.joblib   # Pipeline model terbaik terserialisasi
│   └── model_metadata.json         # Metadata versi, threshold, & metrik evaluasi
├── outputs/                        # Plot evaluasi & hasil_evaluasi.txt
├── scripts/
│   ├── generate_dataset.py         # Generator dataset reproduktif
│   └── train_and_evaluate.py       # 5-Fold CV, GridSearchCV, threshold, & plot
├── tests/                          # Pengujian otomatis pytest (conftest, validator, model, api)
├── docs/api_contract.md            # Dokumentasi lengkap kontrak REST API
├── .env.example                    # Template variabel lingkungan
├── .gitignore                      # Pengecualian .env, instance/, *.db, __pycache__/
├── Dockerfile                      # Container deployment (python:3.11-slim + gunicorn)
├── Procfile                        # Entrypoint deployment PaaS (gunicorn)
├── requirements.txt                # Dependensi terkontrol
├── run.py                          # Entrypoint server lokal
└── plan.md                         # Dokumen perencanaan & roadmap proyek
```

---

## 5. Instalasi & Cara Menjalankan

```bash
# 1. Instal dependensi
pip install -r requirements.txt

# 2. (Opsional) Salin konfigurasi lingkungan
cp .env.example .env

# 3. (Opsional) Bangkitkan ulang dataset & latih/evaluasi ulang model secara reproduktif
python scripts/generate_dataset.py
python scripts/train_and_evaluate.py

# 4. Jalankan server lokal (default: http://localhost:5000)
python run.py

# 5. Jalankan server produksi dengan Gunicorn (Linux/macOS/Docker)
gunicorn --bind 0.0.0.0:5000 "app:create_app()"

# 6. Jalankan seluruh pengujian otomatis
python -m pytest -v
```

---

## 6. Contoh Singkat Penggunaan REST API

Dokumentasi lengkap semua endpoint, parameter query, autentikasi opsional `X-API-Key`, dan kode status HTTP tersedia di [docs/api_contract.md](docs/api_contract.md).

```bash
# Cek kesehatan layanan
curl -s http://localhost:5000/health

# Prediksi tunggal
curl -s -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"jumlah_buku": 7, "rata_lama_pinjam": 16.0, "jenis_anggota": 0}'

# Statistik bulanan & unduh riwayat CSV
curl -s "http://localhost:5000/api/stats/monthly?limit=12"
curl -s -o log_prediksi.csv "http://localhost:5000/api/logs?format=csv"

```

---

## 7. Gambaran Ouput Website

<img width="1055" height="906" alt="Screenshot 2026-11-29 202015" src="https://github.com/user-attachments/assets/0c6868f9-f1c3-4fbc-922f-569365cf9ba4" />
<img width="997" height="592" alt="Screenshot 2026-11-29 202046" src="https://github.com/user-attachments/assets/d14ada0e-9f3b-4d3e-bb93-8f597be5a30c" />
<img width="995" height="427" alt="Screenshot 2026-11-29 202059" src="https://github.com/user-attachments/assets/a99f5adb-2996-4507-8dc5-db41f616dc20" />
<img width="990" height="733" alt="Screenshot 2026-11-29 202118" src="https://github.com/user-attachments/assets/b1e6a9e2-69b1-4380-a1fc-bca9d1143686" />
<img width="1017" height="923" alt="Screenshot 2026-11-29 202131" src="https://github.com/user-attachments/assets/103fa99b-b95f-407d-89ec-a1e00f7b9469" />
<img width="1036" height="712" alt="Screenshot 2026-11-29 202142" src="https://github.com/user-attachments/assets/dfa9324e-f995-4d02-9b69-cba65e1de78d" />
<img width="1022" height="481" alt="Screenshot 2026-11-29 202220" src="https://github.com/user-attachments/assets/13db1af3-642c-493e-a282-9e2d2a4d75c2" />
<img width="990" height="437" alt="Screenshot 2026-11-29 202229" src="https://github.com/user-attachments/assets/a1a4440a-2c20-48fc-8630-2f66b4f63d5e" />






