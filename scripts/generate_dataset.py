"""Generator dataset sintetis realistis untuk Prediksi Keterlambatan Pengembalian Buku.

Menghasilkan data reproduktif (random_state=42) dengan pola domain perpustakaan:
- jumlah_buku      : 1..12 buku per transaksi
- rata_lama_pinjam : 2.0..25.0 hari (rata-rata historis peminjaman anggota)
- jenis_anggota    : 0 = Mahasiswa (~72%), 1 = Dosen/Tendik (~28%)
- terlambat        : 0 = Tepat Waktu, 1 = Terlambat (proporsi positif ~38%-43%)
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_CSV = BASE_DIR / "data" / "dataset_perpustakaan.csv"
RANDOM_STATE = 42
N_SAMPLES = 560


def generate_library_dataset(n_samples: int = N_SAMPLES, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # 0 = Mahasiswa (72%), 1 = Dosen/Tendik (28%)
    jenis_anggota = rng.choice([0, 1], size=n_samples, p=[0.72, 0.28])

    # Jumlah buku: Mahasiswa umumnya 1-8 (kadang hingga 10), Dosen 1-12
    jumlah_buku = np.where(
        jenis_anggota == 0,
        rng.integers(1, 10, size=n_samples),
        rng.integers(1, 13, size=n_samples),
    )

    # Rata-rata lama pinjam (hari): campuran pola peminjam disiplin & rawan terlambat
    base_lama = rng.normal(loc=9.5, scale=4.8, size=n_samples)
    # Sedikit korelasi realistis: meminjam lebih banyak buku cenderung sedikit lebih lama dibaca
    lama_pinjam = np.clip(base_lama + 0.35 * (jumlah_buku - 4), 2.0, 25.0)
    rata_lama_pinjam = np.round(lama_pinjam, 1)

    # Model probabilistik domain perpustakaan (log-odds) + noise terbatas
    # Faktor pendorong keterlambatan:
    # 1. rata_lama_pinjam di atas ~10 hari meningkatkan risiko kuat
    # 2. jumlah_buku banyak meningkatkan risiko
    # 3. interaksi jumlah_buku * rata_lama_pinjam (beban bacaan tinggi)
    # 4. Dosen/Tendik (jenis_anggota=1) memiliki risiko sedikit lebih rendah karena tenggat lebih longgar
    logit = (
        -5.65
        + 0.30 * rata_lama_pinjam
        + 0.28 * jumlah_buku
        + 0.015 * (jumlah_buku * rata_lama_pinjam)
        - 1.15 * jenis_anggota
        + rng.normal(0.0, 0.75, size=n_samples)
    )
    prob_terlambat = 1.0 / (1.0 + np.exp(-logit))
    terlambat = (rng.random(size=n_samples) < prob_terlambat).astype(int)

    df = pd.DataFrame(
        {
            "jumlah_buku": jumlah_buku.astype(int),
            "rata_lama_pinjam": rata_lama_pinjam.astype(float),
            "jenis_anggota": jenis_anggota.astype(int),
            "terlambat": terlambat.astype(int),
        }
    )
    return df


def main() -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = generate_library_dataset()
    df.to_csv(OUTPUT_CSV, index=False)

    counts = df["terlambat"].value_counts().sort_index().to_dict()
    pos_ratio = df["terlambat"].mean() * 100
    print(f"Dataset disimpan ke: {OUTPUT_CSV}")
    print(f"Total baris        : {len(df)}")
    print(f"Distribusi kelas   : {counts} (Positif = {pos_ratio:.2f}%)")
    print(f"Ringkasan fitur    :\n{df.describe().round(2)}")


if __name__ == "__main__":
    main()
