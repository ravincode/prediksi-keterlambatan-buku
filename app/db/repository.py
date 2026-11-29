"""Repository SQLite untuk pencatatan riwayat prediksi dan statistik bulanan."""
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import sqlite3
from typing import Any, Generator


class LogRepository:
    """Mengelola koneksi dan operasi CRUD/agregasi tabel log_prediksi."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)

    @contextmanager
    def get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        with self.get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS log_prediksi (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    waktu TEXT NOT NULL,
                    bulan TEXT NOT NULL,
                    jumlah_buku INTEGER NOT NULL,
                    rata_lama_pinjam REAL NOT NULL,
                    jenis_anggota INTEGER NOT NULL,
                    prediksi INTEGER NOT NULL,
                    label TEXT NOT NULL,
                    probabilitas REAL NOT NULL,
                    probabilitas_terlambat REAL NOT NULL DEFAULT 0.0,
                    threshold_used REAL NOT NULL DEFAULT 0.5,
                    status TEXT NOT NULL DEFAULT 'recorded',
                    model_version TEXT NOT NULL
                )
                """
            )
            self._migrate_columns_if_needed(conn)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_log_bulan ON log_prediksi (bulan)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_log_prediksi ON log_prediksi (prediksi)"
            )

    @staticmethod
    def _migrate_columns_if_needed(conn: sqlite3.Connection) -> None:
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(log_prediksi)").fetchall()
        }
        migrations = {
            "probabilitas_terlambat": "ALTER TABLE log_prediksi ADD COLUMN probabilitas_terlambat REAL NOT NULL DEFAULT 0.0",
            "threshold_used": "ALTER TABLE log_prediksi ADD COLUMN threshold_used REAL NOT NULL DEFAULT 0.5",
            "status": "ALTER TABLE log_prediksi ADD COLUMN status TEXT NOT NULL DEFAULT 'recorded'",
        }
        for col, ddl in migrations.items():
            if col not in existing_cols:
                conn.execute(ddl)

    def check_connection(self) -> bool:
        try:
            with self.get_connection() as conn:
                conn.execute("SELECT 1").fetchone()
            return True
        except sqlite3.Error:
            return False

    def insert_log(
        self,
        *,
        jumlah_buku: int,
        rata_lama_pinjam: float,
        jenis_anggota: int,
        prediksi: int,
        label: str,
        probabilitas: float,
        probabilitas_terlambat: float,
        threshold_used: float,
        model_version: str,
        status: str = "recorded",
    ) -> int:
        now = datetime.now()
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO log_prediksi (
                    waktu, bulan, jumlah_buku, rata_lama_pinjam, jenis_anggota,
                    prediksi, label, probabilitas, probabilitas_terlambat,
                    threshold_used, status, model_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now.isoformat(timespec="seconds"),
                    now.strftime("%Y-%m"),
                    jumlah_buku,
                    rata_lama_pinjam,
                    jenis_anggota,
                    prediksi,
                    label,
                    probabilitas,
                    probabilitas_terlambat,
                    threshold_used,
                    status,
                    model_version,
                ),
            )
            return int(cursor.lastrowid)

    def insert_logs_batch(self, records: list[dict[str, Any]]) -> list[int]:
        """Menyimpan banyak log prediksi dalam satu transaksi SQLite."""
        now = datetime.now()
        waktu = now.isoformat(timespec="seconds")
        bulan = now.strftime("%Y-%m")
        log_ids: list[int] = []

        with self.get_connection() as conn:
            for rec in records:
                cursor = conn.execute(
                    """
                    INSERT INTO log_prediksi (
                        waktu, bulan, jumlah_buku, rata_lama_pinjam, jenis_anggota,
                        prediksi, label, probabilitas, probabilitas_terlambat,
                        threshold_used, status, model_version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        waktu,
                        bulan,
                        rec["jumlah_buku"],
                        rec["rata_lama_pinjam"],
                        rec["jenis_anggota"],
                        rec["prediksi"],
                        rec["label"],
                        rec["probabilitas"],
                        rec["probabilitas_terlambat"],
                        rec["threshold_used"],
                        rec.get("status", "recorded"),
                        rec["model_version"],
                    ),
                )
                log_ids.append(int(cursor.lastrowid))
        return log_ids

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "waktu": row["waktu"],
            "bulan": row["bulan"],
            "jumlah_buku": int(row["jumlah_buku"]),
            "rata_lama_pinjam": float(row["rata_lama_pinjam"]),
            "jenis_anggota": int(row["jenis_anggota"]),
            "prediksi": int(row["prediksi"]),
            "label": row["label"],
            "probabilitas": float(row["probabilitas"]),
            "probabilitas_terlambat": float(row["probabilitas_terlambat"]),
            "threshold_used": float(row["threshold_used"]),
            "status": row["status"],
            "model_version": row["model_version"],
        }

    def query_logs(
        self,
        *,
        bulan: str | None = None,
        prediksi: int | None = None,
        jenis_anggota: int | None = None,
        limit: int = 50,
        offset: int = 0,
        paginate: bool = True,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []

        if bulan is not None:
            clauses.append("bulan = ?")
            params.append(bulan)
        if prediksi is not None:
            clauses.append("prediksi = ?")
            params.append(prediksi)
        if jenis_anggota is not None:
            clauses.append("jenis_anggota = ?")
            params.append(jenis_anggota)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self.get_connection() as conn:
            total = int(
                conn.execute(
                    f"SELECT COUNT(*) AS cnt FROM log_prediksi {where_sql}",
                    tuple(params),
                ).fetchone()["cnt"]
            )

            data_sql = f"SELECT * FROM log_prediksi {where_sql} ORDER BY id DESC"
            data_params = list(params)
            if paginate:
                data_sql += " LIMIT ? OFFSET ?"
                data_params.extend([limit, offset])

            rows = conn.execute(data_sql, tuple(data_params)).fetchall()

        return {
            "items": [self._row_to_dict(r) for r in rows],
            "total": total,
            "limit": limit if paginate else total,
            "offset": offset if paginate else 0,
        }

    def get_monthly_stats(self, limit: int | None = None) -> list[dict[str, Any]]:
        query = """
            SELECT
                bulan,
                COUNT(*) AS total_permintaan,
                SUM(CASE WHEN prediksi = 1 THEN 1 ELSE 0 END) AS diprediksi_terlambat,
                SUM(CASE WHEN prediksi = 0 THEN 1 ELSE 0 END) AS diprediksi_tepat_waktu,
                ROUND(100.0 * SUM(prediksi) / COUNT(*), 2) AS rasio_terlambat_persen,
                ROUND(AVG(probabilitas), 3) AS rata_probabilitas,
                ROUND(AVG(probabilitas_terlambat), 3) AS rata_probabilitas_terlambat
            FROM log_prediksi
            GROUP BY bulan
            ORDER BY bulan DESC
        """
        params: tuple[Any, ...] = ()
        if limit is not None:
            query += " LIMIT ?"
            params = (limit,)

        with self.get_connection() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            {
                "bulan": row["bulan"],
                "total_permintaan": int(row["total_permintaan"]),
                "diprediksi_terlambat": int(row["diprediksi_terlambat"]),
                "diprediksi_tepat_waktu": int(row["diprediksi_tepat_waktu"]),
                "rasio_terlambat_persen": float(row["rasio_terlambat_persen"]),
                "rata_probabilitas": float(row["rata_probabilitas"]),
                "rata_probabilitas_terlambat": float(row["rata_probabilitas_terlambat"]),
            }
            for row in rows
        ]
