"""Eksperimen pelatihan, Stratified 5-Fold CV, tuning, analisis threshold, & evaluasi model.

Pencegahan Data Leakage:
1. Pembagian train/test (80%/20%, stratified, random_state=42) dilakukan sebelum preprocessing.
2. StandardScaler dibungkus di dalam Pipeline sehingga mean/std hanya dipelajari dari data latih.
3. Hyperparameter tuning dan pemilihan decision threshold dilakukan hanya pada data latih (CV/OOF),
   kemudian dievaluasi sekali pada hold-out test set.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "data" / "dataset_perpustakaan.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = MODEL_DIR / "model_perpustakaan.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

FEATURE_COLS = ["jumlah_buku", "rata_lama_pinjam", "jenis_anggota"]
TARGET_COL = "terlambat"
RANDOM_STATE = 42
TEST_SIZE = 0.20
MODEL_VERSION = "perpustakaan_v2.0"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict[str, float]:
    res = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }
    if y_prob is not None:
        res["roc_auc"] = round(float(roc_auc_score(y_true, y_prob)), 4)
    return res


def evaluate_cv(estimator: Any, X_train: np.ndarray, y_train: np.ndarray, cv: StratifiedKFold) -> dict[str, dict[str, float]]:
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
    }
    scores = cross_validate(estimator, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    summary: dict[str, dict[str, float]] = {}
    for metric in scoring:
        vals = scores[f"test_{metric}"]
        summary[metric] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
        }
    return summary


def analyze_thresholds(y_true: np.ndarray, oof_probs: np.ndarray) -> tuple[float, list[dict[str, float]]]:
    thresholds = np.round(np.arange(0.30, 0.701, 0.02), 2)
    records: list[dict[str, float]] = []

    for thr in thresholds:
        preds = (oof_probs >= thr).astype(int)
        prec = float(precision_score(y_true, preds, zero_division=0))
        rec = float(recall_score(y_true, preds, zero_division=0))
        f1 = float(f1_score(y_true, preds, zero_division=0))
        acc = float(accuracy_score(y_true, preds))
        # Skor komposit menekankan F1 seimbang sekaligus prioritas Recall tinggi (menekan FN)
        balanced_score = 0.70 * f1 + 0.30 * rec
        records.append(
            {
                "threshold": float(thr),
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "balanced_score": round(balanced_score, 4),
            }
        )

    # Prioritaskan threshold dengan Precision sehat (>= 0.68) dan Recall tinggi (>= 0.75)
    eligible = [r for r in records if r["precision"] >= 0.68 and r["recall"] >= 0.75]
    pool = eligible if eligible else records
    best_record = max(pool, key=lambda r: (r["balanced_score"], r["f1"], -abs(r["threshold"] - 0.5)))
    return float(best_record["threshold"]), records


def plot_confusion_matrix(y_test: np.ndarray, y_pred: np.ndarray, model_label: str, threshold: float, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 4.9), dpi=200)
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        labels=[0, 1],
        display_labels=["Tepat Waktu (0)", "Terlambat (1)"],
        cmap="Greens",
        values_format="d",
        ax=ax,
    )
    ax.set_title(
        f"Confusion Matrix — {model_label}\n(Data Uji = {len(y_test)}, Threshold = {threshold:.2f})",
        fontweight="bold",
        fontsize=10.5,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()


def plot_model_comparison(comparison: list[dict[str, Any]], out_path: Path) -> None:
    metrics = ["accuracy", "precision", "recall", "f1"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-score"]
    colors = ["#94A3B8", "#0284C7", "#2A694B", "#D97706"]

    x = np.arange(len(metrics))
    n_models = len(comparison)
    width = 0.19

    fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=200)
    for i, item in enumerate(comparison):
        vals = [item["cv_mean"][m] * 100 for m in metrics]
        offset = (i - (n_models - 1) / 2) * width
        bars = ax.bar(offset + x, vals, width, label=item["name"], color=colors[i % len(colors)])
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

    ax.set_ylabel("Skor Rata-rata 5-Fold CV (%)", fontweight="bold")
    ax.set_title("Perbandingan 4 Model (Stratified 5-Fold CV) — Perpustakaan", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()


def plot_threshold_curve(records: list[dict[str, float]], best_threshold: float, model_label: str, out_path: Path) -> None:
    thrs = [r["threshold"] for r in records]
    precs = [r["precision"] * 100 for r in records]
    recs = [r["recall"] * 100 for r in records]
    f1s = [r["f1"] * 100 for r in records]

    fig, ax = plt.subplots(figsize=(7.8, 4.8), dpi=200)
    ax.plot(thrs, precs, marker="o", markersize=4, linewidth=2, color="#0284C7", label="Precision (%)")
    ax.plot(thrs, recs, marker="s", markersize=4, linewidth=2, color="#DC2626", label="Recall (%) — Prioritas FN")
    ax.plot(thrs, f1s, marker="^", markersize=4, linewidth=2.2, color="#2A694B", label="F1-score (%)")
    ax.axvline(
        best_threshold,
        color="#181D1A",
        linestyle="--",
        linewidth=1.5,
        label=f"Threshold Optimal = {best_threshold:.2f}",
    )

    ax.set_title(f"Analisis Decision Threshold (OOF Latih) — {model_label}", fontweight="bold")
    ax.set_xlabel("Decision Threshold P(Terlambat = 1)", fontweight="bold")
    ax.set_ylabel("Skor (%)", fontweight="bold")
    ax.set_xlim(0.29, 0.71)
    ax.set_ylim(50, 103)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="lower left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV_PATH)
    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values

    # 1. Split train/test sebelum seluruh preprocessing & tuning
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 2. Definisikan kandidat & tuning untuk MLP serta Random Forest
    dummy_clf = DummyClassifier(strategy="most_frequent")
    lr_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
        ]
    )

    mlp_grid = GridSearchCV(
        estimator=Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", MLPClassifier(activation="relu", max_iter=2000, random_state=RANDOM_STATE)),
            ]
        ),
        param_grid={
            "clf__hidden_layer_sizes": [(8,), (16,), (16, 8)],
            "clf__alpha": [0.0001, 0.001, 0.01],
            "clf__learning_rate_init": [0.001, 0.01],
        },
        scoring="f1",
        cv=cv,
        n_jobs=1,
    )
    mlp_grid.fit(X_train, y_train)
    best_mlp = mlp_grid.best_estimator_

    rf_grid = GridSearchCV(
        estimator=RandomForestClassifier(random_state=RANDOM_STATE),
        param_grid={
            "n_estimators": [100, 200],
            "max_depth": [4, 6, 8, None],
            "min_samples_leaf": [1, 2, 4],
        },
        scoring="f1",
        cv=cv,
        n_jobs=1,
    )
    rf_grid.fit(X_train, y_train)
    best_rf = rf_grid.best_estimator_

    candidates = [
        ("Baseline (Dummy most_frequent)", dummy_clf, {}),
        ("Logistic Regression", lr_pipe, {"C": 1.0, "max_iter": 1000}),
        ("MLPClassifier (Tuned)", best_mlp, mlp_grid.best_params_),
        ("Random Forest (Tuned)", best_rf, rf_grid.best_params_),
    ]

    comparison_records: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}

    for name, est, params in candidates:
        cv_summary = evaluate_cv(est, X_train, y_train, cv)
        est.fit(X_train, y_train)
        fitted_models[name] = est

        y_test_pred = est.predict(X_test)
        y_test_prob = est.predict_proba(X_test)[:, 1]
        test_m = compute_metrics(y_test, y_test_pred, y_test_prob)

        selection_score = round(0.55 * cv_summary["f1"]["mean"] + 0.45 * cv_summary["recall"]["mean"], 4)
        comparison_records.append(
            {
                "name": name,
                "best_params": params,
                "cv_mean": {k: v["mean"] for k, v in cv_summary.items()},
                "cv_std": {k: v["std"] for k, v in cv_summary.items()},
                "test_default_threshold": test_m,
                "selection_score": selection_score,
            }
        )

    # 3. Pilih model terbaik (non-baseline) berdasarkan keseimbangan F1 & Recall CV
    non_baseline = [c for c in comparison_records if not c["name"].startswith("Baseline")]
    best_entry = max(non_baseline, key=lambda c: (c["selection_score"], c["cv_mean"]["f1"], c["cv_mean"]["recall"]))
    best_name = best_entry["name"]
    best_model = fitted_models[best_name]

    # 4. Analisis decision threshold pada OOF data latih (mencegah leakage ke test set)
    oof_probs = cross_val_predict(best_model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    best_threshold, threshold_records = analyze_thresholds(y_train, oof_probs)

    # 5. Evaluasi final model terbaik pada hold-out test set dengan threshold optimal
    y_test_prob_best = best_model.predict_proba(X_test)[:, 1]
    y_test_pred_opt = (y_test_prob_best >= best_threshold).astype(int)
    test_metrics_opt = compute_metrics(y_test, y_test_pred_opt, y_test_prob_best)

    cm = confusion_matrix(y_test, y_test_pred_opt, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    cls_rep = classification_report(
        y_test,
        y_test_pred_opt,
        labels=[0, 1],
        target_names=["Tepat Waktu (0)", "Terlambat (1)"],
        zero_division=0,
    )

    # 6. Simpan artefak model & metadata JSON
    joblib.dump(best_model, MODEL_PATH)

    class_dist = {str(k): int(v) for k, v in df[TARGET_COL].value_counts().sort_index().items()}
    metadata = {
        "model_version": MODEL_VERSION,
        "selected_model": best_name,
        "best_params": best_entry["best_params"],
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "random_state": RANDOM_STATE,
        "features": FEATURE_COLS,
        "target": TARGET_COL,
        "positive_class": {"value": 1, "label": "Terlambat"},
        "dataset": {
            "source": "data/dataset_perpustakaan.csv",
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size": TEST_SIZE,
            "class_distribution": class_dist,
            "positive_ratio_percent": round(float(df[TARGET_COL].mean() * 100), 2),
        },
        "threshold": best_threshold,
        "cv_folds": 5,
        "cv_summary": {
            m: {"mean": best_entry["cv_mean"][m], "std": best_entry["cv_std"][m]}
            for m in ("accuracy", "precision", "recall", "f1", "roc_auc")
        },
        "test_metrics": test_metrics_opt,
        "test_metrics_default_threshold": best_entry["test_default_threshold"],
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "model_comparison": comparison_records,
        "threshold_analysis": threshold_records,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 7. Bangkitkan grafik ke outputs/
    cm_path = OUTPUT_DIR / "cm_perpustakaan.png"
    cmp_path = OUTPUT_DIR / "cmp_perpustakaan.png"
    thr_path = OUTPUT_DIR / "threshold_curve.png"
    plot_confusion_matrix(y_test, y_test_pred_opt, best_name, best_threshold, cm_path)
    plot_model_comparison(comparison_records, cmp_path)
    plot_threshold_curve(threshold_records, best_threshold, best_name, thr_path)

    # 8. Tulis laporan evaluasi lengkap + perhitungan manual ke outputs/hasil_evaluasi.txt
    total = tp + tn + fp + fn
    acc_man = (tp + tn) / total
    prec_man = tp / (tp + fp) if (tp + fp) else 0.0
    rec_man = tp / (tp + fn) if (tp + fn) else 0.0
    f1_man = 2 * prec_man * rec_man / (prec_man + rec_man) if (prec_man + rec_man) else 0.0

    lines = [
        "==============================================================================",
        "EVALUASI & PERBANDINGAN MODEL — SISTEM INFORMASI PERPUSTAKAAN (FASE 2)",
        "==============================================================================",
        f"Versi Model       : {MODEL_VERSION}",
        f"Model Terpilih    : {best_name}",
        f"Best Params       : {best_entry['best_params']}",
        f"Sumber Dataset    : data/dataset_perpustakaan.csv",
        f"Total Baris       : {len(df)} | Fitur: {FEATURE_COLS}",
        f"Distribusi Kelas  : {class_dist} (Positif = 1: Terlambat, {metadata['dataset']['positive_ratio_percent']}%)",
        f"Pembagian Data    : Latih = {len(X_train)} (80%), Uji = {len(X_test)} (20%, stratified, random_state={RANDOM_STATE})",
        f"Validasi Silang   : Stratified 5-Fold CV pada data latih (anti data leakage via Pipeline)",
        f"Decision Threshold: {best_threshold:.2f} (dipilih dari probabilitas OOF data latih)",
        "",
        "--- 1. Perbandingan 4 Model (Stratified 5-Fold CV: Mean +/- Std) ---",
    ]
    for c in comparison_records:
        lines.append(
            f"- {c['name']:<32} | "
            f"Acc: {c['cv_mean']['accuracy']*100:5.2f}% (+/-{c['cv_std']['accuracy']*100:4.2f}%) | "
            f"Prec: {c['cv_mean']['precision']*100:5.2f}% | "
            f"Rec: {c['cv_mean']['recall']*100:5.2f}% | "
            f"F1: {c['cv_mean']['f1']*100:5.2f}% | "
            f"AUC: {c['cv_mean']['roc_auc']:.4f}"
        )

    lines.extend(["", "--- 2. Evaluasi Hold-out Test Set (Default Threshold 0.50) ---"])
    for c in comparison_records:
        tm = c["test_default_threshold"]
        lines.append(
            f"- {c['name']:<32} | "
            f"Acc: {tm['accuracy']*100:5.2f}% | Prec: {tm['precision']*100:5.2f}% | "
            f"Rec: {tm['recall']*100:5.2f}% | F1: {tm['f1']*100:5.2f}% | AUC: {tm['roc_auc']:.4f}"
        )

    lines.extend(
        [
            "",
            f"--- 3. Hasil Final Model Terpilih pada Test Set (Threshold = {best_threshold:.2f}) ---",
            f"Confusion Matrix [labels=[0, 1]]:\n{cm}",
            f"TN (Aktual 0, Prediksi 0) = {tn}",
            f"FP (Aktual 0, Prediksi 1) = {fp}",
            f"FN (Aktual 1, Prediksi 0) = {fn}",
            f"TP (Aktual 1, Prediksi 1) = {tp}",
            "",
            "--- 4. Perhitungan Manual Langkah demi Langkah ---",
            f"1. Accuracy  = (TP + TN) / (TP + TN + FP + FN) = ({tp} + {tn}) / {total} = {tp+tn}/{total} = {acc_man:.4f} ({acc_man*100:.2f}%)",
            f"2. Precision = TP / (TP + FP) = {tp} / ({tp} + {fp}) = {tp}/{tp+fp} = {prec_man:.4f} ({prec_man*100:.2f}%)",
            f"3. Recall    = TP / (TP + FN) = {tp} / ({tp} + {fn}) = {tp}/{tp+fn} = {rec_man:.4f} ({rec_man*100:.2f}%)",
            f"4. F1-score  = 2 * ({prec_man:.4f} * {rec_man:.4f}) / ({prec_man:.4f} + {rec_man:.4f}) = {f1_man:.4f} ({f1_man*100:.2f}%)",
            f"5. ROC-AUC   = {test_metrics_opt['roc_auc']:.4f}",
            "",
            "--- 5. Classification Report (scikit-learn) ---",
            cls_rep.strip(),
            "",
            "--- 6. Cuplikan Analisis Decision Threshold (OOF Data Latih) ---",
        ]
    )
    for r in threshold_records[::2]:
        marker = " <-- OPTIMAL" if abs(r["threshold"] - best_threshold) < 1e-6 else ""
        lines.append(
            f"  thr={r['threshold']:.2f} | Acc={r['accuracy']*100:5.2f}% | "
            f"Prec={r['precision']*100:5.2f}% | Rec={r['recall']*100:5.2f}% | "
            f"F1={r['f1']*100:5.2f}%{marker}"
        )

    lines.extend(
        [
            "",
            f"Artefak Model         : models/{MODEL_PATH.name}",
            f"Metadata Model        : models/{METADATA_PATH.name}",
            f"Plot Confusion Matrix : outputs/{cm_path.name}",
            f"Plot Perbandingan     : outputs/{cmp_path.name}",
            f"Plot Threshold Curve  : outputs/{thr_path.name}",
        ]
    )

    out_txt = OUTPUT_DIR / "hasil_evaluasi.txt"
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
