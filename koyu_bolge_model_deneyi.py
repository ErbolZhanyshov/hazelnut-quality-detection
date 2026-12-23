from concurrent.futures import ProcessPoolExecutor
import os
import time
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from yerel_hasar_analizi import process_dataset_row


RANDOM_SEED = 42
DARK_COLS = [
    "koyu_bolge_sayisi",
    "koyu_bolge_alani_px2",
    "koyu_bolge_orani_pct",
    "en_buyuk_koyu_px2",
]


def add_dark_features(df, executor):
    """Mevcut küme CSV'sine 4 yerel koyu bölge özelliğini nut_image_name üzerinden ekler."""
    rows = df.to_dict(orient="records")
    extracted = list(executor.map(process_dataset_row, rows, chunksize=25))
    dark_df = pd.DataFrame(extracted)[["nut_image_name"] + DARK_COLS]
    merged = df.merge(dark_df, on="nut_image_name", how="left")
    assert not merged[DARK_COLS].isna().any().any(), "Koyu bölge özelliklerinde NaN oluştu!"
    return merged


def run_cv_and_eval(name, X_tr, y_tr, groups_tr, X_va, y_va, X_te, y_te):
    """5-katlı StratifiedGroupKFold CV + Eğitim/Doğrulama/Test değerlendirmesi yapar."""
    params = {
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_split": 5,
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
    }

    sgkf = StratifiedGroupKFold(n_splits=5)
    cv_acc, cv_prec, cv_rec, cv_f1 = [], [], [], []
    for tr_idx, va_idx in sgkf.split(X_tr, y_tr, groups_tr):
        clf = RandomForestClassifier(**params)
        clf.fit(X_tr.iloc[tr_idx], y_tr.iloc[tr_idx])
        p = clf.predict(X_tr.iloc[va_idx])
        yt = y_tr.iloc[va_idx]
        cv_acc.append(accuracy_score(yt, p))
        cv_prec.append(precision_score(yt, p, zero_division=0))
        cv_rec.append(recall_score(yt, p, zero_division=0))
        cv_f1.append(f1_score(yt, p, zero_division=0))

    model = RandomForestClassifier(**params)
    model.fit(X_tr, y_tr)

    def metrics(X, y):
        yp = model.predict(X)
        return {
            "acc": accuracy_score(y, yp),
            "prec": precision_score(y, yp, zero_division=0),
            "rec": recall_score(y, yp, zero_division=0),
            "f1": f1_score(y, yp, zero_division=0),
            "cm": confusion_matrix(y, yp),
        }

    return {
        "name": name,
        "model": model,
        "cv": {
            "acc": (np.mean(cv_acc), np.std(cv_acc)),
            "prec": (np.mean(cv_prec), np.std(cv_prec)),
            "rec": (np.mean(cv_rec), np.std(cv_rec)),
            "f1": (np.mean(cv_f1), np.std(cv_f1)),
        },
        "train": metrics(X_tr, y_tr),
        "val": metrics(X_va, y_va),
        "test": metrics(X_te, y_te),
    }


def main():
    t0 = time.perf_counter()
    tr_base = pd.read_csv("data/tek_kamera_nihai_egitim.csv")
    va_base = pd.read_csv("data/tek_kamera_nihai_dogrulama.csv")
    te_base = pd.read_csv("data/tek_kamera_nihai_test.csv")

    workers = min(8, os.cpu_count() or 4)
    print(f"4 yerel koyu bölge özelliği çıkarılıyor ({workers} çekirdek)...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        tr_full = add_dark_features(tr_base, ex)
        va_full = add_dark_features(va_base, ex)
        te_full = add_dark_features(te_base, ex)

    excluded = {
        "nut_id",
        "nut_image_name",
        "etiket",
        "goruntu_genisligi_px",
        "goruntu_yuksekligi_px",
    }
    cols_a = [
        c
        for c in tr_base.select_dtypes(include=[np.number]).columns
        if c not in excluded
    ]
    cols_b = cols_a + DARK_COLS

    res_a = run_cv_and_eval(
        "Model A (29 özellik)",
        tr_full[cols_a],
        tr_full["etiket"],
        tr_full["nut_id"],
        va_full[cols_a],
        va_full["etiket"],
        te_full[cols_a],
        te_full["etiket"],
    )
    res_b = run_cv_and_eval(
        "Model B (29 + 4 koyu bölge)",
        tr_full[cols_b],
        tr_full["etiket"],
        tr_full["nut_id"],
        va_full[cols_b],
        va_full["etiket"],
        te_full[cols_b],
        te_full["etiket"],
    )

    print("\n=== 5-Katlı StratifiedGroupKFold (Eğitim Verisi, 737 Fındık) ===")
    for r in (res_a, res_b):
        c = r["cv"]
        print(
            f"{r['name']:28s} | Acc={c['acc'][0]:.4f}±{c['acc'][1]:.4f} | "
            f"Prec={c['prec'][0]:.4f}±{c['prec'][1]:.4f} | "
            f"Rec={c['rec'][0]:.4f}±{c['rec'][1]:.4f} | "
            f"F1={c['f1'][0]:.4f}±{c['f1'][1]:.4f}"
        )

    for split_key, split_label in [
        ("val", "Doğrulama Kümesi (158)"),
        ("test", "Test Kümesi (159 - Keşifsel, Daha Önce İncelendi)"),
    ]:
        print(f"\n=== {split_label} ===")
        for r in (res_a, res_b):
            m = r[split_key]
            print(
                f"{r['name']:28s} | Acc={m['acc']:.4f} | Prec={m['prec']:.4f} | "
                f"Rec={m['rec']:.4f} | F1={m['f1']:.4f} | CM={m['cm'].tolist()}"
            )

    # Model B içinde 4 yeni özelliğin önem sıralaması
    imp_b = pd.Series(
        res_b["model"].feature_importances_, index=cols_b
    ).sort_values(ascending=False)
    print("\n=== Model B İçinde 4 Yeni Özelliğin Sıralaması (Toplam 33 Özellik) ===")
    for rank, (feat, val) in enumerate(imp_b.items(), start=1):
        if feat in DARK_COLS:
            print(f"  Sıra {rank:2d}/33 | {feat:23s}: {val:.4f} (%{val * 100:.2f})")

    # Karşılaştırma grafiği kaydet
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    metrics_names = ["Accuracy", "Precision", "Recall (Hasarlı)", "F1-score"]
    a_vals = [res_a["val"]["acc"], res_a["val"]["prec"], res_a["val"]["rec"], res_a["val"]["f1"]]
    b_vals = [res_b["val"]["acc"], res_b["val"]["prec"], res_b["val"]["rec"], res_b["val"]["f1"]]
    x = np.arange(len(metrics_names))
    w = 0.35

    axes[0].bar(x - w / 2, a_vals, w, label="Model A (29 öz.)", color="#546e7a")
    axes[0].bar(x + w / 2, b_vals, w, label="Model B (33 öz.)", color="#1b5e20")
    axes[0].set_title("Doğrulama Kümesi Karşılaştırması")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics_names, rotation=15)
    axes[0].set_ylim(0.6, 1.0)
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    a_t = [res_a["test"]["acc"], res_a["test"]["prec"], res_a["test"]["rec"], res_a["test"]["f1"]]
    b_t = [res_b["test"]["acc"], res_b["test"]["prec"], res_b["test"]["rec"], res_b["test"]["f1"]]
    axes[1].bar(x - w / 2, a_t, w, label="Model A (29 öz.)", color="#546e7a")
    axes[1].bar(x + w / 2, b_t, w, label="Model B (33 öz.)", color="#1b5e20")
    axes[1].set_title("Test Kümesi Karşılaştırması (Keşifsel)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metrics_names, rotation=15)
    axes[1].set_ylim(0.6, 1.0)
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    chart_path = os.path.join("data", "koyu_bolge_model_deneyi_karsilastirma.png")
    plt.savefig(chart_path, dpi=150)
    plt.close(fig)

    print(f"\nGrafik kaydedildi: {chart_path}")
    print(f"Toplam süre: {time.perf_counter() - t0:.1f} saniye")


if __name__ == "__main__":
    main()
