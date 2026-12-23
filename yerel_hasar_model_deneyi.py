from concurrent.futures import ProcessPoolExecutor
import os
import time
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from koyu_bolge_model_deneyi import DARK_COLS, add_dark_features, run_cv_and_eval


NEW_COLS = [
    "max_cevre_v_farki",
    "max_yerel_kontrast",
    "max_doluluk",
    "max_dairesellik",
]


def merge_new_features(base_df, koyu_csv_path):
    """Önceden çıkarılan (etiketten bağımsız) yerel hasar özelliklerini nut_image_name üzerinden ekler."""
    kdf = pd.read_csv(koyu_csv_path)[["nut_image_name"] + NEW_COLS]
    merged = base_df.merge(kdf, on="nut_image_name", how="left")
    assert len(merged) == len(base_df), "Birleştirme sonrası satır sayısı değişti!"
    return merged


def main():
    t0 = time.perf_counter()

    tr_base = pd.read_csv("data/tek_kamera_nihai_egitim.csv")
    va_base = pd.read_csv("data/tek_kamera_nihai_dogrulama.csv")
    te_base = pd.read_csv("data/tek_kamera_nihai_test.csv")

    workers = min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        tr_full = add_dark_features(tr_base, ex)
        va_full = add_dark_features(va_base, ex)
        te_full = add_dark_features(te_base, ex)

    tr_full = merge_new_features(tr_full, "data/koyu_bolge_iyilestirme/koyu_iyilestirme_eğitim.csv")
    va_full = merge_new_features(va_full, "data/koyu_bolge_iyilestirme/koyu_iyilestirme_doğrulama.csv")
    te_full = merge_new_features(te_full, "data/koyu_bolge_iyilestirme/koyu_iyilestirme_test.csv")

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
    cols_c = cols_a + NEW_COLS

    # NaN ve Inf kontrolü
    all_check_cols = list(dict.fromkeys(cols_b + cols_c))
    for name, df in [("Eğitim", tr_full), ("Doğrulama", va_full), ("Test", te_full)]:
        nan_cnt = int(df[all_check_cols].isna().sum().sum())
        inf_cnt = int(np.isinf(df[all_check_cols]).sum().sum())
        assert nan_cnt == 0 and inf_cnt == 0, f"{name} kümesinde NaN={nan_cnt} veya Inf={inf_cnt} var!"
    print("NaN / Inf kontrolü: Tüm kümelerde 0 NaN, 0 Inf doğrulandı.")

    res_a = run_cv_and_eval(
        "Model A (29 oz.)",
        tr_full[cols_a],
        tr_full["etiket"],
        tr_full["nut_id"],
        va_full[cols_a],
        va_full["etiket"],
        te_full[cols_a],
        te_full["etiket"],
    )
    res_b = run_cv_and_eval(
        "Model B (29 + 4 eski)",
        tr_full[cols_b],
        tr_full["etiket"],
        tr_full["nut_id"],
        va_full[cols_b],
        va_full["etiket"],
        te_full[cols_b],
        te_full["etiket"],
    )
    res_c = run_cv_and_eval(
        "Model C (29 + 4 yeni)",
        tr_full[cols_c],
        tr_full["etiket"],
        tr_full["nut_id"],
        va_full[cols_c],
        va_full["etiket"],
        te_full[cols_c],
        te_full["etiket"],
    )

    summary_rows = []
    print("\n=== 5-Katlı StratifiedGroupKFold (Eğitim Verisi, 737 Fındık) ===")
    for r in (res_a, res_b, res_c):
        c = r["cv"]
        print(
            f"{r['name']:22s} | Acc={c['acc'][0]:.4f}±{c['acc'][1]:.4f} | "
            f"Prec={c['prec'][0]:.4f}±{c['prec'][1]:.4f} | "
            f"Rec={c['rec'][0]:.4f}±{c['rec'][1]:.4f} | "
            f"F1={c['f1'][0]:.4f}±{c['f1'][1]:.4f}"
        )
        summary_rows.append(
            {
                "model": r["name"],
                "cv_acc": round(c["acc"][0], 4),
                "cv_acc_std": round(c["acc"][1], 4),
                "cv_f1": round(c["f1"][0], 4),
                "cv_f1_std": round(c["f1"][1], 4),
                "val_acc": round(r["val"]["acc"], 4),
                "val_prec": round(r["val"]["prec"], 4),
                "val_rec": round(r["val"]["rec"], 4),
                "val_f1": round(r["val"]["f1"], 4),
                "test_acc_kesifsel": round(r["test"]["acc"], 4),
                "test_prec_kesifsel": round(r["test"]["prec"], 4),
                "test_rec_kesifsel": round(r["test"]["rec"], 4),
                "test_f1_kesifsel": round(r["test"]["f1"], 4),
            }
        )

    for split_key, split_label in [
        ("val", "Doğrulama Kümesi (158)"),
        ("test", "Test Kümesi (159 - Keşifsel, Test Cohen's d Daha Önce İncelendi)"),
    ]:
        print(f"\n=== {split_label} ===")
        for r in (res_a, res_b, res_c):
            m = r[split_key]
            print(
                f"{r['name']:22s} | Acc={m['acc']:.4f} | Prec={m['prec']:.4f} | "
                f"Rec={m['rec']:.4f} | F1={m['f1']:.4f} | CM={m['cm'].tolist()}"
            )

    imp_c = pd.Series(
        res_c["model"].feature_importances_, index=cols_c
    ).sort_values(ascending=False)
    print("\n=== Model C İçinde 4 Yeni Özelliğin Sıralaması (33 Özellik) ===")
    for rank, (feat, val) in enumerate(imp_c.items(), start=1):
        if feat in NEW_COLS:
            print(f"  Sıra {rank:2d}/33 | {feat:21s}: {val:.4f} (%{val * 100:.2f})")

    table_csv = os.path.join("data", "yerel_hasar_model_deneyi_tablo.csv")
    pd.DataFrame(summary_rows).to_csv(table_csv, index=False)

    # Karşılaştırma grafiği
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    labels = ["Model A\n(29)", "Model B\n(29+4 Eski)", "Model C\n(29+4 Yeni)"]
    x = np.arange(3)
    w = 0.32

    cv_acc = [r["cv"]["acc"][0] for r in (res_a, res_b, res_c)]
    cv_f1 = [r["cv"]["f1"][0] for r in (res_a, res_b, res_c)]
    axes[0].bar(x - w / 2, cv_acc, w, label="Accuracy", color="#37474f")
    axes[0].bar(x + w / 2, cv_f1, w, label="F1-score", color="#00838f")
    axes[0].set_title("5-Katlı CV (Eğitim)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0.7, 0.95)
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    val_acc = [r["val"]["acc"] for r in (res_a, res_b, res_c)]
    val_rec = [r["val"]["rec"] for r in (res_a, res_b, res_c)]
    val_f1 = [r["val"]["f1"] for r in (res_a, res_b, res_c)]
    axes[1].bar(x - w, val_acc, w, label="Accuracy", color="#37474f")
    axes[1].bar(x, val_rec, w, label="Recall", color="#e65100")
    axes[1].bar(x + w, val_f1, w, label="F1-score", color="#00838f")
    axes[1].set_title("Doğrulama Kümesi (158)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0.7, 0.95)
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    te_acc = [r["test"]["acc"] for r in (res_a, res_b, res_c)]
    te_rec = [r["test"]["rec"] for r in (res_a, res_b, res_c)]
    te_f1 = [r["test"]["f1"] for r in (res_a, res_b, res_c)]
    axes[2].bar(x - w, te_acc, w, label="Accuracy", color="#37474f")
    axes[2].bar(x, te_rec, w, label="Recall", color="#e65100")
    axes[2].bar(x + w, te_f1, w, label="F1-score", color="#00838f")
    axes[2].set_title("Test Kümesi (Keşifsel)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylim(0.7, 0.95)
    axes[2].legend()
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    chart_p = os.path.join("data", "yerel_hasar_model_deneyi_karsilastirma.png")
    plt.savefig(chart_p, dpi=150)
    plt.close(fig)

    print(f"\nKaydedilen tablo: {table_csv}")
    print(f"Kaydedilen grafik: {chart_p}")
    print(f"Toplam süre: {time.perf_counter() - t0:.1f} saniye")


if __name__ == "__main__":
    main()
