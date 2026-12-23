from concurrent.futures import ProcessPoolExecutor
import os
import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from koyu_bolge_model_deneyi import DARK_COLS, add_dark_features


RANDOM_SEED = 42


def resolve_image_path(nut_class_name, nut_image_name):
    p = os.path.join("nuts", nut_class_name, nut_image_name)
    if not os.path.isfile(p) and nut_image_name.startswith("damaged_nuts_"):
        alt = os.path.join(
            "nuts", nut_class_name, nut_image_name.replace("damaged_nuts_", "damaged_nut_", 1)
        )
        if os.path.isfile(alt):
            return alt
    return p


def build_group_grid(sub_df, title, max_items=6):
    """Belirli bir hata grubundan en fazla max_items örneği yan yana görselleştirir."""
    if len(sub_df) == 0:
        return None
    tiles = []
    for _, r in sub_df.head(max_items).iterrows():
        img = cv2.imread(resolve_image_path(r["nut_class_name"], r["nut_image_name"]))
        if img is None:
            continue
        im = cv2.resize(img, (224, 224))
        cv2.putText(
            im,
            f"id:{int(r['nut_id'])} G:{int(r['gercek_etiket'])} A:{int(r['model_a_tahmin'])} B:{int(r['model_b_tahmin'])}",
            (5, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
        )
        cv2.putText(
            im,
            f"K:{int(r['koyu_bolge_sayisi'])} Alan:{r['koyu_bolge_alani_px2']:.0f}",
            (5, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
        )
        tiles.append(im)
    if not tiles:
        return None
    row = np.hstack(tiles)
    banner = np.full((30, row.shape[1], 3), (35, 35, 35), dtype=np.uint8)
    cv2.putText(
        banner,
        f"{title} (gosterilen {len(tiles)}/{len(sub_df)})",
        (8, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
    )
    return np.vstack([banner, row])


def main():
    out_dir = os.path.join("data", "hata_analizi")
    os.makedirs(out_dir, exist_ok=True)

    tr_base = pd.read_csv("data/tek_kamera_nihai_egitim.csv")
    te_base = pd.read_csv("data/tek_kamera_nihai_test.csv")

    workers = min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        tr_full = add_dark_features(tr_base, ex)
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

    params = {
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_split": 5,
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
    }

    model_a = RandomForestClassifier(**params).fit(tr_full[cols_a], tr_full["etiket"])
    model_b = RandomForestClassifier(**params).fit(tr_full[cols_b], tr_full["etiket"])

    pred_a = model_a.predict(te_full[cols_a])
    prob_a = model_a.predict_proba(te_full[cols_a])
    pred_b = model_b.predict(te_full[cols_b])
    prob_b = model_b.predict_proba(te_full[cols_b])

    y_true = te_full["etiket"].to_numpy()
    ok_a = pred_a == y_true
    ok_b = pred_b == y_true

    groups = []
    for a_ok, b_ok in zip(ok_a, ok_b):
        if a_ok and b_ok:
            groups.append("iki_model_dogru")
        elif a_ok and not b_ok:
            groups.append("yalnizca_model_a_dogru")
        elif not a_ok and b_ok:
            groups.append("yalnizca_model_b_dogru")
        else:
            groups.append("iki_model_yanlis")

    fn_status = []
    for yt, pa, pb in zip(y_true, pred_a, pred_b):
        if yt == 1 and pa == 0 and pb == 0:
            fn_status.append("iki_model_FN")
        elif yt == 1 and pa == 0 and pb == 1:
            fn_status.append("yalnizca_A_FN_B_yakaladi")
        elif yt == 1 and pa == 1 and pb == 0:
            fn_status.append("yalnizca_B_FN_A_yakaladi")
        else:
            fn_status.append("FN_degil")

    analysis_df = pd.DataFrame(
        {
            "nut_id": te_full["nut_id"],
            "nut_class_name": te_full["nut_class_name"],
            "nut_image_name": te_full["nut_image_name"],
            "gercek_etiket": y_true,
            "model_a_tahmin": pred_a,
            "model_a_p0": np.round(prob_a[:, 0], 4),
            "model_a_p1": np.round(prob_a[:, 1], 4),
            "model_b_tahmin": pred_b,
            "model_b_p0": np.round(prob_b[:, 0], 4),
            "model_b_p1": np.round(prob_b[:, 1], 4),
            "koyu_bolge_sayisi": te_full["koyu_bolge_sayisi"],
            "koyu_bolge_alani_px2": te_full["koyu_bolge_alani_px2"],
            "koyu_bolge_orani_pct": te_full["koyu_bolge_orani_pct"],
            "en_buyuk_koyu_px2": te_full["en_buyuk_koyu_px2"],
            "hata_grubu": groups,
            "fn_durumu": fn_status,
        }
    )

    csv_out = os.path.join(out_dir, "model_hata_analizi_test.csv")
    analysis_df.to_csv(csv_out, index=False)

    print("=== Fiziksel Fındık Bazlı Hata Analizi (Test Kümesi: 159 Fındık - Keşifsel) ===")
    print(analysis_df["hata_grubu"].value_counts().to_string())
    print("\n--- False Negative (Hasarlı=1 iken Sağlam=0 Tahmini) Dağılımı ---")
    print(analysis_df["fn_durumu"].value_counts().to_string())

    b_only_damaged = analysis_df[
        (analysis_df["hata_grubu"] == "yalnizca_model_b_dogru")
        & (analysis_df["gercek_etiket"] == 1)
    ]
    print(f"\n--- Yalnızca Model B'nin Yakaladığı Ek Hasarlı Fındıklar ({len(b_only_damaged)} adet) ---")
    print(
        b_only_damaged[
            ["nut_id", "nut_image_name", "model_a_p1", "model_b_p1"] + DARK_COLS
        ].to_string(index=False)
    )

    both_fn = analysis_df[analysis_df["fn_durumu"] == "iki_model_FN"]
    print(f"\n--- Her İki Modelin Kaçırdığı Hasarlı Fındıklar / Ortak FN ({len(both_fn)} adet) ---")
    print(
        both_fn[
            ["nut_id", "nut_image_name", "model_a_p1", "model_b_p1"] + DARK_COLS
        ].to_string(index=False)
    )

    # Görsel karşılaştırma şeritleri oluştur
    for gname, gtitle, fname in [
        ("yalnizca_model_b_dogru", "Yalnizca Model B Dogru", "grup_yalnizca_B.png"),
        ("yalnizca_model_a_dogru", "Yalnizca Model A Dogru", "grup_yalnizca_A.png"),
        ("iki_model_yanlis", "Iki Model Yanlis", "grup_iki_yanlis.png"),
        ("iki_model_dogru", "Iki Model Dogru (Ilk 6)", "grup_iki_dogru.png"),
    ]:
        sub = analysis_df[analysis_df["hata_grubu"] == gname]
        grid = build_group_grid(sub, gtitle, max_items=6)
        if grid is not None:
            cv2.imwrite(os.path.join(out_dir, fname), grid)

    both_fn_grid = build_group_grid(both_fn, "Ortak False Negative (Hasarli -> Saglam)", max_items=6)
    if both_fn_grid is not None:
        cv2.imwrite(os.path.join(out_dir, "grup_ortak_FN.png"), both_fn_grid)

    print(f"\nCSV kaydedildi: {csv_out}")
    print(f"Görseller kaydedildi: {out_dir}/")


if __name__ == "__main__":
    main()
