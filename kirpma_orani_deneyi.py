import os
import pickle
import tempfile
import cv2
import numpy as np
import pandas as pd
from tek_fotograf_tahmin import extract_features_for_image
from toplu_fotograf_tahmin import detect_separated_nuts


PADDING_RATIOS = [0.05, 0.08, 0.12, 0.15, 0.20]


def build_known_multi_nut_image(save_path):
    """Bilinen etiketli 4 test fındığından oluşan çoklu test görüntüsünü oluşturur."""
    canvas = np.full((600, 600, 3), (185, 195, 205), dtype=np.uint8)
    samples = [
        ("nuts/quality_nuts/quality_nuts_00054.jpg", 40, 40, 0),
        ("nuts/damaged_nuts/damaged_nut_00426.jpg", 330, 40, 1),
        ("nuts/damaged_nuts/damaged_nut_02009.jpg", 40, 330, 1),
        ("nuts/quality_nuts/quality_nuts_00205.jpg", 330, 330, 0),
    ]
    for p, x, y, _ in samples:
        im = cv2.imread(p)
        crop = im[20:204, 20:204]
        canvas[y : y + 184, x : x + 184] = crop
    cv2.imwrite(save_path, canvas)
    return [lbl for _, _, _, lbl in samples]


def run_padding_on_image(image, boxes, pad_ratio, model, feature_cols, out_vis_path):
    """Verilen görüntüdeki kutuları belirtilen kenar payıyla kırpar, 29 özellik çıkarır ve tahmin yapar."""
    img_h, img_w, _ = image.shape
    vis = image.copy()
    records = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, (x, y, w, h) in enumerate(boxes, start=1):
            pad_x = max(2, int(w * pad_ratio))
            pad_y = max(2, int(h * pad_ratio))
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(img_w, x + w + pad_x)
            y2 = min(img_h, y + h + pad_y)

            crop = image[y1:y2, x1:x2]
            crop_224 = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
            tmp_path = os.path.join(tmp_dir, f"nut_{idx}.png")
            cv2.imwrite(tmp_path, crop_224)

            feats = extract_features_for_image(tmp_path)
            X_in = pd.DataFrame([feats])[feature_cols]
            pred = int(model.predict(X_in)[0])
            probs = model.predict_proba(X_in)[0]

            color = (0, 255, 0) if pred == 0 else (0, 0, 255)
            lbl_txt = "S" if pred == 0 else "H"
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                vis,
                f"#{idx} {lbl_txt} %{max(probs) * 100:.0f}",
                (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

            records.append(
                {
                    "idx": idx,
                    "pred": pred,
                    "p_saglam": float(probs[0]),
                    "p_hasarli": float(probs[1]),
                    **feats,
                }
            )

    cv2.putText(
        vis,
        f"Kenar payi: %{int(pad_ratio * 100)}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2,
    )
    cv2.imwrite(out_vis_path, vis)
    return pd.DataFrame(records)


def main():
    out_dir = os.path.join("data", "kirpma_deneyi")
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join("data", "tek_kamera_nihai_rf_model.pkl"), "rb") as f:
        bundle = pickle.load(f)
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]

    train_df = pd.read_csv(os.path.join("data", "tek_kamera_nihai_egitim.csv"))
    compare_cols = [
        "findik_alani_px2",
        "maske_orani_yuzde",
        "ortalama_r",
        "hsv_h_std",
        "hsv_v_ort",
        "lbp_0",
        "glcm_kontrast",
        "glcm_homojenlik",
    ]
    train_means = train_df[compare_cols].mean()
    train_stds = train_df[compare_cols].std()

    print("=== Eğitim Verisi Referans Ortalamaları (737 Fındık) ===")
    for c in compare_cols:
        print(f"  {c:20s}: {train_means[c]:.4f} ± {train_stds[c]:.4f}")

    # Görüntüleri hazırla
    img6 = cv2.imread(os.path.join("testimage", "image6.png"))
    boxes6 = detect_separated_nuts(img6)

    multi_path = os.path.join(out_dir, "multi_nut_test.jpg")
    true_labels = build_known_multi_nut_image(multi_path)
    img_multi = cv2.imread(multi_path)
    boxes_multi = detect_separated_nuts(img_multi)

    print("\n=== Kırpma Oranı Deney Sonuçları ===")
    for pad in PADDING_RATIOS:
        pct = int(pad * 100)
        df6 = run_padding_on_image(
            img6,
            boxes6,
            pad,
            model,
            feature_cols,
            os.path.join(out_dir, f"image6_pad_{pct:02d}.png"),
        )
        df_m = run_padding_on_image(
            img_multi,
            boxes_multi,
            pad,
            model,
            feature_cols,
            os.path.join(out_dir, f"multi_pad_{pct:02d}.png"),
        )

        # Eğitim dağılımına ortalama mutlak z-uzaklığı (her iki görüntüdeki 9 fındık üzerinden)
        comb = pd.concat([df6[compare_cols], df_m[compare_cols]], ignore_index=True)
        z_dist = np.abs((comb - train_means) / train_stds).mean().mean()

        correct_known = int((df_m["pred"].to_numpy() == np.array(true_labels)).sum())
        preds6 = df6["pred"].tolist()
        low6 = int((df6[["p_saglam", "p_hasarli"]].max(axis=1) < 0.65).sum())

        print(
            f"Pay %{pct:2d} | Ort. Alan={comb['findik_alani_px2'].mean():.0f} px2 "
            f"(Eğitim: {train_means['findik_alani_px2']:.0f}) | "
            f"Maske Oranı=%{comb['maske_orani_yuzde'].mean():.2f} (Eğitim: %{train_means['maske_orani_yuzde']:.2f}) | "
            f"Ort. Z-Uzaklık={z_dist:.3f} | "
            f"Bilinen Etiketli Doğru: {correct_known}/4 | "
            f"image6 S/H: {preds6.count(0)}S/{preds6.count(1)}H (Düşük güven: {low6}/5)"
        )


if __name__ == "__main__":
    main()
