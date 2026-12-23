import os
import pickle
import tempfile
import cv2
import numpy as np
import pandas as pd
from tek_fotograf_tahmin import extract_features_for_image
from toplu_fotograf_tahmin import detect_separated_nuts


def make_c2_canvas(crop):
    """Büyütme yapmadan (yalnızca 224'ü aşarsa küçülterek) BORDER_REPLICATE 224x224 tuvale yerleştirir."""
    ch, cw, _ = crop.shape
    if ch > 224 or cw > 224:
        scale = 224.0 / max(ch, cw)
        nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
        crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
        ch, cw, _ = crop.shape
    top = (224 - ch) // 2
    bottom = 224 - ch - top
    left = (224 - cw) // 2
    right = 224 - cw - left
    return cv2.copyMakeBorder(crop, top, bottom, left, right, cv2.BORDER_REPLICATE)


def draw_annotated(image, boxes, preds, probs, title):
    vis = image.copy()
    for idx, ((x, y, w, h), pr, pb) in enumerate(zip(boxes, preds, probs), start=1):
        color = (0, 255, 0) if pr == 0 else (0, 0, 255)
        lbl = f"#{idx} {'S' if pr == 0 else 'H'} %{max(pb)*100:.0f}"
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
        cv2.putText(vis, lbl, (x, max(22, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    cv2.putText(vis, title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 0, 0), 2)
    return vis


def main():
    out_dir = os.path.join("data", "c2_karsilastirma")
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join("data", "tek_kamera_nihai_rf_model.pkl"), "rb") as f:
        bundle = pickle.load(f)
    model = bundle["model"]
    fcols = bundle["feature_cols"]

    tr_df = pd.read_csv(os.path.join("data", "tek_kamera_nihai_egitim.csv"))
    tr_mean = tr_df[fcols].mean()
    tr_std = tr_df[fcols].std()

    lbp_cols = [f"lbp_{i}" for i in range(10)]
    glcm_cols = ["glcm_kontrast", "glcm_homojenlik", "glcm_enerji", "glcm_korelasyon"]

    test_files = sorted(
        f for f in os.listdir("testimage") if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )

    records = []
    print("=== testimage/ Tüm Fotoğraflarda B vs C2 Karşılaştırması ===")

    with tempfile.TemporaryDirectory() as td:
        for fname in test_files:
            fpath = os.path.join("testimage", fname)
            img = cv2.imread(fpath)
            if img is None:
                continue

            img_h, img_w, _ = img.shape
            boxes = detect_separated_nuts(img)
            if len(boxes) == 0:
                print(f"{fname:12s}: 0 fındık tespit edildi (atlandı).")
                continue

            preds_b, probs_b = [], []
            preds_c2, probs_c2 = [], []
            z_b_list, z_c2_list = [], []

            for idx, (x, y, w, h) in enumerate(boxes, start=1):
                px, py = max(6, int(w * 0.12)), max(6, int(h * 0.12))
                x1, y1 = max(0, x - px), max(0, y - py)
                x2, y2 = min(img_w, x + w + px), min(img_h, y + h + py)
                crop = img[y1:y2, x1:x2]

                im_b = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
                im_c2 = make_c2_canvas(crop)

                pb = os.path.join(td, f"{fname}_{idx}_b.png")
                pc2 = os.path.join(td, f"{fname}_{idx}_c2.png")
                cv2.imwrite(pb, im_b)
                cv2.imwrite(pc2, im_c2)

                try:
                    fb = extract_features_for_image(pb)
                    fc2 = extract_features_for_image(pc2)
                except Exception as exc:
                    print(f"  Uyarı {fname} #{idx}: {exc}")
                    continue

                xb = pd.DataFrame([fb])[fcols]
                xc2 = pd.DataFrame([fc2])[fcols]
                pr_b = int(model.predict(xb)[0])
                pb_arr = model.predict_proba(xb)[0]
                pr_c2 = int(model.predict(xc2)[0])
                pc2_arr = model.predict_proba(xc2)[0]

                preds_b.append(pr_b)
                probs_b.append(pb_arr)
                preds_c2.append(pr_c2)
                probs_c2.append(pc2_arr)

                zb = float(np.abs((xb.iloc[0] - tr_mean) / tr_std).mean())
                zc2 = float(np.abs((xc2.iloc[0] - tr_mean) / tr_std).mean())
                zb_lbp = float(np.abs((xb.iloc[0][lbp_cols] - tr_mean[lbp_cols]) / tr_std[lbp_cols]).mean())
                zc2_lbp = float(np.abs((xc2.iloc[0][lbp_cols] - tr_mean[lbp_cols]) / tr_std[lbp_cols]).mean())
                zb_glcm = float(np.abs((xb.iloc[0][glcm_cols] - tr_mean[glcm_cols]) / tr_std[glcm_cols]).mean())
                zc2_glcm = float(np.abs((xc2.iloc[0][glcm_cols] - tr_mean[glcm_cols]) / tr_std[glcm_cols]).mean())

                z_b_list.append(zb)
                z_c2_list.append(zc2)

                # Kutu en-boy oranı aşırıysa veya kenara yapışmışsa olası kesilme uyarısı
                box_ratio = min(w, h) / max(w, h)
                touches_img_edge = x1 == 0 or y1 == 0 or x2 == img_w or y2 == img_h
                clip_flag = "olasi_kesilme" if (box_ratio < 0.72 or touches_img_edge) else "normal"

                records.append(
                    {
                        "fotograf": fname,
                        "findik_no": idx,
                        "kutu_w": w,
                        "kutu_h": h,
                        "kutu_durumu": clip_flag,
                        "b_tahmin": "S" if pr_b == 0 else "H",
                        "b_p_saglam": round(float(pb_arr[0]), 4),
                        "b_p_hasarli": round(float(pb_arr[1]), 4),
                        "c2_tahmin": "S" if pr_c2 == 0 else "H",
                        "c2_p_saglam": round(float(pc2_arr[0]), 4),
                        "c2_p_hasarli": round(float(pc2_arr[1]), 4),
                        "b_lbp0": fb["lbp_0"],
                        "c2_lbp0": fc2["lbp_0"],
                        "b_glcm_kontrast": fb["glcm_kontrast"],
                        "c2_glcm_kontrast": fc2["glcm_kontrast"],
                        "b_z_29": round(zb, 3),
                        "c2_z_29": round(zc2, 3),
                        "b_z_lbp": round(zb_lbp, 3),
                        "c2_z_lbp": round(zc2_lbp, 3),
                        "b_z_glcm": round(zb_glcm, 3),
                        "c2_z_glcm": round(zc2_glcm, 3),
                    }
                )

            if preds_b:
                vis_b = draw_annotated(img, boxes[: len(preds_b)], preds_b, probs_b, f"{fname} - Mevcut B")
                vis_c2 = draw_annotated(img, boxes[: len(preds_c2)], preds_c2, probs_c2, f"{fname} - Yeni C2")
                cv2.imwrite(os.path.join(out_dir, f"karsilastirma_{fname}"), np.hstack([vis_b, vis_c2]))
                print(
                    f"{fname:12s}: {len(preds_b):2d} fındık | "
                    f"B (S/H): {preds_b.count(0)}S/{preds_b.count(1)}H (Z={np.mean(z_b_list):.3f}) | "
                    f"C2 (S/H): {preds_c2.count(0)}S/{preds_c2.count(1)}H (Z={np.mean(z_c2_list):.3f})"
                )

    res_df = pd.DataFrame(records)
    csv_p = os.path.join(out_dir, "c2_tum_sonuclar.csv")
    res_df.to_csv(csv_p, index=False)

    print(f"\nToplam tespit edilen fındık: {len(res_df)}")
    print(f"Olası kutu kesilmesi işaretlenen: {int((res_df['kutu_durumu'] != 'normal').sum())}/{len(res_df)}")
    print(f"Ortalama 29-Özellik Z -> B: {res_df['b_z_29'].mean():.3f} | C2: {res_df['c2_z_29'].mean():.3f}")
    print(f"Ortalama LBP Z        -> B: {res_df['b_z_lbp'].mean():.3f} | C2: {res_df['c2_z_lbp'].mean():.3f}")
    print(f"Ortalama GLCM Z       -> B: {res_df['b_z_glcm'].mean():.3f} | C2: {res_df['c2_z_glcm'].mean():.3f}")
    print("Kaydedilen CSV:", csv_p)


if __name__ == "__main__":
    main()
