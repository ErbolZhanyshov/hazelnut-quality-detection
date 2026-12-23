import os
import pickle
import tempfile
import cv2
import numpy as np
import pandas as pd
from c2_coklu_fotograf_karsilastirma import make_c2_canvas
from tek_fotograf_tahmin import extract_features_for_image
from toplu_fotograf_tahmin import detect_separated_nuts


def expand_box(box, img_w, img_h, method_name):
    x, y, w, h = box
    if method_name == "M1_pay12":
        px, py = max(6, int(w * 0.12)), max(6, int(h * 0.12))
        rx1, ry1, rx2, ry2 = x - px, y - py, x + w + px, y + h + py
    elif method_name == "M2_pay20":
        px, py = max(6, int(w * 0.20)), max(6, int(h * 0.20))
        rx1, ry1, rx2, ry2 = x - px, y - py, x + w + px, y + h + py
    elif method_name == "M3_pay25":
        px, py = max(6, int(w * 0.25)), max(6, int(h * 0.25))
        rx1, ry1, rx2, ry2 = x - px, y - py, x + w + px, y + h + py
    elif method_name == "M4_kare15":
        # Fındık yaklaşık dairesel olduğu için eksik ekseni max(w, h) kareye tamamla + %15 pay
        side = max(w, h)
        cx, cy = x + w / 2.0, y + h / 2.0
        half = (side * 1.30) / 2.0
        rx1, ry1 = int(round(cx - half)), int(round(cy - half))
        rx2, ry2 = int(round(cx + half)), int(round(cy + half))
    else:
        raise ValueError(method_name)

    border_hit = rx1 < 0 or ry1 < 0 or rx2 > img_w or ry2 > img_h
    x1, y1 = max(0, rx1), max(0, ry1)
    x2, y2 = min(img_w, rx2), min(img_h, ry2)
    return (x1, y1, x2, y2), border_hit


def boxes_overlap(b1, b2):
    """İki (x1, y1, x2, y2) kutusunun kesişip kesişmediğini ve kesişim alanını döndürür."""
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    if ix2 > ix1 and iy2 > iy1:
        return (ix2 - ix1) * (iy2 - iy1)
    return 0


def main():
    out_dir = os.path.join("data", "kutu_genisletme")
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join("data", "tek_kamera_nihai_rf_model.pkl"), "rb") as f:
        bundle = pickle.load(f)
    model, fcols = bundle["model"], bundle["feature_cols"]
    tr_df = pd.read_csv(os.path.join("data", "tek_kamera_nihai_egitim.csv"))
    tr_mean, tr_std = tr_df[fcols].mean(), tr_df[fcols].std()

    methods = ["M1_pay12", "M2_pay20", "M3_pay25", "M4_kare15"]
    test_files = ["image2.png", "image3.png", "image4.png", "image5.png", "image6.png", "image7.png"]

    summary = []
    with tempfile.TemporaryDirectory() as td:
        for fname in test_files:
            img = cv2.imread(os.path.join("testimage", fname))
            img_h, img_w, _ = img.shape
            raw_boxes = detect_separated_nuts(img)
            raw_xyxy = [(bx, by, bx + bw, by + bh) for (bx, by, bw, bh) in raw_boxes]

            vis_panels = []
            for mname in methods:
                vis = img.copy()
                border_hits = 0
                neighbor_hits = 0
                z_list = []
                preds = []

                for idx, box in enumerate(raw_boxes, start=1):
                    exp_b, b_hit = expand_box(box, img_w, img_h, mname)
                    if b_hit:
                        border_hits += 1

                    # Başka bir fındığın ham tespit kutusuna taşıyor mu?
                    n_ov = sum(
                        boxes_overlap(exp_b, raw_xyxy[j]) > 0
                        for j in range(len(raw_xyxy))
                        if j != (idx - 1)
                    )
                    if n_ov > 0:
                        neighbor_hits += 1

                    x1, y1, x2, y2 = exp_b
                    crop = img[y1:y2, x1:x2]
                    im_c2 = make_c2_canvas(crop)
                    tp = os.path.join(td, f"{fname}_{mname}_{idx}.png")
                    cv2.imwrite(tp, im_c2)
                    feats = extract_features_for_image(tp)
                    x_in = pd.DataFrame([feats])[fcols]
                    pr = int(model.predict(x_in)[0])
                    preds.append(pr)
                    z_list.append(float(np.abs((x_in.iloc[0] - tr_mean) / tr_std).mean()))

                    color = (0, 255, 0) if pr == 0 else (0, 0, 255)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        vis,
                        f"#{idx}",
                        (x1 + 3, max(20, y1 + 18)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 0),
                        2,
                    )

                cv2.putText(
                    vis,
                    f"{mname} | S:{preds.count(0)} H:{preds.count(1)} | Komsu:{neighbor_hits}",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 0, 0),
                    2,
                )
                vis_panels.append(vis)
                summary.append(
                    {
                        "fotograf": fname,
                        "yontem": mname,
                        "findik_sayisi": len(raw_boxes),
                        "sinir_asan": border_hits,
                        "komsu_tasan": neighbor_hits,
                        "saglam": preds.count(0),
                        "hasarli": preds.count(1),
                        "ort_z29": round(float(np.mean(z_list)), 3),
                    }
                )

            grid = np.vstack(
                [np.hstack(vis_panels[:2]), np.hstack(vis_panels[2:])]
            )
            cv2.imwrite(os.path.join(out_dir, f"kutu_karsilastirma_{fname}"), grid)

    sdf = pd.DataFrame(summary)
    sdf.to_csv(os.path.join(out_dir, "kutu_genisletme_ozet.csv"), index=False)

    print("=== Kutu Genişletme Yöntemleri Özeti (19 Fındık) ===")
    agg = sdf.groupby("yontem", sort=False).agg(
        toplam_findik=("findik_sayisi", "sum"),
        sinir_asan=("sinir_asan", "sum"),
        komsu_tasan=("komsu_tasan", "sum"),
        ort_z29=("ort_z29", "mean"),
    )
    print(agg.to_string())
    print("\n--- Fotoğraf Bazlı Detay ---")
    print(sdf.to_string(index=False))


if __name__ == "__main__":
    main()
