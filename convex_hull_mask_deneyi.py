import os
import pickle
import tempfile
import cv2
import numpy as np
import pandas as pd
from domain_shift_deneyi import (
    detect_watershed_components,
    evaluate_baseline_12,
    evaluate_isolated_canvas,
)
from tek_fotograf_tahmin import extract_features_for_image
from toplu_fotograf_tahmin import detect_separated_nuts
from watershed_mask_deneyi import evaluate_watershed_canvas


def build_convex_hull_canvas(image, box, comp_mask, other_nuts_mask, target_max_dim=154):
    """Watershed bileşen konturundan convex hull maskesi oluşturur ve komşu fındıkları dışlar."""
    img_h, img_w, _ = image.shape
    x, y, w, h = box

    pad_x = max(6, int(w * 0.08))
    pad_y = max(6, int(h * 0.08))
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(img_w, x + w + pad_x)
    y2 = min(img_h, y + h + pad_y)

    roi_img = image[y1:y2, x1:x2]
    roi_mask = comp_mask[y1:y2, x1:x2]
    roi_others = other_nuts_mask[y1:y2, x1:x2]

    cnts, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        hull_mask = roi_mask.copy()
    else:
        main_cnt = max(cnts, key=cv2.contourArea)
        hull = cv2.convexHull(main_cnt)
        hull_mask = np.zeros_like(roi_mask)
        cv2.drawContours(hull_mask, [hull], -1, 255, thickness=cv2.FILLED)

    # Komşu fındıkların piksellerini kesinlikle maskeye alma
    hull_mask[roi_others > 0] = 0

    nx, ny, nw, nh = cv2.boundingRect(hull_mask)
    if nw == 0 or nh == 0:
        nx, ny, nw, nh = 0, 0, roi_img.shape[1], roi_img.shape[0]

    scale = target_max_dim / max(nw, nh)
    new_w = max(1, int(round(nw * scale)))
    new_h = max(1, int(round(nh * scale)))

    nut_crop = roi_img[ny : ny + nh, nx : nx + nw]
    mask_crop = hull_mask[ny : ny + nh, nx : nx + nw]

    nut_resized = cv2.resize(nut_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    mask_resized = cv2.resize(mask_crop, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    canvas = np.full((224, 224, 3), (185, 195, 205), dtype=np.uint8)
    ox = (224 - new_w) // 2
    oy = (224 - new_h) // 2

    m_bool = mask_resized > 0
    canvas[oy : oy + new_h, ox : ox + new_w][m_bool] = nut_resized[m_bool]
    return canvas


def evaluate_convex_hull_canvas(image, items, model, feature_cols):
    """Convex hull maskesiyle izole edilmiş 224x224 tuvaller üzerinde 29 özellik + tahmin yapar."""
    rows = []
    canvases = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, (box, comp_mask) in enumerate(items, start=1):
            # Diğer tüm tespit edilen fındıkların maskesini birleştir
            other_mask = np.zeros_like(comp_mask)
            for j, (_, other_comp) in enumerate(items, start=1):
                if j != idx:
                    other_mask = cv2.bitwise_or(other_mask, other_comp)

            canvas = build_convex_hull_canvas(
                image, box, comp_mask, other_mask, target_max_dim=154
            )
            canvases.append(canvas)
            tmp_p = os.path.join(tmp_dir, f"hull_{idx}.png")
            cv2.imwrite(tmp_p, canvas)
            feats = extract_features_for_image(tmp_p)
            X_in = pd.DataFrame([feats])[feature_cols]
            pred = int(model.predict(X_in)[0])
            probs = model.predict_proba(X_in)[0]
            rows.append(
                {
                    "idx": idx,
                    "pred": pred,
                    "p0": float(probs[0]),
                    "p1": float(probs[1]),
                    **feats,
                }
            )
    return pd.DataFrame(rows), canvases


def main():
    out_dir = os.path.join("data", "convex_hull_deneyi")
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join("data", "tek_kamera_nihai_rf_model.pkl"), "rb") as f:
        bundle = pickle.load(f)
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]

    train_df = pd.read_csv(os.path.join("data", "tek_kamera_nihai_egitim.csv"))
    all_29_cols = [c for c in feature_cols]
    tr_mean = train_df[all_29_cols].mean()
    tr_std = train_df[all_29_cols].std().replace(0, 1.0)

    # 1. Bilinen etiketli multi_nut_test.jpg
    multi_path = os.path.join("data", "kirpma_deneyi", "multi_nut_test.jpg")
    true_labels = [0, 1, 1, 0]
    img_m = cv2.imread(multi_path)
    boxes_m = detect_separated_nuts(img_m)
    items_m = detect_watershed_components(img_m)

    base_m, base_crops_m = evaluate_baseline_12(img_m, boxes_m, model, feature_cols)
    gc_m, gc_crops_m = evaluate_isolated_canvas(img_m, items_m, model, feature_cols)
    ws_m, ws_crops_m = evaluate_watershed_canvas(img_m, items_m, model, feature_cols)
    ch_m, ch_crops_m = evaluate_convex_hull_canvas(img_m, items_m, model, feature_cols)

    # 2. Gerçek fotoğraf testimage/image6.png (etiketsiz)
    img6 = cv2.imread(os.path.join("testimage", "image6.png"))
    boxes6 = detect_separated_nuts(img6)
    items6 = detect_watershed_components(img6)

    base_6, base_crops_6 = evaluate_baseline_12(img6, boxes6, model, feature_cols)
    gc_6, gc_crops_6 = evaluate_isolated_canvas(img6, items6, model, feature_cols)
    ws_6, ws_crops_6 = evaluate_watershed_canvas(img6, items6, model, feature_cols)
    ch_6, ch_crops_6 = evaluate_convex_hull_canvas(img6, items6, model, feature_cols)

    # 4 yöntem karşılaştırma görsellerini kaydet
    cv2.imwrite(
        os.path.join(out_dir, "karsilastirma_4yontem_multi.png"),
        np.vstack(
            [
                np.hstack(base_crops_m),
                np.hstack(gc_crops_m),
                np.hstack(ws_crops_m),
                np.hstack(ch_crops_m),
            ]
        ),
    )
    cv2.imwrite(
        os.path.join(out_dir, "karsilastirma_4yontem_image6.png"),
        np.vstack(
            [
                np.hstack(base_crops_6),
                np.hstack(gc_crops_6),
                np.hstack(ws_crops_6),
                np.hstack(ch_crops_6),
            ]
        ),
    )

    print("=== 1. Bilinen Etiketli Çoklu Test (multi_nut_test.jpg, 4 Fındık) ===")
    for label, df in [
        ("%12 Kırpma", base_m),
        ("GrabCut Tuval", gc_m),
        ("Watershed Maske", ws_m),
        ("Convex Hull Maske", ch_m),
    ]:
        corr = int((df["pred"].to_numpy() == np.array(true_labels)).sum())
        print(f"  {label:18s}: {corr}/4 doğru")

    for i, tl in enumerate(true_labels):
        print(
            f"    #{i+1} (Gerçek={tl}): "
            f"%12={base_m.loc[i,'pred']}({base_m.loc[i,'p0']:.2f}/{base_m.loc[i,'p1']:.2f}) | "
            f"GC={gc_m.loc[i,'pred']}({gc_m.loc[i,'p0']:.2f}/{gc_m.loc[i,'p1']:.2f}) | "
            f"WS={ws_m.loc[i,'pred']}({ws_m.loc[i,'p0']:.2f}/{ws_m.loc[i,'p1']:.2f}) | "
            f"CH={ch_m.loc[i,'pred']}({ch_m.loc[i,'p0']:.2f}/{ch_m.loc[i,'p1']:.2f})"
        )

    print("\n=== 2. Maske Oranı ve 29 Özellik Dağılımı (Eğitim Ortalamasına Göre) ===")
    for label, df_m, df_6 in [
        ("%12 Kırpma", base_m, base_6),
        ("GrabCut Tuval", gc_m, gc_6),
        ("Watershed Maske", ws_m, ws_6),
        ("Convex Hull Maske", ch_m, ch_6),
    ]:
        comb = pd.concat([df_m[all_29_cols], df_6[all_29_cols]], ignore_index=True)
        z29 = np.abs((comb - tr_mean) / tr_std).mean().mean()
        print(
            f"  {label:18s}: Ort. Alan={comb['findik_alani_px2'].mean():.0f} px2 "
            f"(Eğitim: {tr_mean['findik_alani_px2']:.0f}) | "
            f"Maske Oranı=%{comb['maske_orani_yuzde'].mean():.2f} (Eğitim: %{tr_mean['maske_orani_yuzde']:.2f}) | "
            f"29-Özellik Z-Uzaklığı={z29:.3f}"
        )

    print("\n=== 3. image6.png Tahminleri (Etiketsiz) ===")
    for i in range(len(ch_6)):
        print(
            f"  image6 #{i+1}: "
            f"%12={'S' if base_6.loc[i,'pred']==0 else 'H'}({max(base_6.loc[i,'p0'], base_6.loc[i,'p1']):.2f}) | "
            f"GC={'S' if gc_6.loc[i,'pred']==0 else 'H'}({max(gc_6.loc[i,'p0'], gc_6.loc[i,'p1']):.2f}) | "
            f"WS={'S' if ws_6.loc[i,'pred']==0 else 'H'}({max(ws_6.loc[i,'p0'], ws_6.loc[i,'p1']):.2f}) | "
            f"CH={'S' if ch_6.loc[i,'pred']==0 else 'H'}({max(ch_6.loc[i,'p0'], ch_6.loc[i,'p1']):.2f})"
        )


if __name__ == "__main__":
    main()
