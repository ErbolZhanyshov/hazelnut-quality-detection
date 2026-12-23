import os
import pickle
import tempfile
import cv2
import numpy as np
import pandas as pd
from tek_fotograf_tahmin import extract_features_for_image
from toplu_fotograf_tahmin import detect_separated_nuts


def detect_watershed_components(image):
    """LAB kroma + koyuluk ve Watershed ile her fındığın (kutu, bileşen_maskesi) çiftini döndürür."""
    height, width, _ = image.shape
    total_pixels = height * width

    blur = cv2.GaussianBlur(image, (7, 7), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    chroma = np.hypot(a_ch.astype(np.float32) - 128.0, b_ch.astype(np.float32) - 128.0)
    chroma_u8 = np.clip(chroma * 2.0, 0, 255).astype(np.uint8)
    _, chroma_mask = cv2.threshold(chroma_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark_mask = np.where(l_ch < 110, 255, 0).astype(np.uint8)
    combined = cv2.bitwise_or(chroma_mask, dark_mask)

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, k5, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k5, iterations=2)

    if np.count_nonzero(cleaned) == 0:
        return []

    dist = cv2.distanceTransform(cleaned, cv2.DIST_L2, 5)
    dist_max = dist.max()
    if dist_max == 0:
        return []

    _, sure_fg = cv2.threshold(dist, 0.45 * dist_max, 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(cleaned, sure_fg)

    num_labels, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[cleaned == 0] = 1
    markers[unknown == 255] = 0

    smooth = cv2.GaussianBlur(image, (5, 5), 0)
    markers = cv2.watershed(smooth, markers)

    min_area = max(400.0, total_pixels * 0.003)
    max_area = total_pixels * 0.80

    items = []
    for label_id in range(2, num_labels + 1):
        comp_mask = np.where(markers == label_id, 255, 0).astype(np.uint8)
        cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cnt = max(cnts, key=cv2.contourArea)
            area = cv2.contourArea(cnt)
            if min_area <= area <= max_area:
                x, y, w, h = cv2.boundingRect(cnt)
                if w >= 20 and h >= 20:
                    items.append(((x, y, w, h), comp_mask))

    items.sort(key=lambda item: (item[0][1] // 50, item[0][0]))
    return items


def build_isolated_canvas(image, box, comp_mask, target_max_dim=148):
    """Fındığı komşulardan ve arka plandan izole edip eğitim ölçeğinde 224x224 tuvale yerleştirir."""
    img_h, img_w, _ = image.shape
    x, y, w, h = box

    # Fındık kenarlarının kesilmemesi için %15 genişletilmiş ROI al, ancak komşuları comp_mask ile dışla
    pad_x = max(8, int(w * 0.15))
    pad_y = max(8, int(h * 0.15))
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(img_w, x + w + pad_x)
    y2 = min(img_h, y + h + pad_y)

    roi_img = image[y1:y2, x1:x2].copy()
    roi_ws_mask = comp_mask[y1:y2, x1:x2]

    # Sadece bu bileşenin maskesini biraz genişletip GrabCut ile ince sınır çıkar
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    roi_allowed = cv2.dilate(roi_ws_mask, k7, iterations=1)

    gc_mask = np.full(roi_img.shape[:2], cv2.GC_BGD, dtype=np.uint8)
    gc_mask[roi_allowed > 0] = cv2.GC_PR_BGD
    gc_mask[roi_ws_mask > 0] = cv2.GC_PR_FGD

    # Bileşenin merkez çekirdeğini kesin ön plan yap
    eroded_fg = cv2.erode(roi_ws_mask, k7, iterations=2)
    if np.count_nonzero(eroded_fg) > 0:
        gc_mask[eroded_fg > 0] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(roi_img, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)

    nut_mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    # Komşu nesnelerin girmesini kesinlikle önlemek için izin verilen bölgeyle kesiştir
    nut_mask = cv2.bitwise_and(nut_mask, roi_allowed)

    cnts, _ = cv2.findContours(nut_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        nut_mask = roi_ws_mask
        cnts, _ = cv2.findContours(nut_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    main_cnt = max(cnts, key=cv2.contourArea)
    clean_mask = np.zeros_like(nut_mask)
    cv2.drawContours(clean_mask, [main_cnt], -1, 255, thickness=cv2.FILLED)
    nx, ny, nw, nh = cv2.boundingRect(main_cnt)

    # İzole fındığı eğitim ölçeğine (en uzun kenar = target_max_dim ~ 148 px) göre orantılı ölçekle
    scale = target_max_dim / max(nw, nh)
    new_w = max(1, int(round(nw * scale)))
    new_h = max(1, int(round(nh * scale)))

    nut_crop = roi_img[ny : ny + nh, nx : nx + nw]
    mask_crop = clean_mask[ny : ny + nh, nx : nx + nw]

    nut_resized = cv2.resize(nut_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    mask_resized = cv2.resize(mask_crop, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    # 224x224 nötr açık tuval üzerine ortala
    canvas = np.full((224, 224, 3), (185, 195, 205), dtype=np.uint8)
    ox = (224 - new_w) // 2
    oy = (224 - new_h) // 2

    m_bool = mask_resized > 0
    canvas[oy : oy + new_h, ox : ox + new_w][m_bool] = nut_resized[m_bool]
    return canvas


def evaluate_baseline_12(image, boxes, model, feature_cols):
    """Referans: Mevcut %12 kenar paylı kırpma yöntemi."""
    img_h, img_w, _ = image.shape
    rows = []
    crops = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, (x, y, w, h) in enumerate(boxes, start=1):
            px, py = max(6, int(w * 0.12)), max(6, int(h * 0.12))
            crop = image[max(0, y - py) : min(img_h, y + h + py), max(0, x - px) : min(img_w, x + w + px)]
            crop_224 = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
            crops.append(crop_224)
            tmp_p = os.path.join(tmp_dir, f"b_{idx}.png")
            cv2.imwrite(tmp_p, crop_224)
            feats = extract_features_for_image(tmp_p)
            X_in = pd.DataFrame([feats])[feature_cols]
            pred = int(model.predict(X_in)[0])
            probs = model.predict_proba(X_in)[0]
            rows.append({"idx": idx, "pred": pred, "p0": float(probs[0]), "p1": float(probs[1]), **feats})
    return pd.DataFrame(rows), crops


def evaluate_isolated_canvas(image, items, model, feature_cols):
    """Yeni yöntem: İzole edilmiş + ölçeklenmiş 224x224 tuval."""
    rows = []
    canvases = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, (box, comp_mask) in enumerate(items, start=1):
            canvas = build_isolated_canvas(image, box, comp_mask, target_max_dim=148)
            canvases.append(canvas)
            tmp_p = os.path.join(tmp_dir, f"iso_{idx}.png")
            cv2.imwrite(tmp_p, canvas)
            feats = extract_features_for_image(tmp_p)
            X_in = pd.DataFrame([feats])[feature_cols]
            pred = int(model.predict(X_in)[0])
            probs = model.predict_proba(X_in)[0]
            rows.append({"idx": idx, "pred": pred, "p0": float(probs[0]), "p1": float(probs[1]), **feats})
    return pd.DataFrame(rows), canvases


def main():
    out_dir = os.path.join("data", "domain_shift_deneyi")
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
    tr_mean = train_df[compare_cols].mean()
    tr_std = train_df[compare_cols].std()

    # 1. Bilinen etiketli multi_nut_test.jpg
    multi_path = os.path.join("data", "kirpma_deneyi", "multi_nut_test.jpg")
    true_labels = [0, 1, 1, 0]
    img_m = cv2.imread(multi_path)
    boxes_m = detect_separated_nuts(img_m)
    items_m = detect_watershed_components(img_m)

    base_m, base_crops_m = evaluate_baseline_12(img_m, boxes_m, model, feature_cols)
    iso_m, iso_crops_m = evaluate_isolated_canvas(img_m, items_m, model, feature_cols)

    # 2. Gerçek fotoğraf testimage/image6.png (etiketsiz)
    img6 = cv2.imread(os.path.join("testimage", "image6.png"))
    boxes6 = detect_separated_nuts(img6)
    items6 = detect_watershed_components(img6)

    base_6, base_crops_6 = evaluate_baseline_12(img6, boxes6, model, feature_cols)
    iso_6, iso_crops_6 = evaluate_isolated_canvas(img6, items6, model, feature_cols)

    # Görsel karşılaştırma şeritlerini kaydet (üst: %12 kırpma, alt: izole 224x224 tuval)
    cv2.imwrite(
        os.path.join(out_dir, "karsilastirma_multi_nut.png"),
        np.vstack([np.hstack(base_crops_m), np.hstack(iso_crops_m)]),
    )
    cv2.imwrite(
        os.path.join(out_dir, "karsilastirma_image6.png"),
        np.vstack([np.hstack(base_crops_6), np.hstack(iso_crops_6)]),
    )

    print("=== 1. Bilinen Etiketli Çoklu Test (multi_nut_test.jpg, 4 Fındık) ===")
    base_acc = (base_m["pred"].to_numpy() == np.array(true_labels)).sum()
    iso_acc = (iso_m["pred"].to_numpy() == np.array(true_labels)).sum()
    print(f"Referans %12 Kırpma Doğru Sayısı: {base_acc}/4")
    print(f"Yeni İzole Tuval Doğru Sayısı   : {iso_acc}/4")
    for i, tl in enumerate(true_labels):
        print(
            f"  Fındık #{i+1} (Gerçek={tl}): "
            f"%12 Kırpma -> {base_m.loc[i, 'pred']} (P_S={base_m.loc[i, 'p0']:.3f}, P_H={base_m.loc[i, 'p1']:.3f}) | "
            f"İzole Tuval -> {iso_m.loc[i, 'pred']} (P_S={iso_m.loc[i, 'p0']:.3f}, P_H={iso_m.loc[i, 'p1']:.3f})"
        )

    print("\n=== 2. Özellik Dağılımı Karşılaştırması (Eğitim Ortalamasına Göre) ===")
    base_all = pd.concat([base_m[compare_cols], base_6[compare_cols]], ignore_index=True)
    iso_all = pd.concat([iso_m[compare_cols], iso_6[compare_cols]], ignore_index=True)
    base_z = np.abs((base_all - tr_mean) / tr_std).mean().mean()
    iso_z = np.abs((iso_all - tr_mean) / tr_std).mean().mean()
    print(f"Ortalama Z-Uzaklığı -> Referans %12: {base_z:.3f} | Yeni İzole Tuval: {iso_z:.3f}")
    print(f"Ortalama Alan (Eğitim: {tr_mean['findik_alani_px2']:.0f}) -> %12: {base_all['findik_alani_px2'].mean():.0f} | İzole: {iso_all['findik_alani_px2'].mean():.0f}")
    print(f"Maske Oranı (Eğitim: %{tr_mean['maske_orani_yuzde']:.2f}) -> %12: %{base_all['maske_orani_yuzde'].mean():.2f} | İzole: %{iso_all['maske_orani_yuzde'].mean():.2f}")

    print("\n=== 3. image6.png Tahminleri (Etiketsiz) ===")
    for i in range(len(iso_6)):
        print(
            f"  image6 #{i+1}: "
            f"%12 -> {'S' if base_6.loc[i, 'pred']==0 else 'H'} ({max(base_6.loc[i, 'p0'], base_6.loc[i, 'p1']):.3f}) | "
            f"İzole -> {'S' if iso_6.loc[i, 'pred']==0 else 'H'} ({max(iso_6.loc[i, 'p0'], iso_6.loc[i, 'p1']):.3f})"
        )


if __name__ == "__main__":
    main()
