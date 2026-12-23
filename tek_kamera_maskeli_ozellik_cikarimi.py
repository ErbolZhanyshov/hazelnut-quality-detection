from concurrent.futures import ProcessPoolExecutor
import os
import time
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycoprops, local_binary_pattern


def get_grabcut_mask_and_bbox(image):
    """Mevcut GrabCut yöntemiyle fındık maskesini ve sınırlayıcı dikdörtgenini döndürür."""
    height, width, _ = image.shape
    gc_mask = np.zeros((height, width), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    margin_x = max(5, int(width * 0.08))
    margin_y = max(5, int(height * 0.08))
    rect = (margin_x, margin_y, width - 2 * margin_x, height - 2 * margin_y)

    cv2.grabCut(
        image, gc_mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT
    )

    binary_mask = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    kernel_3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel_3)

    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if len(contours) == 0:
        return None, None

    hazelnut_contour = max(contours, key=cv2.contourArea)
    final_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(
        final_mask, [hazelnut_contour], -1, 255, thickness=cv2.FILLED
    )

    if np.count_nonzero(final_mask) == 0:
        return None, None

    bbox = cv2.boundingRect(hazelnut_contour)
    return final_mask, bbox


def compute_masked_glcm_props(roi_gray, roi_mask, levels=64):
    """Yalnızca her iki ucu da geçerli fındık maskesi içindeki piksel çiftleriyle GLCM hesaplar."""
    roi_q = (roi_gray // (256 // levels)).astype(np.int32)
    h, w = roi_q.shape
    distances = [1, 2]
    # 0°, 45°, 90°, 135° yönleri için (dy, dx) birim vektörleri
    directions = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]

    glcm_4d = np.zeros(
        (levels, levels, len(distances), len(directions)), dtype=np.float64
    )
    valid_matrix_count = 0

    for d_idx, d in enumerate(distances):
        for a_idx, (uy, ux) in enumerate(directions):
            dy, dx = uy * d, ux * d

            y1_start = max(0, -dy)
            y1_end = min(h, h - dy)
            x1_start = max(0, -dx)
            x1_end = min(w, w - dx)

            if y1_end <= y1_start or x1_end <= x1_start:
                continue

            y2_start, y2_end = y1_start + dy, y1_end + dy
            x2_start, x2_end = x1_start + dx, x1_end + dx

            m1 = roi_mask[y1_start:y1_end, x1_start:x1_end]
            m2 = roi_mask[y2_start:y2_end, x2_start:x2_end]
            both_valid = m1 & m2

            if not np.any(both_valid):
                continue

            v1 = roi_q[y1_start:y1_end, x1_start:x1_end][both_valid]
            v2 = roi_q[y2_start:y2_end, x2_start:x2_end][both_valid]

            counts = np.bincount(
                v1 * levels + v2, minlength=levels * levels
            ).reshape(levels, levels)
            sym = (counts + counts.T).astype(np.float64)
            total = sym.sum()
            if total > 0:
                glcm_4d[:, :, d_idx, a_idx] = sym / total
                valid_matrix_count += 1

    if valid_matrix_count == 0:
        return None

    return {
        "glcm_kontrast": float(graycoprops(glcm_4d, "contrast").mean()),
        "glcm_homojenlik": float(graycoprops(glcm_4d, "homogeneity").mean()),
        "glcm_enerji": float(graycoprops(glcm_4d, "energy").mean()),
        "glcm_korelasyon": float(graycoprops(glcm_4d, "correlation").mean()),
    }


def extract_masked_features_row(row_dict):
    """Mevcut satırı koruyarak tüm özellikleri yalnızca geçerli maske piksellerinden çıkarır."""
    class_dir = os.path.join("nuts", row_dict["nut_class_name"])
    img_path = os.path.join(class_dir, row_dict["nut_image_name"])
    if not os.path.isfile(img_path) and row_dict["nut_image_name"].startswith("damaged_nuts_"):
        alt_name = row_dict["nut_image_name"].replace("damaged_nuts_", "damaged_nut_", 1)
        alt_path = os.path.join(class_dir, alt_name)
        if os.path.isfile(alt_path):
            img_path = alt_path

    image = cv2.imread(img_path)
    if image is None:
        return {"ok": False, "reason": "goruntu_okunamadi", "row": row_dict}

    mask, bbox = get_grabcut_mask_and_bbox(image)
    if mask is None:
        return {"ok": False, "reason": "gecersiz_veya_bos_maske", "row": row_dict}

    mask_bool = mask > 0

    # 1. HSV istatistikleri (yalnızca geçerli maske pikselleri; H kanalı 0-179 dairesel)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_vals = hsv[:, :, 0][mask_bool].astype(np.float64)
    s_vals = hsv[:, :, 1][mask_bool].astype(np.float64)
    v_vals = hsv[:, :, 2][mask_bool].astype(np.float64)

    theta = h_vals * (2.0 * np.pi / 180.0)
    sin_mean = float(np.mean(np.sin(theta)))
    cos_mean = float(np.mean(np.cos(theta)))
    R = float(np.hypot(sin_mean, cos_mean))
    if R < 1e-12:
        # R sıfıra çok yakınsa dairesel ortalama tanımsızdır; güvenli varsayılan 0.0 atanır
        h_circ_ort = 0.0
    else:
        circ_angle = float(np.arctan2(sin_mean, cos_mean) % (2.0 * np.pi))
        h_circ_ort = float(circ_angle * (180.0 / (2.0 * np.pi)))
    h_circ_std = float(np.sqrt(max(0.0, -2.0 * np.log(max(R, 1e-12)))))

    # 2. LBP doku özellikleri (histogram yalnızca geçerli maske piksellerinden)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_masked = lbp[mask_bool]
    lbp_hist, _ = np.histogram(lbp_masked, bins=np.arange(0, 11), range=(0, 10))
    lbp_hist = lbp_hist.astype(np.float64)
    if lbp_hist.sum() > 0:
        lbp_hist /= lbp_hist.sum()

    # 3. Maskeli GLCM (yalnızca her iki ucu da maske içindeki komşuluklar)
    x, y, w, h = bbox
    roi_gray = gray[y : y + h, x : x + w]
    roi_mask = mask_bool[y : y + h, x : x + w]
    glcm_props = compute_masked_glcm_props(roi_gray, roi_mask, levels=64)
    if glcm_props is None:
        return {"ok": False, "reason": "glcm_gecerli_komsu_yok", "row": row_dict}

    new_features = {
        "hsv_h_ort": round(h_circ_ort, 4),
        "hsv_h_std": round(h_circ_std, 4),
        "hsv_s_ort": round(float(s_vals.mean()), 4),
        "hsv_s_std": round(float(s_vals.std()), 4),
        "hsv_v_ort": round(float(v_vals.mean()), 4),
        "hsv_v_std": round(float(v_vals.std()), 4),
        **{f"lbp_{i}": round(float(lbp_hist[i]), 6) for i in range(10)},
        "glcm_kontrast": round(glcm_props["glcm_kontrast"], 4),
        "glcm_homojenlik": round(glcm_props["glcm_homojenlik"], 4),
        "glcm_enerji": round(glcm_props["glcm_enerji"], 4),
        "glcm_korelasyon": round(glcm_props["glcm_korelasyon"], 4),
    }

    return {"ok": True, "data": {**row_dict, **new_features}}


def main():
    start_time = time.perf_counter()

    splits = [
        (
            "Eğitim",
            os.path.join("data", "tek_kamera_rf_egitim.csv"),
            os.path.join("data", "tek_kamera_nihai_egitim.csv"),
        ),
        (
            "Doğrulama",
            os.path.join("data", "tek_kamera_rf_dogrulama.csv"),
            os.path.join("data", "tek_kamera_nihai_dogrulama.csv"),
        ),
        (
            "Test",
            os.path.join("data", "tek_kamera_rf_test.csv"),
            os.path.join("data", "tek_kamera_nihai_test.csv"),
        ),
    ]

    workers = min(8, os.cpu_count() or 4)
    print(f"Maskeli (arka plansız) GLCM + HSV + LBP çıkarımı başlatılıyor ({workers} çekirdek)...")

    failed_records = []
    all_dfs = []

    with ProcessPoolExecutor(max_workers=workers) as executor:
        for split_name, in_csv, out_csv in splits:
            in_df = pd.read_csv(in_csv)
            rows = in_df.to_dict(orient="records")
            valid_rows = []
            for res in executor.map(extract_masked_features_row, rows, chunksize=25):
                if res["ok"]:
                    valid_rows.append(res["data"])
                else:
                    failed_records.append({"kume": split_name, **res})

            out_df = pd.DataFrame(valid_rows)
            out_df.to_csv(out_csv, index=False)
            all_dfs.append(out_df)
            print(
                f"[{split_name}] Başarılı: {len(out_df)} | "
                f"Başarısız: {len(in_df) - len(out_df)} | "
                f"Sütun: {len(out_df.columns)} -> {out_csv}"
            )

    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"\nToplam süre: {time.perf_counter() - start_time:.1f} saniye")
    print(f"Geçersiz/boş maske nedeniyle elenen örnek sayısı: {len(failed_records)}")
    print("\nMaskeli GLCM özellik aralıkları (1054 görüntü):")
    for col in ["glcm_kontrast", "glcm_homojenlik", "glcm_enerji", "glcm_korelasyon"]:
        print(f"- {col:18s}: min={combined[col].min():.4f}, max={combined[col].max():.4f}")


if __name__ == "__main__":
    main()
