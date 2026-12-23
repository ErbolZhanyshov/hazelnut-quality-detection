from concurrent.futures import ProcessPoolExecutor
import os
import time
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern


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
    bbox = cv2.boundingRect(hazelnut_contour)
    return final_mask, bbox


def extract_advanced_features_row(row_dict):
    """Mevcut satırı koruyarak HSV, LBP ve GLCM özelliklerini çıkarır."""
    class_dir = os.path.join("nuts", row_dict["nut_class_name"])
    img_path = os.path.join(class_dir, row_dict["nut_image_name"])
    if not os.path.isfile(img_path) and row_dict["nut_image_name"].startswith("damaged_nuts_"):
        alt_name = row_dict["nut_image_name"].replace("damaged_nuts_", "damaged_nut_", 1)
        alt_path = os.path.join(class_dir, alt_name)
        if os.path.isfile(alt_path):
            img_path = alt_path

    image = cv2.imread(img_path)
    if image is None:
        raise RuntimeError(f"Görüntü okunamadı: {img_path}")

    mask, bbox = get_grabcut_mask_and_bbox(image)
    if mask is None:
        raise RuntimeError(f"GrabCut maskesi oluşturulamadı: {img_path}")

    mask_bool = mask > 0

    # 1. HSV renk uzayından H, S ve V kanal istatistikleri (yalnızca fındık maskesi içinden)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_vals = hsv[:, :, 0][mask_bool].astype(np.float64)
    s_vals = hsv[:, :, 1][mask_bool].astype(np.float64)
    v_vals = hsv[:, :, 2][mask_bool].astype(np.float64)

    # 2. LBP (Local Binary Patterns) ile yüzey doku özellikleri (P=8, R=1, uniform -> 10 bin)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_masked = lbp[mask_bool]
    lbp_hist, _ = np.histogram(lbp_masked, bins=np.arange(0, 11), range=(0, 10))
    lbp_hist = lbp_hist.astype(np.float64)
    if lbp_hist.sum() > 0:
        lbp_hist /= lbp_hist.sum()

    # 3. GLCM ile kontrast, homojenlik, enerji ve korelasyon (fındık sınırlayıcı kutusu içinde)
    x, y, w, h = bbox
    roi_gray = gray[y : y + h, x : x + w]
    roi_quantized = (roi_gray // 4).astype(np.uint8)  # 64 gri seviye
    glcm = graycomatrix(
        roi_quantized,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=64,
        symmetric=True,
        normed=True,
    )

    glcm_contrast = float(graycoprops(glcm, "contrast").mean())
    glcm_homogeneity = float(graycoprops(glcm, "homogeneity").mean())
    glcm_energy = float(graycoprops(glcm, "energy").mean())
    glcm_correlation = float(graycoprops(glcm, "correlation").mean())

    new_features = {
        "hsv_h_ort": round(float(h_vals.mean()), 4),
        "hsv_h_std": round(float(h_vals.std()), 4),
        "hsv_s_ort": round(float(s_vals.mean()), 4),
        "hsv_s_std": round(float(s_vals.std()), 4),
        "hsv_v_ort": round(float(v_vals.mean()), 4),
        "hsv_v_std": round(float(v_vals.std()), 4),
        **{f"lbp_{i}": round(float(lbp_hist[i]), 6) for i in range(10)},
        "glcm_kontrast": round(glcm_contrast, 4),
        "glcm_homojenlik": round(glcm_homogeneity, 4),
        "glcm_enerji": round(glcm_energy, 4),
        "glcm_korelasyon": round(glcm_correlation, 4),
    }

    return {**row_dict, **new_features}


def main():
    start_time = time.perf_counter()

    splits = [
        (
            "Eğitim",
            os.path.join("data", "tek_kamera_rf_egitim.csv"),
            os.path.join("data", "tek_kamera_gelismis_egitim.csv"),
        ),
        (
            "Doğrulama",
            os.path.join("data", "tek_kamera_rf_dogrulama.csv"),
            os.path.join("data", "tek_kamera_gelismis_dogrulama.csv"),
        ),
        (
            "Test",
            os.path.join("data", "tek_kamera_rf_test.csv"),
            os.path.join("data", "tek_kamera_gelismis_test.csv"),
        ),
    ]

    new_feature_names = [
        "hsv_h_ort",
        "hsv_h_std",
        "hsv_s_ort",
        "hsv_s_std",
        "hsv_v_ort",
        "hsv_v_std",
        *[f"lbp_{i}" for i in range(10)],
        "glcm_kontrast",
        "glcm_homojenlik",
        "glcm_enerji",
        "glcm_korelasyon",
    ]

    workers = min(8, os.cpu_count() or 4)
    print(f"Gelişmiş özellik çıkarımı başlatılıyor ({workers} çekirdek)...")

    all_dfs = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for split_name, in_csv, out_csv in splits:
            in_df = pd.read_csv(in_csv)
            rows = in_df.to_dict(orient="records")
            out_rows = list(
                executor.map(extract_advanced_features_row, rows, chunksize=25)
            )
            out_df = pd.DataFrame(out_rows)
            assert len(out_df) == len(in_df), f"{split_name} satır sayısı değişti!"
            assert not out_df[new_feature_names].isna().any().any(), f"{split_name} NaN değer var!"
            out_df.to_csv(out_csv, index=False)
            all_dfs.append(out_df)
            print(f"[{split_name}] {len(out_df)} satır, {len(out_df.columns)} sütun -> {out_csv}")

    combined_df = pd.concat(all_dfs, ignore_index=True)
    print(f"\nToplam süre: {time.perf_counter() - start_time:.1f} saniye")
    print(f"\nEklenen {len(new_feature_names)} yeni özellik ve değer aralıkları (1054 görüntü):")
    for col in new_feature_names:
        print(f"- {col:18s}: min={combined_df[col].min():.4f}, max={combined_df[col].max():.4f}")


if __name__ == "__main__":
    main()
