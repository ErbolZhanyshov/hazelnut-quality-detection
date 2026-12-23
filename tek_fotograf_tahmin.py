import argparse
import os
import pickle
import cv2
import numpy as np
import pandas as pd
from skimage.feature import local_binary_pattern
from tek_kamera_maskeli_ozellik_cikarimi import (
    compute_masked_glcm_props,
    get_grabcut_mask_and_bbox,
)


def extract_features_for_image(image_path):
    """Tek bir fındık fotoğrafından eğitimdekiyle birebir aynı 29 özelliği çıkarır."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Fotoğraf okunamadı: {image_path}")

    height, width, _ = image.shape
    total_pixels = width * height

    # 1. GrabCut maskesi ve dış kontur
    mask, bbox = get_grabcut_mask_and_bbox(image)
    if mask is None:
        raise RuntimeError("Görüntüde geçerli bir GrabCut fındık maskesi oluşturulamadı.")

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        raise RuntimeError("Maske üzerinde dış kontur bulunamadı.")

    hazelnut_contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(hazelnut_contour)
    perimeter = cv2.arcLength(hazelnut_contour, True)
    x, y, w, h = bbox
    if h == 0 or area == 0:
        raise RuntimeError("Geçersiz kontur alanı veya yüksekliği.")

    aspect_ratio = w / h
    mask_ratio = (np.count_nonzero(mask) / total_pixels) * 100.0
    mean_b, mean_g, mean_r, _ = cv2.mean(image, mask=mask)

    mask_bool = mask > 0

    # 2. HSV istatistikleri (H kanalı 0-179 dairesel)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_vals = hsv[:, :, 0][mask_bool].astype(np.float64)
    s_vals = hsv[:, :, 1][mask_bool].astype(np.float64)
    v_vals = hsv[:, :, 2][mask_bool].astype(np.float64)

    theta = h_vals * (2.0 * np.pi / 180.0)
    sin_mean = float(np.mean(np.sin(theta)))
    cos_mean = float(np.mean(np.cos(theta)))
    R = float(np.hypot(sin_mean, cos_mean))
    if R < 1e-12:
        h_circ_ort = 0.0
    else:
        circ_angle = float(np.arctan2(sin_mean, cos_mean) % (2.0 * np.pi))
        h_circ_ort = float(circ_angle * (180.0 / (2.0 * np.pi)))
    h_circ_std = float(np.sqrt(max(0.0, -2.0 * np.log(max(R, 1e-12)))))

    # 3. LBP yüzey doku özellikleri (P=8, R=1, uniform)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp[mask_bool], bins=np.arange(0, 11), range=(0, 10))
    lbp_hist = lbp_hist.astype(np.float64)
    if lbp_hist.sum() > 0:
        lbp_hist /= lbp_hist.sum()

    # 4. Maskeli GLCM doku özellikleri
    roi_gray = gray[y : y + h, x : x + w]
    roi_mask = mask_bool[y : y + h, x : x + w]
    glcm_props = compute_masked_glcm_props(roi_gray, roi_mask, levels=64)
    if glcm_props is None:
        raise RuntimeError("GLCM için geçerli komşu piksel çifti bulunamadı.")

    return {
        "findik_alani_px2": round(area, 2),
        "findik_cevresi_px": round(perimeter, 2),
        "dikdortgen_genisligi_px": w,
        "dikdortgen_yuksekligi_px": h,
        "en_boy_orani": round(aspect_ratio, 4),
        "maske_orani_yuzde": round(mask_ratio, 2),
        "ortalama_b": round(mean_b, 2),
        "ortalama_g": round(mean_g, 2),
        "ortalama_r": round(mean_r, 2),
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


def main():
    parser = argparse.ArgumentParser(
        description="Tek bir fındık fotoğrafı için Sağlam/Hasarlı tahmini yapar."
    )
    parser.add_argument(
        "image_path",
        nargs="?",
        default=os.path.join("nuts", "quality_nuts", "quality_nuts_00001.jpg"),
        help="Tahmin yapılacak fındık fotoğrafının dosya yolu",
    )
    args = parser.parse_args()

    model_path = os.path.join("data", "tek_kamera_nihai_rf_model.pkl")
    if not os.path.isfile(model_path):
        print(f"Hata: Model dosyası bulunamadı: {model_path}")
        return

    with open(model_path, "rb") as f:
        bundle = pickle.load(f)

    model = bundle["model"]
    feature_cols = bundle["feature_cols"]

    features = extract_features_for_image(args.image_path)
    X_input = pd.DataFrame([features])[feature_cols]

    pred_class = int(model.predict(X_input)[0])
    probs = model.predict_proba(X_input)[0]

    class_names = {0: "Sağlam (quality_nuts)", 1: "Hasarlı (damaged_nuts)"}

    print("=== Tek Fotoğraf Fındık Sınıflandırma Sonucu ===")
    print("Fotoğraf        :", args.image_path)
    print("Tahmin Edilen   :", class_names.get(pred_class, str(pred_class)))
    print(f"Sağlam Olasılığı: %{probs[0] * 100:.2f} ({probs[0]:.4f})")
    print(f"Hasarlı Olasılığı: %{probs[1] * 100:.2f} ({probs[1]:.4f})")


if __name__ == "__main__":
    main()
