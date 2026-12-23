import argparse
import os
import pickle
import tempfile
import cv2
import numpy as np
import pandas as pd
from tek_fotograf_tahmin import extract_features_for_image


def detect_separated_nuts(image):
    """LAB kroma + koyuluk maskesi ve Watershed ile ayrık fındıkları tespit eder."""
    height, width, _ = image.shape
    total_pixels = height * width

    blur = cv2.GaussianBlur(image, (7, 7), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    # Nötr gri arka plan ve yumuşak gölgeleri elemek için LAB kroma + koyu nesne maskesi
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

    # Distance Transform + Watershed ile birbirine yakın fındık maskelerini ayır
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

    boxes = []
    for label_id in range(2, num_labels + 1):
        comp_mask = np.where(markers == label_id, 255, 0).astype(np.uint8)
        cnts, _ = cv2.findContours(
            comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if cnts:
            cnt = max(cnts, key=cv2.contourArea)
            area = cv2.contourArea(cnt)
            if min_area <= area <= max_area:
                x, y, w, h = cv2.boundingRect(cnt)
                if w >= 20 and h >= 20:
                    boxes.append((x, y, w, h))

    # Soldan sağa, yukarıdan aşağıya sırala
    boxes.sort(key=lambda b: (b[1] // 50, b[0]))
    return boxes


def main():
    parser = argparse.ArgumentParser(
        description="Toplu fındık fotoğrafındaki ayrık fındıkları tespit eder ve sınıflandırır."
    )
    parser.add_argument(
        "image_path",
        help="Toplu fındık fotoğrafının dosya yolu",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=os.path.join("data", "toplu_tahmin_sonucu.png"),
        help="Sonuç görselinin kaydedileceği dosya yolu",
    )
    args = parser.parse_args()

    image = cv2.imread(args.image_path)
    if image is None:
        print(f"Hata: Fotoğraf okunamadı: {args.image_path}")
        return

    model_path = os.path.join("data", "tek_kamera_nihai_rf_model.pkl")
    if not os.path.isfile(model_path):
        print(f"Hata: Model dosyası bulunamadı: {model_path}")
        return

    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]

    boxes = detect_separated_nuts(image)
    if len(boxes) == 0:
        print("Fotoğrafta fındık tespit edilemedi!")
        return

    annotated = image.copy()
    img_h, img_w, _ = image.shape

    healthy_count = 0
    damaged_count = 0
    skipped_count = 0

    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, (x, y, w, h) in enumerate(boxes, start=1):
            # Eğitimdeki %8-12 kenar boşluğuna benzer şekilde kırpma payı ekle
            pad_x = max(6, int(w * 0.12))
            pad_y = max(6, int(h * 0.12))
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(img_w, x + w + pad_x)
            y2 = min(img_h, y + h + pad_y)

            crop = image[y1:y2, x1:x2]
            # Model 224x224 ölçeğindeki piksel özellikleriyle eğitildiği için aynı boyuta getir
            crop_resized = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)

            tmp_path = os.path.join(tmp_dir, f"nut_{idx}.png")
            cv2.imwrite(tmp_path, crop_resized)

            try:
                features = extract_features_for_image(tmp_path)
            except Exception as exc:
                print(f"Uyarı: {idx}. tespit için özellik çıkarılamadı ({exc})")
                skipped_count += 1
                continue

            X_input = pd.DataFrame([features])[feature_cols]
            pred = int(model.predict(X_input)[0])
            probs = model.predict_proba(X_input)[0]

            if pred == 0:
                healthy_count += 1
                color = (0, 255, 0)  # Yeşil: Sağlam
                label = f"#{idx} Saglam (%{probs[0] * 100:.1f})"
            else:
                damaged_count += 1
                color = (0, 0, 255)  # Kırmızı: Hasarlı
                label = f"#{idx} Hasarli (%{probs[1] * 100:.1f})"

            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            text_y = max(20, y - 8)
            cv2.putText(
                annotated,
                label,
                (x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    cv2.imwrite(args.output, annotated)

    print("=== Toplu Fındık Fotoğrafı Sınıflandırma Sonucu ===")
    print("Girdi fotoğrafı         :", args.image_path)
    print("Toplam tespit edilen    :", len(boxes))
    print("Sağlam fındık sayısı    :", healthy_count)
    print("Hasarlı fındık sayısı   :", damaged_count)
    if skipped_count > 0:
        print("Atlanan tespit sayısı   :", skipped_count)
    print("Kaydedilen sonuç görseli:", args.output)


if __name__ == "__main__":
    main()
