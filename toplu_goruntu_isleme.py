import csv
import os
import cv2
import numpy as np


def extract_hazelnut_features(image):
    """Tek bir fındık görüntüsüne mevcut segmentasyon yöntemini uygular ve özellikleri çıkarır."""
    # Görüntü boyutlarını al (piksel)
    height, width, _ = image.shape
    total_pixels = width * height

    # 1. Gri tonlama ve Gaussian Blur (gürültü azaltma)
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

    # 2. Ters Adaptive Thresholding (THRESH_BINARY_INV)
    adaptive_inv = cv2.adaptiveThreshold(
        blur_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21,
        5,
    )

    # 3. Küçük (3x3) çekirdekle morfolojik kapama ve dış kontur tespiti
    kernel_3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    adaptive_close_3 = cv2.morphologyEx(adaptive_inv, cv2.MORPH_CLOSE, kernel_3)
    mask_contours, _ = cv2.findContours(
        adaptive_close_3, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if len(mask_contours) == 0:
        return None

    # 4. En büyük konturun içini doldurarak tam fındık maskesi oluştur
    hazelnut_mask = np.zeros_like(gray_image)
    target_contour = max(mask_contours, key=cv2.contourArea)
    cv2.drawContours(
        hazelnut_mask, [target_contour], -1, 255, thickness=cv2.FILLED
    )

    # Tekil nesne maskesi üzerinde 9x9 kapama ve 3x3 açma ile kenar/iç iyileştirme
    kernel_9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    hazelnut_mask = cv2.morphologyEx(hazelnut_mask, cv2.MORPH_CLOSE, kernel_9)
    hazelnut_mask = cv2.morphologyEx(hazelnut_mask, cv2.MORPH_OPEN, kernel_3)

    # Maskede hiç beyaz piksel kalmadıysa başarısız kabul et
    if np.count_nonzero(hazelnut_mask) == 0:
        return None

    # 5. Yalnızca oluşturulan maskenin dış konturundan geometrik ölçümleri hesapla
    final_contours, _ = cv2.findContours(
        hazelnut_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if len(final_contours) == 0:
        return None

    hazelnut_contour = max(final_contours, key=cv2.contourArea)
    hazelnut_area = cv2.contourArea(hazelnut_contour)
    hazelnut_perimeter = cv2.arcLength(hazelnut_contour, True)
    _, _, rect_width, rect_height = cv2.boundingRect(hazelnut_contour)

    if rect_height == 0 or hazelnut_area == 0:
        return None

    aspect_ratio = rect_width / rect_height

    # 6. Yalnızca fındık maskesi içerisinden ortalama BGR renk değerlerini hesapla
    mean_b, mean_g, mean_r, _ = cv2.mean(image, mask=hazelnut_mask)

    # Şüpheli/zayıf segmentasyonları gizlememek için alan oranına göre durum bayrağı ekle
    area_ratio = hazelnut_area / total_pixels
    if area_ratio < 0.05:
        segmentation_note = "supheli_kucuk"
    elif area_ratio > 0.85:
        segmentation_note = "supheli_buyuk"
    else:
        segmentation_note = "normal"

    return {
        "goruntu_genisligi_px": width,
        "goruntu_yuksekligi_px": height,
        "findik_alani_px2": round(hazelnut_area, 2),
        "findik_cevresi_px": round(hazelnut_perimeter, 2),
        "dikdortgen_genisligi_px": rect_width,
        "dikdortgen_yuksekligi_px": rect_height,
        "en_boy_orani": round(aspect_ratio, 4),
        "ortalama_b": round(mean_b, 2),
        "ortalama_g": round(mean_g, 2),
        "ortalama_r": round(mean_r, 2),
        "segmentasyon_durumu": segmentation_note,
    }


def main():
    input_dir = os.path.join("nuts", "quality_nuts")
    output_csv = os.path.join("data", "goruntu_ozellikleri.csv")

    if not os.path.isdir(input_dir):
        print(f"Hata: '{input_dir}' klasörü bulunamadı!")
        return

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    # Klasördeki dosyaları sıralı olarak listele
    all_files = sorted(os.listdir(input_dir))
    valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

    columns = [
        "dosya_adi",
        "goruntu_genisligi_px",
        "goruntu_yuksekligi_px",
        "findik_alani_px2",
        "findik_cevresi_px",
        "dikdortgen_genisligi_px",
        "dikdortgen_yuksekligi_px",
        "en_boy_orani",
        "ortalama_b",
        "ortalama_g",
        "ortalama_r",
        "segmentasyon_durumu",
    ]

    processed_count = 0
    failed_count = 0
    suspicious_small_count = 0
    suspicious_large_count = 0

    # Sonuçları CSV dosyasına yaz
    with open(output_csv, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()

        for filename in all_files:
            # Gizli sistem dosyalarını (.DS_Store vb.) veya görüntü olmayanları atla
            if not filename.lower().endswith(valid_extensions):
                continue

            file_path = os.path.join(input_dir, filename)
            image = cv2.imread(file_path)

            if image is None:
                failed_count += 1
                continue

            features = extract_hazelnut_features(image)
            if features is None:
                failed_count += 1
                continue

            if features["segmentasyon_durumu"] == "supheli_kucuk":
                suspicious_small_count += 1
            elif features["segmentasyon_durumu"] == "supheli_buyuk":
                suspicious_large_count += 1

            row = {"dosya_adi": filename, **features}
            writer.writerow(row)
            processed_count += 1

    print("--- Toplu Görüntü İşleme Tamamlandı ---")
    print("İşlenen toplam fotoğraf sayısı:", processed_count)
    print("İşlenemeyen / atlanan fotoğraf sayısı:", failed_count)
    print("Şüpheli küçük segmentasyon sayısı (alan < %5):", suspicious_small_count)
    print("Şüpheli büyük segmentasyon sayısı (alan > %85):", suspicious_large_count)
    print("Kaydedilen CSV dosyası:", output_csv)
    print("CSV sütunları:", ", ".join(columns))


if __name__ == "__main__":
    main()
