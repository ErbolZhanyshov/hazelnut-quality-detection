import csv
import os
import cv2
import numpy as np


def segment_and_extract_grabcut(image):
    """GrabCut ile fındığı arka plandan ayırır ve geometrik/renk özelliklerini çıkarır."""
    height, width, _ = image.shape
    total_pixels = width * height

    # 1. GrabCut başlangıç maskesi, modelleri ve %8 kenar boşluklu dikdörtgen
    gc_mask = np.zeros((height, width), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    margin_x = max(5, int(width * 0.08))
    margin_y = max(5, int(height * 0.08))
    rect = (margin_x, margin_y, width - 2 * margin_x, height - 2 * margin_y)

    # 2. GrabCut algoritmasını 5 iterasyon çalıştır
    cv2.grabCut(
        image, gc_mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT
    )

    # Ön plan (1) ve olası ön plan (3) piksellerini beyaz (255), arka planı siyah (0) yap
    binary_mask = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    # Küçük gürültü noktalarını temizle
    kernel_3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel_3)

    # 3. Dış konturları bul ve en büyük nesneyi seç
    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    final_mask = np.zeros((height, width), dtype=np.uint8)

    if len(contours) == 0:
        return None

    hazelnut_contour = max(contours, key=cv2.contourArea)
    cv2.drawContours(
        final_mask, [hazelnut_contour], -1, 255, thickness=cv2.FILLED
    )

    # 4. Geometrik özellikleri piksel biriminde hesapla
    area = cv2.contourArea(hazelnut_contour)
    perimeter = cv2.arcLength(hazelnut_contour, True)
    _, _, rect_width, rect_height = cv2.boundingRect(hazelnut_contour)

    if rect_height == 0 or area == 0:
        return None

    aspect_ratio = rect_width / rect_height
    mask_ratio = (np.count_nonzero(final_mask) / total_pixels) * 100.0

    # 5. Yalnızca fındık maskesi içerisinden ortalama BGR değerlerini hesapla
    mean_b, mean_g, mean_r, _ = cv2.mean(image, mask=final_mask)

    # 6. Başarısız veya şüpheli segmentasyonları işaretle
    # Not: Bu bayraklar gerçek doğruluk oranı değil, alan ve oran tabanlı ön uyarıdır
    if mask_ratio < 5.0:
        status = "supheli_kucuk_alan"
    elif mask_ratio > 85.0:
        status = "supheli_buyuk_alan"
    elif aspect_ratio < 0.45 or aspect_ratio > 2.2:
        status = "supheli_en_boy_orani"
    else:
        status = "normal"

    segmented_img = cv2.bitwise_and(image, image, mask=final_mask)

    return {
        "mask": final_mask,
        "segmented": segmented_img,
        "goruntu_genisligi_px": width,
        "goruntu_yuksekligi_px": height,
        "findik_alani_px2": round(area, 2),
        "findik_cevresi_px": round(perimeter, 2),
        "dikdortgen_genisligi_px": rect_width,
        "dikdortgen_yuksekligi_px": rect_height,
        "en_boy_orani": round(aspect_ratio, 4),
        "maske_orani_yuzde": round(mask_ratio, 2),
        "ortalama_b": round(mean_b, 2),
        "ortalama_g": round(mean_g, 2),
        "ortalama_r": round(mean_r, 2),
        "segmentasyon_durumu": status,
    }


def main():
    input_dir = os.path.join("nuts", "quality_nuts")
    sample_list_path = os.path.join("data", "rastgele_100_fotograf.txt")
    output_csv = os.path.join("data", "grabcut_ozellikleri.csv")

    if not os.path.isfile(sample_list_path):
        print(f"Hata: Sabit test listesi '{sample_list_path}' bulunamadı!")
        return

    with open(sample_list_path, "r", encoding="utf-8") as f:
        sample_files = [line.strip() for line in f if line.strip()]

    columns = [
        "dosya_adi",
        "goruntu_genisligi_px",
        "goruntu_yuksekligi_px",
        "findik_alani_px2",
        "findik_cevresi_px",
        "dikdortgen_genisligi_px",
        "dikdortgen_yuksekligi_px",
        "en_boy_orani",
        "maske_orani_yuzde",
        "ortalama_b",
        "ortalama_g",
        "ortalama_r",
        "segmentasyon_durumu",
    ]

    processed_count = 0
    failed_count = 0
    suspicious_count = 0
    visual_strips = []

    with open(output_csv, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()

        for idx, filename in enumerate(sample_files):
            img_path = os.path.join(input_dir, filename)
            image = cv2.imread(img_path)

            if image is None:
                failed_count += 1
                continue

            res = segment_and_extract_grabcut(image)
            if res is None:
                failed_count += 1
                continue

            if res["segmentasyon_durumu"] != "normal":
                suspicious_count += 1

            writer.writerow(
                {
                    "dosya_adi": filename,
                    "goruntu_genisligi_px": res["goruntu_genisligi_px"],
                    "goruntu_yuksekligi_px": res["goruntu_yuksekligi_px"],
                    "findik_alani_px2": res["findik_alani_px2"],
                    "findik_cevresi_px": res["findik_cevresi_px"],
                    "dikdortgen_genisligi_px": res["dikdortgen_genisligi_px"],
                    "dikdortgen_yuksekligi_px": res["dikdortgen_yuksekligi_px"],
                    "en_boy_orani": res["en_boy_orani"],
                    "maske_orani_yuzde": res["maske_orani_yuzde"],
                    "ortalama_b": res["ortalama_b"],
                    "ortalama_g": res["ortalama_g"],
                    "ortalama_r": res["ortalama_r"],
                    "segmentasyon_durumu": res["segmentasyon_durumu"],
                }
            )
            processed_count += 1

            # İlk 10 örneği görsel inceleme için yan yana (Orijinal | Maske | Sonuç) hazırla
            if len(visual_strips) < 10:
                mask_bgr = cv2.cvtColor(res["mask"], cv2.COLOR_GRAY2BGR)
                strip = np.hstack([image, mask_bgr, res["segmented"]])
                cv2.putText(
                    strip,
                    f"{len(visual_strips) + 1}. {filename} ({res['segmentasyon_durumu']})",
                    (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1,
                )
                visual_strips.append(strip)

    print("=== GrabCut Ana Segmentasyon Özeti ===")
    print("Kullanılan sabit liste:", sample_list_path)
    print("İşlenen toplam fotoğraf sayısı:", processed_count)
    print("Okunamayan / tamamen başarısız fotoğraf sayısı:", failed_count)
    print("Şüpheli işaretlenen (alan/oran uyarılı) fotoğraf sayısı:", suspicious_count)
    print("Kaydedilen CSV dosyası:", output_csv)
    print("CSV sütunları:", ", ".join(columns))

    # 10 örneği yan yana (5'erlik 2 pencerede) göster
    if len(visual_strips) >= 10:
        grid_1 = np.vstack(visual_strips[:5])
        grid_2 = np.vstack(visual_strips[5:10])
        cv2.imshow("GrabCut Ornekleri 1-5 (Orijinal | Maske | Sonuc)", grid_1)
        cv2.imshow("GrabCut Ornekleri 6-10 (Orijinal | Maske | Sonuc)", grid_2)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
