import csv
import os
import random
import time
import cv2
import numpy as np


def segment_hsv(image):
    """HSV renk uzayında kahverengi tonlarını ve morfolojik işlemleri kullanarak fındığı ayırır."""
    start_time = time.perf_counter()
    height, width, _ = image.shape
    total_pixels = width * height

    # 1. Gürültüyü azalt ve HSV renk uzayına dönüştür
    blur = cv2.GaussianBlur(image, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    # 2. Kahverengi tonları için HSV alt ve üst sınırları
    # OpenCV'de H: [0, 179], S: [0, 255], V: [0, 255]
    lower_brown = np.array([5, 45, 20])
    upper_brown = np.array([28, 255, 230])
    raw_mask = cv2.inRange(hsv, lower_brown, upper_brown)

    # 3. Morfolojik işlemlerle gürültüyü temizle ve kopuklukları birleştir
    kernel_5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    clean_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel_5)
    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel_9)

    # 4. En büyük dış konturu bul ve içini doldur (açık renkli iç bölgeyi dahil etmek için)
    contours, _ = cv2.findContours(
        clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    final_mask = np.zeros((height, width), dtype=np.uint8)

    if len(contours) > 0:
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(
            final_mask, [largest_contour], -1, 255, thickness=cv2.FILLED
        )
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
    else:
        area = 0.0
        perimeter = 0.0

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    mask_ratio = (np.count_nonzero(final_mask) / total_pixels) * 100.0

    if area == 0.0 or mask_ratio < 5.0:
        status = "basarisiz_veya_kucuk"
    elif mask_ratio > 85.0:
        status = "supheli_buyuk"
    else:
        status = "normal"

    result_img = cv2.bitwise_and(image, image, mask=final_mask)
    return {
        "mask": final_mask,
        "result": result_img,
        "area_px2": round(area, 2),
        "perimeter_px": round(perimeter, 2),
        "mask_ratio_pct": round(mask_ratio, 2),
        "time_ms": round(elapsed_ms, 2),
        "status": status,
    }


def segment_grabcut(image):
    """GrabCut algoritması ile görüntü merkezindeki dikdörtgenden fındığı ayırır."""
    start_time = time.perf_counter()
    height, width, _ = image.shape
    total_pixels = width * height

    # 1. GrabCut için başlangıç maskesi, arka plan/ön plan modelleri ve dikdörtgen
    gc_mask = np.zeros((height, width), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    # Görüntü kenarlarından %8 içeride başlangıç dikdörtgeni belirle
    margin_x = max(5, int(width * 0.08))
    margin_y = max(5, int(height * 0.08))
    rect = (margin_x, margin_y, width - 2 * margin_x, height - 2 * margin_y)

    # 2. GrabCut algoritmasını 5 iterasyon çalıştır
    cv2.grabCut(
        image, gc_mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT
    )

    # Ön plan (1) ve olası ön plan (3) piksellerini 255, diğerlerini 0 yap
    binary_mask = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    # Küçük gürültüleri temizle ve en büyük konturu seç
    kernel_3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel_3)

    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    final_mask = np.zeros((height, width), dtype=np.uint8)

    if len(contours) > 0:
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(
            final_mask, [largest_contour], -1, 255, thickness=cv2.FILLED
        )
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
    else:
        area = 0.0
        perimeter = 0.0

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    mask_ratio = (np.count_nonzero(final_mask) / total_pixels) * 100.0

    if area == 0.0 or mask_ratio < 5.0:
        status = "basarisiz_veya_kucuk"
    elif mask_ratio > 85.0:
        status = "supheli_buyuk"
    else:
        status = "normal"

    result_img = cv2.bitwise_and(image, image, mask=final_mask)
    return {
        "mask": final_mask,
        "result": result_img,
        "area_px2": round(area, 2),
        "perimeter_px": round(perimeter, 2),
        "mask_ratio_pct": round(mask_ratio, 2),
        "time_ms": round(elapsed_ms, 2),
        "status": status,
    }


def main():
    input_dir = os.path.join("nuts", "quality_nuts")
    output_csv = os.path.join("data", "hsv_grabcut_karsilastirma.csv")
    selected_list_path = os.path.join("data", "rastgele_100_fotograf.txt")

    valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    all_images = sorted(
        f for f in os.listdir(input_dir) if f.lower().endswith(valid_extensions)
    )

    # Tekrarlanabilirlik için sabit seed ile rastgele 100 fotoğraf seç
    random.seed(42)
    sample_files = sorted(random.sample(all_images, min(100, len(all_images))))

    # Rastgele seçilen 100 fotoğrafın isimlerini kaydet
    with open(selected_list_path, "w", encoding="utf-8") as f:
        for name in sample_files:
            f.write(name + "\n")

    columns = [
        "dosya_adi",
        "hsv_alan_px2",
        "hsv_cevre_px",
        "hsv_maske_orani_yuzde",
        "hsv_sure_ms",
        "hsv_durum",
        "grabcut_alan_px2",
        "grabcut_cevre_px",
        "grabcut_maske_orani_yuzde",
        "grabcut_sure_ms",
        "grabcut_durum",
    ]

    hsv_times, gc_times = [], []
    hsv_ratios, gc_ratios = [], []
    hsv_suspect, gc_suspect = 0, 0
    first_sample = None

    with open(output_csv, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()

        for idx, filename in enumerate(sample_files):
            img_path = os.path.join(input_dir, filename)
            image = cv2.imread(img_path)
            if image is None:
                continue

            hsv_res = segment_hsv(image)
            gc_res = segment_grabcut(image)

            hsv_times.append(hsv_res["time_ms"])
            gc_times.append(gc_res["time_ms"])
            hsv_ratios.append(hsv_res["mask_ratio_pct"])
            gc_ratios.append(gc_res["mask_ratio_pct"])

            if hsv_res["status"] != "normal":
                hsv_suspect += 1
            if gc_res["status"] != "normal":
                gc_suspect += 1

            writer.writerow(
                {
                    "dosya_adi": filename,
                    "hsv_alan_px2": hsv_res["area_px2"],
                    "hsv_cevre_px": hsv_res["perimeter_px"],
                    "hsv_maske_orani_yuzde": hsv_res["mask_ratio_pct"],
                    "hsv_sure_ms": hsv_res["time_ms"],
                    "hsv_durum": hsv_res["status"],
                    "grabcut_alan_px2": gc_res["area_px2"],
                    "grabcut_cevre_px": gc_res["perimeter_px"],
                    "grabcut_maske_orani_yuzde": gc_res["mask_ratio_pct"],
                    "grabcut_sure_ms": gc_res["time_ms"],
                    "grabcut_durum": gc_res["status"],
                }
            )

            if idx == 0:
                first_sample = (filename, image, hsv_res, gc_res)

    print("=== HSV vs GrabCut Karşılaştırma (100 Rastgele Fotoğraf) ===")
    print("Seçilen dosya listesi:", selected_list_path)
    print("Karşılaştırma CSV:", output_csv)
    print(
        f"HSV -> Ortalama süre: {np.mean(hsv_times):.2f} ms | "
        f"Ortalama maske oranı: %{np.mean(hsv_ratios):.2f} | "
        f"Şüpheli/Başarısız: {hsv_suspect}/100"
    )
    print(
        f"GrabCut -> Ortalama süre: {np.mean(gc_times):.2f} ms | "
        f"Ortalama maske oranı: %{np.mean(gc_ratios):.2f} | "
        f"Şüpheli/Başarısız: {gc_suspect}/100"
    )

    # Örnek bir görüntü üzerinde HSV ve GrabCut sonuçlarını ayrı pencerelerde göster
    if first_sample is not None:
        fname, orig, h_res, g_res = first_sample
        cv2.imshow(f"1. Orijinal ({fname})", orig)
        cv2.imshow("2. HSV Maske", h_res["mask"])
        cv2.imshow("3. HSV Arka Plan Kaldirilmis", h_res["result"])
        cv2.imshow("4. GrabCut Maske", g_res["mask"])
        cv2.imshow("5. GrabCut Arka Plan Kaldirilmis", g_res["result"])
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
