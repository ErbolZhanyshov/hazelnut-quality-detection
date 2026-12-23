import cv2
import numpy as np

# 1. Fındık fotoğrafını oku
image = cv2.imread("nuts/quality_nuts/quality_nuts_00001.jpg")

# Fotoğrafın başarıyla okunup okunmadığını kontrol et
if image is None:
    print("Fotoğraf bulunamadı!")
else:
    print("Fotoğraf başarıyla yüklendi.")

    # 2. Görüntü boyutlarını, renk kanallarını ve toplam piksel sayısını incele
    height, width, channels = image.shape
    print("Görüntü genişliği:", width)
    print("Görüntü yüksekliği:", height)
    print("Renk kanalı sayısı:", channels)
    print("Toplam piksel:", width * height)

    # 3. Grayscale (Gri tonlama) dönüşümü
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 4. Gaussian Blur ile gürültü azaltma
    blur_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

    # 5. Adaptive Thresholding (Uyarlanabilir Eşikleme) işlemi
    adaptive_image = cv2.adaptiveThreshold(
        blur_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21,
        5,
    )

    # 6. Contour Detection (Kontur Tespiti) - Adaptive Thresholding çıktısı üzerinden
    # RETR_TREE iç içe tüm konturları hiyerarşiyle bulur; CHAIN_APPROX_SIMPLE köşe noktalarını sadeleştirir
    contours, hierarchy = cv2.findContours(
        adaptive_image, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )

    # Bulunan toplam kontur sayısını terminale yazdır
    print("Bulunan toplam kontur sayısı:", len(contours))

    # Tüm konturları orijinal görüntünün bir kopyası üzerine yeşil renkle (BGR: 0, 255, 0) çiz
    contour_image = image.copy()
    cv2.drawContours(contour_image, contours, -1, (0, 255, 0), 1)

    # 7. En büyük konturu belirle, alanını ve çevresini hesapla
    largest_contour_image = image.copy()
    if len(contours) > 0:
        largest_contour = max(contours, key=cv2.contourArea)
        largest_area = cv2.contourArea(largest_contour)
        largest_perimeter = cv2.arcLength(largest_contour, True)

        print("En büyük konturun alanı (piksel^2):", largest_area)
        print("En büyük konturun çevresi (piksel):", round(largest_perimeter, 2))

        # En büyük konturu ayrı bir kopya üzerinde belirgin şekilde (kırmızı, kalınlık 2) çiz
        cv2.drawContours(largest_contour_image, [largest_contour], -1, (0, 0, 255), 2)
    else:
        print("Hiç kontur bulunamadı!")

    # 8. İlk aşama sonuçlarını anlaşılır isimlere sahip ayrı pencerelerde göster
    cv2.imshow("1. Orijinal Goruntu", image)
    cv2.imshow("2. Gri Tonlama (Grayscale)", gray_image)
    cv2.imshow("3. Gaussian Blur", blur_image)
    cv2.imshow("4. Adaptive Thresholding", adaptive_image)
    cv2.imshow("5. Tum Konturlar (Yesil)", contour_image)
    cv2.imshow("6. En Buyuk Kontur", largest_contour_image)

    # =========================================================================
    # YENİ SEGMENTASYON DENEMELERİ (Arka plan gürültüsünü azaltma karşılaştırması)
    # =========================================================================

    # 9. Ters Adaptive Thresholding (THRESH_BINARY_INV)
    # Koyu fındık kabuğu kenarlarını beyaz (255), açık renkli arka planı siyah (0) yapmayı hedefler
    adaptive_inv = cv2.adaptiveThreshold(
        blur_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21,
        5,
    )

    # 10. Otsu Thresholding (THRESH_BINARY_INV + THRESH_OTSU)
    # Görüntü histogramına göre tek bir global eşik değeri otomatik olarak hesaplar
    otsu_threshold_val, otsu_inv = cv2.threshold(
        blur_image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    print("\n--- Yeni Segmentasyon Denemeleri ---")
    print("Otsu otomatik eşik değeri:", otsu_threshold_val)

    # Morfolojik işlemler için 5x5 elips yapısal eleman (kernel) oluştur
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # 11. Morfolojik Açma (Morphological Opening = Aşındırma + Genişletme)
    # Arka plandaki küçük beyaz gürültü noktalarını temizlemek için kullanılır
    morph_open = cv2.morphologyEx(adaptive_inv, cv2.MORPH_OPEN, kernel)

    # 12. Morfolojik Kapama (Morphological Closing = Genişletme + Aşındırma)
    # Nesne üzerindeki küçük siyah boşlukları ve kopuklukları doldurmak için kullanılır
    morph_close = cv2.morphologyEx(adaptive_inv, cv2.MORPH_CLOSE, kernel)

    # 13. Uygun sonuç veren yöntem (Ters Adaptive Thresholding) üzerinde kontur tespiti
    # Not: Otsu global ışık/gölge değişiminden etkilendiği, 5x5 Opening ise fındık halkasını
    # kopardığı için sınırları en iyi koruyan adaptive_inv çıktısı üzerinde kontur aranır
    seg_contours, _ = cv2.findContours(
        adaptive_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    print("Ters Adaptive Thresholding dış kontur sayısı:", len(seg_contours))

    seg_contour_image = image.copy()
    cv2.drawContours(seg_contour_image, seg_contours, -1, (0, 255, 0), 1)

    if len(seg_contours) > 0:
        seg_largest_contour = max(seg_contours, key=cv2.contourArea)
        seg_largest_area = cv2.contourArea(seg_largest_contour)
        seg_largest_perimeter = cv2.arcLength(seg_largest_contour, True)

        print(
            "Ters Adaptive en büyük kontur alanı (piksel^2):", seg_largest_area
        )
        print(
            "Ters Adaptive en büyük kontur çevresi (piksel):",
            round(seg_largest_perimeter, 2),
        )

        # En büyük konturu kırmızı renkle vurgula (görsel doğrulama gerektirir)
        cv2.drawContours(
            seg_contour_image, [seg_largest_contour], -1, (0, 0, 255), 2
        )

    # Yeni deneme sonuçlarını ayrı pencerelerde göster
    cv2.imshow("7. Adaptive Thresholding (BINARY_INV)", adaptive_inv)
    cv2.imshow("8. Otsu Thresholding (BINARY_INV)", otsu_inv)
    cv2.imshow("9. Morfolojik Acma (Opening)", morph_open)
    cv2.imshow("10. Morfolojik Kapama (Closing)", morph_close)
    cv2.imshow("11. Uygun Yontem Kontur (Adaptive INV)", seg_contour_image)

    # =========================================================================
    # TAM FINDIK MASKESİ VE ARKA PLAN KALDIRMA (İç açık bölge dahil)
    # =========================================================================

    # 14. Küçük (3x3) çekirdekle morfolojik kapama:
    # 5x5 kapama sağdaki arka plan gürültüsünü fındığa birleştirdiği için 3x3 kullanılır
    kernel_3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    adaptive_close_3 = cv2.morphologyEx(adaptive_inv, cv2.MORPH_CLOSE, kernel_3)

    # Kapama sonrası dış konturları bul
    mask_contours, _ = cv2.findContours(
        adaptive_close_3, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Siyah (0) bir maske oluştur ve en büyük konturun içini tamamen beyaz (255) doldur
    # Böylece fındığın içindeki açık renkli bölge de maskeye dahil edilir
    hazelnut_mask = np.zeros_like(gray_image)
    if len(mask_contours) > 0:
        target_contour = max(mask_contours, key=cv2.contourArea)
        cv2.drawContours(
            hazelnut_mask, [target_contour], -1, 255, thickness=cv2.FILLED
        )

        # Tekil nesne maskesi üzerinde 9x9 kapama ile iç/kenar kopukluklarını birleştir
        # (Arka plan artık siyah olduğu için bu işlem arka planı maskeye çekmez)
        kernel_9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        hazelnut_mask = cv2.morphologyEx(hazelnut_mask, cv2.MORPH_CLOSE, kernel_9)

        # Kenarlardaki 1-2 piksellik ince çıkıntıları 3x3 açma ile yumuşat
        hazelnut_mask = cv2.morphologyEx(hazelnut_mask, cv2.MORPH_OPEN, kernel_3)

    # 15. Oluşturulan maskeyi orijinal görüntü üzerine uygula (arka plan siyah kalır)
    segmented_hazelnut = cv2.bitwise_and(image, image, mask=hazelnut_mask)

    print("\n--- Tam Fındık Maskesi ---")
    print("Maske beyaz piksel sayısı (fındık alanı):", np.count_nonzero(hazelnut_mask))

    # Maske ve arka planı kaldırılmış fındığı ayrı pencerelerde göster
    cv2.imshow("12. Findik Maskesi (Tam)", hazelnut_mask)
    cv2.imshow("13. Arka Plani Kaldirilmis Findik", segmented_hazelnut)

    # =========================================================================
    # FINDIK GEOMETRİK ÖZELLİKLERİNİN HESAPLANMASI (hazelnut_mask üzerinden)
    # =========================================================================

    # 16. Yalnızca oluşturulan fındık maskesinin dış konturunu bul
    final_contours, _ = cv2.findContours(
        hazelnut_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    geometry_image = image.copy()
    if len(final_contours) > 0:
        # Birden fazla kontur varsa en büyük alana sahip nesneyi (fındığı) seç
        hazelnut_contour = max(final_contours, key=cv2.contourArea)

        # 17. Alan, çevre, sınırlayıcı dikdörtgen ve en-boy oranını hesapla
        # Not: Kalibrasyon yapılmadığı için tüm uzunluklar piksel, alan piksel^2 birimindedir
        hazelnut_area = cv2.contourArea(hazelnut_contour)
        hazelnut_perimeter = cv2.arcLength(hazelnut_contour, True)
        x, y, w, h = cv2.boundingRect(hazelnut_contour)
        aspect_ratio = w / h if h > 0 else 0.0

        print("\n--- Fındık Geometrik Özellikleri (Kalibrasyonsuz Piksel Ölçümleri) ---")
        print("Maske dış kontur sayısı:", len(final_contours))
        print("Fındık alanı (piksel^2):", hazelnut_area)
        print("Fındık çevresi (piksel):", round(hazelnut_perimeter, 2))
        print("Sınırlayıcı dikdörtgen genişliği (piksel):", w)
        print("Sınırlayıcı dikdörtgen yüksekliği (piksel):", h)
        print("En-boy oranı (genişlik / yükseklik):", round(aspect_ratio, 4))

        # 18. Dış sınırı (yeşil) ve sınırlayıcı dikdörtgeni (mavi) orijinal görüntüye çiz
        cv2.drawContours(geometry_image, [hazelnut_contour], -1, (0, 255, 0), 2)
        cv2.rectangle(geometry_image, (x, y), (x + w, y + h), (255, 0, 0), 2)
    else:
        print("\nMaske üzerinde dış kontur bulunamadı!")

    # Geometrik ölçümlerin görselleştirildiği pencereyi göster
    cv2.imshow("14. Findik Geometrik Olcumleri", geometry_image)

    # Bir tuşa basılana kadar bekle ve ardından tüm pencereleri kapat
    cv2.waitKey(0)
    cv2.destroyAllWindows()
