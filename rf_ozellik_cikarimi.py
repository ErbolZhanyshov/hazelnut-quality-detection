from concurrent.futures import ProcessPoolExecutor
import os
import time
import cv2
import numpy as np
import pandas as pd


def process_single_row(row_dict):
    """Tek bir CSV satırındaki görüntüyü okur, GrabCut ile ayırır ve özellikleri çıkarır."""
    img_path = os.path.join(row_dict["path_"], row_dict["nut_image_name"])
    # nuts.csv içinde 'damaged_nuts_XXXXX.jpg' yazarken diskte 'damaged_nut_XXXXX.jpg' olarak bulunuyor
    if not os.path.isfile(img_path) and row_dict["nut_image_name"].startswith("damaged_nuts_"):
        alt_name = row_dict["nut_image_name"].replace("damaged_nuts_", "damaged_nut_", 1)
        alt_path = os.path.join(row_dict["path_"], alt_name)
        if os.path.isfile(alt_path):
            img_path = alt_path

    image = cv2.imread(img_path)

    if image is None:
        return {
            "ok": False,
            "reason": "goruntu_okunamadi",
            "row": row_dict,
        }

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

    binary_mask = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    kernel_3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel_3)

    # 3. Dış konturları bul ve en büyük nesneyi seç
    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if len(contours) == 0:
        return {
            "ok": False,
            "reason": "kontur_bulunamadi",
            "row": row_dict,
        }

    hazelnut_contour = max(contours, key=cv2.contourArea)
    final_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(
        final_mask, [hazelnut_contour], -1, 255, thickness=cv2.FILLED
    )

    # 4. Geometrik özellikleri hesapla (piksel birimleriyle)
    area = cv2.contourArea(hazelnut_contour)
    perimeter = cv2.arcLength(hazelnut_contour, True)
    _, _, rect_width, rect_height = cv2.boundingRect(hazelnut_contour)

    if rect_height == 0 or area == 0:
        return {
            "ok": False,
            "reason": "sifir_alan_veya_yukseklik",
            "row": row_dict,
        }

    aspect_ratio = rect_width / rect_height
    mask_ratio = (np.count_nonzero(final_mask) / total_pixels) * 100.0

    # 5. Yalnızca fındık maskesi içerisinden ortalama BGR değerlerini hesapla
    mean_b, mean_g, mean_r, _ = cv2.mean(image, mask=final_mask)

    # Şüpheli segmentasyonları işaretle (ön uyarı bayrağı)
    if mask_ratio < 5.0:
        status = "supheli_kucuk_alan"
    elif mask_ratio > 85.0:
        status = "supheli_buyuk_alan"
    elif aspect_ratio < 0.45 or aspect_ratio > 2.2:
        status = "supheli_en_boy_orani"
    else:
        status = "normal"

    return {
        "ok": True,
        "data": {
            "nut_id": int(row_dict["nut_id"]),
            "nut_class_name": row_dict["nut_class_name"],
            "etiket": int(row_dict["etiket"]),
            "nut_image_name": row_dict["nut_image_name"],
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
        },
    }


def extract_split_features(split_name, input_csv, output_csv, executor):
    """Bir veri kümesi (eğitim/doğrulama/test) için paralel GrabCut özellik çıkarımı yapar."""
    df = pd.read_csv(input_csv)
    rows = df.to_dict(orient="records")

    success_rows = []
    failed_rows = []

    for res in executor.map(process_single_row, rows, chunksize=50):
        if res["ok"]:
            success_rows.append(res["data"])
        else:
            r = res["row"]
            failed_rows.append(
                {
                    "kume": split_name,
                    "nut_id": r["nut_id"],
                    "nut_class_name": r["nut_class_name"],
                    "etiket": r["etiket"],
                    "nut_image_name": r["nut_image_name"],
                    "neden": res["reason"],
                }
            )

    out_df = pd.DataFrame(success_rows)
    out_df.to_csv(output_csv, index=False)

    suspicious_count = (
        int((out_df["segmentasyon_durumu"] != "normal").sum())
        if len(out_df) > 0
        else 0
    )

    return out_df, failed_rows, suspicious_count


def main():
    start_time = time.perf_counter()

    splits = [
        ("egitim", os.path.join("data", "egitim_verisi.csv"), os.path.join("data", "rf_egitim_ozellikleri.csv")),
        ("dogrulama", os.path.join("data", "dogrulama_verisi.csv"), os.path.join("data", "rf_dogrulama_ozellikleri.csv")),
        ("test", os.path.join("data", "test_verisi.csv"), os.path.join("data", "rf_test_ozellikleri.csv")),
    ]

    all_failed = []
    split_dfs = {}

    workers = min(8, os.cpu_count() or 4)
    print(f"GrabCut özellik çıkarımı başlatılıyor ({workers} paralel işlemci çekirdeği)...")

    with ProcessPoolExecutor(max_workers=workers) as executor:
        for split_name, in_csv, out_csv in splits:
            out_df, failed_rows, susp_count = extract_split_features(
                split_name, in_csv, out_csv, executor
            )
            split_dfs[split_name] = out_df
            all_failed.extend(failed_rows)
            print(
                f"[{split_name.upper()}] Başarılı: {len(out_df)} | "
                f"Başarısız: {len(failed_rows)} | Şüpheli (alan/oran uyarılı): {susp_count} -> {out_csv}"
            )

    # Başarısız örnekleri kaydet (hiç yoksa bile boş başlıklı CSV oluştur)
    failed_csv = os.path.join("data", "rf_basarisiz_ornekler.csv")
    failed_cols = ["kume", "nut_id", "nut_class_name", "etiket", "nut_image_name", "neden"]
    pd.DataFrame(all_failed, columns=failed_cols).to_csv(failed_csv, index=False)

    # Etiket ve nut_id bütünlüğü doğrulaması
    for split_name, sdf in split_dfs.items():
        if len(sdf) > 0:
            q_ok = (sdf[sdf["nut_class_name"] == "quality_nuts"]["etiket"] == 0).all()
            d_ok = (sdf[sdf["nut_class_name"] == "damaged_nuts"]["etiket"] == 1).all()
            assert q_ok and d_ok, f"{split_name} kümesinde etiket eşleşme hatası!"

    e_ids = set(split_dfs["egitim"]["nut_id"]) if len(split_dfs["egitim"]) else set()
    d_ids = set(split_dfs["dogrulama"]["nut_id"]) if len(split_dfs["dogrulama"]) else set()
    t_ids = set(split_dfs["test"]["nut_id"]) if len(split_dfs["test"]) else set()

    assert len(e_ids.intersection(d_ids)) == 0, "Eğitim-Doğrulama nut_id sızıntısı!"
    assert len(e_ids.intersection(t_ids)) == 0, "Eğitim-Test nut_id sızıntısı!"
    assert len(d_ids.intersection(t_ids)) == 0, "Doğrulama-Test nut_id sızıntısı!"

    elapsed_sec = time.perf_counter() - start_time
    print(f"\nToplam süre: {elapsed_sec:.1f} saniye")
    print(f"Başarısız örnek kaydı: {failed_csv} (toplam {len(all_failed)} kayıt)")
    print("Doğrulama: Tüm kümelerde etiket eşleşmesi ve nut_id ayrımı (sızıntı = 0) doğrulandı.")


if __name__ == "__main__":
    main()
