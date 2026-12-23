from concurrent.futures import ProcessPoolExecutor
import os
import time
import cv2
import numpy as np
import pandas as pd
from domain_shift_deneyi import detect_watershed_components
from tek_kamera_maskeli_ozellik_cikarimi import (
    compute_masked_glcm_props,
    get_grabcut_mask_and_bbox,
)


def compute_local_defect_features(image, hull_mask):
    """Convex Hull maskesi içinde koyu bölge, black-hat çatlak ve yerel doku özelliklerini çıkarır."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hull_area = float(np.count_nonzero(hull_mask))
    if hull_area == 0:
        return None

    # Dış kenar gölgelerini ve kabuk sınır çizgisini dışlamak için iç bölge maskesi (4px aşındırma)
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    interior_mask = cv2.erode(hull_mask, k_erode, iterations=1)
    if np.count_nonzero(interior_mask) < 50:
        interior_mask = hull_mask

    interior_bool = interior_mask > 0

    # 1. Koyu bölge / delik analizi (yerel parlaklık farkı + mutlak koyuluk)
    # Doğal koyu kabuklu fındıklarda tüm kabuk koyu olsa bile yerel delik/leke çevresinden çok daha koyudur
    local_bg = cv2.GaussianBlur(gray, (31, 31), 0)
    dark_diff = local_bg.astype(np.int16) - gray.astype(np.int16)
    dark_mask = np.where((dark_diff > 32) & (gray < 85) & interior_bool, 255, 0).astype(np.uint8)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, k3, iterations=1)

    dark_cnts, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_dark = [c for c in dark_cnts if cv2.contourArea(c) >= 12.0]
    dark_areas = [cv2.contourArea(c) for c in valid_dark]
    dark_total_area = float(sum(dark_areas))
    dark_count = len(valid_dark)
    dark_max_area = float(max(dark_areas)) if dark_areas else 0.0
    dark_ratio = (dark_total_area / hull_area) * 100.0

    # 2. Çatlak analizi (Black-Hat morfolojik dönüşümü)
    k_bh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k_bh)
    bh_vals = blackhat[interior_bool].astype(np.float64)
    bh_mean = float(bh_vals.mean())
    bh_p95 = float(np.percentile(bh_vals, 95))

    crack_mask = np.where((blackhat > 28) & interior_bool, 255, 0).astype(np.uint8)
    crack_cnts, _ = cv2.findContours(crack_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Çok küçük gürültüleri ele; ince uzun veya belirgin adayları tut
    valid_cracks = []
    crack_total_len = 0.0
    for c in crack_cnts:
        area = cv2.contourArea(c)
        perim = cv2.arcLength(c, True)
        if area >= 15.0 or perim >= 25.0:
            valid_cracks.append(c)
            crack_total_len += perim / 2.0

    # 3. Convex Hull içi yerel doku (GLCM)
    x, y, w, h = cv2.boundingRect(hull_mask)
    roi_gray = gray[y : y + h, x : x + w]
    roi_mask = (hull_mask > 0)[y : y + h, x : x + w]
    glcm_props = compute_masked_glcm_props(roi_gray, roi_mask, levels=64)
    if glcm_props is None:
        return None

    return {
        "features": {
            "koyu_bolge_sayisi": dark_count,
            "koyu_bolge_alani_px2": round(dark_total_area, 2),
            "koyu_bolge_orani_pct": round(dark_ratio, 4),
            "en_buyuk_koyu_px2": round(dark_max_area, 2),
            "blackhat_ort": round(bh_mean, 4),
            "blackhat_p95": round(bh_p95, 4),
            "catlak_sayisi": len(valid_cracks),
            "catlak_uzunlugu_px": round(crack_total_len, 2),
            "hull_glcm_kontrast": round(glcm_props["glcm_kontrast"], 4),
            "hull_glcm_homojenlik": round(glcm_props["glcm_homojenlik"], 4),
        },
        "dark_cnts": valid_dark,
        "crack_cnts": valid_cracks,
    }


def process_dataset_row(row_dict):
    class_dir = os.path.join("nuts", row_dict["nut_class_name"])
    img_path = os.path.join(class_dir, row_dict["nut_image_name"])
    if not os.path.isfile(img_path) and row_dict["nut_image_name"].startswith("damaged_nuts_"):
        img_path = os.path.join(
            class_dir, row_dict["nut_image_name"].replace("damaged_nuts_", "damaged_nut_", 1)
        )

    image = cv2.imread(img_path)
    mask, _ = get_grabcut_mask_and_bbox(image)
    if mask is None:
        return None

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    main_cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(main_cnt)
    hull_mask = np.zeros_like(mask)
    cv2.drawContours(hull_mask, [hull], -1, 255, thickness=cv2.FILLED)

    res = compute_local_defect_features(image, hull_mask)
    if res is None:
        return None

    return {
        "nut_id": row_dict["nut_id"],
        "etiket": row_dict["etiket"],
        "nut_image_name": row_dict["nut_image_name"],
        **res["features"],
    }


def cohens_d(s0, s1):
    n0, n1 = len(s0), len(s1)
    if n0 < 2 or n1 < 2:
        return 0.0
    pooled = np.sqrt((s0.var(ddof=1) + s1.var(ddof=1)) / 2.0)
    return float((s1.mean() - s0.mean()) / pooled) if pooled > 0 else 0.0


def summarize_split(name, df, feat_cols):
    print(f"\n=== {name} Kümesi (Sağlam={int((df['etiket']==0).sum())}, Hasarlı={int((df['etiket']==1).sum())}) ===")
    g0 = df[df["etiket"] == 0]
    g1 = df[df["etiket"] == 1]
    for col in feat_cols:
        d = cohens_d(g0[col], g1[col])
        print(
            f"  {col:23s} | Sağlam: {g0[col].mean():7.3f}±{g0[col].std():6.3f} | "
            f"Hasarlı: {g1[col].mean():7.3f}±{g1[col].std():6.3f} | Cohen_d={d:+.3f}"
        )


def draw_defect_overlay(image, hull_mask, dark_cnts, crack_cnts, title):
    vis = image.copy()
    hull_cnts, _ = cv2.findContours(hull_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, hull_cnts, -1, (0, 255, 0), 1)
    cv2.drawContours(vis, dark_cnts, -1, (255, 255, 0), 2)   # Camgöbeği: Koyu bölge / delik
    cv2.drawContours(vis, crack_cnts, -1, (0, 0, 255), 1)    # Kırmızı: Black-hat çatlak adayı
    cv2.putText(vis, title, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return vis


def main():
    t0 = time.perf_counter()
    out_dir = os.path.join("data", "yerel_hasar_analizi")
    os.makedirs(out_dir, exist_ok=True)

    splits = [
        ("Eğitim", "data/tek_kamera_nihai_egitim.csv"),
        ("Doğrulama", "data/tek_kamera_nihai_dogrulama.csv"),
        ("Test", "data/tek_kamera_nihai_test.csv"),
    ]

    workers = min(8, os.cpu_count() or 4)
    split_dfs = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for name, csv_p in splits:
            in_df = pd.read_csv(csv_p)
            rows = list(ex.map(process_dataset_row, in_df.to_dict("records"), chunksize=25))
            out_df = pd.DataFrame([r for r in rows if r is not None])
            split_dfs[name] = out_df

    feat_cols = [
        "koyu_bolge_sayisi",
        "koyu_bolge_alani_px2",
        "koyu_bolge_orani_pct",
        "en_buyuk_koyu_px2",
        "blackhat_ort",
        "blackhat_p95",
        "catlak_sayisi",
        "catlak_uzunlugu_px",
        "hull_glcm_kontrast",
        "hull_glcm_homojenlik",
    ]

    for name in ["Eğitim", "Doğrulama", "Test"]:
        summarize_split(name, split_dfs[name], feat_cols)

    # Görsel doğrulama 1: Veri setinden seçilen sağlam & hasarlı örnekler (yanlış pozitif kontrolü)
    sample_paths = [
        ("S_00054", "nuts/quality_nuts/quality_nuts_00054.jpg"),
        ("S_00205", "nuts/quality_nuts/quality_nuts_00205.jpg"),
        ("S_00313", "nuts/quality_nuts/quality_nuts_00313.jpg"),
        ("H_00426", "nuts/damaged_nuts/damaged_nut_00426.jpg"),
        ("H_02009", "nuts/damaged_nuts/damaged_nut_02009.jpg"),
        ("H_02763", "nuts/damaged_nuts/damaged_nut_02763.jpg"),
    ]
    sample_vis = []
    for tag, p in sample_paths:
        im = cv2.imread(p)
        mask, _ = get_grabcut_mask_and_bbox(im)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
        hmask = np.zeros_like(mask)
        cv2.drawContours(hmask, [hull], -1, 255, thickness=cv2.FILLED)
        res = compute_local_defect_features(im, hmask)
        f = res["features"]
        sample_vis.append(
            draw_defect_overlay(
                im,
                hmask,
                res["dark_cnts"],
                res["crack_cnts"],
                f"{tag} K:{f['koyu_bolge_sayisi']} C:{f['catlak_sayisi']}",
            )
        )
    cv2.imwrite(
        os.path.join(out_dir, "veri_seti_yerel_hasar_ornekleri.png"),
        np.vstack([np.hstack(sample_vis[:3]), np.hstack(sample_vis[3:])]),
    )

    # Görsel doğrulama 2: testimage/image6.png (etiketsiz, yalnızca görsel inceleme)
    img6 = cv2.imread("testimage/image6.png")
    items6 = detect_watershed_components(img6)
    img6_vis = []
    print("\n=== image6.png Yerel Hasar İncelemesi (Etiketsiz) ===")
    for idx, (box, comp_mask) in enumerate(items6, start=1):
        x, y, w, h = box
        px, py = max(6, int(w * 0.08)), max(6, int(h * 0.08))
        x1, y1 = max(0, x - px), max(0, y - py)
        x2, y2 = min(img6.shape[1], x + w + px), min(img6.shape[0], y + h + py)
        roi = img6[y1:y2, x1:x2]
        rmask = comp_mask[y1:y2, x1:x2]
        cnts, _ = cv2.findContours(rmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
        hmask = np.zeros_like(rmask)
        cv2.drawContours(hmask, [hull], -1, 255, thickness=cv2.FILLED)

        roi_224 = cv2.resize(roi, (224, 224), interpolation=cv2.INTER_AREA)
        hmask_224 = cv2.resize(hmask, (224, 224), interpolation=cv2.INTER_NEAREST)
        res = compute_local_defect_features(roi_224, hmask_224)
        f = res["features"]
        print(
            f"  image6 #{idx}: koyu_sayi={f['koyu_bolge_sayisi']}, koyu_alan={f['koyu_bolge_alani_px2']}, "
            f"catlak_sayi={f['catlak_sayisi']}, catlak_uzunluk={f['catlak_uzunlugu_px']}, "
            f"bh_p95={f['blackhat_p95']}"
        )
        img6_vis.append(
            draw_defect_overlay(
                roi_224,
                hmask_224,
                res["dark_cnts"],
                res["crack_cnts"],
                f"#{idx} K:{f['koyu_bolge_sayisi']} C:{f['catlak_sayisi']}",
            )
        )

    cv2.imwrite(os.path.join(out_dir, "image6_yerel_hasar.png"), np.hstack(img6_vis))
    print(f"\nToplam süre: {time.perf_counter() - t0:.1f} saniye")


if __name__ == "__main__":
    main()
