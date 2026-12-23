from concurrent.futures import ProcessPoolExecutor
import os
import time
import cv2
import numpy as np
import pandas as pd
from tek_kamera_maskeli_ozellik_cikarimi import get_grabcut_mask_and_bbox


def resolve_image_path(nut_class_name, nut_image_name):
    p = os.path.join("nuts", nut_class_name, nut_image_name)
    if not os.path.isfile(p) and nut_image_name.startswith("damaged_nuts_"):
        alt = os.path.join(
            "nuts", nut_class_name, nut_image_name.replace("damaged_nuts_", "damaged_nut_", 1)
        )
        if os.path.isfile(alt):
            return alt
    return p


def analyze_dark_candidates(image):
    """Convex Hull maskesi içindeki koyu bölge adaylarının şekil, renk farkı ve parlak-bölge yakınlığını ölçer."""
    mask, _ = get_grabcut_mask_and_bbox(image)
    if mask is None:
        return None

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    main_cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(main_cnt)
    hull_mask = np.zeros_like(mask)
    cv2.drawContours(hull_mask, [hull], -1, 255, thickness=cv2.FILLED)

    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    interior_mask = cv2.erode(hull_mask, k_erode, iterations=1)
    if np.count_nonzero(interior_mask) < 50:
        interior_mask = hull_mask
    interior_bool = interior_mask > 0
    hull_bool = hull_mask > 0

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    v_ch = hsv[:, :, 2].astype(np.float64)
    s_ch = hsv[:, :, 1].astype(np.float64)
    r_ch = image[:, :, 2].astype(np.float64)

    # Koyu bölge adayları (mevcut yöntemle aynı eşik)
    local_bg = cv2.GaussianBlur(gray, (31, 31), 0)
    dark_diff = local_bg.astype(np.int16) - gray.astype(np.int16)
    dark_mask = np.where(
        (dark_diff > 32) & (gray < 85) & interior_bool, 255, 0
    ).astype(np.uint8)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, k3, iterations=1)

    dark_cnts, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_dark = [c for c in dark_cnts if cv2.contourArea(c) >= 12.0]

    # Sezgisel parlak/düşük-doygunluklu bölge vekili (kesin hilum etiketi değildir)
    bright_matte = np.where((v_ch > 135) & (s_ch < 65) & hull_bool, 255, 0).astype(np.uint8)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bright_matte = cv2.morphologyEx(bright_matte, cv2.MORPH_OPEN, k5, iterations=1)
    bright_matte = cv2.morphologyEx(bright_matte, cv2.MORPH_CLOSE, k5, iterations=1)

    bm_cnts, _ = cv2.findContours(bright_matte, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bm_proxy_mask = np.zeros_like(bright_matte)
    bm_dist_map = None
    if bm_cnts:
        largest_bm = max(bm_cnts, key=cv2.contourArea)
        if cv2.contourArea(largest_bm) >= 100.0:
            cv2.drawContours(bm_proxy_mask, [largest_bm], -1, 255, thickness=cv2.FILLED)
            bm_dist_map = cv2.distanceTransform(cv2.bitwise_not(bm_proxy_mask), cv2.DIST_L2, 5)

    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    candidates = []

    for c in valid_dark:
        area = float(cv2.contourArea(c))
        perim = float(cv2.arcLength(c, True))
        circularity = (4.0 * np.pi * area / (perim * perim)) if perim > 0 else 0.0

        _, _, bw, bh = cv2.boundingRect(c)
        aspect = (min(bw, bh) / max(bw, bh)) if max(bw, bh) > 0 else 0.0

        c_hull = cv2.convexHull(c)
        c_hull_area = float(cv2.contourArea(c_hull))
        solidity = (area / c_hull_area) if c_hull_area > 0 else 0.0

        c_mask = np.zeros_like(gray)
        cv2.drawContours(c_mask, [c], -1, 255, thickness=cv2.FILLED)
        c_bool = c_mask > 0

        # Çevre kabuk halkası (aday maskesi dışındaki 7px halka, yalnızca hull içinde)
        dilated = cv2.dilate(c_mask, k_ring, iterations=1)
        ring_bool = (dilated > 0) & (~c_bool) & hull_bool
        if not np.any(ring_bool):
            ring_bool = interior_bool & (~c_bool)

        in_v = float(v_ch[c_bool].mean())
        in_r = float(r_ch[c_bool].mean())
        ring_v = float(v_ch[ring_bool].mean())
        ring_r = float(r_ch[ring_bool].mean())

        v_diff = ring_v - in_v
        r_diff = ring_r - in_r
        local_contrast = float(dark_diff[c_bool].mean())

        # Parlak-mat bölge vekiline uzaklık (piksel; varsa)
        if bm_dist_map is not None:
            m_pts = cv2.moments(c)
            if m_pts["m00"] > 0:
                cx = int(round(m_pts["m10"] / m_pts["m00"]))
                cy = int(round(m_pts["m01"] / m_pts["m00"]))
                proxy_dist = float(bm_dist_map[min(cy, 223), min(cx, 223)])
            else:
                proxy_dist = float(bm_dist_map[c_bool].min())
        else:
            proxy_dist = -1.0

        candidates.append(
            {
                "alan_px2": round(area, 2),
                "dairesellik": round(circularity, 4),
                "en_boy_orani": round(aspect, 4),
                "doluluk": round(solidity, 4),
                "cevre_v_farki": round(v_diff, 2),
                "cevre_r_farki": round(r_diff, 2),
                "yerel_kontrast": round(local_contrast, 2),
                "parlak_bolge_mesafe_px": round(proxy_dist, 2),
                "contour": c,
            }
        )

    return {
        "hull_mask": hull_mask,
        "bm_proxy_mask": bm_proxy_mask,
        "candidates": candidates,
    }


def process_row_worker(row_dict):
    p = resolve_image_path(row_dict["nut_class_name"], row_dict["nut_image_name"])
    img = cv2.imread(p)
    if img is None:
        return None
    res = analyze_dark_candidates(img)
    if res is None:
        return None

    cands = res["candidates"]
    if len(cands) == 0:
        return {
            "nut_id": row_dict["nut_id"],
            "etiket": row_dict["etiket"],
            "nut_image_name": row_dict["nut_image_name"],
            "koyu_bolge_sayisi": 0,
            "max_alan_px2": 0.0,
            "max_dairesellik": 0.0,
            "max_en_boy": 0.0,
            "max_doluluk": 0.0,
            "max_cevre_v_farki": 0.0,
            "max_cevre_r_farki": 0.0,
            "max_yerel_kontrast": 0.0,
            "min_parlak_mesafe_px": -1.0,
        }

    # En büyük alana sahip aday üzerinden özet çıkar
    best = max(cands, key=lambda x: x["alan_px2"])
    return {
        "nut_id": row_dict["nut_id"],
        "etiket": row_dict["etiket"],
        "nut_image_name": row_dict["nut_image_name"],
        "koyu_bolge_sayisi": len(cands),
        "max_alan_px2": best["alan_px2"],
        "max_dairesellik": best["dairesellik"],
        "max_en_boy": best["en_boy_orani"],
        "max_doluluk": best["doluluk"],
        "max_cevre_v_farki": best["cevre_v_farki"],
        "max_cevre_r_farki": best["cevre_r_farki"],
        "max_yerel_kontrast": best["yerel_kontrast"],
        "min_parlak_mesafe_px": best["parlak_bolge_mesafe_px"],
    }


def cohens_d(s0, s1):
    if len(s0) < 2 or len(s1) < 2:
        return 0.0
    pooled = np.sqrt((s0.var(ddof=1) + s1.var(ddof=1)) / 2.0)
    return float((s1.mean() - s0.mean()) / pooled) if pooled > 0 else 0.0


def report_split(name, df, cols):
    g0 = df[df["etiket"] == 0]
    g1 = df[df["etiket"] == 1]
    c0 = g0[g0["koyu_bolge_sayisi"] > 0]
    c1 = g1[g1["koyu_bolge_sayisi"] > 0]
    print(
        f"\n=== {name} (Tüm: S={len(g0)}, H={len(g1)} | Koyu Adaylı: S={len(c0)}, H={len(c1)}) ==="
    )
    for col in cols:
        d_all = cohens_d(g0[col], g1[col])
        print(
            f"  {col:21s} | Tüm S:{g0[col].mean():6.2f}±{g0[col].std():5.2f} vs "
            f"H:{g1[col].mean():6.2f}±{g1[col].std():5.2f} (d={d_all:+.3f})"
        )


def draw_case_strip(rows_df, title):
    tiles = []
    for _, r in rows_df.iterrows():
        p = resolve_image_path(r["nut_class_name"], r["nut_image_name"])
        img = cv2.imread(p)
        res = analyze_dark_candidates(img)
        vis = img.copy()

        # Yeşil: Convex Hull, Macenta: Sezgisel parlak-mat vekil, Camgöbeği/Kırmızı: Koyu bölge adayı
        h_cnts, _ = cv2.findContours(res["hull_mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, h_cnts, -1, (0, 255, 0), 1)
        bm_cnts, _ = cv2.findContours(res["bm_proxy_mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, bm_cnts, -1, (255, 0, 255), 1)

        for cinfo in res["candidates"]:
            color = (255, 255, 0) if cinfo["dairesellik"] >= 0.55 else (0, 0, 255)
            cv2.drawContours(vis, [cinfo["contour"]], -1, color, 2)

        top_info = f"id:{int(r['nut_id'])} K:{len(res['candidates'])}"
        if res["candidates"]:
            b = max(res["candidates"], key=lambda x: x["alan_px2"])
            sub_info = f"D:{b['dairesellik']:.2f} dV:{b['cevre_v_farki']:.0f} M:{b['parlak_bolge_mesafe_px']:.0f}"
        else:
            sub_info = "Aday yok"

        cv2.putText(vis, top_info, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(vis, sub_info, (5, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        tiles.append(vis)

    row = np.hstack(tiles)
    banner = np.full((30, row.shape[1], 3), (30, 30, 30), dtype=np.uint8)
    cv2.putText(banner, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
    return np.vstack([banner, row])


def main():
    t0 = time.perf_counter()
    out_dir = os.path.join("data", "koyu_bolge_iyilestirme")
    os.makedirs(out_dir, exist_ok=True)

    splits = [
        ("Eğitim", "data/tek_kamera_nihai_egitim.csv"),
        ("Doğrulama", "data/tek_kamera_nihai_dogrulama.csv"),
        ("Test", "data/tek_kamera_nihai_test.csv"),
    ]

    workers = min(8, os.cpu_count() or 4)
    dfs = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for name, csv_p in splits:
            in_df = pd.read_csv(csv_p)
            res = list(ex.map(process_row_worker, in_df.to_dict("records"), chunksize=25))
            df_out = pd.DataFrame([r for r in res if r is not None])
            df_out["nut_class_name"] = in_df["nut_class_name"].values
            dfs[name] = df_out
            df_out.to_csv(os.path.join(out_dir, f"koyu_iyilestirme_{name.lower()}.csv"), index=False)

    cols = [
        "koyu_bolge_sayisi",
        "max_alan_px2",
        "max_dairesellik",
        "max_en_boy",
        "max_doluluk",
        "max_cevre_v_farki",
        "max_cevre_r_farki",
        "max_yerel_kontrast",
    ]
    for name in ["Eğitim", "Doğrulama", "Test"]:
        report_split(name, dfs[name], cols)

    # Özel inceleme: 5 kurt delikli hasarlı test örneği vs hilum kaynaklı FP üreten sağlam test örnekleri
    te_df = dfs["Test"]
    hole_ids = [1214, 1229, 1235, 1274, 1452]
    holes_df = te_df[te_df["nut_id"].isin(hole_ids)].copy()
    fp_healthy_df = te_df[(te_df["etiket"] == 0) & (te_df["koyu_bolge_sayisi"] > 0)].copy()

    print("\n=== 5 Belirgin Kurt Delikli Hasarlı Örnek (Test) ===")
    print(
        holes_df[
            ["nut_id", "max_alan_px2", "max_dairesellik", "max_en_boy", "max_cevre_v_farki", "max_cevre_r_farki", "min_parlak_mesafe_px"]
        ].to_string(index=False)
    )

    print(f"\n=== Koyu Aday Üreten Sağlam Test Örnekleri ({len(fp_healthy_df)} adet) ===")
    print(
        fp_healthy_df[
            ["nut_id", "max_alan_px2", "max_dairesellik", "max_en_boy", "max_cevre_v_farki", "max_cevre_r_farki", "min_parlak_mesafe_px"]
        ].to_string(index=False)
    )

    if len(holes_df) > 0:
        cv2.imwrite(
            os.path.join(out_dir, "kurt_delikli_5_ornek.png"),
            draw_case_strip(holes_df, "5 Kurt Delikli Hasarli Ornek (Camgobegi: D>=0.55, Kirmizi: D<0.55, Macenta: Parlak Vekil)"),
        )
    if len(fp_healthy_df) > 0:
        cv2.imwrite(
            os.path.join(out_dir, "saglam_yanlis_pozitif_adaylar.png"),
            draw_case_strip(fp_healthy_df.head(6), "Saglam Orneklerde Koyu Adaylar / Hilum Yanlis Pozitifleri"),
        )

    print(f"\nToplam süre: {time.perf_counter() - t0:.1f} saniye")


if __name__ == "__main__":
    main()
