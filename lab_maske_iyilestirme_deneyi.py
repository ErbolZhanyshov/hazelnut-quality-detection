import os
import cv2
import numpy as np
from domain_shift_deneyi import detect_watershed_components
from kutu_genisletme_deneyi import expand_box


def apply_mask_variants(image, items):
    """Mevcut LAB+Watershed bileşenleri üzerinde 5 maske varyantı üretir."""
    img_h, img_w, _ = image.shape
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0].astype(np.float32)

    # Tüm fındıkların birleşik maskesi -> arka plan L medyanını tahmin et
    all_fg = np.zeros((img_h, img_w), dtype=np.uint8)
    for _, cm in items:
        all_fg = cv2.bitwise_or(all_fg, cm)
    bg_pixels = l_ch[all_fg == 0]
    l_bg = float(np.median(bg_pixels)) if len(bg_pixels) > 0 else 220.0

    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    variants = {
        "A_mevcut_ws": [],
        "B_morfolojik_kapatma": [],
        "C_kontur_doldurma": [],
        "D_convex_hull": [],
        "E_komsu_korumali_genisletme": [],
    }

    for idx, (box, comp_mask) in enumerate(items):
        other_mask = np.zeros_like(comp_mask)
        for j, (_, om) in enumerate(items):
            if j != idx:
                other_mask = cv2.bitwise_or(other_mask, om)

        # A: Mevcut Watershed bileşeni
        variants["A_mevcut_ws"].append(comp_mask.copy())

        # B: Kontrollü morfolojik kapatma (15x15 elips, komşular hariç)
        m_close = cv2.morphologyEx(comp_mask, cv2.MORPH_CLOSE, k15, iterations=2)
        m_close[other_mask > 0] = 0
        variants["B_morfolojik_kapatma"].append(m_close)

        # C: Kontur doldurma
        cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        m_fill = np.zeros_like(comp_mask)
        if cnts:
            main_c = max(cnts, key=cv2.contourArea)
            cv2.drawContours(m_fill, [main_c], -1, 255, thickness=cv2.FILLED)
        variants["C_kontur_doldurma"].append(m_fill)

        # D: Convex Hull (komşular hariç)
        m_hull = np.zeros_like(comp_mask)
        if cnts:
            hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
            cv2.drawContours(m_hull, [hull], -1, 255, thickness=cv2.FILLED)
        m_hull[other_mask > 0] = 0
        variants["D_convex_hull"].append(m_hull)

        # E: M2_pay20 referans kutusu içinde L_bg - 18 eşiğiyle komşu korumalı sınır genişletme
        (x1, y1, x2, y2), _ = expand_box(box, img_w, img_h, "M2_pay20")
        box_mask = np.zeros_like(comp_mask)
        box_mask[y1:y2, x1:x2] = 255

        # Arka plandan belirgin koyu pikselleri al ve bileşene bağlı olanları koru
        fg_candidate = np.where((l_ch < (l_bg - 18.0)) & (box_mask > 0) & (other_mask == 0), 255, 0).astype(np.uint8)
        fg_candidate = cv2.bitwise_or(fg_candidate, comp_mask)
        fg_candidate = cv2.morphologyEx(fg_candidate, cv2.MORPH_CLOSE, k5, iterations=2)
        fg_candidate[other_mask > 0] = 0

        # Sadece comp_mask ile kesişen ana bağlı bileşeni seç
        num_cc, labels = cv2.connectedComponents(fg_candidate)
        m_exp = np.zeros_like(comp_mask)
        overlap_labels = set(labels[comp_mask > 0]) - {0}
        for lbl in overlap_labels:
            m_exp[labels == lbl] = 255

        ecnts, _ = cv2.findContours(m_exp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if ecnts:
            ehull = cv2.convexHull(max(ecnts, key=cv2.contourArea))
            m_exp_clean = np.zeros_like(comp_mask)
            cv2.drawContours(m_exp_clean, [ehull], -1, 255, thickness=cv2.FILLED)
            m_exp_clean[other_mask > 0] = 0
            m_exp = m_exp_clean

        variants["E_komsu_korumali_genisletme"].append(m_exp)

    return variants, l_bg


def draw_variant_contours(image, masks, color, title):
    vis = image.copy()
    for m in masks:
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, color, 3)
    cv2.putText(vis, title, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
    return vis


def main():
    out_dir = os.path.join("data", "lab_maske_iyilestirme")
    os.makedirs(out_dir, exist_ok=True)

    target_files = ["image2.png", "image4.png", "image7.png"]
    colors = {
        "A_mevcut_ws": (0, 0, 255),                  # Kırmızı
        "B_morfolojik_kapatma": (255, 140, 0),       # Mavi-Turuncu
        "C_kontur_doldurma": (0, 200, 255),          # Sarı
        "D_convex_hull": (255, 0, 255),              # Macenta
        "E_komsu_korumali_genisletme": (0, 220, 0),  # Yeşil
    }

    for fname in target_files:
        img = cv2.imread(os.path.join("testimage", fname))
        items = detect_watershed_components(img)
        variants, l_bg = apply_mask_variants(img, items)

        print(f"\n=== {fname} (Arka plan L medyanı: {l_bg:.1f}, Fındık sayısı: {len(items)}) ===")
        panels = []
        for vname, mlist in variants.items():
            areas = [int(np.count_nonzero(m)) for m in mlist]
            print(f"  {vname:29s}: alanlar={areas}")
            panels.append(draw_variant_contours(img, mlist, colors[vname], vname))

        # 5 paneli 2x3 veya 1x5 yerine 2 satır (3 + 2+boş) grid olarak kaydet
        h, w, _ = img.shape
        blank = np.full((h, w, 3), 240, dtype=np.uint8)
        row1 = np.hstack(panels[:3])
        row2 = np.hstack([panels[3], panels[4], blank])
        grid = np.vstack([row1, row2])
        cv2.imwrite(os.path.join(out_dir, f"maske_karsilastirma_{fname}"), grid)

    print(f"\nGörseller kaydedildi: {out_dir}/")


if __name__ == "__main__":
    main()
