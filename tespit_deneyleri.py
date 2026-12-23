import os
import cv2
import numpy as np


def filter_boxes(contours, total_pixels):
    """Konturlardan anlamlı fındık sınırlayıcı kutularını süzer."""
    min_area = max(400.0, total_pixels * 0.003)
    max_area = total_pixels * 0.80
    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area <= area <= max_area:
            x, y, w, h = cv2.boundingRect(cnt)
            if w >= 20 and h >= 20:
                boxes.append((x, y, w, h))
    boxes.sort(key=lambda b: (b[1] // 50, b[0]))
    return boxes


def draw_boxes(image, boxes, title):
    out = image.copy()
    for idx, (x, y, w, h) in enumerate(boxes, start=1):
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 0), 3)
        cv2.putText(
            out,
            f"#{idx}",
            (x, max(25, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )
    cv2.putText(
        out,
        f"{title}: {len(boxes)} kutu",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 0, 0),
        2,
    )
    return out


def method_otsu_gray(image):
    """1. Mevcut yöntem: Grayscale + GaussianBlur + Otsu BINARY_INV."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, k5, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, k5, iterations=1)
    cnts, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = filter_boxes(cnts, image.shape[0] * image.shape[1])
    return boxes, {"gray": gray, "thresh": thresh, "cleaned": cleaned}


def method_adaptive(image):
    """2. Adaptive Thresholding (BINARY_INV)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 8
    )
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, k5, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, k5, iterations=2)
    cnts, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = filter_boxes(cnts, image.shape[0] * image.shape[1])
    return boxes, {"thresh": thresh, "cleaned": cleaned}


def method_hsv(image):
    """3. HSV: Doygunluk (S) veya çok koyu parlaklık (V) ile gölgesiz fındık maskesi."""
    blur = cv2.GaussianBlur(image, (7, 7), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    # Nötr gri gölgeler düşük S ve orta-yüksek V değerine sahiptir
    mask = np.where((s > 35) | (v < 95), 255, 0).astype(np.uint8)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k5, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k5, iterations=2)
    cnts, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = filter_boxes(cnts, image.shape[0] * image.shape[1])
    return boxes, {"thresh": mask, "cleaned": cleaned}


def method_lab(image):
    """4. LAB renk uzayı: Nötr gri arka plan/gölgeden kroma (a,b) ve koyuluk (L) ile ayırma."""
    blur = cv2.GaussianBlur(image, (7, 7), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    # Kroma: nötr gri (128, 128) merkezinden uzaklık; gölgeler nötr kaldığı için kroma ~ 0 olur
    chroma = np.hypot(a_ch.astype(np.float32) - 128.0, b_ch.astype(np.float32) - 128.0)
    chroma_u8 = np.clip(chroma * 2.0, 0, 255).astype(np.uint8)
    _, chroma_mask = cv2.threshold(chroma_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Çok koyu fındık bölgeleri için L eşiği (yumuşak gölgelerden daha koyu)
    dark_mask = np.where(l_ch < 110, 255, 0).astype(np.uint8)
    combined = cv2.bitwise_or(chroma_mask, dark_mask)

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, k5, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k5, iterations=2)

    cnts, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = filter_boxes(cnts, image.shape[0] * image.shape[1])
    return boxes, {"thresh": combined, "cleaned": cleaned}


def method_grabcut(image):
    """5. GrabCut: Kenar çerçevesini arka plan kabul ederek çoklu nesne maskesi."""
    h, w, _ = image.shape
    scale = min(1.0, 600.0 / max(h, w))
    small = cv2.resize(image, (int(w * scale), int(h * scale))) if scale < 1.0 else image.copy()
    sh, sw, _ = small.shape
    mask = np.zeros((sh, sw), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    mx, my = max(5, int(sw * 0.03)), max(5, int(sh * 0.03))
    cv2.grabCut(small, mask, (mx, my, sw - 2 * mx, sh - 2 * my), bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    bin_small = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)
    cleaned = cv2.resize(bin_small, (w, h), interpolation=cv2.INTER_NEAREST)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, k5, iterations=2)
    cnts, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = filter_boxes(cnts, h * w)
    return boxes, {"cleaned": cleaned}


def method_lab_watershed(image):
    """6. LAB maskesi + Distance Transform + Watershed (birleşmiş nesneleri ayırma)."""
    _, stages = method_lab(image)
    mask = stages["cleaned"]

    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dist_max = dist.max()
    if dist_max == 0:
        return [], {"cleaned": mask}

    _, sure_fg = cv2.threshold(dist, 0.45 * dist_max, 255, 0)
    sure_fg = np.uint8(sure_fg)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    sure_bg = cv2.dilate(mask, k5, iterations=3)
    unknown = cv2.subtract(sure_bg, sure_fg)

    num_labels, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(image, markers)

    total_pixels = image.shape[0] * image.shape[1]
    min_area = max(400.0, total_pixels * 0.003)
    max_area = total_pixels * 0.80

    boxes = []
    for label_id in range(2, num_labels + 1):
        comp_mask = np.where(markers == label_id, 255, 0).astype(np.uint8)
        cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            area = cv2.contourArea(c)
            if min_area <= area <= max_area:
                x, y, w, h = cv2.boundingRect(c)
                if w >= 20 and h >= 20:
                    boxes.append((x, y, w, h))
    boxes.sort(key=lambda b: (b[1] // 50, b[0]))
    return boxes, {"cleaned": mask, "sure_fg": sure_fg}


def main():
    img_path = os.path.join("testimage", "image6.png")
    image = cv2.imread(img_path)
    if image is None:
        print("Görüntü okunamadı:", img_path)
        return

    out_dir = os.path.join("data", "tespit_deneyleri")
    os.makedirs(out_dir, exist_ok=True)

    methods = [
        ("1_otsu_gray", method_otsu_gray),
        ("2_adaptive", method_adaptive),
        ("3_hsv", method_hsv),
        ("4_lab", method_lab),
        ("5_grabcut", method_grabcut),
        ("6_lab_watershed", method_lab_watershed),
    ]

    print(f"=== {img_path} ({image.shape[1]}x{image.shape[0]}) Tespit Deneyleri ===")
    for name, fn in methods:
        boxes, stages = fn(image)
        print(f"{name:18s}: {len(boxes)} kutu tespit edildi -> {boxes}")
        for st_name, st_img in stages.items():
            cv2.imwrite(os.path.join(out_dir, f"{name}_{st_name}.png"), st_img)
        vis = draw_boxes(image, boxes, name)
        cv2.imwrite(os.path.join(out_dir, f"{name}_sonuc.png"), vis)


if __name__ == "__main__":
    main()
