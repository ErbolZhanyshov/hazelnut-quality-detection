import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RANDOM_SEED = 42


def main():
    nuts_csv_path = os.path.join("nuts", "nuts.csv")
    output_dir = "data"
    os.makedirs(output_dir, exist_ok=True)

    # 1. nuts.csv dosyasını oku ve yalnızca quality_nuts ile damaged_nuts sınıflarını seç
    df = pd.read_csv(nuts_csv_path)
    target_classes = ["quality_nuts", "damaged_nuts"]
    df = df[df["nut_class_name"].isin(target_classes)].copy()

    # İkili sınıflandırma için sayısal etiket ekle (0: Sağlam, 1: Hasarlı)
    label_map = {"quality_nuts": 0, "damaged_nuts": 1}
    df["etiket"] = df["nut_class_name"].map(label_map)

    # Her fiziksel fındığın (nut_id) tek sınıfa ait ve 10 fotoğraflı olduğunu doğrula
    nut_summary = df.groupby("nut_id").agg(
        sinif=("nut_class_name", "first"),
        sinif_sayisi=("nut_class_name", "nunique"),
        foto_sayisi=("nut_image_name", "count"),
    )
    assert (nut_summary["sinif_sayisi"] == 1).all(), "Birden fazla sınıfa sahip nut_id var!"
    assert (nut_summary["foto_sayisi"] == 10).all(), "10 fotoğraftan farklı sayıda nut_id var!"

    # 2. Sabit rastgelelik tohumu ile sınıf oranlarını koruyarak nut_id bazlı %70 / %15 / %15 ayırma
    rng = np.random.default_rng(RANDOM_SEED)
    train_ids, val_ids, test_ids = [], [], []

    for cls_name in target_classes:
        cls_nut_ids = nut_summary[nut_summary["sinif"] == cls_name].index.to_numpy()
        shuffled_ids = rng.permutation(cls_nut_ids)

        n_total = len(shuffled_ids)
        n_train = round(n_total * 0.70)
        n_val = round(n_total * 0.15)

        train_ids.extend(shuffled_ids[:n_train])
        val_ids.extend(shuffled_ids[n_train : n_train + n_val])
        test_ids.extend(shuffled_ids[n_train + n_val :])

    train_set = set(train_ids)
    val_set = set(val_ids)
    test_set = set(test_ids)

    # 3. Veri sızıntısı (data leakage) kontrolleri
    overlap_tv = train_set.intersection(val_set)
    overlap_tt = train_set.intersection(test_set)
    overlap_vt = val_set.intersection(test_set)

    assert len(overlap_tv) == 0, "Eğitim ve doğrulama arasında nut_id sızıntısı var!"
    assert len(overlap_tt) == 0, "Eğitim ve test arasında nut_id sızıntısı var!"
    assert len(overlap_vt) == 0, "Doğrulama ve test arasında nut_id sızıntısı var!"

    train_df = df[df["nut_id"].isin(train_set)].copy()
    val_df = df[df["nut_id"].isin(val_set)].copy()
    test_df = df[df["nut_id"].isin(test_set)].copy()

    # Fotoğraf bazlı çakışma ve nuts_kernel hariç tutulma kontrolleri
    assert len(set(train_df["nut_image_name"]).intersection(val_df["nut_image_name"])) == 0
    assert len(set(train_df["nut_image_name"]).intersection(test_df["nut_image_name"])) == 0
    assert len(set(val_df["nut_image_name"]).intersection(test_df["nut_image_name"])) == 0
    assert "nuts_kernel" not in set(df["nut_class_name"])

    # Bölünmüş veri setlerini yeni CSV dosyalarına kaydet
    train_csv = os.path.join(output_dir, "egitim_verisi.csv")
    val_csv = os.path.join(output_dir, "dogrulama_verisi.csv")
    test_csv = os.path.join(output_dir, "test_verisi.csv")

    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    # 4. Sayısal raporlama
    splits = [
        ("Eğitim (%70)", train_df),
        ("Doğrulama (%15)", val_df),
        ("Test (%15)", test_df),
    ]

    print("=== Makine Öğrenmesi Veri Hazırlığı Raporu ===")
    print(f"Sabit rastgelelik tohumu (RANDOM_SEED): {RANDOM_SEED}")
    print(f"Toplam fiziksel fındık (nut_id): {len(nut_summary)} | Toplam fotoğraf: {len(df)}")
    print("\n--- Küme Bazlı Dağılım ---")

    plot_data = {"quality_nuts": [], "damaged_nuts": []}
    for split_name, sdf in splits:
        n_nuts = sdf["nut_id"].nunique()
        n_imgs = len(sdf)
        q_nuts = sdf[sdf["nut_class_name"] == "quality_nuts"]["nut_id"].nunique()
        d_nuts = sdf[sdf["nut_class_name"] == "damaged_nuts"]["nut_id"].nunique()
        q_imgs = len(sdf[sdf["nut_class_name"] == "quality_nuts"])
        d_imgs = len(sdf[sdf["nut_class_name"] == "damaged_nuts"])

        plot_data["quality_nuts"].append(q_imgs)
        plot_data["damaged_nuts"].append(d_imgs)

        print(
            f"{split_name}: {n_nuts} fiziksel fındık ({n_imgs} fotoğraf) -> "
            f"quality_nuts: {q_nuts} fındık ({q_imgs} foto), "
            f"damaged_nuts: {d_nuts} fındık ({d_imgs} foto)"
        )

    print("\n--- Veri Sızıntısı Kontrolü ---")
    print("Eğitim ∩ Doğrulama ortak nut_id sayısı:", len(overlap_tv))
    print("Eğitim ∩ Test ortak nut_id sayısı:", len(overlap_tt))
    print("Doğrulama ∩ Test ortak nut_id sayısı:", len(overlap_vt))
    print("Sonuç: Veri sızıntısı tespit edilmedi (her nut_id yalnızca tek kümede).")

    # 5. Sınıf dağılımı grafiği oluştur
    labels = ["Eğitim (%70)", "Doğrulama (%15)", "Test (%15)"]
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars_q = ax.bar(
        x - width / 2,
        plot_data["quality_nuts"],
        width,
        label="quality_nuts (Sağlam)",
        color="#2e7d32",
    )
    bars_d = ax.bar(
        x + width / 2,
        plot_data["damaged_nuts"],
        width,
        label="damaged_nuts (Hasarlı)",
        color="#c62828",
    )

    ax.set_title("Eğitim, Doğrulama ve Test Kümelerinde Sınıf Dağılımı (Fotoğraf Sayısı)")
    ax.set_ylabel("Fotoğraf Sayısı")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar in list(bars_q) + list(bars_d):
        h = bar.get_height()
        ax.annotate(
            f"{h}\n({h // 10} fındık)",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.ylim(0, max(plot_data["quality_nuts"]) * 1.18)
    plt.tight_layout()
    chart_path = os.path.join(output_dir, "sinif_dagilimi.png")
    plt.savefig(chart_path, dpi=150)
    plt.close(fig)

    print("\nOluşturulan dosyalar:")
    print("-", train_csv)
    print("-", val_csv)
    print("-", test_csv)
    print("-", chart_path)


if __name__ == "__main__":
    main()
