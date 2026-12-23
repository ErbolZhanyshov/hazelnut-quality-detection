import os
import numpy as np
import pandas as pd


RANDOM_SEED = 42


def select_one_image_per_nut(input_csv, output_csv, rng):
    """Her nut_id grubundan sabit tohumla rastgele yalnızca 1 görüntü seçer."""
    df = pd.read_csv(input_csv)

    selected_rows = []
    # Deterministik sıra için nut_id'leri sırala
    for nut_id in sorted(df["nut_id"].unique()):
        group = df[df["nut_id"] == nut_id]
        # Mümkünse segmentasyonu normal olan görüntüler arasından rastgele 1 açı seç
        normal_group = group[group["segmentasyon_durumu"] == "normal"]
        pool = normal_group if len(normal_group) > 0 else group

        chosen_idx = rng.integers(0, len(pool))
        selected_rows.append(pool.iloc[chosen_idx])

    out_df = pd.DataFrame(selected_rows).reset_index(drop=True)
    out_df.to_csv(output_csv, index=False)
    return out_df


def main():
    rng = np.random.default_rng(RANDOM_SEED)

    splits = [
        (
            "Eğitim",
            os.path.join("data", "rf_egitim_ozellikleri.csv"),
            os.path.join("data", "tek_kamera_egitim.csv"),
        ),
        (
            "Doğrulama",
            os.path.join("data", "rf_dogrulama_ozellikleri.csv"),
            os.path.join("data", "tek_kamera_dogrulama.csv"),
        ),
        (
            "Test",
            os.path.join("data", "rf_test_ozellikleri.csv"),
            os.path.join("data", "tek_kamera_test.csv"),
        ),
    ]

    result_dfs = {}
    print("=== Tek Kameralı Sistem Deneyi: Veri Hazırlığı ===")
    print(f"Seçim kriteri: Sabit tohum (RANDOM_SEED={RANDOM_SEED}) ile her nut_id içinden rastgele 1 normal görüntü")
    print("\n--- Küme ve Sınıf Dağılımı ---")

    for name, in_csv, out_csv in splits:
        out_df = select_one_image_per_nut(in_csv, out_csv, rng)
        result_dfs[name] = out_df

        # Her nut_id için tam 1 görüntü olduğunu doğrula
        assert len(out_df) == out_df["nut_id"].nunique(), f"{name} kümesinde tekrarlı nut_id var!"

        q_count = int((out_df["nut_class_name"] == "quality_nuts").sum())
        d_count = int((out_df["nut_class_name"] == "damaged_nuts").sum())
        print(
            f"{name}: {len(out_df)} fiziksel fındık (1 foto/fındık) -> "
            f"quality_nuts (etiket=0): {q_count}, damaged_nuts (etiket=1): {d_count} -> {out_csv}"
        )

    # Küme arası nut_id sızıntısı olmadığını doğrula
    e_ids = set(result_dfs["Eğitim"]["nut_id"])
    v_ids = set(result_dfs["Doğrulama"]["nut_id"])
    t_ids = set(result_dfs["Test"]["nut_id"])

    assert len(e_ids.intersection(v_ids)) == 0
    assert len(e_ids.intersection(t_ids)) == 0
    assert len(v_ids.intersection(t_ids)) == 0

    total_nuts = len(e_ids) + len(v_ids) + len(t_ids)
    print(f"\nToplam fiziksel fındık: {total_nuts} (Sızıntı kontrolü: 0 ortak nut_id)")


if __name__ == "__main__":
    main()
