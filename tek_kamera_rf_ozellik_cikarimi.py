from concurrent.futures import ProcessPoolExecutor
import os
import time
import pandas as pd
from rf_ozellik_cikarimi import process_single_row


def run_for_split(split_name, input_csv, output_csv, executor):
    """Tek kameralı küme CSV'si üzerinden GrabCut özellik çıkarımı yapar."""
    df = pd.read_csv(input_csv)
    rows = []
    for r in df.to_dict(orient="records"):
        r["path_"] = os.path.join("nuts", r["nut_class_name"])
        rows.append(r)

    success_rows = []
    failed_rows = []

    for res in executor.map(process_single_row, rows, chunksize=25):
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
        (
            "egitim",
            os.path.join("data", "tek_kamera_egitim.csv"),
            os.path.join("data", "tek_kamera_rf_egitim.csv"),
        ),
        (
            "dogrulama",
            os.path.join("data", "tek_kamera_dogrulama.csv"),
            os.path.join("data", "tek_kamera_rf_dogrulama.csv"),
        ),
        (
            "test",
            os.path.join("data", "tek_kamera_test.csv"),
            os.path.join("data", "tek_kamera_rf_test.csv"),
        ),
    ]

    all_failed = []
    split_dfs = {}

    workers = min(8, os.cpu_count() or 4)
    print(f"Tek kameralı GrabCut özellik çıkarımı başlatılıyor ({workers} çekirdek)...")

    with ProcessPoolExecutor(max_workers=workers) as executor:
        for split_name, in_csv, out_csv in splits:
            out_df, failed_rows, susp_count = run_for_split(
                split_name, in_csv, out_csv, executor
            )
            split_dfs[split_name] = out_df
            all_failed.extend(failed_rows)
            print(
                f"[{split_name.upper()}] Başarılı: {len(out_df)} | "
                f"Başarısız: {len(failed_rows)} | Şüpheli: {susp_count} -> {out_csv}"
            )

    failed_csv = os.path.join("data", "tek_kamera_rf_basarisiz.csv")
    failed_cols = ["kume", "nut_id", "nut_class_name", "etiket", "nut_image_name", "neden"]
    pd.DataFrame(all_failed, columns=failed_cols).to_csv(failed_csv, index=False)

    # Küme arası nut_id ayrımı ve 1 foto/nut_id kontrolü
    for split_name, sdf in split_dfs.items():
        assert len(sdf) == sdf["nut_id"].nunique(), f"{split_name} tekrarlı nut_id!"

    e_ids = set(split_dfs["egitim"]["nut_id"])
    v_ids = set(split_dfs["dogrulama"]["nut_id"])
    t_ids = set(split_dfs["test"]["nut_id"])
    assert len(e_ids.intersection(v_ids)) == 0
    assert len(e_ids.intersection(t_ids)) == 0
    assert len(v_ids.intersection(t_ids)) == 0

    elapsed = time.perf_counter() - start_time
    print(f"\nToplam süre: {elapsed:.1f} saniye")
    print(f"Başarısız kayıt dosyası: {failed_csv} (toplam {len(all_failed)} kayıt)")
    print("Doğrulama: Tüm kümelerde nut_id ayrımı (sızıntı = 0) doğrulandı.")


if __name__ == "__main__":
    main()
