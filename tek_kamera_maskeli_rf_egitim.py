import os
import pickle
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold


RANDOM_SEED = 42


def evaluate_split(model, X, y):
    """Accuracy, Precision, Recall, F1-score ve Confusion Matrix hesaplar."""
    y_pred = model.predict(X)
    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
        "cm": confusion_matrix(y, y_pred),
        "y_pred": y_pred,
    }


def print_metrics(title, m):
    print(f"\n--- {title} ---")
    print(f"Accuracy : {m['accuracy']:.4f} (%{m['accuracy'] * 100:.2f})")
    print(f"Precision: {m['precision']:.4f}")
    print(f"Recall   : {m['recall']:.4f}")
    print(f"F1-score : {m['f1']:.4f}")
    print("Confusion Matrix [[TN, FP], [FN, TP]]:")
    print(m["cm"])


def main():
    train_df = pd.read_csv(os.path.join("data", "tek_kamera_nihai_egitim.csv"))
    val_df = pd.read_csv(os.path.join("data", "tek_kamera_nihai_dogrulama.csv"))
    test_df = pd.read_csv(os.path.join("data", "tek_kamera_nihai_test.csv"))

    # 1. Sabit boyut sütunları ve kimlik/etiket sütunlarını model girişinden çıkar
    excluded_cols = {
        "nut_id",
        "nut_image_name",
        "etiket",
        "goruntu_genisligi_px",
        "goruntu_yuksekligi_px",
    }
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c not in excluded_cols]

    X_train, y_train = train_df[feature_cols], train_df["etiket"]
    X_val, y_val = val_df[feature_cols], val_df["etiket"]
    X_test, y_test = test_df[feature_cols], test_df["etiket"]

    print(f"Nihai giriş özelliği sayısı: {len(feature_cols)}")

    model_params = {
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_split": 5,
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
    }

    # 2. Eğitim verisi üzerinde 5-katlı StratifiedGroupKFold (nut_id gruplarını koruyarak)
    sgkf = StratifiedGroupKFold(n_splits=5)
    cv_acc, cv_prec, cv_rec, cv_f1 = [], [], [], []
    for tr_idx, va_idx in sgkf.split(X_train, y_train, train_df["nut_id"]):
        cv_clf = RandomForestClassifier(**model_params)
        cv_clf.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        p = cv_clf.predict(X_train.iloc[va_idx])
        yt = y_train.iloc[va_idx]
        cv_acc.append(accuracy_score(yt, p))
        cv_prec.append(precision_score(yt, p, zero_division=0))
        cv_rec.append(recall_score(yt, p, zero_division=0))
        cv_f1.append(f1_score(yt, p, zero_division=0))

    print("\n--- Eğitim Verisi 5-Katlı StratifiedGroupKFold Çapraz Doğrulama ---")
    print(f"CV Accuracy : {np.mean(cv_acc):.4f} ± {np.std(cv_acc):.4f}")
    print(f"CV Precision: {np.mean(cv_prec):.4f} ± {np.std(cv_prec):.4f}")
    print(f"CV Recall   : {np.mean(cv_rec):.4f} ± {np.std(cv_rec):.4f}")
    print(f"CV F1-score : {np.mean(cv_f1):.4f} ± {np.std(cv_f1):.4f}")

    # 3. Nihai modeli tam eğitim kümesiyle eğit, doğrulama ve testte değerlendir
    final_model = RandomForestClassifier(**model_params)
    final_model.fit(X_train, y_train)

    train_m = evaluate_split(final_model, X_train, y_train)
    val_m = evaluate_split(final_model, X_val, y_val)
    test_m = evaluate_split(final_model, X_test, y_test)

    print_metrics("Nihai Model - Eğitim", train_m)
    print_metrics("Nihai Model - Doğrulama", val_m)
    print_metrics("Nihai Model - Test (Tek Seferlik Nihai Değerlendirme)", test_m)

    # 4. Feature Importance
    importances = pd.Series(
        final_model.feature_importances_, index=feature_cols
    ).sort_values(ascending=False)

    print("\n--- En Etkili İlk 12 Özellik (Feature Importance) ---")
    for feat, imp in importances.head(12).items():
        print(f"{feat:26s}: {imp:.4f} (%{imp * 100:.2f})")

    # 5. Yeni modeli ayrı .pkl dosyasına kaydet
    new_model_path = os.path.join("data", "tek_kamera_nihai_rf_model.pkl")
    with open(new_model_path, "wb") as f:
        pickle.dump(
            {
                "model": final_model,
                "feature_cols": feature_cols,
                "params": model_params,
                "label_map": {0: "quality_nuts (Saglam)", 1: "damaged_nuts (Hasarli)"},
            },
            f,
        )
    print("\nNihai model kaydedildi:", new_model_path)

    # 6. Feature Importance grafiği
    fig_fi, ax_fi = plt.subplots(figsize=(9, 7.5))
    imp_sorted = importances.sort_values(ascending=True)
    bars = ax_fi.barh(imp_sorted.index, imp_sorted.values, color="#1b5e20")
    ax_fi.set_title("Nihai Random Forest (Dairesel H + Maskeli GLCM + LBP) - Özellik Önemi")
    ax_fi.set_xlabel("Önem Skoru")
    ax_fi.grid(axis="x", linestyle="--", alpha=0.4)
    for bar in bars:
        w = bar.get_width()
        ax_fi.text(
            w + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.3f}",
            va="center",
            fontsize=7.5,
        )
    plt.xlim(0, imp_sorted.max() * 1.15)
    plt.tight_layout()
    fi_path = os.path.join("data", "tek_kamera_nihai_rf_feature_importance.png")
    plt.savefig(fi_path, dpi=150)
    plt.close(fig_fi)

    # 7. Confusion Matrix grafiği
    fig_cm, axes = plt.subplots(1, 3, figsize=(13, 4))
    cm_items = [
        ("Eğitim", train_m["cm"]),
        ("Doğrulama", val_m["cm"]),
        ("Test", test_m["cm"]),
    ]
    class_names = ["Sağlam (0)", "Hasarlı (1)"]
    for ax, (title, cm) in zip(axes, cm_items):
        ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
        ax.set_title(f"{title} Confusion Matrix")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gerçek")
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=12,
                    fontweight="bold",
                )
    plt.tight_layout()
    cm_path = os.path.join("data", "tek_kamera_nihai_rf_confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close(fig_cm)

    # 8. Önceki modellerle aynı 159 test görüntüsü üzerinden keşifsel karşılaştırma
    print("\n=== Keşifsel Test Karşılaştırması (Aynı 159 Görüntü - Test Daha Önce İncelendi) ===")
    prev_configs = [
        ("Temel Model (11 öz.)", "data/tek_kamera_rf_model.pkl", "data/tek_kamera_rf_test.csv"),
        ("Önceki Maskeli (31 öz.)", "data/tek_kamera_maskeli_rf_model.pkl", "data/tek_kamera_maskeli_test.csv"),
    ]
    for label, m_path, csv_path in prev_configs:
        with open(m_path, "rb") as f:
            b = pickle.load(f)
        prev_df = pd.read_csv(csv_path)
        assert prev_df["nut_image_name"].tolist() == test_df["nut_image_name"].tolist()
        pm = evaluate_split(b["model"], prev_df[b["feature_cols"]], prev_df["etiket"])
        print(
            f"{label:24s} -> Acc: {pm['accuracy']:.4f} | Prec: {pm['precision']:.4f} | "
            f"Rec: {pm['recall']:.4f} | F1: {pm['f1']:.4f}"
        )
    print(
        f"{'Nihai Model (29 öz.)':24s} -> Acc: {test_m['accuracy']:.4f} | Prec: {test_m['precision']:.4f} | "
        f"Rec: {test_m['recall']:.4f} | F1: {test_m['f1']:.4f}"
    )
    print("Oluşturulan grafikler:", fi_path, "|", cm_path)


if __name__ == "__main__":
    main()
