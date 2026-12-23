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


RANDOM_SEED = 42


def evaluate_split(model, X, y):
    """Verilen küme için Accuracy, Precision, Recall, F1 ve Confusion Matrix hesaplar."""
    y_pred = model.predict(X)
    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
        "cm": confusion_matrix(y, y_pred),
    }


def print_metrics(split_name, metrics):
    """Küme metriklerini terminale okunaklı biçimde yazdırır."""
    print(f"\n--- {split_name} Sonuçları ---")
    print(f"Accuracy : {metrics['accuracy']:.4f} (%{metrics['accuracy'] * 100:.2f})")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-score : {metrics['f1']:.4f}")
    print("Confusion Matrix (Satır: Gerçek [0,1], Sütun: Tahmin [0,1]):")
    print(metrics["cm"])


def main():
    train_df = pd.read_csv(os.path.join("data", "tek_kamera_rf_egitim.csv"))
    val_df = pd.read_csv(os.path.join("data", "tek_kamera_rf_dogrulama.csv"))
    test_df = pd.read_csv(os.path.join("data", "tek_kamera_rf_test.csv"))

    # 1. nut_id, nut_image_name ve etiket dışındaki sayısal özellikleri seç
    excluded_cols = {"nut_id", "nut_image_name", "etiket"}
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c not in excluded_cols]

    X_train, y_train = train_df[feature_cols], train_df["etiket"]
    X_val, y_val = val_df[feature_cols], val_df["etiket"]
    X_test, y_test = test_df[feature_cols], test_df["etiket"]

    print("Kullanılan giriş özellikleri:", ", ".join(feature_cols))

    # 2. Hiperparametre karşılaştırması (yalnızca eğitimde eğit, doğrulamada seç)
    param_grid = {
        "n_estimators": [50, 100, 200, 300],
        "max_depth": [5, 10, 15, None],
        "min_samples_split": [2, 5, 10],
    }

    best_score = (-1.0, -1.0)  # (val_f1, val_accuracy)
    best_params = None
    best_model = None

    print("\nDoğrulama kümesi üzerinde hiperparametre taraması yapılıyor...")
    for n_est in param_grid["n_estimators"]:
        for m_depth in param_grid["max_depth"]:
            for min_split in param_grid["min_samples_split"]:
                clf = RandomForestClassifier(
                    n_estimators=n_est,
                    max_depth=m_depth,
                    min_samples_split=min_split,
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                )
                clf.fit(X_train, y_train)
                val_pred = clf.predict(X_val)
                val_f1 = f1_score(y_val, val_pred, zero_division=0)
                val_acc = accuracy_score(y_val, val_pred)

                if (val_f1, val_acc) > best_score:
                    best_score = (val_f1, val_acc)
                    best_params = {
                        "n_estimators": n_est,
                        "max_depth": m_depth,
                        "min_samples_split": min_split,
                    }
                    best_model = clf

    print("Seçilen en iyi parametreler (doğrulama F1/Accuracy'e göre):", best_params)

    # 3. En iyi modeli Eğitim, Doğrulama ve (yalnızca bir kez) Test kümesinde değerlendir
    train_metrics = evaluate_split(best_model, X_train, y_train)
    val_metrics = evaluate_split(best_model, X_val, y_val)
    test_metrics = evaluate_split(best_model, X_test, y_test)

    print_metrics("Eğitim", train_metrics)
    print_metrics("Doğrulama", val_metrics)
    print_metrics("Test (Tek Seferlik Final Değerlendirme)", test_metrics)

    # 4. Feature Importance (Özellik Önemi)
    importances = pd.Series(
        best_model.feature_importances_, index=feature_cols
    ).sort_values(ascending=False)

    print("\n--- Özellik Önem Dereceleri (Feature Importance) ---")
    for feat, imp in importances.items():
        print(f"{feat:26s}: {imp:.4f} (%{imp * 100:.2f})")

    # 5. Modeli .pkl olarak kaydet
    model_path = os.path.join("data", "tek_kamera_rf_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(
            {
                "model": best_model,
                "feature_cols": feature_cols,
                "best_params": best_params,
                "label_map": {0: "quality_nuts (Saglam)", 1: "damaged_nuts (Hasarli)"},
            },
            f,
        )
    print("\nKaydedilen model:", model_path)

    # 6. Confusion Matrix grafiği oluştur (Eğitim, Doğrulama, Test)
    fig_cm, axes = plt.subplots(1, 3, figsize=(13, 4))
    cm_items = [
        ("Eğitim", train_metrics["cm"]),
        ("Doğrulama", val_metrics["cm"]),
        ("Test", test_metrics["cm"]),
    ]
    class_names = ["Sağlam (0)", "Hasarlı (1)"]

    for ax, (title, cm) in zip(axes, cm_items):
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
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
    cm_path = os.path.join("data", "tek_kamera_rf_confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close(fig_cm)

    # 7. Feature Importance grafiği oluştur
    fig_fi, ax_fi = plt.subplots(figsize=(8, 5))
    imp_sorted = importances.sort_values(ascending=True)
    bars = ax_fi.barh(imp_sorted.index, imp_sorted.values, color="#1565c0")
    ax_fi.set_title("Random Forest Özellik Önem Dereceleri (Feature Importance)")
    ax_fi.set_xlabel("Önem Skoru")
    ax_fi.grid(axis="x", linestyle="--", alpha=0.4)

    for bar in bars:
        w = bar.get_width()
        ax_fi.text(
            w + 0.003,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.3f}",
            va="center",
            fontsize=8,
        )

    plt.xlim(0, imp_sorted.max() * 1.15)
    plt.tight_layout()
    fi_path = os.path.join("data", "tek_kamera_rf_feature_importance.png")
    plt.savefig(fi_path, dpi=150)
    plt.close(fig_fi)

    print("Oluşturulan grafikler:")
    print("-", cm_path)
    print("-", fi_path)


if __name__ == "__main__":
    main()
