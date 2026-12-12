"""
Melatih dua model dari data Kane et al. (ESM mind-wandering).

1. Supervised  : Decision Tree, label = melamun atau tidak (kolom esm01).
2. Unsupervised: K-Means, mengelompokkan orang berdasarkan rata-rata pola perasaannya.

Cara jalankan (dari folder proyek):
    python train.py data/Kane_ESM_L1_1.csv
Hasilnya: models/*.joblib dan reports/hasil_latih.txt
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix, f1_score, silhouette_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Kolom ESM yang dipakai sebagai fitur. Nama di kanan dipakai juga di aplikasi.
FITUR = {
    "esm07": "Seberapa fokus kamu sekarang",
    "esm10": "Pikiran terasa jelas",
    "esm16": "Saya merasa bahagia",
    "esm20": "Saya merasa cemas",
    "esm21": "Saya merasa lelah",
}
KOLOM_FITUR = list(FITUR.keys())
LABEL = "esm01"      # 1 = melamun (ya), 2 = tidak. Lihat README.
GRUP = "subjnumb"    # identitas orang, dipakai agar tidak bocor antar lipatan
SEED = 42

BASE = Path(__file__).parent
MODEL_DIR = BASE / "models"
REPORT_DIR = BASE / "reports"


def muat_data(path):
    d = pd.read_csv(path)
    for c in [LABEL] + KOLOM_FITUR:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    # hanya baris yang punya jawaban melamun/tidak dan semua fitur terisi
    d = d[d[LABEL].isin([1, 2])].dropna(subset=KOLOM_FITUR).copy()
    d["y"] = (d[LABEL] == 1).astype(int)
    return d


def latih_supervised(d, laporan):
    X = d[KOLOM_FITUR].values
    y = d["y"].values
    grup = d[GRUP].values

    def model_baru():
        return DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=50, class_weight="balanced", random_state=SEED
        )

    cv = GroupKFold(n_splits=5)
    pred_pohon, pred_tebakan = np.zeros_like(y), np.zeros_like(y)
    for latih, uji in cv.split(X, y, grup):
        pohon = model_baru().fit(X[latih], y[latih])
        pred_pohon[uji] = pohon.predict(X[uji])
        tebakan = DummyClassifier(strategy="most_frequent").fit(X[latih], y[latih])
        pred_tebakan[uji] = tebakan.predict(X[uji])

    laporan.append("=== SUPERVISED: Decision Tree (GroupKFold 5, per orang) ===")
    laporan.append(f"Jumlah baris: {len(y)}, jumlah orang: {d[GRUP].nunique()}")
    laporan.append(f"Proporsi melamun: {y.mean():.3f}")
    laporan.append(f"Tebakan mayoritas  -> Macro F1 {f1_score(y, pred_tebakan, average='macro'):.3f}")
    laporan.append(f"Decision Tree      -> Macro F1 {f1_score(y, pred_pohon, average='macro'):.3f}")
    laporan.append("Confusion matrix (baris = kenyataan, kolom = tebakan; 0 tidak, 1 melamun):")
    laporan.append(str(confusion_matrix(y, pred_pohon)))

    model_akhir = model_baru().fit(X, y)
    laporan.append("Aturan pohon (bisa dibaca manusia):")
    from sklearn.tree import export_text
    laporan.append(export_text(model_akhir, feature_names=[FITUR[c] for c in KOLOM_FITUR]))

    joblib.dump(
        {"model": model_akhir, "fitur": KOLOM_FITUR, "nama_fitur": FITUR},
        MODEL_DIR / "model_melamun.joblib",
    )


def latih_unsupervised(d, laporan):
    # rata-rata per orang, satu baris per orang
    per_orang = d.groupby(GRUP)[KOLOM_FITUR].mean()
    skala = StandardScaler().fit(per_orang.values)
    Z = skala.transform(per_orang.values)

    laporan.append("")
    laporan.append("=== UNSUPERVISED: K-Means pada rata-rata per orang ===")
    laporan.append(f"Jumlah orang: {len(per_orang)}")
    # pilih k dengan silhouette tertinggi (k 2 sampai 5)
    skor = {}
    for kk in range(2, 6):
        km_uji = KMeans(n_clusters=kk, n_init=10, random_state=SEED).fit(Z)
        skor[kk] = silhouette_score(Z, km_uji.labels_)
        laporan.append(f"k={kk}: silhouette {skor[kk]:.3f}")
    k = max(skor, key=skor.get)
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
    laporan.append(f"Model dipakai: k={k} (silhouette tertinggi)")

    # deskripsi tiap kelompok: fitur yang paling tinggi/rendah dibanding rata-rata semua orang
    deskripsi = {}
    pusat = pd.DataFrame(skala.inverse_transform(km.cluster_centers_), columns=KOLOM_FITUR)
    for i, baris in pusat.iterrows():
        selisih = (baris - per_orang.mean()) / per_orang.std()
        tinggi = selisih.sort_values(ascending=False)
        deskripsi[int(i)] = {
            "naik": [FITUR[c] for c in tinggi.index[:2]],
            "turun": [FITUR[c] for c in tinggi.index[-2:]],
            "jumlah_orang": int((km.labels_ == i).sum()),
        }
        laporan.append(
            f"Kelompok {i} ({deskripsi[int(i)]['jumlah_orang']} orang): "
            f"lebih tinggi pada {deskripsi[int(i)]['naik']}, "
            f"lebih rendah pada {deskripsi[int(i)]['turun']}"
        )

    joblib.dump(
        {"skala": skala, "kmeans": km, "fitur": KOLOM_FITUR, "deskripsi": deskripsi},
        MODEL_DIR / "model_kelompok.joblib",
    )


def main():
    if len(sys.argv) < 2:
        print("Pakai: python train.py <path ke Kane_ESM_L1_1.csv>")
        sys.exit(1)
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    d = muat_data(sys.argv[1])
    laporan = []
    latih_supervised(d, laporan)
    latih_unsupervised(d, laporan)

    teks = "\n".join(laporan)
    (REPORT_DIR / "hasil_latih.txt").write_text(teks, encoding="utf-8")
    print(teks)


if __name__ == "__main__":
    main()
