# Daily Doose (prototipe deteksi melamun)

Aplikasi Daily Doose yang memperkirakan apakah seseorang sedang melamun dari lima perasaannya,
lalu menempatkannya ke salah satu pola kelompok. Data dari Kane et al. (ESM, mind-wandering).

## Isi folder
- `train.py`: melatih dua model dan menyimpannya. Dijalankan sekali.
- `app.py`: aplikasi Streamlit. Hanya memakai model yang sudah disimpan.
- `models/`: hasil latih (`model_melamun.joblib`, `model_kelompok.joblib`).
- `reports/hasil_latih.txt`: angka evaluasi dan aturan pohon. Ini yang dibuka saat presentasi.
- `data/Kane_ESM_L1_1.csv`: data mentah ESM.

## Cara menjalankan
```
pip install -r requirements.txt
python train.py data/Kane_ESM_L1_1.csv     # opsional, model sudah tersedia
streamlit run app.py
```

## Alur dari awal sampai akhir
1. Data ESM: tiap baris adalah satu laporan dari satu orang pada satu waktu.
2. Label: `esm01` (1 = melamun, 2 = tidak). Hanya baris yang terisi yang dipakai.
3. Fitur: lima item perasaan (`esm07`, `esm10`, `esm16`, `esm20`, `esm21`).
4. Supervised: Decision Tree dievaluasi dengan GroupKFold per orang, dibandingkan dengan tebakan mayoritas.
5. Unsupervised: rata-rata tiap orang dikelompokkan dengan K-Means. Jumlah kelompok dipilih dengan silhouette.
6. Aplikasi memuat model, menghitung perkiraan, lalu menyimpan jawaban ke `data/jawaban.csv`.

## Hal yang harus dicek sebelum presentasi
- Asumsi kode `esm01`: 1 = ya, 2 = tidak. Skrip PDF dari Kane tidak menyebut kode ini secara eksplisit. Cek ulang di codebook OSF.
- Fitur adalah perasaan yang dilaporkan bersamaan dengan lamunan, jadi model mengukur hubungan, bukan prediksi ke depan.
- Data hanya dari 274 orang dalam penelitian Kane. Belum tentu mewakili mahasiswa Indonesia.
- Angka di `reports/hasil_latih.txt` harus dibaca langsung dari file itu, bukan dari catatan ini.
