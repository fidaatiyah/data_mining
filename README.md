# DFU-Seg — Prototype Web (v2)

Prototype web untuk sistem segmentasi dan pengukuran luas *Diabetic Foot
Ulcer* (DFU) menggunakan **YOLO11-Seg**, sebagai versi web dari sistem yang
dijelaskan pada **Bab 3.9 (Implementasi Sistem)** skripsi ini. Arsitektur
tetap client–server sesuai rancangan awal — hanya "client"-nya diganti dari
aplikasi mobile menjadi halaman web, agar bisa didemokan langsung dari
browser saat UAS.

Tampilan mengikuti desain kartu (upload di kiri, hasil di kanan) yang sudah
disesuaikan sebelumnya, dengan tambahan:
- Slider Confidence & IoU threshold yang langsung memengaruhi hasil inferensi.
- Dua citra hasil: overlay (mask + bounding box) dan mask biner murni.
- Panel "Performa Model (5 Metrik Evaluasi)" — IoU, Dice, Precision, Recall,
  mAP — yang bisa diedit langsung dan **tersimpan otomatis** di browser
  (localStorage), jadi tidak hilang saat halaman di-refresh.
- Analisis sekarang benar-benar memanggil backend Flask + YOLO11-Seg —
  bukan simulasi kanvas di browser lagi.

## Struktur proyek

```
dfu-web/
├── app.py                 # Backend Flask (REST API + serve halaman)
├── requirements.txt
├── models/
│   └── best.pt             # ⚠️ TARUH DI SINI model hasil training Colab Anda
├── templates/
│   └── index.html
├── static/
│   ├── css/style.css
│   └── js/script.js
├── uploads/                # citra yang diunggah pengguna (auto-generated)
└── results/                # citra hasil segmentasi (auto-generated)
```

## Cara menjalankan

1. **Taruh model hasil training** (file `best.pt` dari notebook Colab Anda)
   ke folder `models/`, sehingga menjadi `models/best.pt`.

   Kalau file ini belum ada, aplikasi tetap bisa jalan — otomatis memakai
   bobot YOLO11-Seg pretrained (COCO) sebagai **mode demo**, hanya untuk
   menunjukkan alur upload → inferensi → hasil. Hasil segmentasinya *tidak*
   akan spesifik ke luka DFU sebelum bobot hasil fine-tuning ditaruh.

2. Buat virtual environment (opsional tapi disarankan):
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   ```

3. Install dependency:
   ```bash
   pip install -r requirements.txt
   ```

4. Jalankan server:
   ```bash
   python app.py
   ```

5. Buka `http://localhost:5000` di browser.

## Alur sistem (sesuai Bab 3.9.2)

1. Pengguna mengunggah citra luka kaki melalui halaman web.
2. Backend melakukan praproses otomatis (resize ke 640×640, normalisasi)
   melalui pipeline internal Ultralytics.
3. Citra diteruskan ke model YOLO11-Seg untuk menghasilkan mask segmentasi.
4. Sistem menghitung luas luka dari mask menggunakan Persamaan 3.1 dan 3.2
   (lihat fungsi `compute_wound_area` di `app.py`).
5. Hasil (visualisasi mask overlay + luas piksel + persentase) ditampilkan
   di halaman web.

## Catatan penting untuk presentasi UAS

- Ini adalah **prototype**, sesuai arahan dosen — bukan pengganti aplikasi
  mobile pada rancangan akhir skripsi. Sampaikan bahwa arsitektur
  backend (Flask REST API + YOLO11-Seg) identik dengan yang dirancang untuk
  versi mobile; yang berbeda hanya lapisan antarmukanya.
- Kalau belum sempat menaruh `best.pt` sebelum presentasi, tetap jalankan
  saja — aplikasi otomatis fallback ke mode demo dan akan menampilkan
  pemberitahuan itu di halaman, jadi tidak terlihat seperti bug.
- Untuk deployment cepat non-lokal (misalnya biar bisa dibuka dosen dari
  laptop lain), bisa memakai `ngrok http 5000` setelah server jalan.
