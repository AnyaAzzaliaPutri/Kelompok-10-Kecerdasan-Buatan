# Deteksi Kendaraan (car, van, truck) - YOLOv8n + KITTI

## Persiapan
- Python 3.12
- Koneksi internet (untuk install, dataset, dan bobot awal yolov8n.pt)
- Buka terminal di folder project ini

## Tahapan

### 1. Buat virtual environment
    python -m venv venv
    venv\Scripts\activate          (Windows)
    source venv/bin/activate       (Linux/Mac)

### 2. Install library
    pip install -r requirements.txt

### 3. Siapkan dataset
Unduh https://github.com/ultralytics/assets/releases/download/v0.0.0/kitti.zip (sekitar 390 MB),
lalu ekstrak ke folder `kitti`. Pastikan ada `kitti/images` dan `kitti/labels`.

### 4. Bagi data
    python prepare_data.py kitti
Hasil: folder `data` (600 train, 150 val, 200 test) dan `dataset_stats.json`.

### 5. Training
    python train.py
Hasil: `runs/kendaraan/` (model terbaik di `weights/best.pt`).
Kalau terputus, jalankan lagi perintah yang sama untuk melanjutkan.
Untuk latih ulang dari awal, hapus folder `runs/kendaraan`.

### 6. Evaluasi data test
    python evaluate.py
Hasil: `hasil_test.json`, `contoh/`, `gambar/contoh.png`.

### 7. Buat grafik dan diagram
    python plots.py
Hasil: `gambar/` dan `cm.json`.

### 8. Buat laporan
    python laporan.py
Hasil: `Laporan_Deteksi_Kendaraan.pdf`.

## Demo (bisa tanpa training)
    python infer.py foto.jpg
Ganti `foto.jpg` dengan gambar jalanmu. Hasil ada di `runs/demo/`.
Script memakai `model/best.pt`.

## Lisensi
KITTI: CC BY-NC-SA 3.0 (non-komersial). Ultralytics: AGPL-3.0.