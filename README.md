# Penghitung Kendaraan dengan Streamlit + YOLO

Aplikasi ini mendeteksi dan menghitung **bicycle, motorcycle, car, bus, dan truck**
pada gambar jalan raya. Hasil mencakup gambar beranotasi, jumlah per kelas,
skor confidence tiap deteksi, dan unduhan CSV.

## Struktur berkas

```text
vehicle_counter_streamlit/
├── app.py
├── utils.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Menjalankan secara lokal

Disarankan menggunakan Python 3.10 atau 3.11.

```bash
python -m venv .venv
```

Aktifkan lingkungan virtual:

- Windows PowerShell: `.venv\\Scripts\\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Pasang dependensi dan jalankan:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Buka alamat lokal yang ditampilkan Streamlit (biasanya `http://localhost:8501`).

## Bobot model

Secara default aplikasi menggunakan **YOLOv8n pralatih COCO** (`yolov8n.pt`).
Ultralytics akan mengunduh bobot tersebut ke cache lokal pada saat pertama kali
model dimuat jika file belum tersedia. Setelah tersedia, inferensi dilakukan
secara lokal; tidak ada panggilan API inferensi eksternal.

Untuk memakai bobot `.pt` sendiri, tempatkan file di proyek atau lingkungan
deployment, lalu atur variabel lingkungan `MODEL_PATH` ke lokasi file tersebut.
Model kustom sebaiknya dilatih dengan label kelas yang kompatibel; pemetaan ID
kelas di `utils.py` perlu disesuaikan jika urutan labelnya berbeda.

## Deploy ke Streamlit Community Cloud

1. Unggah `app.py`, `utils.py`, `requirements.txt`, dan `README.md` ke repositori GitHub.
2. Buat aplikasi baru di Streamlit Community Cloud.
3. Pilih repositori dan tetapkan `app.py` sebagai entry point.
4. Deploy. Pada proses pertama, lingkungan deployment perlu mengunduh bobot YOLO.

Untuk Replit, unggah berkas yang sama, jalankan `pip install -r requirements.txt`,
lalu gunakan perintah `streamlit run app.py --server.address 0.0.0.0`.

## Prapemrosesan singkat

Gambar dibaca sebagai RGB. Pipeline Ultralytics menangani perubahan ukuran
(letterbox agar rasio aspek terjaga), konversi ke tensor, normalisasi nilai piksel,
inferensi, dan non-maximum suppression (NMS) untuk mengurangi kotak yang tumpang
tindih. Hasil kotak dikembalikan ke koordinat gambar sumber.

## Catatan

- `confidence` mengatur batas minimum skor deteksi.
- `image_size` mengatur ukuran inferensi; ukuran lebih besar dapat membantu objek
  kecil, tetapi membutuhkan waktu dan memori lebih banyak.
- Model COCO mendeteksi objek umum. Kualitas hitungan dipengaruhi resolusi,
  sudut kamera, pencahayaan, objek yang saling menutupi, dan kualitas model.
- Aplikasi menghitung objek yang terlihat pada satu gambar, bukan melacak
  kendaraan antar-frame atau menghindari hitung ganda pada video.
