<div align="center">

<h1>✋ Hand Frame & Draw</h1>

<p><strong>A real-time, gesture-controlled webcam experience built with Python, MediaPipe, and OpenCV.</strong></p>

<p>Create a monochrome camera frame, draw in the air with your index finger, switch colors with an open palm, and reset everything using both hands.</p>

<p>
  <img alt="Python 3.14" src="https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white">
  <img alt="MediaPipe 0.10.35" src="https://img.shields.io/badge/MediaPipe-0.10.35-00A67E?logo=google&logoColor=white">
  <img alt="OpenCV 5.0" src="https://img.shields.io/badge/OpenCV-5.0-5C3EE8?logo=opencv&logoColor=white">
  <img alt="Windows" src="https://img.shields.io/badge/Platform-Windows-0078D4?logo=windows11&logoColor=white">
  <img alt="Local camera processing" src="https://img.shields.io/badge/Camera_processing-Local-2E7D32?logo=shield&logoColor=white">
</p>

<p>
  <a href="#-fitur-utama">Fitur</a> ·
  <a href="#-peta-gesture">Gesture</a> ·
  <a href="#-quick-start">Instalasi</a> ·
  <a href="#-cara-kerja">Arsitektur</a> ·
  <a href="#-pengujian">Pengujian</a>
</p>

</div>

---

## 🎯 Tentang proyek

Hand Frame & Draw adalah demo webcam multimode yang dikendalikan sepenuhnya melalui gestur tangan. Aplikasi dimulai dalam **Mode bingkai**, tempat dua gestur L membentuk area hitam-putih dengan scanline bergerak. Satu telunjuk kemudian dapat mengaktifkan **Mode gambar**, sehingga gerakan ujung jari berubah menjadi garis pada layar.

Seluruh frame kamera diproses secara lokal. Kode aplikasi tidak merekam, menyimpan, atau mengirim gambar dari webcam.

## ✨ Fitur utama

- **Pelacakan responsif** — worker kamera hanya menyimpan frame terbaru agar antrean lama tidak menambah latensi.
- **Frame gesture dinamis** — dua gestur L menentukan ROI hitam-putih secara real time.
- **Scanner dua arah** — scanline bergerak dari atas ke bawah lalu kembali ke atas di dalam ROI.
- **Corner-only viewfinder** — batas ROI hanya digambar pada delapan segmen sudut.
- **Air drawing** — ujung telunjuk mengendalikan kanvas persisten dengan garis ber-outline kontras.
- **Kontrol hands-free** — satu telapak mengganti warna; dua telapak kembali ke mode awal.
- **Tahan flicker** — countdown, warna, reset, dan ROI memiliki toleransi terhadap deteksi yang terputus sesaat.
- **Tampilan minimal** — tanpa landmark, skeleton, label tangan, atau penghitung FPS.
- **Aman saat berhenti** — kamera, MediaPipe, thread capture, dan jendela OpenCV selalu dibersihkan.

## 🖐️ Peta gesture

| Gesture | Tahan | Mode | Hasil |
| --- | ---: | --- | --- |
| Dua tangan membentuk **L + L** | — | Bingkai | Membentuk ROI hitam-putih dengan scanline |
| **☝️ Satu telunjuk** | 3 detik | Bingkai | Countdown `3 → 2 → 1`, lalu masuk Mode gambar |
| **☝️ Gerakkan telunjuk** | — | Gambar | Menggambar garis yang mengikuti ujung jari |
| **🖐️ Satu telapak / 5 jari** | ±0,45 detik | Gambar | Mengganti warna garis satu langkah |
| **🙌 Dua telapak / 10 jari** | ±0,65 detik | Semua | Membersihkan kanvas dan kembali ke Mode bingkai |

> [!TIP]
> Setelah mengganti warna, turunkan telapak sebentar sebelum mengulang gesture agar satu gerakan tidak memicu beberapa perubahan.

## 🚀 Quick start

### 1. Persyaratan

| Komponen | Versi / keterangan |
| --- | --- |
| Sistem operasi | Windows 10 atau Windows 11 |
| Python | 3.14.4 |
| Kamera | Webcam internal atau eksternal |

### 2. Buat virtual environment

Buka PowerShell di direktori proyek:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Jika PowerShell menolak skrip aktivasi, izinkan hanya untuk sesi terminal saat ini:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Pasang dependensi

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Dependensi utama dipin agar instalasi konsisten:

```text
mediapipe==0.10.35
opencv-contrib-python==5.0.0.93
numpy==2.5.1
```

> [!WARNING]
> Jangan memasang `opencv-python` bersamaan dengan `opencv-contrib-python`. Keduanya menyediakan modul `cv2` dan dapat menyebabkan konflik.

### 4. Jalankan aplikasi

```powershell
python main.py
```

Konfigurasi default menggunakan kamera `0`, resolusi `640×480`, maksimal dua tangan, dan tampilan mirror.

## ⌨️ Penggunaan CLI

```powershell
python main.py --camera 0 --width 640 --height 480 --max-hands 2 --no-mirror
```

| Opsi | Default | Keterangan |
| --- | ---: | --- |
| `--camera` | `0` | Indeks perangkat kamera |
| `--width` | `640` | Lebar frame yang diminta |
| `--height` | `480` | Tinggi frame yang diminta |
| `--max-hands` | `2` | Jumlah maksimum tangan; minimal `2` |
| `--no-mirror` | nonaktif | Menonaktifkan tampilan selfie/mirror |

Lihat seluruh opsi:

```powershell
python main.py --help
```

Kontrol keyboard:

- `Q` — keluar dari aplikasi.
- `Esc` — keluar dari aplikasi.

Klik jendela video terlebih dahulu jika tombol tidak merespons.

## 🧩 Cara kerja

```mermaid
flowchart LR
    Camera["Webcam"] --> Capture["Latest-frame worker"]
    Capture --> Tracker["MediaPipe Hand Landmarker"]
    Tracker --> Classifier["Gesture classifier"]
    Classifier --> Controller{"Gesture controller"}
    Controller -->|"L + L"| Frame["Frame mode<br/>Grayscale ROI + scanner"]
    Controller -->|"Index hold"| Draw["Draw mode<br/>Persistent canvas"]
    Frame --> Output["OpenCV window"]
    Draw --> Output
```

### Pipeline rendah latensi

1. `LatestFrameCapture` menguras backend kamera secara kontinu dan hanya mempertahankan frame terbaru.
2. Frame besar diperkecil untuk inferensi dengan sisi terpanjang maksimal `640` piksel, tanpa mengubah rasio aspek.
3. MediaPipe menghasilkan 21 landmark untuk setiap tangan.
4. Geometri gesture dikoreksi terhadap rasio aspek kamera agar konsisten pada 4:3 dan 16:9.
5. State machine berbasis waktu menangani countdown, debounce, pergantian warna, dan reset.
6. Hanya crop ROI yang dikonversi ke grayscale; area di luar ROI tidak diproses ulang.

### Mode bingkai

Empat ujung jari—ibu jari dan telunjuk dari kedua tangan—menentukan ROI. Delapan garis pendek membentuk sudut viewfinder, sedangkan scanline horizontal memakai pola gelombang segitiga agar bergerak bolak-balik tanpa berkedip. ROI terakhir dipertahankan sekitar `0,14` detik ketika deteksi terlewat sesaat.

### Mode gambar

Gesture telunjuk dipertahankan selama countdown tiga detik. Setelah aktif, setiap posisi `INDEX_FINGER_TIP` ditambahkan ke kanvas. Jarak yang tidak wajar otomatis memulai stroke baru agar pergantian atau deteksi ulang tangan tidak membuat garis liar melintasi layar.

## 📁 Struktur proyek

```text
hand-tracker/
├── main.py                 # Loop aplikasi dan overlay status
├── camera_stream.py        # Worker kamera latest-frame
├── hand_tracker.py         # Wrapper MediaPipe Hand Landmarker
├── gestures.py             # Klasifikasi jumlah dan pose jari
├── interaction.py          # State machine dan kanvas gambar
├── roi_filter.py           # ROI, grayscale, scanner, corner frame
├── PRODUCT.md              # Konteks dan prinsip produk
├── requirements.txt        # Dependensi dengan versi tetap
├── models/
│   └── hand_landmarker.task
└── tests/                  # Unit dan smoke tests
```

Model `models/hand_landmarker.task` adalah model float16 MediaPipe. SHA-256 yang diharapkan:

```text
FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1
```

Verifikasi checksum di PowerShell:

```powershell
(Get-FileHash .\models\hand_landmarker.task -Algorithm SHA256).Hash
```

## ✅ Pengujian

Jalankan seluruh unit test dan model smoke test:

```powershell
python -m unittest discover -s tests -v
```

Suite pengujian mencakup:

- worker kamera dan pembuangan frame lama;
- konversi landmark dan koreksi rasio aspek;
- klasifikasi gesture pada berbagai rotasi tangan;
- countdown dan toleransi dropout;
- pergantian warna dan reset 10 jari;
- persistensi, pemutusan, dan pembersihan stroke;
- grayscale ROI, scanline, dan corner frame;
- cleanup kamera, tracker, thread, dan jendela;
- pemuatan model MediaPipe.

Pengujian webcam manual tetap diperlukan karena hasil dipengaruhi perangkat, driver, pencahayaan, latar belakang, dan izin kamera.

## 🛠️ Troubleshooting

<details>
<summary><strong>Kamera tidak dapat dibuka</strong></summary>

1. Tutup aplikasi lain yang menggunakan kamera, seperti Teams, Zoom, atau Camera.
2. Buka **Settings → Privacy & security → Camera** dan izinkan akses untuk desktop apps.
3. Coba indeks lain, misalnya `python main.py --camera 1`.
4. Untuk webcam eksternal, coba port USB lain dan periksa driver di Device Manager.

</details>

<details>
<summary><strong>Layar hitam atau frame gagal dibaca</strong></summary>

- Pastikan penutup fisik webcam terbuka.
- Gunakan resolusi yang didukung kamera, misalnya `1280×720` atau `640×480`.
- Pastikan kamera tidak sedang dikunci aplikasi lain.

</details>

<details>
<summary><strong>ModuleNotFoundError untuk cv2 atau mediapipe</strong></summary>

Pastikan virtual environment aktif dan paket dipasang melalui interpreter yang sama:

```powershell
python -m pip install -r requirements.txt
python -m pip show mediapipe opencv-contrib-python
```

Jika beberapa distribusi OpenCV pernah terpasang:

```powershell
python -m pip uninstall opencv-python opencv-python-headless opencv-contrib-python
python -m pip install -r requirements.txt
```

</details>

<details>
<summary><strong>Tracking lambat atau kurang stabil</strong></summary>

- Gunakan pencahayaan yang cukup dan latar belakang yang tidak terlalu ramai.
- Pastikan seluruh telapak dan jari terlihat.
- Turunkan resolusi ke `640×480`.
- Hindari tangan saling menutupi; oklusi penuh tidak dapat dipulihkan dari frame kamera.
- Tutup aplikasi kamera lain agar driver tidak menambah antrean.

</details>

<details>
<summary><strong>Filter, countdown, atau pergantian mode tidak aktif</strong></summary>

- **Filter:** bentuk dua gestur L dengan ukuran ROI minimal sekitar 40 piksel.
- **Countdown:** luruskan hanya telunjuk; lipat ibu jari dan tiga jari lainnya.
- **Ganti warna:** buka lima jari pada satu tangan dan tahan hingga konfirmasi muncul.
- **Reset:** tampilkan dua telapak lengkap secara bersamaan.
- Lepaskan gesture sebentar sebelum mencoba memicunya kembali.

</details>

## 🔒 Privasi

Frame webcam hanya diproses di memori selama aplikasi berjalan. Kode proyek tidak menyimpan atau mengirim video maupun gambar kamera. Dependensi MediaPipe dapat mencoba koneksi telemetri diagnostik miliknya; koneksi tersebut berasal dari runtime pihak ketiga, bukan dari jalur pemrosesan atau pengiriman frame proyek ini.
