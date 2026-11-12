# DOKUMENTASI LENGKAP SISTEM SKRINING ANOMALI BRAIN MRI (NeuroCADe)
## Panduan Arsitektur, Penjelasan Kode, dan Relevansi Naskah Skripsi
**Jurusan Teknik Informatika, Fakultas Ilmu Komputer, Universitas Sriwijaya**

---

## 1. Identitas dan Gambaran Umum Sistem

* **Nama Perangkat Lunak:** NeuroCADe (*Neurological Computer-Aided Detection & Screening System*)
* **Kategori Aplikasi:** Aplikasi Web Skrining Klinis Berbantuan Komputer (*Standalone Clinical CADe Web Prototype*)
* **Tujuan Pengembangan:** Memenuhi ketentuan wajib luaran produk perangkat lunak pada Jurusan Teknik Informatika Fasilkom UNSRI, yaitu merealisasikan model deteksi anomali tanpa supervisi (*unsupervised anomaly detection*) ke dalam produk terapan yang fungsional, terverifikasi, dan siap digunakan oleh tenaga medis/radiolog.
* **Model Inti Pembelajaran Mesin:** EfficientAD berbasis adaptasi domain *teacher* RadImageNet dan penalti *Out-of-Distribution* (OOD) MedMNIST (Konfigurasi Eksperimen K4).
* **Filosofi Arsitektur:** *Zero-Build & Zero-Dependency Native Architecture*. Sistem dirancang agar dapat dijalankan secara instan di lingkungan fasilitas kesehatan (faskes) tanpa memerlukan ekosistem Node.js, `npm`, atau *bundler* yang rumit. Peladen dijalankan menggunakan FastAPI (Python), sedangkan antarmuka klien menggunakan *Native ES6 Modules* dan akselerasi HTML5 Canvas 60 FPS.

---

## 2. Arsitektur Sistem dan Alur Inferensi *End-to-End*

Arsitektur perangkat lunak mengadopsi model *Client-Server* dua lapis yang terpisah secara tegas (*Separation of Concerns*):

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                          LAPISAN KLIEN (BROWSER)                            │
│                                                                             │
│  [ Unggah Citra / Pilih Sampel ] ──(FormData / multipart)──┐                │
│                                                            │                │
│  ┌───────────────────────────────────────────────────────┐ │                │
│  │ 60 FPS HTML5 Canvas Engine (TypedArray Manipulation)  │ │                │
│  │  - Panel 1: Citra Asli T2-FLAIR (256x256 px)          │ │                │
│  │  - Panel 2: Peta Panas Anomali (Jet Colormap)         │ │                │
│  │  - Panel 3: Brain-Masked Alpha Overlay (Slider a)     │ │                │
│  │  - Panel 4: Segmentasi Biner Lesi (Slider t)          │ │                │
│  └───────────────────────────────────────────────────────┘ │                │
│                                ▲                           │                │
│                   JSON Response│(Base64 Buffers)           │POST /predict   │
└────────────────────────────────┼───────────────────────────┼────────────────┘
                                 │                           │
┌────────────────────────────────┼───────────────────────────▼────────────────┐
│                          LAPISAN SERVER (FASTAPI)                           │
│                                                                             │
│  1. Validasi Masukan (Equivalence Partitioning & Boundary Value Analysis)   │
│  2. Ekstraksi Masker Morfologi ROI Otak (Binary Closing + Hole Filling)    │
│  3. Standardisasi Citra (256x256 px Grayscale -> 3-Channel Tensor)         │
│  4. Forward Pass PyTorch (Student-Teacher PDN-Small + Autoencoder)         │
│  5. Kalibrasi Kuantil Empiris (qa, qb) & Penekanan Latar Belakang          │
│  6. Filter Spasial Gaussian (sigma = 4,0) & Agregasi Skor Irisan (s)       │
│  7. Serialisasi Biner Base64 (Float32Array Anomaly Map + Uint8Array Masks) │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Dekomposisi Berkas dan Penjelasan Kode Sumber

### 3.1 Berkas Sisi Peladen (*Backend Python*)

#### A. `web_app/app.py` (Layanan REST API FastAPI)
* **Tanggung Jawab:** Menyediakan *entry point* layanan HTTP, konfigurasi CORS, penanganan siklus hidup aplikasi (*lifespan events*), dan *routing endpoint*.
* **Rincian *Endpoint*:**
  1. `GET /`: Menyajikan antarmuka pengguna `static/index.html`.
  2. `GET /api/health`: Memeriksa kesiapan *server*, perangkat keras inferensi aktif (CPU/CUDA), model *default* (`k4_final`), serta parameter kalibrasi kuantil ($q_{ST}$, $q_{AE}$, $\tau^*$).
  3. `GET /api/models`: Mengembalikan daftar model faktorial K1 s.d. K4 beserta varian *checkpoint*-nya.
  4. `GET /api/samples`: Menyajikan katalog 10 citra sampel bawaan BraTS2021 (5 Sehat dan 5 Glioma) beserta tautan masker anotasi pakar (*Ground Truth*).
  5. `POST /api/predict`: Menerima masukan citra (berkas unggahan atau ID sampel), parameter ambang batas $\tau$, mode cabang deteksi (`combined`, `local_st`, `global_ae`), dan kunci *checkpoint*. Melakukan validasi ketat (menolak non-citra, citra korup, citra kosong, atau resolusi abnormal) lalu meneruskannya ke mesin inferensi.

#### B. `web_app/inference_engine.py` (Mesin Inferensi dan Prapemrosesan Citra)
* **Tanggung Jawab:** Mengelola pemuatan bobot model PyTorch, prapemrosesan matriks citra, ekstraksi ROI morfologis, komputasi kuantil, dan penyandian *buffer* biner Base64.
* **Blok Kode Kritis:**
  1. `extract_brain_mask(image_tensor, threshold=0.01)`: Memisahkan parenkim otak dari latar belakang hitam tanpa supervisi menggunakan operasi morfologi biner:
     * *Intensity Thresholding* ($I > 0,01$).
     * *Binary Closing* dengan 2 iterasi untuk menutup celah kontur perifer.
     * *Binary Hole Filling* untuk menyatukan ventrikel hipointens ke dalam masker organ utuh.
     * *Connected Component Labeling* untuk mengambil komponen terbesar ($\arg\max_i |K_i|$) guna membuang artefak derau di luar tengkorak kepala.
  2. `predict_slice(...)`:
     * Melakukan inferensi *forward pass* pada model EfficientAD.
     * Menghitung peta anomali lokal $M_{ST} = \frac{1}{C}\sum (T(I) - S(I))^2$ dan global $M_{AE} = \frac{1}{C}\sum (A(I) - S'(I))^2$.
     * Menerapkan normalisasi kuantil empiris $\widehat{M} = 0,1 \cdot \frac{M - q_a}{q_b - q_a}$ dengan perlindungan pembagian nol $\max(q_b - q_a, 10^{-4})$.
     * Menerapkan penekanan latar belakang: piksel di luar ROI otak dipaksa bernilai $0,0$.
     * Menghaluskan peta anomali dengan filter Gaussian ($\sigma = 4,0$).
     * Mengemas matriks anomali `Float32Array` (256×256) dan masker biner `Uint8Array` ke dalam format Base64 untuk dikirimkan secara efisien ke *browser*.

#### C. `web_app/model.py` (Arsitektur Jaringan Saraf Tiruan)
* **Tanggung Jawab:** Mendefinisikan kelas PyTorch untuk komponen EfficientAD:
  * `PDN_Small`: Jaringan konvolusi 4-lapisan berbobot ringan dengan bidang reseptif lokal terbatas (33×33 piksel) dan 384 kanal keluaran.
  * `Autoencoder`: Jaringan penyandi-pendekode dengan *latent bottleneck* 64 kanal untuk menangkap anomali logis/global.
  * `EfficientAD`: Penggabungan *student*, *teacher*, dan *autoencoder*.

#### D. `web_app/tests/test_web_app.py` (Rangkaian Pengujian Otomatis)
* **Tanggung Jawab:** Melakukan verifikasi *Black-Box Testing* secara menyeluruh terhadap REST API:
  * **10 Kasus Uji Equivalence Partitioning (EP-01 s.d. EP-10):** Menguji partisi kelas sah (citra PNG, JPG, pemilihan sampel, pemilihan cabang) dan kelas tidak sah (dokumen non-citra .pdf/.txt, biner rusak, berkas 0 byte, resolusi terlalu kecil < 32×32 piksel, permintaan kosong).
  * **8 Kasus Uji Boundary Value Analysis (BVA-01 s.d. BVA-08):** Menguji nilai batas parameter ambang batas $\tau$ pada titik ekstrem: $\tau = -0,01$ (HTTP 422), $\tau = 0,00$ (HTTP 200), $\tau = 0,01$, $\tau = \tau^* = 0,01545$, $\tau = 0,50$, $\tau = 0,99$, $\tau = 1,00$, dan $\tau = 1,01$ (HTTP 422).
  * **Tolok Ukur Latensi:** Mengukur waktu tanggap inferensi murni mesin (*engine latency*) dan waktu putaran penuh HTTP (*round-trip latency*) sebanyak 30 iterasi pengujian.

---

### 3.2 Berkas Sisi Klien (*Frontend Native ES6 Modules*)

Direktori `web_app/static/js/` diorganisasikan berdasarkan kaidah *Single Responsibility Principle* (SRP):

#### A. `web_app/static/js/state.js` (Manajemen Status Reaktif)
* **Tanggung Jawab:** Menyimpan konstanta kanvas (`CANVAS_SIZE = 256`, `TOTAL_PIXELS = 65536`), deskripsi cabang deteksi, serta objek reaktif tunggal `state`.
* **Properti Utama:** Menyimpan nilai ambang aktif (`currentTau`), opasitas aktif (`currentOpacity`), sampel aktif (`activeSampleId`), model terpilih (`selectedExperiment`), dan penampung *buffer* biner TypedArray (`origRgbBytes`, `anomalyMap`, `roiMask`, `gtMask`, `heatmapRgb`).

#### B. `web_app/static/js/utils.js` (Fungsi Transformasi Murni)
* **Tanggung Jawab:** Menyediakan fungsi-fungsi utilitas deterministik tanpa efek samping:
  * `fmtComma(val, decimals)`: Format angka desimal menggunakan koma standar Indonesia.
  * `base64ToUint8Array(b64)` dan `base64ToFloat32Array(b64)`: Mengonversi biner Base64 langsung ke memori TypedArray JavaScript.
  * `computeBoundaryEdges(maskU8)`: Algoritma deteksi tepi batas 1-piksel (*4-connectivity edge contour*) untuk menampilkan garis kontur lesi secara tegas di atas kanvas.
  * `jetColormapRgb(v)`: Fungsi pewarnaan Jet colormap matematika murni tanpa ketergantungan pustaka visualisasi eksternal.
  * `decodeDataUrlToRgba(dataUrl)`: Memuat citra PNG menjadi matriks piksel mentah RGBA.
  * `showAlert(...)` dan `hideAlert()`: Mengendalikan visibilitas bilah peringatan validasi EP/BVA.

#### C. `web_app/static/js/api.js` (Abstraksi Komunikasi REST API)
* **Tanggung Jawab:** Mengisolasi seluruh pemanggilan HTTP asinkron (`fetch`) ke *endpoint* peladen FastAPI (`fetchHealth`, `fetchSamples`, `fetchModels`, `runPredictionApi`). Mengirim data menggunakan `FormData` *multipart*.

#### D. `web_app/static/js/renderer.js` (Mesin Perender Kanvas 60 FPS dan Kalkulator Metrik)
* **Tanggung Jawab:**
  * `renderInteractivePanels(dom)`: Menggambar 4 panel kanvas secara simultan menggunakan `ImageData`:
    * Panel 1: Citra Asli T2-FLAIR beserta batas ROI otak.
    * Panel 2: Peta Panas Anomali Jet Colormap terkalibrasi di dalam ROI otak.
    * Panel 3: Brain-Masked Alpha Overlay (perpaduan citra anatomi dan peta panas dengan bobot $\alpha$).
    * Panel 4: Segmentasi Biner Lesi ($M \ge \tau$) dengan warna merah koral, kontur tepi putih-merah muda, dan kontur sian *Ground Truth* pakar.
  * **Kalkulator Metrik Klinis Real-Time:** Menghitung luas lesi terhadap parenkim otak, skor Dice interaktif, skor IoU, serta pembaruan status kartu keputusan (*Normal* vs *Terindikasi Anomali*) seketika saat slider $\tau$ digeser.
  * `attachCanvasInspector(canvasEl, dom)`: Mengaktifkan inspeksi piksel saat kursor digerakkan di atas kanvas (menampilkan koordinat $(x,y)$, skor anomali kontinu, dan zona anatomi).
  * `exportClinicalReportPng(dom)`: Menghasilkan gambar komposit laporan penapisan klinis resolusi tinggi (1240×480 piksel) siap unduh.
  * `exportTelemetryJson(dom)`: Menyalin seluruh telemetri diagnostik ke papan klip (*clipboard*).

#### E. `web_app/static/js/main.js` (Pengendali Utama dan Penangan Event)
* **Tanggung Jawab:** Mengorkestrasi interaksi antarmuka pengguna:
  * Penukaran tab (*Tab Switching*) antara Sampel Bawaan dan Unggah Berkas.
  * Penanganan *Drag-and-Drop* dan seleksi berkas citra.
  * Pengendali *slider* $\tau$ dan $\alpha$ yang memicu *rendering loop* 60 FPS.
  * Penegakan batasan nilai input (BVA) pada input teks $\tau$: otomatis menolak input di luar rentang $[0,00; 1,00]$ dengan *alert banner* interaktif.
  * Penanganan tombol ekspor laporan PNG dan penyalinan telemetri JSON.
  * Fungsi *bootstrapper* `initApp()` saat `DOMContentLoaded`.

---

## 4. Pemetaan dan Relevansi Langsung dengan Naskah Skripsi

Perangkat lunak ini bukan sekadar pelengkap demonstrasi, melainkan pilar implementasi utama yang terhubung langsung dengan setiap bab dalam naskah skripsi:

| Bagian Skripsi | Rujukan Subbab / Tabel | Relevansi dan Manifestasi pada Perangkat Lunak |
| :--- | :--- | :--- |
| **BAB I** | Subbab 1.6 (Batasan Masalah Butir 7) | Menetapkan batasan implementasi perangkat lunak pada purwarupa aplikasi web lokal berbasis FastAPI untuk visualisasi interaktif dan validasi inferensi tanpa koneksi langsung ke PACS rumah sakit. |
| **BAB II** | Subbab 2.2.8 & 2.2.9 | Mengadopsi metodologi rekayasa perangkat lunak model *Prototyping* (Pressman & Maxim, 2020) serta kaidah pengujian perangkat lunak kotak hitam (*Black-Box Testing*) berbasis *Equivalence Partitioning* dan *Boundary Value Analysis* (Myers et al., 2011). |
| **BAB III** | Subbab 3.4.5 & 3.5 | Pilihan model inferensi pada antarmuka menyediakan 4 varian konfigurasi eksperimen faktorial $2 \times 2$ (K1, K2, K3, dan K4). Parameter kalibrasi kuantil ($q_a, q_b$) dan ambang batas optimal $\tau^*$ yang dirumuskan pada Bab III diintegrasikan langsung sebagai konfigurasi baku sistem. |
| **BAB IV** | Subbab 4.2 (Analisis Kebutuhan) | Mengimplementasikan 8 Kebutuhan Fungsional (FR-01 s.d. FR-08) dan 4 Kebutuhan Non-Fungsional (NF-01 s.d. NF-04). |
| **BAB IV** | Subbab 4.3 (Perancangan Sistem) | Realisasi langsung dari diagram arsitektur sistem, *Use Case Diagram* (4 *use case* klinis), *Activity Diagram*, *Sequence Diagram*, dan *Wireframe* antarmuka pengguna. |
| **BAB IV** | Subbab 4.4 (Implementasi) | Pemaparan kode modul mesin inferensi Python (`extract_brain_mask`, kalibrasi kuantil) dan kode manipulasi biner *canvas* JavaScript. |
| **BAB IV** | Subbab 4.5 (Pengujian Sistem) | Hasil pengujian otomatis 10 kasus uji EP (Tabel IV-15) dan 8 kasus uji BVA (Tabel IV-16) dengan tingkat kelulusan 100%, serta verifikasi tolok ukur latensi CPU lokal ($435,26 \pm 7,10\text{ ms}$, Tabel IV-17). |
| **BAB V** | Subbab 5.4.1 & 5.4.2 | Citra visualisasi kualitatif 4 panel pada Gambar V-4 dan Gambar V-5 dihasilkan langsung melalui antarmuka perangkat lunak ini. Dokter dapat mengamati fenomena pemulihan kuantil dan segmentasi lesi tumor secara interaktif. |
| **BAB VI** | Subbab 6.1 (Kesimpulan Butir 4) | Menegaskan keberhasilan perealisasian produk perangkat lunak CADe berbasis web dengan pemenuhan seluruh spesifikasi fungsional dan latensi di bawah 1 detik per irisan. |
| **BAB VI** | Subbab 6.2 (Saran Butir 4) | Merumuskan saran pengembangan lanjutan perangkat lunak di masa mendatang, yaitu integrasi modul DICOM dan protokol PACS rumah sakit. |

---

## 5. Lembar Tanya-Jawab Ujian Skripsi / Sidang Komprehensif

Berikut adalah rangkuman pertanyaan kritis yang berpotensi diajukan oleh dosen penguji terkait aspek Rekayasa Perangkat Lunak dan implementasi *software*, beserta jawaban berbobot ilmiah yang disarankan:

### Q1: *"Mengapa memilih arsitektur Native ES6 Module di frontend daripada menggunakan framework modern seperti React atau Vue?"*
> **Jawaban:**
> *"Alasan utamanya adalah efisiensi operasional dan kemudahan distribusi klinis (prinsip Zero-Build & Zero-Dependency). 
> Pertama, lingkungan fasilitas kesehatan membutuhkan sistem yang ringan dan tidak bergantung pada instalasi runtime Node.js, `npm`, atau kompilasi bundler (Webpack/Vite) yang rentan mengalami masalah dependensi versi. 
> Kedua, untuk manipulasi matriks piksel biner berkecepatan tinggi pada 4 kanvas secara simultan, manipulasi langsung pada array biner TypedArray (`Float32Array` dan `Uint8ClampedArray`) jauh lebih responsif dan hemat memori dibandingkan overhead Virtual DOM yang dimiliki React/Vue. Hal ini menjamin slider interaktif berjalan stabil pada 60 frame per detik."*

### Q2: *"Bagaimana software ini mencegah pembagian nol pada model baseline yang mengalami keruntuhan kuantil (K1 dan K2)?"*
> **Jawaban:**
> *"Pada modul `inference_engine.py`, diterapkan mekanisme pembatas penyebut $\max(q_b - q_a, 10^{-4})$. Pada model baseline K1 dan K2 di mana terjadi fenomena quantile plateau error ($q_a = q_b$), penyebut tidak pernah bernilai nol murni sehingga server terhindar dari ZeroDivisionError atau lonjakan nilai inf/NaN. Meskipun demikian, visualisasi antarmuka secara transparan menunjukkan bahwa model K1 dan K2 menghasilkan artefak kontur semu di batas organ akibat nilai rentang kuantil yang abnormal, membuktikan keunggulan model usulan K4."*

### Q3: *"Mengapa penyesuaian ambang batas tau dan opasitas alpha tidak mengirimkan request berulang ke server?"*
> **Jawaban:**
> *"Ini adalah keunggulan desain asinkron kami. Server hanya dipanggil sekali pada saat inferensi awal (`POST /api/predict`). Server mengirimkan citra asli dan matriks anomali mengambang (`Float32Array`) dalam format biner Base64 ke browser. Setelah didekode di memori klien, seluruh operasi thresholding biner ($M \ge \tau$), pewarnaan alpha, dan kalkulasi Dice Score dilakukan langsung oleh browser menggunakan perulangan teroptimasi. Dengan demikian, beban server tidak terbebani dan pengguna mendapatkan pengalaman interaktif instan tanpa latensi jaringan."*

### Q4: *"Bagaimana Anda menguji keandalan perangkat lunak ini sebelum disidangkan?"*
> **Jawaban:**
> *"Pengujian dilakukan secara otomatis menggunakan metode Black-Box Testing berbasis dua teknik standar rekayasa perangkat lunak (Myers et al., 2011), yaitu Equivalence Partitioning (EP) dengan 10 kasus uji untuk memvalidasi penanganan masukan sah dan penolakan masukan tidak sah, serta Boundary Value Analysis (BVA) dengan 8 kasus uji untuk menguji kekokohan sistem pada nilai batas parameter tau di titik ekstrem. Seluruh 18 kasus uji dinyatakan lulus 100% dan terdokumentasi pada Tabel IV-15 dan Tabel IV-16 naskah skripsi."*

