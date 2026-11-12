# NeuroCADe: Brain MRI Anomaly Detection and Localization Web Application

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.162.0-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A clinical-grade, high-performance web workstation for **unsupervised anomaly detection and lesion localization in Brain MRI (T2-FLAIR)**. Built on the **EfficientAD (PDN-Small)** architecture adapted with **RadImageNet** medical domain knowledge and **MedMNIST** out-of-distribution penalty distillation.

Developed as a software product fulfillment for Undergraduate Thesis (*Skripsi*) at **Jurusan Teknik Informatika, Fakultas Ilmu Komputer, Universitas Sriwijaya (UNSRI)**.

> 📖 **Dokumentasi Lengkap & Relevansi Skripsi:** Silakan merujuk pada [DOKUMENTASI_SOFTWARE.md](DOKUMENTASI_SOFTWARE.md) untuk pembahasan arsitektur modular, penjelasan detail berkas kode, relevansi per bab skripsi, dan panduan tanya-jawab sidang komprehensif.

---

## Key Features

- **End-to-End Unsupervised Screening:** Detects subtle brain lesions (e.g., glioblastoma, edema) without requiring pixel-level anomaly training annotations.
- **Client-Server RESTful Architecture:** Asynchronous **FastAPI** backend with low-latency PyTorch in-memory model execution.
- **60 FPS Interactive Client Rendering:** Leverages HTML5 `<canvas>` and typed binary buffers (`Float32Array`) to recompute segmentation masks in $< 1.5\text{ ms}$ per frame upon dragging the threshold ($\tau$) slider, completely eliminating server round-trips.
- **4-Panel Synchronized Radiological Viewport:**
  1. **Original MRI:** Preprocessed 2D T2-FLAIR slice ($256 \times 256$ pixels).
  2. **Calibrated Anomaly Heatmap:** Normalized spatial score map mapped via Jet colormap.
  3. **Brain-Masked Alpha Overlay:** Heatmap blended seamlessly over cranial anatomy ($\alpha = 55\%$) with non-brain background suppression.
  4. **Binary Lesion Mask:** Segmented pathology ($M(x,y) \ge \tau$) with real-time lesion area percentage and ground truth contour alignment.
- **Automated Morphological Brain Extraction:** Fully autonomous cranial parenchyma masking without reliance on external skull-stripping toolkits.
- **Shadcn/UI & Radix Zinc Dark Design:** High-contrast clinical theme optimized for radiologist eye comfort and precise grayscale inspection.
- **Comprehensive Quality Assurance:** Verified with 10 Equivalence Partitioning (EP) and 8 Boundary Value Analysis (BVA) automated test cases (100% pass rate).

---

## Repository Structure

```text
├── DOKUMENTASI_SOFTWARE.md     # Penjelasan lengkap arsitektur, kode, dan relevansi skripsi
├── app.py                      # FastAPI application and RESTful route definitions
├── inference_engine.py         # PyTorch inference engine, ROI segmentation, and calibration
├── model.py                    # PDN-Small, Autoencoder, and EfficientAD neural network architecture
├── requirements.txt            # Pinned Python package dependencies
├── .gitignore                  # Git ignore rules for virtual environments and caches
├── model/                      # Self-contained model checkpoint directory
│   └── v1_model_bmad_brain_radimagenet_final.pth  # Trained K4 weights (30.76 MB)
├── samples/                    # Built-in test gallery slices from BraTS2021 test split
│   ├── manifest.json           # Catalog metadata for test samples
│   ├── normal/                 # 5 healthy brain slices (00000_96.png, etc.)
│   ├── tumor/                  # 5 glioma tumor slices (00002_84.png, etc.)
│   └── tumor_labels/           # Expert ground truth binary masks
├── static/                     # Frontend client assets
│   ├── index.html              # Single-page clinical dashboard DOM
│   ├── style.css               # Shadcn/Radix zinc dark theme styles
│   └── js/                     # Native ES6 modular client architecture
│       ├── state.js            # Reactive application state and constants
│       ├── utils.js            # Pure binary decoders, colormaps, and edge detection
│       ├── api.js              # FastAPI REST client abstraction
│       ├── renderer.js         # 60 FPS HTML5 Canvas engine and KPI calculator
│       └── main.js             # Event listeners, DOM binding, and bootstrapper
└── tests/
    ├── test_web_app.py         # Automated EP and BVA Black-Box test suite
    ├── capture_screenshots.py  # Headless browser automated screenshot capture
    └── test_results.json       # Exported test results and latency telemetry
```

---

## Quick Start

### 1. Prerequisites
- Python 3.10, 3.11, or 3.12
- Git

### 2. Clone Repository
```bash
git clone https://github.com/<your-username>/neurocade-brain-mri-web.git
cd neurocade-brain-mri-web
```

### 3. Setup Virtual Environment
```bash
# Windows
python -m venv .venv
.\.venv\Scripts\activate

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Launch the Server
```bash
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Open your browser and navigate to:
```
http://127.0.0.1:8000
```

---

## RESTful API Endpoints

Interactive Swagger documentation is automatically available at `http://127.0.0.1:8000/docs`.

### 1. Health Check
`GET /api/health`
Returns compute device (CPU/CUDA), model checkpoint metadata, and calibration quantiles.

### 2. Sample Catalog
`GET /api/samples`
Returns the metadata catalog of 10 built-in representative test slices (Normal and Glioma).

### 3. Predict Anomaly
`POST /api/predict`
Accepts `multipart/form-data`:
- `file`: MRI image file (`.png`, `.jpg`, `.jpeg`) OR `sample_id`: Preset slice ID (e.g. `tumor_01`, `normal_01`)
- `tau`: Optional segmentation threshold $\tau \in [0.00, 1.00]$ (default: `0.01545`)
- `branch_mode`: `combined` (default), `local_st`, or `global_ae`

**Sample JSON Response:**
```json
{
  "status": "success",
  "filename": "00002_84.png",
  "metrics": {
    "slice_score": 1.82829,
    "st_branch_score": 3.45077,
    "ae_branch_score": 0.30876,
    "threshold_tau": 0.01545,
    "default_tau_star": 0.01545,
    "is_anomaly": true,
    "verdict": "Terindikasi Anomali",
    "lesion_pixels": 6606,
    "brain_roi_pixels": 19915,
    "lesion_area_percentage": 33.17,
    "brain_coverage_percentage": 30.39,
    "inference_time_ms": 435.26
  },
  "ground_truth_evaluation": {
    "has_ground_truth": true,
    "dice_score": 0.7815,
    "iou_score": 0.6414
  }
}
```

---

## Automated Verification & Testing

To execute the automated Black-Box testing suite:
```bash
python -m tests.test_web_app
```

### Verification Summary
- **Equivalence Partitioning (EP):** 10 / 10 passed (100%). Correct handling of valid formats (`.png`, `.jpg`), presets, corrupted images, invalid extensions (`.pdf`), and zero-byte files.
- **Boundary Value Analysis (BVA):** 8 / 8 passed (100%). Rigorous validation across $\tau \in \{-0.01, 0.00, 0.01, 0.01545, 0.50, 0.99, 1.00, 1.01\}$.
- **Latency Benchmark:**
  - Local CPU (AMD Ryzen 5): $435.26 \pm 7.10\text{ ms}$ per slice.
  - Accelerator GPU (NVIDIA Tesla T4): $3.78 \pm 0.42\text{ ms}$ per slice.
  - Client-side Canvas update: $< 1.5\text{ ms}$ ($> 60\text{ FPS}$).

---

## References

1. **Batzner, K., Heckler, L., & König, R. (2024).** EfficientAD: Accurate visual anomaly detection at millisecond-level latencies. *IEEE/CVF WACV 2024*, pp. 128-138.
2. **Mei, X., et al. (2022).** RadImageNet: An open radiologic deep learning research dataset for effective transfer learning. *Radiology: Artificial Intelligence*, 4(5), e210315.
3. **Bao, J., et al. (2024).** BMAD: Benchmarks for medical anomaly detection. *IEEE/CVF CVPRW 2024*, pp. 4031-4041.
4. **Pressman, R. S., & Maxim, B. R. (2020).** *Software Engineering: A Practitioner's Approach* (9th ed.). McGraw-Hill Education.

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

