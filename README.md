# BoneScan AI — Musculoskeletal Fracture Research Workstation (v4.0)

[![CI](https://github.com/paula785/bone_fracture_detection/actions/workflows/ci.yml/badge.svg)](https://github.com/paula785/bone_fracture_detection/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.156-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch CUDA 12.4](https://img.shields.io/badge/PyTorch-2.6%20CUDA%2012.4-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Runtime GPU](https://img.shields.io/badge/ONNX%20Runtime-CUDAExecutionProvider-005CED)](https://onnxruntime.ai/)
[![Orthanc PACS](https://img.shields.io/badge/Orthanc%20PACS-1.12.6%20DICOMweb-1E88E5)](https://www.orthanc-server.com/)
![Research Prototype](https://img.shields.io/badge/Status-Research%20Prototype-amber)

*Research prototype for musculoskeletal fracture analysis; experimental outputs require clinician review and have not completed independent clinical validation.*

![BoneScan AI Research Workstation](docs/assets/workstation_desktop.jpg)

---

## Overview & Key Capabilities

**BoneScan AI** is a single-operator musculoskeletal radiograph (X-ray) analysis and DICOMweb research workstation combining multi-model GPU inference, transparent component scoring, source-pixel DICOM windowing, and standards-based DICOM SEG/SR round-tripping:

- **Zero-Footprint HTML5 Canvas PACS Viewer (`http://127.0.0.1:8000`):** Hardware-accelerated pan/zoom, LUT inversion, bone contrast preset, raw-vs-AI spacebar flash, overlay threshold filtering (display-only), and interactive attention/overlay layers.
- **Integrated Local Orthanc 1.12.6 DICOMweb PACS (`http://127.0.0.1:8042`):** Managed via Docker Compose (`infra/compose.yaml`) with server-side Basic Auth credentials stored in `.env` and `infra/orthanc.json` (never sent to the browser).
- **True Source-Pixel DICOM Windowing:** Interactive **Center** and **Width** adjustments (`GET /api/records/{id}/preview`) re-render original 12/16-bit CR/DX pixels on the server using Modality LUT and VOI LUT (`LINEAR`, `LINEAR_EXACT`, `SIGMOID`) without rerunning AI or altering the assessment.
- **Referenced DICOM SEG & Enhanced SR Export:** Explicitly exports derived **Enhanced SR** (marked `RESEARCH ONLY; UNVERIFIED`) and **Binary SEG** (populated strictly from genuine neural segmentation polygons) back to Orthanc via STOW-RS with idempotent retry SOP Instance UIDs.
- **Local SQLite Research History:** Stores study records in `runtime/history.sqlite3` with opaque artifact directories (`source`, `visualizations.json`), automatic cleanup of unsaved records (1-hour TTL / max 20 recent), and zero browser storage of images or findings.
- **Hardened Single-Worker Execution:** `run_server.py` reserves port `8000` before loading models to avoid duplicate GPU allocations; `InferenceService` runs one dedicated worker thread (`ThreadPoolExecutor(max_workers=1)`) with bounded queue admission (HTTP `429`), 25 MiB streaming body limits (HTTP `413`), request correlation (`X-Request-ID`), and `Server-Timing` telemetry.

---

## System Architecture

```mermaid
flowchart TD
    UI["Browser PACS UI ('frontend/')"] <--> API["FastAPI + BodyLimitMiddleware ('backend/app.py')"]
    PACS["Orthanc 1.12.6 DICOMweb ('infra/compose.yaml')"] <--> API
    API --> SVC["InferenceService ('ThreadPoolExecutor max_workers=1', queue<=3)"]
    SVC --> PREP["RadiographPreprocessor ('DICOM CR/DX LUTs + LAB CLAHE')"]
    PREP --> M1["Stage 1: YOLOv8s-seg FracAtlas ('fracatlas_yolov8s_seg.pt', CUDA)"]
    PREP --> M2["Stage 2: SigLIP-B/16 ('siglip_fracture', CUDA + 12L Attention Rollout)"]
    PREP --> M3["Stage 3: YOLO11n ONNX ('yolo11_fracture.onnx', CUDAExecutionProvider)"]
    M1 & M2 & M3 --> DEC["Decision Engine ('backend/decision.py', bundle candidate-98cd35453a8223ed1e4a)"]
    DEC --> VIS["Visualizer ('Pure Neural Rollout + Objectness Heatmap & Masks')"]
    DEC --> MORPH["Experimental Morphometry ('1.5x ROI 2D Eigen-PCA + Black-Hat, Unvalidated')"]
    DEC --> HIST["HistoryStore ('runtime/history.sqlite3') & DICOM SEG/SR STOW-RS Export"]
```

---

## Deep Learning Models & Active Bundle

All active model weights are verified against SHA-256 fingerprints in `evaluation/active_weights_locked.json` and `backend/models/active_bundle.json`:

| Component | Model / Artifact | Architecture & Role | Weights Path & Size | Execution Provider |
| :--- | :--- | :--- | :--- | :--- |
| **Neural Instance Segmenter** | **Ultralytics `YOLOv8s-seg`** (`fracatlas_yolov8s_seg.pt`) | `C2f` backbone + 32-channel ProtoNet mask head fine-tuned on **FracAtlas** COCO fracture polygons. Outputs candidate boxes, `seg_max_confidence`, and learned pixel polygons (`yolov8s_seg_neural`). | `backend/models/weights/fracatlas_yolov8s_seg.pt` (~22.7 MB) | PyTorch CUDA / CPU fallback |
| **Global Vision Transformer** | **`prithivMLmods/Bone-Fracture-Detection`** (`google/siglip2-base-patch16-224`) | 12-layer ViT-B/16 binary fracture classifier (`siglip_probability`) with eager Attention Rollout across 196 (`14×14`) patch tokens. | `backend/models/weights/siglip_fracture/model.safetensors` (~354.4 MB) | PyTorch CUDA / CPU fallback |
| **Spatial Object Detector** | **`Jesteban247/yolo11-fracture-onnx`** | Ultralytics YOLO11n (`C3k2`, `SPPF`, `C2PSA`, PANet strides 8/16/32) evaluating 8,400 multi-scale anchors for boxes (`yolo_max_confidence`) and an `80×80` spatial objectness map. | `backend/models/weights/yolo11_fracture.onnx` (~10.1 MB) | ONNX Runtime `CUDAExecutionProvider` / CPU fallback |
| **Experimental Morphometry** | **Local-Window 2D Eigen-PCA & Black-Hat** | Deterministic CPU geometric estimator (`1.5×` padded ROI bone-shaft PCA + cortical fissure angle). **Unvalidated heuristic** — collapsed in the UI and excluded from standard reports. | `backend/pipeline/morphological_analyzer.py` | Deterministic CPU (OpenCV + NumPy) |

### Active Experimental Bundle & Rollback
- **Active Bundle (`backend/models/active_bundle.json`):** `candidate-98cd35453a8223ed1e4a` (`status: active_experimental`). Applies logistic calibration on standardized `seg_max_confidence` (`mean = 0.1353`, `scale = 0.1900`, `coef = 1.8962`, `intercept = -2.1604`, `threshold = 0.0598`). SigLIP and YOLO11n outputs remain visible in the UI and API for side-by-side comparison.
- **Rollback to `legacy-uncalibrated`:** Stop BoneScan, move `backend/models/active_bundle.json` outside `backend/models/` (for example, to an archive folder), and restart. No weight files need to be replaced.

---

## Quick Start (Fresh Clone Setup)

### Prerequisites
- **OS:** Windows 10 / 11 (launcher script targets Windows; backend/CLI also run manually on Python 3.10)
- **Python:** Python 3.10 (`py -3.10`)
- **Docker Desktop:** Installed with Linux containers enabled (for local Orthanc PACS)
- **GPU (Optional):** NVIDIA GPU with CUDA 12.4 support (PyTorch CUDA + `onnxruntime-gpu`)

### 1. Clone & Create the Python Environment
```powershell
git clone https://github.com/paula785/bone_fracture_detection.git
cd bone_fracture_detection

# For NVIDIA CUDA GPU:
.\setup_environment.ps1 -Device cuda

# Or for CPU-only inference:
# .\setup_environment.ps1 -Device cpu
```

### 2. Download & Verify Model Weights
Download and SHA-256-verify all required model weights (~410 MB total, including `fracatlas_yolov8s_seg.pt` if the repository was cloned without Git LFS):
```powershell
.\.venv\Scripts\python.exe -s backend\download_models.py
```
If you want to retrain or experiment with the segmentation model on Colab GPU, use [`training/BoneScan_Colab_Training_v2.ipynb`](training/BoneScan_Colab_Training_v2.ipynb) (see [`training/COLAB_SETUP.md`](training/COLAB_SETUP.md) for staging via `training.import_result`).

### 3. Verify Environment & Weights
```powershell
.\.venv\Scripts\python.exe -s preflight.py
.\.venv\Scripts\python.exe -s -m pip check
```

### 4. Launch the Workstation
Double-click **[`START_BONESCAN.bat`](START_BONESCAN.bat)** (or run `start_workstation.py` directly). On first run, it automatically:
1. Generates local Orthanc credentials in `.env` and `infra/orthanc.json` (via `setup_pacs.py`) if neither file exists.
2. Starts Docker Desktop (if not already running) and brings up Orthanc (`docker compose -f infra/compose.yaml up -d`).
3. Reserves port `8000`, starts FastAPI/Uvicorn on the dedicated model-owning worker, and opens `http://127.0.0.1:8000`.

Useful CLI flags:
```powershell
# Verify/start Docker + Orthanc PACS only (no backend or GPU models loaded)
.\.venv\Scripts\python.exe -s start_workstation.py --pacs-only

# Start backend server directly without PACS pre-flight
.\.venv\Scripts\python.exe -s run_server.py --no-browser
```

---

## Audited Data & Evaluation

### Audited FracAtlas Partitions (`datasets/fracatlas_v2/`)
Shared dataset preparation lives in `training/dataset_prep.py` (manifest SHA-256: `8b9823505dab88bfd88d1c9958e86643e0da80fc83996d2cd4b3dacec6f2c1a7`). Out of **4,083** audited source images, **4,017** were included and **66** quarantined (59 unreadable/truncated, 7 conflicting duplicate labels):

| Partition | Total | Fractured | Normal |
| :--- | ---: | ---: | ---: |
| **Train** | 2,411 | 430 | 1,981 |
| **Model Validation** | 402 | 72 | 330 |
| **Calibration** | 602 | 107 | 495 |
| **Test (Frozen)** | 602 | 107 | 495 |

### Pilot Evaluation Summary (`evaluation/pilot_acceptance.md` & `evaluation/pilot_summary.json`)

| Metric | Legacy Baseline (`402` Model-Val Cases) | Calibrated Segmenter (`602` Frozen Test Cases) |
| :--- | :---: | :---: |
| **Confusion Matrix (TP / TN / FP / FN)** | `66 / 93 / 237 / 6` | `105 / 355 / 140 / 2` |
| **Sensitivity (Recall)** | `91.7%` | **`98.13%`** |
| **Specificity** | `28.2%` | **`71.72%`** |
| **Precision** | `21.8%` | `42.86%` |
| **ROC-AUC** | `0.548` | **`0.9484`** |
| **Brier Score** | `0.5157` | **`0.0668`** *(legacy on same cases: `0.5716`)* |
| **Median Model Inference / p95** | `357.1 ms / 777.0 ms` | **`192.8 ms / 418.4 ms`** |

---

## REST API Reference

Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs` when running.

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/api/health` | `GET` | Lightweight status, device, active bundle ID, calibration status, and model readiness (never loads models) |
| `/api/readiness` | `GET` | Returns HTTP `200` when required models are ready, otherwise HTTP `503` |
| `/api/samples` (`/api/examples`) | `GET` | Lists local sample radiographs in `samples/` |
| `/api/analyze` | `POST` | Multipart radiograph upload (`file` field; deprecated `conf_threshold` and `mask_alpha` query params) |
| `/api/analyze-base64` | `POST` | JSON payload with `image_base64` and optional `filename` |
| `/api/history` | `GET` | Lists locally saved research records |
| `/api/records/{id}` | `GET` / `DELETE` | Retrieves or deletes a local research record and its artifact directory |
| `/api/records/{id}/save` | `POST` | Marks a temporary record as persistent |
| `/api/records/{id}/preview` | `GET` | Renders source DICOM pixels at custom `?center=&width=` window settings (`image/png`) |
| `/api/records/{id}/export` | `POST` | Generates and exports referenced DICOM Enhanced SR and Binary SEG to local Orthanc |
| `/api/pacs/status` | `GET` | Checks connectivity and authentication against local Orthanc PACS |
| `/api/pacs/studies` | `GET` | Queries Orthanc studies (and `/series`, `/instances`, and `POST .../analyze`) |

---

## Workstation Controls & Keyboard Shortcuts

| Key | Action |
| :---: | :--- |
| <kbd>Space</kbd> *(Hold)* | Temporarily hide AI overlays to inspect original radiograph |
| <kbd>I</kbd> | Invert image LUT |
| <kbd>H</kbd> | Toggle pure neural Attention layer |
| <kbd>R</kbd> | Fit and reset pan/zoom/brightness/contrast |
| <kbd>1</kbd> | Reset contrast to standard view |
| <kbd>2</kbd> | Toggle high-contrast bone preset |
| <kbd>[</kbd> / <kbd>]</kbd> | Adjust segmentation mask opacity by ±5% |

---

## Project Structure

```text
bone_fracture_detection/
├── .github/workflows/ci.yml      # GitHub Actions CPU test workflow
├── LICENSE                       # MIT License
├── START_BONESCAN.bat            # One-click Windows launcher (Docker/Orthanc + Backend + Browser)
├── start_workstation.py          # Ensures Docker & Orthanc DICOMweb readiness before starting backend
├── run_server.py                 # Single-instance port-reserving Uvicorn launcher
├── preflight.py                  # Runtime diagnostics (Python, CUDA, codecs, weights SHA-256, Docker)
├── setup_environment.ps1         # Portable Windows Python 3.10 + PyTorch/lock installer
├── setup_pacs.py                 # Generates .env & infra/orthanc.json credentials once
├── .env.example                  # Template for local PACS environment variables
├── requirements.txt              # Top-level verified runtime dependencies
├── requirements-lock.txt         # Pinned Windows Python 3.10 dependency lock
├── requirements-dev.txt          # Development & notebook validation dependencies
├── backend/
│   ├── app.py                    # FastAPI application, lifespan, error handlers, middleware
│   ├── service.py                # Single-worker inference queue & timeout ownership
│   ├── decision.py               # Calibrated logistic & legacy ensemble decision rules
│   ├── model_adapters.py         # PyTorch & ONNX Runtime model loading/inference adapters
│   ├── schemas.py                # Pydantic contracts for bundles, calibration & assessments
│   ├── pacs.py                   # Server-side Orthanc DICOMweb client (QIDO/WADO/STOW)
│   ├── dicom_view.py             # Source-pixel CR/DX DICOM windowing renderer
│   ├── dicom_export.py           # Referenced DICOM Enhanced SR & Binary SEG exporter
│   ├── history.py                # SQLite metadata & artifact folder lifecycle manager
│   ├── download_models.py        # Resumable SHA-256-verified downloader for all model weights
│   ├── models/active_bundle.json # Active experimental bundle fingerprint & calibration params
│   └── pipeline/                 # Preprocessor, inference engine, visualizer, analyzer, reports
├── frontend/                     # Zero-dependency HTML5 Canvas PACS workstation UI
├── infra/compose.yaml            # Pinned Orthanc 1.12.6 Docker Compose service
├── datasets/fracatlas_v2/        # Audited SHA-256 manifests and train/val/cal/test splits
├── evaluation/                   # Pilot acceptance reports, summaries, and weight SHA-256 lock
├── training/                     # Colab v2 notebook, dataset prep, training, calibration & eval CLI
├── tests/                        # Unit, contract, launcher, reliability, GPU & Playwright browser tests
├── samples/                      # Ready-to-use sample musculoskeletal radiographs
└── docs/
    ├── RESEARCH_PILOT.md         # Detailed operator guide and architecture notes
    └── assets/workstation_desktop.jpg
```

---

## Testing & Verification

Run the standard test suite (unit, contract, launcher, preprocessing, metrics, and notebook integrity checks):
```powershell
.\.venv\Scripts\python.exe -s -m pytest tests -q
```

To run opt-in GPU model and live Orthanc round-trip checks:
```powershell
$env:BONESCAN_RUN_GPU_TESTS = "1"
$env:BONESCAN_RUN_PACS_TESTS = "1"
.\.venv\Scripts\python.exe -s -m pytest tests -q
```

For end-to-end Playwright browser verification against a live server, see [`docs/RESEARCH_PILOT.md`](docs/RESEARCH_PILOT.md) and [`tests/browser_pilot.cjs`](tests/browser_pilot.cjs).

---

## Further Reading

- [**Research Pilot Operator Guide (`docs/RESEARCH_PILOT.md`)**](docs/RESEARCH_PILOT.md)
- [**Research Pilot Acceptance Report (`evaluation/pilot_acceptance.md`)**](evaluation/pilot_acceptance.md)
- [**Google Colab Training Setup (`training/COLAB_SETUP.md`)**](training/COLAB_SETUP.md)

---

## License & Data Attribution

- **Code:** Licensed under the [MIT License](LICENSE).
- **Sample Radiographs & Dataset Manifests (`samples/`, `datasets/fracatlas_v2/`):** Derived from **FracAtlas** (Abedeen et al., *Scientific Data*, 2023, `DOI: 10.6084/m9.figshare.22363012`), licensed under **CC BY 4.0**.
- **Upstream Model Weights:** Retain their respective original licenses (Ultralytics YOLOv8/YOLO11, `prithivMLmods/Bone-Fracture-Detection` / Google SigLIP).
