"""
FastAPI backend server for the Brain MRI CADe Anomaly Detection System.

Exposes RESTful endpoints:
- GET  /             -> Serves the single-page clinical dashboard UI
- GET  /api/health   -> Hardware readiness, loaded checkpoints, and calibration parameters
- GET  /api/samples  -> Preset normal and tumor MRI slices from BraTS2021 test split
- POST /api/predict  -> Executes preprocessing, morphological ROI masking, and EfficientAD inference
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

try:
    from web_app.inference_engine import BrainAnomalyInferenceEngine, InferenceInputError
except ImportError:
    from inference_engine import BrainAnomalyInferenceEngine, InferenceInputError

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = (
    BASE_DIR / "model"
    if (BASE_DIR / "model").exists()
    else BASE_DIR.parent / "model"
)
STATIC_DIR = BASE_DIR / "static"
SAMPLES_DIR = BASE_DIR / "samples"
MANIFEST_PATH = SAMPLES_DIR / "manifest.json"

engine = BrainAnomalyInferenceEngine(model_dir=MODEL_DIR)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load PyTorch checkpoints and calibration statistics into memory at server startup."""
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    if not engine.checkpoints:
        engine.load_models()
    yield


app = FastAPI(
    title="Sistem Skrining CADe Anomali Brain MRI",
    description=(
        "Purwarupa perangkat lunak Computer-Aided Detection (CADe) berbasis web "
        "menggunakan arsitektur EfficientAD dengan adaptasi domain RadImageNet "
        "dan penalti distribusi MedMNIST."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(InferenceInputError)
async def inference_input_exception_handler(
    request: Request, exc: InferenceInputError
) -> JSONResponse:
    """Return structured JSON error responses for domain validation failures."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status": "error",
            "error_code": "VALIDATION_ERROR",
            "detail": exc.message,
        },
    )


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return a clean Indonesian error message when form/query types fail validation."""
    return JSONResponse(
        status_code=422,
        content={
            "status": "error",
            "error_code": "UNPROCESSABLE_ENTITY",
            "detail": "Parameter permintaan tidak valid atau berada di luar format yang ditentukan.",
            "errors": exc.errors(),
        },
    )


def _load_samples_manifest() -> List[Dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        return []
    try:
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


@app.get("/api/health")
async def health_check() -> Dict[str, Any]:
    """Check server readiness, compute device, and model calibration status."""
    if not engine.checkpoints:
        engine.load_models()
    return engine.get_health_info()


@app.get("/api/samples")
async def list_samples() -> Dict[str, Any]:
    """List built-in representative Brain MRI test samples (Normal & Glioma Tumor)."""
    samples = _load_samples_manifest()
    return {
        "status": "success",
        "count": len(samples),
        "samples": samples,
    }


@app.post("/api/predict")
async def predict_anomaly(
    file: Optional[UploadFile] = File(default=None),
    sample_id: Optional[str] = Form(default=None),
    tau: Optional[str] = Form(default=None),
    branch_mode: str = Form(default="combined"),
    checkpoint_key: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    """
    Run Brain MRI anomaly detection on an uploaded slice or a preset sample ID.
    """
    if not engine.checkpoints:
        engine.load_models()

    # Validate threshold tau if provided
    parsed_tau: Optional[float] = None
    if tau is not None and str(tau).strip() != "":
        try:
            parsed_tau = float(str(tau).replace(",", "."))
        except ValueError as exc:
            raise InferenceInputError(
                f"Nilai ambang batas segmentasi (tau = '{tau}') bukan angka desimal yang valid.",
                status_code=422,
            ) from exc

    file_bytes: Optional[bytes] = None
    filename: str = "upload.png"
    content_type: Optional[str] = None
    gt_mask_bytes: Optional[bytes] = None
    sample_meta: Optional[Dict[str, Any]] = None

    if file is not None and file.filename:
        filename = file.filename
        content_type = file.content_type
        file_bytes = await file.read()
    elif sample_id is not None and sample_id.strip() != "":
        manifest = _load_samples_manifest()
        matched = next((s for s in manifest if s["id"] == sample_id.strip()), None)
        if matched is None:
            raise InferenceInputError(
                f"Sampel uji dengan ID '{sample_id}' tidak ditemukan pada katalog peladen.",
                status_code=400,
            )
        sample_meta = matched
        img_path = BASE_DIR / matched["image_path"]
        if not img_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Berkas citra sampel '{matched['filename']}' tidak ditemukan.",
            )
        file_bytes = img_path.read_bytes()
        filename = matched["filename"]
        content_type = "image/png"

        if matched.get("gt_mask_path"):
            gt_path = BASE_DIR / matched["gt_mask_path"]
            if gt_path.exists():
                gt_mask_bytes = gt_path.read_bytes()
    else:
        raise InferenceInputError(
            "Permintaan inferensi ditolak karena tidak ada berkas citra yang diunggah atau sampel yang dipilih.",
            status_code=400,
        )

    result = engine.predict(
        file_bytes=file_bytes,
        filename=filename,
        content_type=content_type,
        tau=parsed_tau,
        branch_mode=branch_mode,
        checkpoint_key=checkpoint_key,
        gt_mask_bytes=gt_mask_bytes,
    )
    if sample_meta is not None:
        result["sample_meta"] = sample_meta
    return result


app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def serve_index() -> FileResponse:
    """Serve the main single-page clinical dashboard."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Antarmuka web belum tersedia.")
    return FileResponse(index_file)

