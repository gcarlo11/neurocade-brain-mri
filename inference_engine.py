"""
In-memory PyTorch inference engine for the Brain MRI CADe Web Application.

Implements image validation, preprocessing, morphological brain ROI extraction,
quantile calibration, Gaussian smoothing (sigma = 4.0), background suppression,
and quantitative diagnostic metric calculation.
"""

from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    gaussian_filter,
    label as connected_components,
)
import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

try:
    from web_app.model import EfficientAD
except ImportError:
    from model import EfficientAD

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
ALLOWED_MIME_TYPES = {"image/png", "image/jpeg", "image/jpg"}

# Empirical calibration quantiles obtained on BMAD BraTS2021 validation split (valid/good)
# and optimal threshold tau* obtained on valid/Ungood (strict no-leakage protocol).
DEFAULT_CALIBRATION = {
    "q_st_a": 0.14149,
    "q_st_b": 0.17652,
    "q_ae_a": 0.02986,
    "q_ae_b": 0.16815,
    "tau_star": 0.01545,
    "gaussian_sigma": 4.0,
    "image_size": 256,
}

BRANCH_MODES = {
    "combined": {
        "id": "combined",
        "name": "K4 Usulan: Hibrida Gabungan (0,5 ST + 0,5 AE)",
        "description": "Kombinasi deteksi anomali struktural lokal (Student-Teacher) dan konteks global (Autoencoder) dengan Teacher RadImageNet + Penalti MedMNIST.",
    },
    "local_st": {
        "id": "local_st",
        "name": "K4 Cabang Lokal: Student-Teacher (PDN-Small)",
        "description": "Mendeteksi anomali tekstur dan batas struktural fokal menggunakan kemiripan fitur lokal PDN-Small.",
    },
    "global_ae": {
        "id": "global_ae",
        "name": "K4 Cabang Global: Autoencoder Rekonstruksi",
        "description": "Mendeteksi anomali konteks anatomi global melalui kesalahan rekonstruksi jaringan Autoencoder.",
    },
}


class InferenceInputError(ValueError):
    """Raised when uploaded file or parameters violate validation rules."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def extract_brain_mask(image_tensor: torch.Tensor, threshold: float = 0.01) -> np.ndarray:
    """
    Segment the brain parenchyma ROI automatically without ground-truth labels.

    Steps:
    1. Denormalize ImageNet tensor back to [0, 1] intensity range.
    2. Average across channels and threshold foreground (> 0.01).
    3. Apply morphological binary closing (2 iterations) and hole filling.
    4. Select the largest connected component corresponding to the cranial section.
    """
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
    img_np = (
        image_tensor.detach().cpu().numpy()
        if isinstance(image_tensor, torch.Tensor)
        else np.asarray(image_tensor, dtype=np.float32)
    )
    raw = np.clip(img_np * std + mean, 0.0, 1.0)
    gray = raw.mean(axis=0)
    fg = gray > threshold
    fg = binary_closing(fg, iterations=2)
    fg = binary_fill_holes(fg)
    comps, count = connected_components(fg)
    if count == 0:
        return fg.astype(bool)
    sizes = np.bincount(comps.ravel())
    sizes[0] = 0
    return (comps == int(sizes.argmax())).astype(bool)


def apply_jet_colormap(norm_map: np.ndarray) -> np.ndarray:
    """
    Convert a normalized 2D array in [0, 1] into an RGB uint8 image using the Jet colormap.
    Vectorized NumPy implementation with zero Matplotlib overhead.
    """
    x = np.clip(norm_map, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def encode_rgb_to_base64_png(rgb_arr: np.ndarray) -> str:
    """Encode an HxWx3 or HxW uint8 NumPy array into a data:image/png;base64 string."""
    pil_img = Image.fromarray(rgb_arr)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=False)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def encode_array_to_base64(arr: np.ndarray) -> str:
    """Encode a raw contiguous NumPy buffer (float32 or uint8) to Base64 string."""
    contiguous = np.ascontiguousarray(arr)
    return base64.b64encode(contiguous.tobytes()).decode("ascii")


@dataclass
class CheckpointBundle:
    """Holds a loaded EfficientAD model and its normalization statistics."""

    key: str
    filename: str
    path: Path
    model: EfficientAD
    teacher_mean: torch.Tensor
    teacher_std: torch.Tensor
    step: int
    teacher_source: str
    model_size: str
    padding: bool


class BrainAnomalyInferenceEngine:
    """Manages model lifecycle and executes the Brain MRI CADe inference pipeline."""

    def __init__(self, model_dir: Path, device: Optional[str] = None) -> None:
        self.model_dir = Path(model_dir)
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.calibration = dict(DEFAULT_CALIBRATION)
        self.image_size = int(self.calibration["image_size"])
        self.normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

        self.checkpoints: Dict[str, CheckpointBundle] = {}
        self.default_checkpoint_key: Optional[str] = None

    def load_models(self) -> None:
        """Discover and load .pth checkpoints from the model directory into memory."""
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"Direktori model tidak ditemukan pada jalur: {self.model_dir}"
            )

        pth_files = sorted(self.model_dir.rglob("*.pth"))
        if not pth_files:
            raise FileNotFoundError(
                f"Tidak ditemukan berkas bobot model (.pth) di dalam {self.model_dir}"
            )

        for pth_path in pth_files:
            ckpt = torch.load(pth_path, map_location=self.device, weights_only=False)
            if "model_state_dict" not in ckpt:
                continue

            cfg = ckpt.get("config", {})
            model_cfg = cfg.get("model", {})
            out_channels = int(model_cfg.get("out_channels", 384))
            model_size = str(model_cfg.get("model_size", "small"))
            padding = bool(model_cfg.get("padding", False))

            net = EfficientAD(
                out_channels=out_channels,
                model_size=model_size,
                padding=padding,
            ).to(self.device)
            net.load_state_dict(ckpt["model_state_dict"])
            net.eval()

            t_mean = ckpt["teacher_mean"].to(self.device)
            t_std = ckpt["teacher_std"].to(self.device)
            step = int(ckpt.get("step", 70000))
            teacher_source = str(
                ckpt.get("teacher_source", "RadImageNet ResNet-50 Distilled")
            )

            key = pth_path.stem
            bundle = CheckpointBundle(
                key=key,
                filename=pth_path.name,
                path=pth_path,
                model=net,
                teacher_mean=t_mean,
                teacher_std=t_std,
                step=step,
                teacher_source=teacher_source,
                model_size=model_size,
                padding=padding,
            )
            self.checkpoints[key] = bundle

            if "final" in key.lower() or self.default_checkpoint_key is None:
                self.default_checkpoint_key = key

        if not self.checkpoints:
            raise RuntimeError("Gagal memuat bobot model EfficientAD yang valid.")

    def get_health_info(self) -> Dict[str, Any]:
        """Return hardware and model readiness metadata for GET /api/health."""
        is_loaded = len(self.checkpoints) > 0 and self.default_checkpoint_key is not None
        default_bundle = (
            self.checkpoints[self.default_checkpoint_key] if is_loaded else None
        )
        return {
            "status": "ok" if is_loaded else "uninitialized",
            "model_loaded": is_loaded,
            "device": str(self.device),
            "cuda_available": torch.cuda.is_available(),
            "default_checkpoint": (
                default_bundle.filename if default_bundle else None
            ),
            "available_checkpoints": [
                {
                    "key": b.key,
                    "filename": b.filename,
                    "model_size": b.model_size,
                    "step": b.step,
                }
                for b in self.checkpoints.values()
            ],
            "available_branch_modes": list(BRANCH_MODES.values()),
            "calibration": self.calibration,
        }

    @staticmethod
    def validate_and_open_image(
        file_bytes: bytes,
        filename: str = "upload.png",
        content_type: Optional[str] = None,
    ) -> Tuple[Image.Image, Tuple[int, int]]:
        """
        Validate file extension, MIME type, binary integrity, and image dimensions.
        Follows Equivalence Partitioning (EP) validation rules.
        """
        if not file_bytes or len(file_bytes) == 0:
            raise InferenceInputError(
                "Berkas citra kosong (0 byte). Silakan unggah berkas citra Brain MRI yang valid.",
                status_code=400,
            )

        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise InferenceInputError(
                f"Format berkas '{ext or 'tanpa ekstensi'}' tidak didukung. Sistem hanya menerima citra format .png, .jpg, atau .jpeg.",
                status_code=400,
            )

        if content_type and content_type.lower() not in ALLOWED_MIME_TYPES:
            # Allow application/octet-stream if the filename extension and magic bytes are valid PNG/JPEG
            if content_type.lower() != "application/octet-stream":
                raise InferenceInputError(
                    f"Tipe konten '{content_type}' tidak valid. Unggah berkas citra MRI (.png, .jpg, .jpeg).",
                    status_code=400,
                )

        try:
            img = Image.open(io.BytesIO(file_bytes))
            img.verify()
            # Re-open after verify() to read pixel data
            img = Image.open(io.BytesIO(file_bytes))
            img.load()
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise InferenceInputError(
                "Berkas citra rusak (corrupted binary) atau bukan merupakan matriks gambar yang valid.",
                status_code=400,
            ) from exc

        width, height = img.size
        if width < 32 or height < 32 or width > 4096 or height > 4096:
            raise InferenceInputError(
                f"Dimensi citra ({width}x{height} piksel) berada di luar rentang yang diizinkan (32x32 hingga 4096x4096 piksel).",
                status_code=400,
            )

        return img.convert("L"), (width, height)

    @staticmethod
    def validate_threshold(tau: Optional[float], default_tau: float) -> float:
        """
        Validate segmentation threshold tau in closed interval [0.00, 1.00].
        Follows Boundary Value Analysis (BVA) validation rules.
        """
        if tau is None:
            return float(default_tau)
        try:
            tau_val = float(tau)
        except (TypeError, ValueError) as exc:
            raise InferenceInputError(
                "Nilai ambang batas segmentasi (tau) harus berupa angka desimal.",
                status_code=422,
            ) from exc

        if np.isnan(tau_val) or np.isinf(tau_val):
            raise InferenceInputError(
                "Nilai ambang batas segmentasi (tau) tidak boleh bernilai NaN atau tak hingga.",
                status_code=422,
            )

        if tau_val < 0.0 or tau_val > 1.0:
            raise InferenceInputError(
                f"Nilai ambang batas segmentasi tau = {tau_val:.4f} berada di luar rentang sah [0,00; 1,00].",
                status_code=422,
            )

        return tau_val

    def predict(
        self,
        file_bytes: bytes,
        filename: str = "upload.png",
        content_type: Optional[str] = None,
        tau: Optional[float] = None,
        branch_mode: str = "combined",
        checkpoint_key: Optional[str] = None,
        gt_mask_bytes: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        """
        Execute the complete Brain MRI anomaly detection and localization pipeline.
        """
        if not self.checkpoints or self.default_checkpoint_key is None:
            raise RuntimeError("Model belum dimuat ke dalam memori peladen.")

        if branch_mode not in BRANCH_MODES:
            raise InferenceInputError(
                f"Mode cabang deteksi '{branch_mode}' tidak dikenali. Pilih salah satu dari: {', '.join(BRANCH_MODES.keys())}.",
                status_code=400,
            )

        tau_val = self.validate_threshold(tau, self.calibration["tau_star"])
        gray_pil, orig_size = self.validate_and_open_image(
            file_bytes=file_bytes,
            filename=filename,
            content_type=content_type,
        )

        selected_key = checkpoint_key or self.default_checkpoint_key
        if selected_key not in self.checkpoints:
            selected_key = self.default_checkpoint_key
        bundle = self.checkpoints[selected_key]

        t0 = time.perf_counter()

        # 1. Preprocess to 256x256 grayscale, replicate to 3 channels, and normalize
        # (Exact bit-for-bit parity with JointTransforms in Phase B training and evaluation)
        gray_resized = TF.resize(
            gray_pil,
            (self.image_size, self.image_size),
            interpolation=InterpolationMode.BILINEAR,
        )
        orig_rgb_np = np.asarray(gray_resized.convert("RGB"), dtype=np.uint8)
        img_tensor_3c = self.normalize(TF.to_tensor(gray_resized).repeat(3, 1, 1))
        img_tensor = img_tensor_3c.unsqueeze(0).to(self.device)

        # 2. Extract Brain Parenchyma ROI Mask via Morphological Operations
        roi_mask = extract_brain_mask(img_tensor[0], threshold=0.01)

        # 3. Forward pass through Teacher, Student, and Autoencoder
        with torch.no_grad():
            st_map_t, ae_map_t = bundle.model.anomaly_maps(
                img_tensor, bundle.teacher_mean, bundle.teacher_std
            )
            st_raw = st_map_t[0, 0].detach().cpu().numpy().astype(np.float32)
            ae_raw = ae_map_t[0, 0].detach().cpu().numpy().astype(np.float32)

        # 4. Quantile Calibration (q_a = 90%, q_b = 99.5% on valid/good)
        q_st_a = float(self.calibration["q_st_a"])
        q_st_b = float(self.calibration["q_st_b"])
        q_ae_a = float(self.calibration["q_ae_a"])
        q_ae_b = float(self.calibration["q_ae_b"])

        spread_st = max(q_st_b - q_st_a, 1e-4)
        spread_ae = max(q_ae_b - q_ae_a, 1e-4)

        st_norm = (0.1 * (st_raw - q_st_a) / spread_st).astype(np.float32)
        ae_norm = (0.1 * (ae_raw - q_ae_a) / spread_ae).astype(np.float32)
        combined_norm = (0.5 * st_norm + 0.5 * ae_norm).astype(np.float32)

        if branch_mode == "local_st":
            selected_raw_map = st_norm
        elif branch_mode == "global_ae":
            selected_raw_map = ae_norm
        else:
            selected_raw_map = combined_norm

        # 5. Gaussian Smoothing (sigma = 4.0) & Background Suppression
        sigma = float(self.calibration["gaussian_sigma"])
        smoothed_map = gaussian_filter(selected_raw_map, sigma=sigma).astype(np.float32)

        # Suppress non-brain background pixels to 0.0 and clamp negative values inside ROI
        masked_map = np.where(roi_mask, np.maximum(smoothed_map, 0.0), 0.0).astype(
            np.float32
        )

        # Also compute branch-specific scores for diagnostic telemetry
        st_smoothed = np.where(
            roi_mask, np.maximum(gaussian_filter(st_norm, sigma=sigma), 0.0), 0.0
        )
        ae_smoothed = np.where(
            roi_mask, np.maximum(gaussian_filter(ae_norm, sigma=sigma), 0.0), 0.0
        )

        # 6. Slice-level Anomaly Score and Binary Lesion Segmentation
        slice_score = float(np.max(masked_map)) if np.any(roi_mask) else 0.0
        st_max_score = float(np.max(st_smoothed)) if np.any(roi_mask) else 0.0
        ae_max_score = float(np.max(ae_smoothed)) if np.any(roi_mask) else 0.0

        lesion_mask = (masked_map >= tau_val) & roi_mask
        brain_pixels = int(np.sum(roi_mask))
        lesion_pixels = int(np.sum(lesion_mask))
        total_canvas_pixels = int(self.image_size * self.image_size)

        lesion_area_pct = (
            round((lesion_pixels / float(brain_pixels)) * 100.0, 2)
            if brain_pixels > 0
            else 0.0
        )
        brain_coverage_pct = round(
            (brain_pixels / float(total_canvas_pixels)) * 100.0, 2
        )

        is_anomaly = bool(slice_score >= tau_val)
        verdict = "Terindikasi Anomali" if is_anomaly else "Normal"

        # 7. Optional Ground Truth Evaluation (for Preset Test Samples)
        gt_eval: Optional[Dict[str, Any]] = None
        gt_mask_b64: Optional[str] = None
        if gt_mask_bytes is not None:
            try:
                gt_pil = Image.open(io.BytesIO(gt_mask_bytes)).convert("L")
                gt_resized = gt_pil.resize(
                    (self.image_size, self.image_size), Image.Resampling.NEAREST
                )
                gt_bool = np.asarray(gt_resized, dtype=np.uint8) > 0
                gt_u8 = gt_bool.astype(np.uint8)
                gt_mask_b64 = encode_array_to_base64(gt_u8)

                gt_pixels = int(np.sum(gt_bool))
                intersection = int(np.sum(lesion_mask & gt_bool))
                union = int(np.sum(lesion_mask | gt_bool))
                denom_dice = lesion_pixels + gt_pixels

                if denom_dice == 0:
                    dice_val = 1.0
                else:
                    dice_val = (2.0 * intersection) / float(denom_dice)

                if union == 0:
                    iou_val = 1.0
                else:
                    iou_val = intersection / float(union)

                gt_eval = {
                    "has_ground_truth": True,
                    "gt_positive_pixels": gt_pixels,
                    "dice_score": round(float(dice_val), 4),
                    "iou_score": round(float(iou_val), 4),
                }
            except Exception:
                gt_eval = None

        # 8. Render static PNG previews for the 4 clinical panels
        # Normalize heatmap visualization scale cleanly relative to max(0.08, slice_score)
        vis_vmax = max(float(self.calibration["tau_star"]) * 3.5, slice_score, 1e-4)
        vis_norm = np.clip(masked_map / vis_vmax, 0.0, 1.0)
        heatmap_rgb = apply_jet_colormap(vis_norm)
        # Keep non-brain background dark zinc/black in the heatmap panel
        heatmap_masked_rgb = np.where(roi_mask[:, :, None], heatmap_rgb, 10).astype(
            np.uint8
        )

        # Overlay panel (alpha = 0.55 inside brain ROI)
        alpha = 0.55
        overlay_rgb = orig_rgb_np.copy().astype(np.float32)
        overlay_rgb[roi_mask] = (
            (1.0 - alpha) * overlay_rgb[roi_mask]
            + alpha * heatmap_rgb[roi_mask].astype(np.float32)
        )
        overlay_rgb_u8 = np.clip(overlay_rgb, 0, 255).astype(np.uint8)

        # Binary segmentation mask panel (Red/Coral lesion highlight over darkened MRI)
        binary_vis_rgb = (orig_rgb_np.astype(np.float32) * 0.35).astype(np.uint8)
        binary_vis_rgb[lesion_mask] = np.array([239, 68, 68], dtype=np.uint8)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "status": "success",
            "filename": filename,
            "original_dimensions": {
                "width": orig_size[0],
                "height": orig_size[1],
            },
            "inference_dimensions": {
                "width": self.image_size,
                "height": self.image_size,
            },
            "model_info": {
                "checkpoint_key": bundle.key,
                "checkpoint_filename": bundle.filename,
                "branch_mode": branch_mode,
                "branch_name": BRANCH_MODES[branch_mode]["name"],
                "device": str(self.device),
            },
            "metrics": {
                "slice_score": round(slice_score, 5),
                "st_branch_score": round(st_max_score, 5),
                "ae_branch_score": round(ae_max_score, 5),
                "threshold_tau": round(tau_val, 5),
                "default_tau_star": float(self.calibration["tau_star"]),
                "is_anomaly": is_anomaly,
                "verdict": verdict,
                "lesion_pixels": lesion_pixels,
                "brain_roi_pixels": brain_pixels,
                "lesion_area_percentage": lesion_area_pct,
                "brain_coverage_percentage": brain_coverage_pct,
                "inference_time_ms": latency_ms,
                "vis_vmax": round(vis_vmax, 5),
            },
            "calibration": self.calibration,
            "ground_truth_evaluation": gt_eval,
            "buffers": {
                "anomaly_map_f32_b64": encode_array_to_base64(masked_map),
                "roi_mask_u8_b64": encode_array_to_base64(roi_mask.astype(np.uint8)),
                "gt_mask_u8_b64": gt_mask_b64,
            },
            "panels": {
                "original_png": encode_rgb_to_base64_png(orig_rgb_np),
                "heatmap_png": encode_rgb_to_base64_png(heatmap_masked_rgb),
                "overlay_png": encode_rgb_to_base64_png(overlay_rgb_u8),
                "binary_mask_png": encode_rgb_to_base64_png(binary_vis_rgb),
            },
        }
