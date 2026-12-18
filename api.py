from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import secrets
import sqlite3
import threading
import uuid
import time
import warnings
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path

import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from face_exp_cli.model import load_checkpoint
from face_exp_cli.data import build_transforms

# Reject unusually large decompressed images to reduce decompression-bomb risk.
Image.MAX_IMAGE_PIXELS = 40_000_000
warnings.simplefilter("error", Image.DecompressionBombWarning)

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
CHECKPOINT_PATH = BASE_DIR / "checkpoints_perf" / "best_model.pth"
FACE_MODEL_PATH = BASE_DIR / "models" / "blaze_face_short_range.tflite"
UPLOAD_DIR = BASE_DIR / "uploads"
DATABASE_PATH = BASE_DIR / "uploads.db"
ABLATION_RESULTS_PATH = BASE_DIR / "results" / "pipeline_ablation_latest.json"
CALIBRATION_RESULTS_PATH = BASE_DIR / "results" / "temperature_calibration.json"


def load_local_environment() -> None:
    """Load simple KEY=VALUE entries from the project .env without extra packages."""
    if not ENV_PATH.is_file():
        return
    for raw_line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def create_or_load_api_key() -> str:
    """Use an environment override or persist a random local API key in .env."""
    configured = os.environ.get("FACESENSE_API_KEY", "").strip()
    if configured:
        return configured

    generated = secrets.token_urlsafe(36)
    try:
        existing = ENV_PATH.read_text(encoding="utf-8") if ENV_PATH.is_file() else ""
        lines = [line for line in existing.splitlines() if not line.strip().startswith("FACESENSE_API_KEY=")]
        lines.append(f"FACESENSE_API_KEY={generated}")
        ENV_PATH.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
        try:
            os.chmod(ENV_PATH, 0o600)
        except OSError:
            pass
    except OSError as exc:
        raise RuntimeError(
            f"Could not create {ENV_PATH}. Create it with FACESENSE_API_KEY=<long-random-secret>."
        ) from exc
    os.environ["FACESENSE_API_KEY"] = generated
    print(f"[FaceSense] Generated API access key and saved it to {ENV_PATH}")
    print("[FaceSense] Enter the FACESENSE_API_KEY value from .env in the browser login screen.")
    return generated


load_local_environment()
API_ACCESS_KEY = create_or_load_api_key()
IMAGE_RETENTION_DAYS = max(0, int(os.environ.get("FACESENSE_IMAGE_RETENTION_DAYS", "30")))

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_FACES = 10
MIN_FACE_PIXELS = 24
FACE_DETECTION_CONFIDENCE = 0.40
FACE_CROP_MARGIN = 0.28
GRADCAM_DISPLAY_SIZE = (440, 440)
WEBCAM_MAX_FILE_SIZE = 4 * 1024 * 1024
WEBCAM_MAX_FACES = 6

# Independent test-set evaluation for checkpoints_perf/best_model.pth.
# These are reported metrics from the user's separate, untouched test split.
# They are intentionally served as fixed checkpoint metadata, not recomputed
# from the live webcam stream or user-uploaded images.
MODEL_EVALUATION = {
    "model": "ResNet18 V2",
    "checkpoint": "checkpoints_perf/best_model.pth",
    "checkpoint_epoch": 19,
    "evaluation_split": "Independent test set",
    "sample_count": 3589,
    "loss": 1.0092,
    "accuracy": 70.27,
    "macro_precision": 69.26,
    "macro_recall": 69.18,
    "macro_f1": 69.15,
    "classes": [
        {"name": "anger", "precision": 60.04, "recall": 68.84, "f1": 64.14, "support": 491},
        {"name": "disgust", "precision": 70.91, "recall": 70.91, "f1": 70.91, "support": 55},
        {"name": "fear", "precision": 54.48, "recall": 54.17, "f1": 54.32, "support": 528},
        {"name": "happiness", "precision": 89.26, "recall": 88.85, "f1": 89.05, "support": 879},
        {"name": "neutral", "precision": 68.46, "recall": 69.01, "f1": 68.74, "support": 626},
        {"name": "sadness", "precision": 57.95, "recall": 53.37, "f1": 55.57, "support": 594},
        {"name": "surprise", "precision": 83.72, "recall": 79.09, "f1": 81.33, "support": 416},
    ],
    "metric_note": "Metrics are from the independent test evaluation of the original full-image pipeline. They are not a measurement of the new face-crop or webcam pipeline.",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ALLOWED_FORMATS = {
    "JPEG": "jpg",
    "PNG": "png",
    "WEBP": "webp",
}


def load_calibration_report() -> dict:
    """Load a separately fitted temperature; never infer calibration from test metrics."""
    default = {
        "available": False,
        "temperature": 1.0,
        "method": "uncalibrated softmax",
        "message": "No calibration report is installed. Predictions currently use the original softmax scores.",
    }
    if not CALIBRATION_RESULTS_PATH.is_file():
        return default
    try:
        report = json.loads(CALIBRATION_RESULTS_PATH.read_text(encoding="utf-8"))
        if not CHECKPOINT_PATH.is_file():
            return default
        digest = hashlib.sha256()
        with CHECKPOINT_PATH.open("rb") as checkpoint_file:
            for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
                digest.update(chunk)
        if report.get("checkpoint_sha256") != digest.hexdigest():
            return {
                **default,
                "message": "The calibration report does not match the currently installed checkpoint. Refit calibration for this checkpoint.",
            }
        temperature = float(report.get("temperature", 1.0))
        if not np.isfinite(temperature) or not 0.05 <= temperature <= 20.0:
            return default
        return {
            **report,
            "available": True,
            "temperature": temperature,
            "method": report.get("method", "Temperature scaling"),
        }
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return default


def uncertainty_summary(probability_values: list[float]) -> dict:
    """Return transparent score diagnostics; this is not a probability of error."""
    values = np.asarray(probability_values, dtype=np.float64)
    values = np.clip(values, 1e-12, 1.0)
    values = values / values.sum()
    ranked = np.sort(values)[::-1]
    top = float(ranked[0]) if len(ranked) else 0.0
    second = float(ranked[1]) if len(ranked) > 1 else 0.0
    margin_pct = (top - second) * 100.0
    entropy = float(-(values * np.log(values)).sum())
    normalized_entropy_pct = entropy / float(np.log(len(values))) * 100.0 if len(values) > 1 else 0.0

    # Explicit heuristic bands. They are UI warnings, not calibrated error probabilities.
    if top < 0.45 or margin_pct < 8.0 or normalized_entropy_pct >= 85.0:
        level = "high"
        label = "High uncertainty"
    elif top < 0.60 or margin_pct < 18.0 or normalized_entropy_pct >= 70.0:
        level = "moderate"
        label = "Moderate uncertainty"
    else:
        level = "lower"
        label = "Lower uncertainty"

    return {
        "level": level,
        "label": label,
        "top_two_margin_pct": round(margin_pct, 2),
        "normalized_entropy_pct": round(normalized_entropy_pct, 2),
        "method": "Heuristic based on top-score margin and normalized predictive entropy; not a probability that the prediction is wrong.",
    }


def cleanup_expired_history() -> int:
    """Delete persisted images and history rows older than the configured retention."""
    if IMAGE_RETENTION_DAYS <= 0:
        return 0
    cutoff = (datetime.now(timezone.utc) - timedelta(days=IMAGE_RETENTION_DAYS)).isoformat()
    with sqlite3.connect(DATABASE_PATH, timeout=30) as connection:
        rows = connection.execute(
            "SELECT sha256, stored_filename FROM uploaded_images WHERE uploaded_at < ?",
            (cutoff,),
        ).fetchall()
        if not rows:
            return 0
        filenames = [row[1] for row in rows]
        hashes = [row[0] for row in rows]
        connection.execute("BEGIN IMMEDIATE")
        connection.executemany("DELETE FROM prediction_history WHERE sha256 = ?", [(value,) for value in hashes])
        connection.executemany("DELETE FROM uploaded_images WHERE sha256 = ?", [(value,) for value in hashes])
        connection.commit()
    for filename in filenames:
        path = UPLOAD_DIR / filename
        if path.is_file():
            try:
                path.unlink()
            except OSError as exc:
                print("Could not remove expired upload:", repr(exc))
    return len(filenames)


def initialize_storage() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS uploaded_images (
                sha256 TEXT PRIMARY KEY,
                original_filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                uploaded_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sha256 TEXT NOT NULL UNIQUE,
                original_filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL,
                created_at TEXT NOT NULL,
                face_count INTEGER NOT NULL,
                primary_prediction TEXT NOT NULL,
                primary_confidence REAL NOT NULL,
                inference_time_ms REAL NOT NULL,
                device TEXT NOT NULL,
                faces_json TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_prediction_history_created_at "
            "ON prediction_history(created_at)"
        )


def store_unique_image(content: bytes, filename: str, extension: str) -> dict:
    image_hash = hashlib.sha256(content).hexdigest()
    stored_filename = f"{image_hash}.{extension}"
    destination = UPLOAD_DIR / stored_filename
    connection = sqlite3.connect(DATABASE_PATH, timeout=30)
    committed = False
    temporary_path = None
    destination_created = False

    try:
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute(
            "SELECT original_filename, stored_filename FROM uploaded_images WHERE sha256 = ?",
            (image_hash,),
        ).fetchone()

        if existing:
            # Older app versions stored uploads before prediction history existed.
            # Allow those legacy records to be analysed once so they can be migrated
            # into the new history table; reject images that already have a history row.
            history_exists = connection.execute(
                "SELECT 1 FROM prediction_history WHERE sha256 = ? LIMIT 1",
                (image_hash,),
            ).fetchone()
            if history_exists:
                connection.rollback()
                return {
                    "duplicate": True,
                    "original_filename": existing[0],
                    "stored_filename": existing[1],
                }
            if not destination.is_file():
                temporary_path = UPLOAD_DIR / f".{uuid.uuid4().hex}.tmp"
                temporary_path.write_bytes(content)
                os.replace(temporary_path, destination)
                destination_created = True
            connection.commit()
            return {
                "duplicate": False,
                "stored_filename": existing[1],
                "sha256": image_hash,
                "legacy_upload": True,
            }

        temporary_path = UPLOAD_DIR / f".{uuid.uuid4().hex}.tmp"
        temporary_path.write_bytes(content)
        os.replace(temporary_path, destination)
        destination_created = True

        connection.execute(
            """
            INSERT INTO uploaded_images
            (sha256, original_filename, stored_filename, size_bytes, uploaded_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                image_hash,
                filename,
                stored_filename,
                len(content),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        connection.commit()
        committed = True
        return {
            "duplicate": False,
            "stored_filename": stored_filename,
            "sha256": image_hash,
        }
    except Exception:
        connection.rollback()
        if not committed:
            if temporary_path and temporary_path.exists():
                temporary_path.unlink()
            if destination_created and destination.exists():
                destination.unlink()
        raise
    finally:
        connection.close()



def record_prediction_history(
    *,
    sha256: str,
    original_filename: str,
    stored_filename: str,
    faces: list[dict],
    inference_time_ms: float,
    device: str,
) -> int:
    """Persist compact face-level results; Grad-CAM/base64 images are not stored."""
    compact_faces = []
    for face in faces:
        compact_faces.append(
            {
                "face_id": int(face.get("face_id", len(compact_faces) + 1)),
                "bbox": face.get("bbox"),
                "prediction": face.get("prediction"),
                "confidence": float(face.get("confidence", 0.0)),
                "probabilities": face.get("probabilities", {}),
                "quality": face.get("quality", {}),
                "uncertainty": face.get("uncertainty", {}),
                "calibration": face.get("calibration", {}),
            }
        )

    created_at = datetime.now(timezone.utc).isoformat()
    primary = compact_faces[0]
    with sqlite3.connect(DATABASE_PATH, timeout=30) as connection:
        cursor = connection.execute(
            """
            INSERT INTO prediction_history (
                sha256, original_filename, stored_filename, created_at,
                face_count, primary_prediction, primary_confidence,
                inference_time_ms, device, faces_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sha256,
                original_filename,
                stored_filename,
                created_at,
                len(compact_faces),
                primary["prediction"],
                primary["confidence"],
                float(inference_time_ms),
                device,
                json.dumps(compact_faces, separators=(",", ":")),
            ),
        )
        return int(cursor.lastrowid)


def _read_history_faces(raw: str) -> list[dict]:
    try:
        value = json.loads(raw)
        return value if isinstance(value, list) else []
    except (TypeError, json.JSONDecodeError):
        return []


def encode_jpeg_data_uri(image: Image.Image, quality: int = 88) -> str:
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def detect_faces(image: Image.Image, detector) -> list[dict]:
    image_array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    image_array = np.ascontiguousarray(image_array)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_array)
    detection_result = detector.detect(mp_image)

    image_width, image_height = image.size
    faces = []

    for detection in detection_result.detections or []:
        rect = detection.bounding_box
        x = max(0, int(rect.origin_x))
        y = max(0, int(rect.origin_y))
        right = min(image_width, int(rect.origin_x + rect.width))
        bottom = min(image_height, int(rect.origin_y + rect.height))
        width = max(0, right - x)
        height = max(0, bottom - y)

        if width < MIN_FACE_PIXELS or height < MIN_FACE_PIXELS:
            continue

        score = 0.0
        if detection.categories:
            score = float(detection.categories[0].score)

        faces.append(
            {
                "x": x,
                "y": y,
                "width": width,
                "height": height,
                "detection_confidence": score,
            }
        )

    # Stable reading order: top to bottom, then left to right.
    faces.sort(key=lambda box: (box["y"], box["x"]))
    return faces[:MAX_FACES]


def crop_face_with_context(image: Image.Image, box: dict) -> Image.Image:
    center_x = box["x"] + box["width"] / 2
    center_y = box["y"] + box["height"] / 2
    side = max(box["width"], box["height"]) * (1 + 2 * FACE_CROP_MARGIN)

    left = int(round(center_x - side / 2))
    top = int(round(center_y - side / 2))
    right = int(round(center_x + side / 2))
    bottom = int(round(center_y + side / 2))

    # Keep a square region where possible; PIL safely clips to image bounds.
    return image.crop((left, top, right, bottom)).convert("RGB")


def assess_face_quality(image: Image.Image, box: dict) -> dict:
    """Estimate input quality using simple image heuristics; not a biometric score."""
    left = max(0, int(box["x"]))
    top = max(0, int(box["y"]))
    right = min(image.width, left + int(box["width"]))
    bottom = min(image.height, top + int(box["height"]))
    face = image.crop((left, top, right, bottom)).convert("L")

    if face.width < 3 or face.height < 3:
        brightness = 0.0
        sharpness = 0.0
    else:
        # Resize very large crops for consistent and inexpensive quality checks.
        face.thumbnail((256, 256), Image.Resampling.LANCZOS)
        gray = np.asarray(face, dtype=np.float32)
        brightness = float(gray.mean())
        if gray.shape[0] < 3 or gray.shape[1] < 3:
            sharpness = 0.0
        else:
            laplacian = (
                gray[:-2, 1:-1]
                + gray[2:, 1:-1]
                + gray[1:-1, :-2]
                + gray[1:-1, 2:]
                - 4.0 * gray[1:-1, 1:-1]
            )
            sharpness = float(laplacian.var())

    face_width = int(box["width"])
    face_height = int(box["height"])
    sharpness_score = min(100.0, max(0.0, sharpness / 120.0 * 100.0))
    lighting_score = max(0.0, 100.0 - abs(brightness - 127.5) * 1.25)
    size_score = min(100.0, min(face_width, face_height) / 160.0 * 100.0)
    quality_score = round(
        0.50 * sharpness_score + 0.30 * lighting_score + 0.20 * size_score,
        1,
    )

    warnings = []
    recommendations = []
    if sharpness < 35.0:
        warnings.append("The face may be blurry or out of focus.")
        recommendations.append("Hold the camera steady and use a sharper image.")
    elif sharpness < 85.0:
        warnings.append("The face sharpness is moderate.")

    if brightness < 55.0:
        warnings.append("The face appears too dark.")
        recommendations.append("Use brighter, even lighting on the face.")
    elif brightness > 215.0:
        warnings.append("The face may be overexposed.")
        recommendations.append("Reduce direct light or exposure on the face.")

    if min(face_width, face_height) < 80:
        warnings.append("The detected face is small in the source image.")
        recommendations.append("Move closer or use a higher-resolution image.")

    if float(box.get("detection_confidence", 0.0)) < 0.55:
        warnings.append("Face detection confidence is relatively low.")
        recommendations.append("Use a more front-facing image with less obstruction.")

    if not warnings:
        status = "Good"
    elif quality_score >= 55.0:
        status = "Fair"
    else:
        status = "Poor"

    return {
        "score": quality_score,
        "status": status,
        "brightness": round(brightness, 1),
        "sharpness": round(sharpness, 1),
        "face_width_px": face_width,
        "face_height_px": face_height,
        "warnings": warnings,
        "recommendations": list(dict.fromkeys(recommendations)),
        "method": "Heuristic estimate using face sharpness, brightness and pixel size",
    }


def make_gradcam_overlay(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_layer: torch.nn.Module,
    face_crop: Image.Image,
) -> Image.Image:
    """Create a Grad-CAM overlay for the predicted class at ResNet18 layer4.1.conv2."""
    activation_cache: dict[str, torch.Tensor] = {}
    gradient_cache: dict[str, torch.Tensor] = {}

    def save_gradient(gradient: torch.Tensor) -> None:
        gradient_cache["value"] = gradient.detach()

    def save_activation(_module, _inputs, output: torch.Tensor) -> None:
        activation_cache["value"] = output
        output.register_hook(save_gradient)

    hook_handle = target_layer.register_forward_hook(save_activation)
    model.zero_grad(set_to_none=True)

    try:
        with torch.enable_grad():
            logits = model(input_tensor)
            target_index = int(logits.detach().argmax(dim=1).item())
            logits[0, target_index].backward()

        activations = activation_cache.get("value")
        gradients = gradient_cache.get("value")
        if activations is None or gradients is None:
            raise RuntimeError("Grad-CAM could not capture feature gradients.")

        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))
        display_crop = face_crop.copy()
        display_crop.thumbnail(GRADCAM_DISPLAY_SIZE, Image.Resampling.LANCZOS)
        cam = F.interpolate(
            cam,
            size=(display_crop.height, display_crop.width),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        cam = cam.detach().float().cpu().numpy()
        cam_min = float(cam.min())
        cam_max = float(cam.max())
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam, dtype=np.float32)
        cam = np.clip(cam, 0.0, 1.0)

        # Compact display image to keep API responses efficient.
        base = display_crop
        heatmap = Image.fromarray(np.uint8(cam * 255))
        heat = np.asarray(heatmap, dtype=np.float32) / 255.0

        # A small Jet-style colour map without requiring OpenCV or Matplotlib.
        red = np.clip(1.5 - np.abs(4.0 * heat - 3.0), 0.0, 1.0)
        green = np.clip(1.5 - np.abs(4.0 * heat - 2.0), 0.0, 1.0)
        blue = np.clip(1.5 - np.abs(4.0 * heat - 1.0), 0.0, 1.0)
        colour_map = np.stack((red, green, blue), axis=-1)
        heat_image = Image.fromarray(np.uint8(colour_map * 255))
        return Image.blend(base.convert("RGB"), heat_image, alpha=0.38)
    finally:
        hook_handle.remove()
        model.zero_grad(set_to_none=True)


def classify_face(
    model,
    transform,
    class_names: list[str],
    face_crop: Image.Image,
    include_gradcam: bool = True,
    temperature: float = 1.0,
    calibration_available: bool = False,
) -> dict:
    input_tensor = transform(face_crop).unsqueeze(0).to(DEVICE)
    if DEVICE.type == "cuda":
        input_tensor = input_tensor.contiguous(memory_format=torch.channels_last)

    start_time = time.perf_counter()
    gradcam_overlay = None
    target_layer = model.layer4[-1].conv2

    if include_gradcam:
        gradcam_overlay = make_gradcam_overlay(
            model=model,
            input_tensor=input_tensor,
            target_layer=target_layer,
            face_crop=face_crop,
        )

    with torch.no_grad():
        if DEVICE.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(input_tensor)
        else:
            logits = model(input_tensor)
        safe_temperature = float(temperature) if np.isfinite(float(temperature)) else 1.0
        safe_temperature = min(20.0, max(0.05, safe_temperature))
        probabilities = F.softmax(logits.float() / safe_temperature, dim=1)[0].cpu().tolist()

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start_time) * 1000

    predicted_index = int(np.argmax(probabilities))
    probability_map = {
        name: round(float(value) * 100, 4)
        for name, value in zip(class_names, probabilities)
    }
    prediction = class_names[predicted_index]
    uncertainty = uncertainty_summary(probabilities)

    result = {
        "prediction": prediction,
        "confidence": probability_map[prediction],
        "probabilities": probability_map,
        "inference_time_ms": round(elapsed_ms, 2),
        "uncertainty": uncertainty,
        "calibration": {
            "available": bool(calibration_available),
            "method": "Temperature scaling" if calibration_available else "Original softmax (not calibrated)",
            "temperature": round(float(temperature), 6) if calibration_available else 1.0,
        },
    }
    if include_gradcam:
        display_crop = face_crop.copy()
        display_crop.thumbnail(GRADCAM_DISPLAY_SIZE, Image.Resampling.LANCZOS)
        result["face_crop_image"] = encode_jpeg_data_uri(display_crop)
        result["gradcam_image"] = encode_jpeg_data_uri(gradcam_overlay)
    return result


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Initializing image storage...")
    initialize_storage()
    expired = cleanup_expired_history()
    if expired:
        print(f"Removed {expired} expired upload(s) using the {IMAGE_RETENTION_DAYS}-day retention policy.")

    if not FACE_MODEL_PATH.is_file():
        raise FileNotFoundError(
            "MediaPipe face-detector model is missing. Download "
            "blaze_face_short_range.tflite into the project's models folder."
        )

    print("Loading MediaPipe face detector...")
    detector_options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(FACE_MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        min_detection_confidence=FACE_DETECTION_CONFIDENCE,
        min_suppression_threshold=0.30,
    )
    face_detector = mp.tasks.vision.FaceDetector.create_from_options(detector_options)

    print("Loading ResNet18 V2 model...")
    model, checkpoint = load_checkpoint(CHECKPOINT_PATH, DEVICE)
    image_size = checkpoint.get("image_size", 224)
    imagenet_normalize = checkpoint.get("imagenet_normalize", True)
    _, evaluation_transform = build_transforms(
        image_size=image_size,
        imagenet_normalize=imagenet_normalize,
    )

    if DEVICE.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    model.eval()

    app.state.model = model
    app.state.transform = evaluation_transform
    app.state.class_names = checkpoint["class_names"]
    app.state.face_detector = face_detector
    app.state.analysis_lock = threading.Lock()
    app.state.calibration = load_calibration_report()
    app.state.temperature = float(app.state.calibration.get("temperature", 1.0))

    print("Models loaded successfully.")
    print("Probability calibration:", "enabled" if app.state.calibration.get("available") else "not configured")
    print("Device:", DEVICE)
    print("Expressions:", app.state.class_names)
    print("Face detector confidence:", FACE_DETECTION_CONFIDENCE)
    print("Upload directory:", UPLOAD_DIR)

    yield

    app.state.face_detector.close()
    app.state.model = None
    print("Backend shutting down.")


app = FastAPI(
    title="FaceSense AI API",
    description="Protected multi-face facial expression recognition API",
    version="3.0.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

_cors_origins = [
    value.strip()
    for value in os.environ.get(
        "FACESENSE_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if value.strip()
]

_PUBLIC_AUTH_PATHS = {"/", "/health", "/auth/config", "/auth/verify"}
_RATE_LIMITS = {
    "/auth/verify": 10,
    "/predict": 12,
    "/predict-frame": 75,
}
_rate_buckets: dict[str, deque] = {}
_rate_lock = threading.Lock()


@app.middleware("http")
async def secure_api_requests(request: Request, call_next):
    """Require an API key, apply coarse per-client limits and set security headers."""
    if request.method == "OPTIONS":
        return await call_next(request)

    path = request.url.path
    client = request.client.host if request.client else "unknown"
    limit = _RATE_LIMITS.get(path, 180)
    bucket_key = f"{client}:{path if path in _RATE_LIMITS else 'general'}"
    now = time.monotonic()
    with _rate_lock:
        bucket = _rate_buckets.setdefault(bucket_key, deque())
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        if len(bucket) >= limit:
            response = JSONResponse(
                status_code=429,
                content={"detail": "Request rate limit reached. Please wait before trying again."},
                headers={"Retry-After": "60"},
            )
        else:
            bucket.append(now)
            response = None

    if response is None and path not in _PUBLIC_AUTH_PATHS:
        supplied = request.headers.get("X-API-Key", "")
        if not supplied or not secrets.compare_digest(supplied, API_ACCESS_KEY):
            response = JSONResponse(
                status_code=401,
                content={"detail": "A valid FaceSense API key is required."},
            )

    if response is None:
        response = await call_next(request)

    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(self)")
    response.headers.setdefault("Cache-Control", "no-store")
    if request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").lower() == "https":
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return response


# Register CORS after the security middleware so browser error responses (401/429)
# also receive the correct CORS headers. CORS is not used as an access-control layer.
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_origin_regex=r"https://[a-z0-9-]+-3000\.[a-z0-9-]+\.devtunnels\.ms",
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
    max_age=600,
)


@app.get("/auth/config")
def auth_config():
    return {
        "auth_required": True,
        "header": "X-API-Key",
        "privacy_mode_default": True,
        "image_retention_days": IMAGE_RETENTION_DAYS,
        "calibration_available": bool(load_calibration_report().get("available")),
    }


@app.post("/auth/verify")
def verify_api_key(request: Request):
    supplied = request.headers.get("X-API-Key", "")
    if not supplied or not secrets.compare_digest(supplied, API_ACCESS_KEY):
        raise HTTPException(status_code=401, detail="The API key is incorrect.")
    return {"authenticated": True}


@app.get("/")
def home():
    return {
        "message": "FaceSense AI API is running",
        "model": "ResNet18 V2",
        "face_detector": "MediaPipe BlazeFace",
        "explainability": "Grad-CAM",
        "features": ["face_quality", "multi_face", "gradcam", "webcam", "model_evaluation", "prediction_history", "expression_distribution", "pipeline_ablation", "privacy_mode", "api_key_authentication", "temperature_calibration", "uncertainty_diagnostics"],
        "device": str(DEVICE),
    }


@app.get("/health")
def health():
    return {
        "status": "ready",
        "model_loaded": app.state.model is not None,
        "face_detector_loaded": app.state.face_detector is not None,
        "webcam_analysis_available": True,
        "model_evaluation_available": True,
        "prediction_history_available": True,
        "expression_distribution_available": True,
        "pipeline_ablation_available": True,
        "api_authentication_required": True,
        "privacy_mode_default": True,
        "temperature_calibration_available": bool(load_calibration_report().get("available")),
        "device": str(DEVICE),
        "classes": app.state.class_names,
    }


@app.get("/model/evaluation")
def model_evaluation():
    """Return the recorded independent-test metrics for the current checkpoint."""
    return MODEL_EVALUATION


@app.get("/model/calibration")
def model_calibration():
    """Reload and return fitted calibration metadata created offline on held-out data."""
    app.state.calibration = load_calibration_report()
    app.state.temperature = float(app.state.calibration.get("temperature", 1.0))
    report = dict(app.state.calibration)
    report.setdefault("available", False)
    report.setdefault("temperature", 1.0)
    report.setdefault("method", "uncalibrated softmax")
    if not report.get("available"):
        report["run_command"] = r"python experiments\calibrate_temperature.py --data-dir Dataset/calibration"
    report["uncertainty_method"] = (
        "Top-two probability margin and normalized predictive entropy. "
        "The level is a heuristic warning, not a probability that a prediction is wrong."
    )
    return report


@app.get("/history")
def get_prediction_history(limit: int = 50, offset: int = 0):
    """Return recent saved image analyses, including per-face predictions."""
    cleanup_expired_history()
    limit = max(1, min(int(limit), 100))
    offset = max(0, int(offset))
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.row_factory = sqlite3.Row
        total = connection.execute("SELECT COUNT(*) FROM prediction_history").fetchone()[0]
        rows = connection.execute(
            """
            SELECT id, original_filename, stored_filename, created_at,
                   face_count, primary_prediction, primary_confidence,
                   inference_time_ms, device, faces_json
            FROM prediction_history
            ORDER BY created_at DESC, id DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()

    items = []
    for row in rows:
        items.append(
            {
                "id": row["id"],
                "filename": row["original_filename"],
                "stored_filename": row["stored_filename"],
                "created_at": row["created_at"],
                "face_count": row["face_count"],
                "prediction": row["primary_prediction"],
                "confidence": row["primary_confidence"],
                "inference_time_ms": row["inference_time_ms"],
                "device": row["device"],
                "faces": _read_history_faces(row["faces_json"]),
                "image_url": f"/history/{row['id']}/image",
            }
        )
    return {
        "items": items,
        "total": total,
        "limit": limit,
        "offset": offset,
        "retention_days": IMAGE_RETENTION_DAYS,
    }


@app.get("/history/{entry_id}/image")
def get_history_image(entry_id: int):
    with sqlite3.connect(DATABASE_PATH) as connection:
        row = connection.execute(
            "SELECT stored_filename FROM prediction_history WHERE id = ?",
            (entry_id,),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="History record was not found.")

    image_path = (UPLOAD_DIR / row[0]).resolve()
    if image_path.parent != UPLOAD_DIR.resolve() or not image_path.is_file():
        raise HTTPException(status_code=404, detail="Stored image is no longer available.")
    media_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
    return FileResponse(image_path, media_type=media_type)


@app.delete("/history/{entry_id}")
def delete_history_entry(entry_id: int):
    """Delete one history row and its corresponding stored image/duplicate record."""
    with sqlite3.connect(DATABASE_PATH, timeout=30) as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT sha256, stored_filename FROM prediction_history WHERE id = ?",
            (entry_id,),
        ).fetchone()
        if not row:
            connection.rollback()
            raise HTTPException(status_code=404, detail="History record was not found.")
        sha256, stored_filename = row
        connection.execute("DELETE FROM prediction_history WHERE id = ?", (entry_id,))
        connection.execute("DELETE FROM uploaded_images WHERE sha256 = ?", (sha256,))
        connection.commit()

    image_path = UPLOAD_DIR / stored_filename
    if image_path.is_file():
        try:
            image_path.unlink()
        except OSError as exc:
            print("Could not remove stored history image:", repr(exc))
    return {"success": True, "deleted_id": entry_id}


@app.delete("/history")
def clear_prediction_history():
    """Clear history and remove images registered by the upload history."""
    with sqlite3.connect(DATABASE_PATH, timeout=30) as connection:
        connection.execute("BEGIN IMMEDIATE")
        # Include legacy registered uploads that pre-date the history feature too.
        filenames = [row[0] for row in connection.execute(
            "SELECT stored_filename FROM uploaded_images"
        ).fetchall()]
        deleted_count = connection.execute("SELECT COUNT(*) FROM prediction_history").fetchone()[0]
        connection.execute("DELETE FROM prediction_history")
        connection.execute("DELETE FROM uploaded_images")
        connection.commit()

    for filename in filenames:
        image_path = UPLOAD_DIR / filename
        if image_path.is_file():
            try:
                image_path.unlink()
            except OSError as exc:
                print("Could not remove stored history image:", repr(exc))
    return {"success": True, "deleted_count": deleted_count}


@app.get("/analytics/expression-distribution")
def expression_distribution(period: str = "all"):
    """Summarise stored image predictions; live webcam frames are deliberately excluded."""
    cleanup_expired_history()
    period = str(period).lower().strip()
    if period not in {"all", "7d", "30d"}:
        raise HTTPException(status_code=400, detail="period must be all, 7d or 30d.")

    params = ()
    where_clause = ""
    if period in {"7d", "30d"}:
        days = 7 if period == "7d" else 30
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        where_clause = "WHERE created_at >= ?"
        params = (cutoff,)

    with sqlite3.connect(DATABASE_PATH) as connection:
        rows = connection.execute(
            f"SELECT created_at, face_count, faces_json FROM prediction_history {where_clause} ORDER BY created_at ASC",
            params,
        ).fetchall()

    counts = {name: 0 for name in app.state.class_names}
    daily_counts: dict[str, int] = {}
    total_faces = 0
    total_face_slots = 0
    for created_at, face_count, faces_json in rows:
        total_face_slots += int(face_count or 0)
        try:
            date_key = datetime.fromisoformat(created_at).date().isoformat()
        except (TypeError, ValueError):
            date_key = str(created_at)[:10]
        daily_counts.setdefault(date_key, 0)
        for face in _read_history_faces(faces_json):
            label = str(face.get("prediction", "")).lower()
            if label in counts:
                counts[label] += 1
                total_faces += 1
                daily_counts[date_key] += 1

    predictions = [
        {
            "name": name,
            "count": counts[name],
            "percentage": round(counts[name] / total_faces * 100, 2) if total_faces else 0.0,
        }
        for name in app.state.class_names
    ]

    # Recent daily buckets are useful for the chart; retain zero-count days.
    trend_days = 30 if period in {"all", "30d"} else 7
    today = datetime.now(timezone.utc).date()
    daily = []
    for offset in range(trend_days - 1, -1, -1):
        day = today - timedelta(days=offset)
        day_key = day.isoformat()
        daily.append({"date": day_key, "count": daily_counts.get(day_key, 0)})

    reference_total = sum(int(item["support"]) for item in MODEL_EVALUATION["classes"])
    reference = [
        {
            "name": item["name"],
            "count": int(item["support"]),
            "percentage": round(int(item["support"]) / reference_total * 100, 2),
        }
        for item in MODEL_EVALUATION["classes"]
    ]
    image_total = len(rows)
    return {
        "period": period,
        "total_images": image_total,
        "total_face_predictions": total_faces,
        "average_faces_per_image": round(total_faces / image_total, 2) if image_total else 0.0,
        "predictions": predictions,
        "daily": daily,
        "reference_test_distribution": reference,
        "reference_test_sample_count": reference_total,
        "note": "Historical distribution counts model-predicted labels from saved image analyses only; webcam frames are excluded. The reference distribution shows ground-truth class support in the recorded independent test set. Neither chart represents emotion prevalence in a population.",
    }


@app.get("/research/ablation")
def get_pipeline_ablation():
    """Return measured pipeline-ablation results, or an explicit not-yet-run state."""
    if not ABLATION_RESULTS_PATH.is_file():
        return {
            "available": False,
            "study_type": "Input-pipeline ablation with a frozen checkpoint",
            "run_command": "python experiments/run_pipeline_ablation.py --data-dir Dataset/test",
            "message": "No ablation experiment has been run yet. Run the command from the project root to generate measured results.",
        }
    try:
        report = json.loads(ABLATION_RESULTS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail="The ablation results file is invalid.") from exc
    report["available"] = True
    return report


@app.get("/research/ablation/download")
def download_pipeline_ablation_csv():
    csv_path = ABLATION_RESULTS_PATH.with_suffix(".csv")
    if not csv_path.is_file():
        raise HTTPException(status_code=404, detail="Run the ablation experiment before downloading its CSV report.")
    return FileResponse(csv_path, media_type="text/csv", filename=csv_path.name)


@app.post("/predict-frame")
async def predict_frame(file: UploadFile = File(...)):
    """Analyse a webcam frame without storing it or generating Grad-CAM images."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="A webcam frame is required.")

    content = await file.read(WEBCAM_MAX_FILE_SIZE + 1)
    if not content:
        raise HTTPException(status_code=400, detail="The webcam frame is empty.")
    if len(content) > WEBCAM_MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="The webcam frame is too large.")

    try:
        with Image.open(BytesIO(content)) as source_image:
            if source_image.format not in ALLOWED_FORMATS:
                raise HTTPException(status_code=400, detail="Unsupported webcam image format.")
            image = ImageOps.exif_transpose(source_image).convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(status_code=400, detail="Invalid, corrupted or excessively large webcam frame.")

    started = time.perf_counter()
    try:
        with app.state.analysis_lock:
            boxes = detect_faces(image, app.state.face_detector)[:WEBCAM_MAX_FACES]
            faces = []
            image_width, image_height = image.size
            for index, box in enumerate(boxes, start=1):
                crop = crop_face_with_context(image, box)
                classified = classify_face(
                    app.state.model,
                    app.state.transform,
                    app.state.class_names,
                    crop,
                    include_gradcam=False,
                    temperature=app.state.temperature,
                    calibration_available=bool(app.state.calibration.get("available")),
                )
                faces.append({
                    "face_id": index,
                    "bbox": {
                        **box,
                        "x_percent": round(box["x"] / image_width * 100, 4),
                        "y_percent": round(box["y"] / image_height * 100, 4),
                        "width_percent": round(box["width"] / image_width * 100, 4),
                        "height_percent": round(box["height"] / image_height * 100, 4),
                    },
                    **classified,
                    "quality": assess_face_quality(image, box),
                })
    except Exception as exc:
        print("Webcam frame analysis failed:", repr(exc))
        raise HTTPException(
            status_code=500,
            detail="Webcam frame analysis failed. Check the FastAPI terminal.",
        ) from exc

    return {
        "success": True,
        "stored": False,
        "face_count": len(faces),
        "faces": faces,
        "image_width": image.width,
        "image_height": image.height,
        "inference_time_ms": round((time.perf_counter() - started) * 1000, 2),
        "device": str(DEVICE),
        "explanation_method": "Not generated for live webcam frames",
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    privacy_mode: bool = Form(True),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Please select an image.")
    safe_filename = Path(str(file.filename).replace("\\", "/")).name[:255] or "upload"

    content = await file.read(MAX_FILE_SIZE + 1)
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="Image must be smaller than 10 MB.")
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    try:
        with Image.open(BytesIO(content)) as check_image:
            image_format = check_image.format
            check_image.verify()
        if image_format not in ALLOWED_FORMATS:
            raise HTTPException(
                status_code=400,
                detail="Only JPG, PNG and WEBP images are supported.",
            )
        with Image.open(BytesIO(content)) as source_image:
            image = ImageOps.exif_transpose(source_image).convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(status_code=400, detail="Invalid, corrupted or excessively large image.")

    # Detection happens before saving: images without a usable face are not stored.
    started = time.perf_counter()
    try:
        with app.state.analysis_lock:
            boxes = detect_faces(image, app.state.face_detector)
            if not boxes:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "No face was detected. Try a clearer, front-facing image "
                        "with a larger, well-lit face."
                    ),
                )

            storage_result = None
            if not privacy_mode:
                storage_result = store_unique_image(
                    content,
                    safe_filename,
                    ALLOWED_FORMATS[image_format],
                )
                if storage_result["duplicate"]:
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            "This image has already been uploaded. Duplicate images "
                            "are not stored or analysed again."
                        ),
                    )

            image_width, image_height = image.size
            face_results = []
            for index, box in enumerate(boxes, start=1):
                crop = crop_face_with_context(image, box)
                classified = classify_face(
                    app.state.model,
                    app.state.transform,
                    app.state.class_names,
                    crop,
                    temperature=app.state.temperature,
                    calibration_available=bool(app.state.calibration.get("available")),
                )
                quality = assess_face_quality(image, box)
                face_results.append(
                    {
                        "face_id": index,
                        "bbox": {
                            **box,
                            "x_percent": round(box["x"] / image_width * 100, 4),
                            "y_percent": round(box["y"] / image_height * 100, 4),
                            "width_percent": round(box["width"] / image_width * 100, 4),
                            "height_percent": round(box["height"] / image_height * 100, 4),
                        },
                        **classified,
                        "quality": quality,
                    }
                )

    except HTTPException:
        raise
    except Exception as exc:
        print("Image analysis failed:", repr(exc))
        raise HTTPException(
            status_code=500,
            detail="Image analysis failed. Check the FastAPI terminal for details.",
        ) from exc

    total_time_ms = (time.perf_counter() - started) * 1000
    primary_face = face_results[0]
    history_id = None
    if storage_result is not None:
        history_id = record_prediction_history(
            sha256=storage_result["sha256"],
            original_filename=safe_filename,
            stored_filename=storage_result["stored_filename"],
            faces=face_results,
            inference_time_ms=total_time_ms,
            device=str(DEVICE),
        )

    # Keep original top-level prediction fields for existing API clients.
    return {
        "success": True,
        "filename": safe_filename,
        "stored": storage_result is not None,
        "privacy_mode": bool(privacy_mode),
        "stored_filename": storage_result["stored_filename"] if storage_result else None,
        "history_id": history_id,
        "face_count": len(face_results),
        "faces": face_results,
        "prediction": primary_face["prediction"],
        "confidence": primary_face["confidence"],
        "probabilities": primary_face["probabilities"],
        "inference_time_ms": round(total_time_ms, 2),
        "device": str(DEVICE),
        "image_width": image.width,
        "image_height": image.height,
        "explanation_method": "Grad-CAM · ResNet18 layer4.1.conv2",
    }
