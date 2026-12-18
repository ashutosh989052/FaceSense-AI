from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from face_exp_cli.model import load_checkpoint
from face_exp_cli.data import build_transforms

BASE_DIR = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = BASE_DIR / "checkpoints_perf" / "best_model.pth"
FACE_MODEL_PATH = BASE_DIR / "models" / "blaze_face_short_range.tflite"
OUTPUT_PATH = BASE_DIR / "results" / "temperature_calibration.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
FACE_CROP_MARGIN = 0.28
MIN_FACE_PIXELS = 24


def crop_face_with_context(image: Image.Image, box: dict) -> Image.Image:
    center_x = box["x"] + box["width"] / 2
    center_y = box["y"] + box["height"] / 2
    side = max(box["width"], box["height"]) * (1 + 2 * FACE_CROP_MARGIN)
    left = int(round(center_x - side / 2))
    top = int(round(center_y - side / 2))
    right = int(round(center_x + side / 2))
    bottom = int(round(center_y + side / 2))
    return image.crop((left, top, right, bottom)).convert("RGB")


def detect_boxes(image: Image.Image, detector) -> list[dict]:
    array = np.ascontiguousarray(np.asarray(image.convert("RGB"), dtype=np.uint8))
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=array))
    boxes = []
    for detection in result.detections or []:
        rect = detection.bounding_box
        x = max(0, int(rect.origin_x))
        y = max(0, int(rect.origin_y))
        right = min(image.width, int(rect.origin_x + rect.width))
        bottom = min(image.height, int(rect.origin_y + rect.height))
        width, height = max(0, right - x), max(0, bottom - y)
        if width < MIN_FACE_PIXELS or height < MIN_FACE_PIXELS:
            continue
        boxes.append({"x": x, "y": y, "width": width, "height": height})
    return boxes


def expected_calibration_error(probabilities: np.ndarray, labels: np.ndarray, bins: int = 15):
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct = (predictions == labels).astype(np.float64)
    ece = 0.0
    reliability = []
    edges = np.linspace(0.0, 1.0, bins + 1)
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        if index == bins - 1:
            selected = (confidence >= lower) & (confidence <= upper)
        else:
            selected = (confidence >= lower) & (confidence < upper)
        count = int(selected.sum())
        if count:
            mean_confidence = float(confidence[selected].mean())
            accuracy = float(correct[selected].mean())
            ece += count / len(labels) * abs(mean_confidence - accuracy)
            reliability.append({
                "bin_lower": round(float(lower), 4),
                "bin_upper": round(float(upper), 4),
                "mean_confidence": round(mean_confidence, 6),
                "accuracy": round(accuracy, 6),
                "count": count,
            })
        else:
            reliability.append({
                "bin_lower": round(float(lower), 4),
                "bin_upper": round(float(upper), 4),
                "mean_confidence": None,
                "accuracy": None,
                "count": 0,
            })
    return float(ece), reliability


def nll(logits: torch.Tensor, labels: torch.Tensor, temperature: float = 1.0) -> float:
    return float(F.cross_entropy(logits / temperature, labels).item())


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fit one temperature parameter on a separate labelled calibration split."
    )
    parser.add_argument("--data-dir", required=True, type=Path,
                        help="ImageFolder directory with one subfolder per expression class.")
    parser.add_argument("--max-samples", type=int, default=5000,
                        help="Maximum number of labelled images to evaluate (default: 5000).")
    parser.add_argument("--min-samples", type=int, default=50,
                        help="Minimum detected samples retained for temperature fitting (default: 50).")
    parser.add_argument("--holdout-fraction", type=float, default=0.20,
                        help="Stratified fraction of the calibration corpus reserved for evaluation (default: 0.20).")
    parser.add_argument("--bins", type=int, default=15,
                        help="Number of reliability-diagram bins (default: 15).")
    parser.add_argument("--seed", type=int, default=20261217,
                        help="Seed for deterministic sample selection and holdout split.")
    args = parser.parse_args()

    if args.max_samples <= 0 or args.min_samples <= 0:
        raise SystemExit("--max-samples and --min-samples must be positive integers.")
    if not 0.05 <= args.holdout_fraction <= 0.40:
        raise SystemExit("--holdout-fraction must be between 0.05 and 0.40.")
    if not 5 <= args.bins <= 50:
        raise SystemExit("--bins must be between 5 and 50.")

    data_dir = args.data_dir.resolve()
    forbidden_parts = {"train", "test", "val", "valid", "validation", "model_selection", "model-selection"}
    if any(part.lower() in forbidden_parts for part in data_dir.parts):
        raise SystemExit(
            "Refusing to calibrate from a train, validation or test path. "
            "Use a separate, non-overlapping Dataset/calibration split."
        )
    if not data_dir.is_dir():
        raise SystemExit(f"Calibration directory not found: {data_dir}")
    if not CHECKPOINT_PATH.is_file():
        raise SystemExit(f"Checkpoint not found: {CHECKPOINT_PATH}")
    if not FACE_MODEL_PATH.is_file():
        raise SystemExit(f"MediaPipe detector model not found: {FACE_MODEL_PATH}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(CHECKPOINT_PATH, device)
    class_names = list(checkpoint["class_names"])
    image_size = checkpoint.get("image_size", 224)
    imagenet_normalize = checkpoint.get("imagenet_normalize", True)
    _, transform = build_transforms(
        image_size=image_size,
        imagenet_normalize=imagenet_normalize,
    )
    model.eval()

    found_classes = sorted(path.name for path in data_dir.iterdir() if path.is_dir())
    if found_classes != sorted(class_names):
        raise SystemExit(
            "Calibration subfolder names must match checkpoint classes exactly.\n"
            f"Expected: {class_names}\nFound: {found_classes}"
        )

    detector_options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(FACE_MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        min_detection_confidence=0.40,
        min_suppression_threshold=0.30,
    )
    detector = mp.tasks.vision.FaceDetector.create_from_options(detector_options)

    logits_rows: list[torch.Tensor] = []
    labels: list[int] = []
    skipped = 0
    started = time.perf_counter()

    # Randomly cap the entire corpus without changing its observed class mix.
    # Calibration data should resemble the intended deployment distribution;
    # forced class balancing could change the effective class prior.
    rng = random.Random(args.seed)
    calibration_items: list[tuple[Path, int]] = []
    for class_index, class_name in enumerate(class_names):
        class_dir = data_dir / class_name
        files = [
            path for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        calibration_items.extend((path, class_index) for path in sorted(files))
    rng.shuffle(calibration_items)
    calibration_items = calibration_items[:args.max_samples]
    scanned = len(calibration_items)

    try:
        with torch.inference_mode():
            for image_path, class_index in calibration_items:
                try:
                    with Image.open(image_path) as source:
                        image = ImageOps.exif_transpose(source).convert("RGB")
                    boxes = detect_boxes(image, detector)
                    if not boxes:
                        skipped += 1
                        continue
                    # ImageFolder labels one expression per image. Use the largest
                    # detected face as the primary face for this labelled sample.
                    box = max(boxes, key=lambda item: item["width"] * item["height"])
                    crop = crop_face_with_context(image, box)
                    tensor = transform(crop).unsqueeze(0).to(device)
                    if device.type == "cuda":
                        tensor = tensor.contiguous(memory_format=torch.channels_last)
                        with torch.autocast(device_type="cuda", dtype=torch.float16):
                            output = model(tensor)
                    else:
                        output = model(tensor)
                    logits_rows.append(output[0].detach().float().cpu())
                    labels.append(class_index)
                except (UnidentifiedImageError, OSError, ValueError):
                    skipped += 1
    finally:
        detector.close()

    if len(labels) < args.min_samples:
        raise SystemExit(
            f"Only {len(labels)} usable face(s) were detected from {scanned} scanned images. "
            f"At least {args.min_samples} are required for the temperature-fitting split."
        )

    logits = torch.stack(logits_rows).float()
    targets = torch.tensor(labels, dtype=torch.long)

    # Stratify by expression so every class contributes to both fitting and
    # held-out calibration diagnostics. The evaluation subset is never used
    # by the LBFGS optimiser.
    split_rng = np.random.default_rng(args.seed)
    fit_indices: list[int] = []
    evaluation_indices: list[int] = []
    for class_index, class_name in enumerate(class_names):
        class_indices = np.flatnonzero(targets.numpy() == class_index)
        if len(class_indices) < 2:
            raise SystemExit(
                f"Class '{class_name}' has only {len(class_indices)} usable face(s). "
                "At least two detected examples per class are needed for a stratified fit/evaluation split."
            )
        shuffled = split_rng.permutation(class_indices)
        evaluation_count = max(1, int(round(len(shuffled) * args.holdout_fraction)))
        evaluation_count = min(evaluation_count, len(shuffled) - 1)
        evaluation_indices.extend(int(value) for value in shuffled[:evaluation_count])
        fit_indices.extend(int(value) for value in shuffled[evaluation_count:])

    fit_index_tensor = torch.tensor(fit_indices, dtype=torch.long)
    evaluation_index_tensor = torch.tensor(evaluation_indices, dtype=torch.long)
    fit_logits = logits[fit_index_tensor]
    fit_targets = targets[fit_index_tensor]
    evaluation_logits = logits[evaluation_index_tensor]
    evaluation_targets = targets[evaluation_index_tensor]

    if len(fit_targets) < args.min_samples:
        raise SystemExit(
            f"Only {len(fit_targets)} samples remain for fitting after the held-out split. "
            f"At least {args.min_samples} are required. Add calibration images or reduce --holdout-fraction."
        )

    log_temperature = torch.nn.Parameter(torch.zeros((), dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.05, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        temperature = torch.exp(log_temperature).clamp(0.05, 20.0)
        loss = F.cross_entropy(fit_logits / temperature, fit_targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    fitted_temperature = float(torch.exp(log_temperature.detach()).clamp(0.05, 20.0).item())

    # All reported before/after quality metrics are computed on held-out
    # calibration examples that were not used to optimise the temperature.
    before_probs = torch.softmax(evaluation_logits, dim=1).cpu().numpy()
    after_probs = torch.softmax(evaluation_logits / fitted_temperature, dim=1).cpu().numpy()
    labels_array = evaluation_targets.cpu().numpy()
    ece_before, reliability_before = expected_calibration_error(before_probs, labels_array, args.bins)
    ece_after, reliability_after = expected_calibration_error(after_probs, labels_array, args.bins)
    accuracy_before = float((before_probs.argmax(axis=1) == labels_array).mean() * 100.0)
    accuracy_after = float((after_probs.argmax(axis=1) == labels_array).mean() * 100.0)

    checkpoint_digest = hashlib.sha256()
    with CHECKPOINT_PATH.open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            checkpoint_digest.update(chunk)

    class_sample_counts = {
        class_names[index]: int(sum(1 for label in labels if label == index))
        for index in range(len(class_names))
    }
    report = {
        "available": True,
        "method": "Multiclass temperature scaling",
        "temperature": fitted_temperature,
        "sample_count": len(labels),
        "fit_sample_count": len(fit_targets),
        "evaluation_sample_count": len(evaluation_targets),
        "holdout_fraction": args.holdout_fraction,
        "scanned_image_count": scanned,
        "skipped_image_count": skipped,
        "class_names": class_names,
        "calibration_dataset": data_dir.name,
        "evaluation_split": "Stratified holdout from the separate calibration corpus",
        "checkpoint": str(CHECKPOINT_PATH.relative_to(BASE_DIR)),
        "checkpoint_sha256": checkpoint_digest.hexdigest(),
        "class_sample_counts": class_sample_counts,
        "fit_class_sample_counts": {
            class_names[index]: int((fit_targets == index).sum().item())
            for index in range(len(class_names))
        },
        "evaluation_class_sample_counts": {
            class_names[index]: int((evaluation_targets == index).sum().item())
            for index in range(len(class_names))
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "nll_before": nll(evaluation_logits, evaluation_targets, 1.0),
        "nll_after": nll(evaluation_logits, evaluation_targets, fitted_temperature),
        "ece_before": ece_before,
        "ece_after": ece_after,
        "accuracy_before": accuracy_before,
        "accuracy_after": accuracy_after,
        "reliability_before": reliability_before,
        "reliability_after": reliability_after,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "data_note": (
            "Temperature was fitted only on the fit subset. ECE, NLL and accuracy before/after are "
            "reported on a stratified held-out subset from this separate labelled calibration corpus. "
            "The whole corpus must not overlap with training, validation/model-selection or independent test data. "
            "Temperature scaling changes probability sharpness but leaves the argmax class unchanged. "
            "For a final external calibration claim, evaluate once on a further untouched labelled dataset."
        ),
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(OUTPUT_PATH)

    print("Temperature calibration completed.")
    print(f"Detected samples: {len(labels)} (scanned {scanned}, skipped {skipped})")
    print(f"Temperature fit samples: {len(fit_targets)}")
    print(f"Held-out evaluation samples: {len(evaluation_targets)}")
    print(f"Temperature: {fitted_temperature:.6f}")
    print(f"ECE: {ece_before:.5f} -> {ece_after:.5f}")
    print(f"NLL: {report['nll_before']:.5f} -> {report['nll_after']:.5f}")
    print(f"Accuracy: {accuracy_before:.2f}% -> {accuracy_after:.2f}%")
    print(f"Report: {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
