"""Compare inference input pipelines with one fixed ResNet18 V2 checkpoint.

This is an input-pipeline ablation, not a retraining ablation. It compares
full-image inference with two face-crop variants while keeping model weights,
labels and evaluation samples fixed.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision.datasets import ImageFolder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from face_exp_cli.model import load_checkpoint  # noqa: E402
from face_exp_cli.data import build_transforms  # noqa: E402

CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints_perf" / "best_model.pth"
DEFAULT_DETECTOR_PATH = PROJECT_ROOT / "models" / "blaze_face_short_range.tflite"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results"


def crop_square(image: Image.Image, box, margin: float) -> Image.Image:
    center_x = box.origin_x + box.width / 2
    center_y = box.origin_y + box.height / 2
    side = max(box.width, box.height) * (1 + 2 * margin)
    left = int(round(center_x - side / 2))
    top = int(round(center_y - side / 2))
    right = int(round(center_x + side / 2))
    bottom = int(round(center_y + side / 2))
    return image.crop((left, top, right, bottom)).convert("RGB")


def compute_metrics(y_true: list[int], y_pred: list[int], class_names: list[str]) -> dict:
    if not y_true:
        return {
            "accuracy": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "classes": [],
        }
    total = len(y_true)
    correct = sum(int(a == b) for a, b in zip(y_true, y_pred))
    per_class = []
    precisions, recalls, f1s = [], [], []
    for class_index, name in enumerate(class_names):
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == class_index and b == class_index)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != class_index and b == class_index)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == class_index and b != class_index)
        support = sum(1 for a in y_true if a == class_index)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        per_class.append({
            "name": name,
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "f1": round(f1 * 100, 2),
            "support": support,
        })
    return {
        "accuracy": round(correct / total * 100, 2),
        "macro_precision": round(float(np.mean(precisions)) * 100, 2),
        "macro_recall": round(float(np.mean(recalls)) * 100, 2),
        "macro_f1": round(float(np.mean(f1s)) * 100, 2),
        "classes": per_class,
    }


def predict_one(model, transform, image: Image.Image, device: torch.device) -> tuple[int, float]:
    tensor = transform(image).unsqueeze(0).to(device, non_blocking=device.type == "cuda")
    if device.type == "cuda":
        tensor = tensor.contiguous(memory_format=torch.channels_last)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(tensor)
        else:
            logits = model(tensor)
        predicted = int(F.softmax(logits.float(), dim=1).argmax(dim=1).item())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return predicted, (time.perf_counter() - started) * 1000


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare full-image and face-crop inference pipelines.")
    parser.add_argument("--data-dir", default="Dataset/test", help="ImageFolder directory with one class subfolder per label, e.g. Dataset/test")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_PATH), help="Path to the trained ResNet18 V2 checkpoint")
    parser.add_argument("--detector-model", default=str(DEFAULT_DETECTOR_PATH), help="MediaPipe BlazeFace TFLite model")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for JSON and CSV reports")
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum image count for a quick smoke test (0 = all images)")
    parser.add_argument("--detection-confidence", type=float, default=0.40, help="MediaPipe face detection confidence threshold")
    args = parser.parse_args()

    data_dir = Path(args.data_dir).expanduser().resolve()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    detector_path = Path(args.detector_model).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    if not data_dir.is_dir():
        parser.error(f"Dataset directory not found: {data_dir}")
    if not checkpoint_path.is_file():
        parser.error(f"Checkpoint not found: {checkpoint_path}")
    if not detector_path.is_file():
        parser.error(f"Face detector model not found: {detector_path}")

    dataset = ImageFolder(str(data_dir))
    if not dataset.samples:
        parser.error(f"No labelled images found under: {data_dir}")
    if args.limit > 0:
        dataset.samples = dataset.samples[: args.limit]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading checkpoint: {checkpoint_path}")
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    class_names = list(checkpoint["class_names"])
    if list(dataset.classes) != class_names:
        parser.error(
            "Dataset class folder order does not match the checkpoint. "
            f"Dataset={dataset.classes}; checkpoint={class_names}"
        )

    image_size = checkpoint.get("image_size", 224)
    imagenet_normalize = checkpoint.get("imagenet_normalize", True)
    _, transform = build_transforms(image_size=image_size, imagenet_normalize=imagenet_normalize)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    model.eval()

    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(detector_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        min_detection_confidence=float(args.detection_confidence),
        min_suppression_threshold=0.30,
    )
    detector = mp.tasks.vision.FaceDetector.create_from_options(options)

    true_all: list[int] = []
    pred_full_all: list[int] = []
    time_full_all: list[float] = []
    time_full_matched: list[float] = []
    true_matched: list[int] = []
    pred_full_matched: list[int] = []
    pred_tight: list[int] = []
    time_tight: list[float] = []
    pred_context: list[int] = []
    time_context: list[float] = []
    detected_count = 0
    no_face_count = 0

    total = len(dataset.samples)
    print(f"Evaluating {total:,} labelled images on {device}...")
    try:
        for index, (image_path, label_index) in enumerate(dataset.samples, start=1):
            try:
                with Image.open(image_path) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                print(f"Skipping unreadable image {image_path}: {exc}")
                continue

            full_prediction, full_ms = predict_one(model, transform, image, device)
            true_all.append(int(label_index))
            pred_full_all.append(full_prediction)
            time_full_all.append(full_ms)

            array = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
            detection_result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=array))
            detections = detection_result.detections or []
            if not detections:
                no_face_count += 1
            else:
                # FER folder datasets generally contain one primary face. For
                # multi-face images, consistently select the largest detected face.
                detection = max(
                    detections,
                    key=lambda item: item.bounding_box.width * item.bounding_box.height,
                )
                box = detection.bounding_box
                tight_crop = crop_square(image, box, margin=0.0)
                context_crop = crop_square(image, box, margin=0.28)

                pred_tight_value, tight_ms = predict_one(model, transform, tight_crop, device)
                pred_context_value, context_ms = predict_one(model, transform, context_crop, device)
                detected_count += 1
                true_matched.append(int(label_index))
                pred_full_matched.append(full_prediction)
                time_full_matched.append(full_ms)
                pred_tight.append(pred_tight_value)
                time_tight.append(tight_ms)
                pred_context.append(pred_context_value)
                time_context.append(context_ms)

            if index % 100 == 0 or index == total:
                print(f"Processed {index:,}/{total:,} images | faces found: {detected_count:,}")
    finally:
        detector.close()

    if not true_all:
        parser.error("No readable images were evaluated.")
    if not true_matched:
        parser.error("No faces were detected in the evaluated images; no crop comparison can be computed.")

    variants = [
        {
            "id": "full_image_all",
            "name": "Full image · all readable samples",
            "sample_count": len(true_all),
            "coverage_percent": 100.0,
            "average_inference_ms": round(float(np.mean(time_full_all)), 2),
            "metrics": compute_metrics(true_all, pred_full_all, class_names),
        },
        {
            "id": "full_image_detected_subset",
            "name": "Full image · detected-face subset",
            "sample_count": len(true_matched),
            "coverage_percent": round(len(true_matched) / len(true_all) * 100, 2),
            "average_inference_ms": round(float(np.mean(time_full_matched)), 2),
            "metrics": compute_metrics(true_matched, pred_full_matched, class_names),
        },
        {
            "id": "tight_face_crop",
            "name": "Tight face crop · no context margin",
            "sample_count": len(true_matched),
            "coverage_percent": round(len(true_matched) / len(true_all) * 100, 2),
            "average_inference_ms": round(float(np.mean(time_tight)), 2),
            "metrics": compute_metrics(true_matched, pred_tight, class_names),
        },
        {
            "id": "face_crop_with_context",
            "name": "Face crop · 28% context margin",
            "sample_count": len(true_matched),
            "coverage_percent": round(len(true_matched) / len(true_all) * 100, 2),
            "average_inference_ms": round(float(np.mean(time_context)), 2),
            "metrics": compute_metrics(true_matched, pred_context, class_names),
        },
    ]

    split_name = data_dir.name
    is_test_split = split_name.lower() in {"test", "testing"}
    is_validation_split = split_name.lower() in {"val", "valid", "validation"}
    caveat = (
        "The selected directory is named test. This project already reported baseline metrics on this test split; treat this preprocessing comparison as exploratory and reserve a new holdout for a fresh final claim."
        if is_test_split else
        "The selected directory is named validation. The checkpoint was selected using validation performance, so these results are development comparisons rather than a fresh independent test."
        if is_validation_split else
        "Confirm that this labelled folder was not used to select or tune the checkpoint before presenting the results as an independent evaluation."
    )

    report = {
        "schema_version": 1,
        "available": True,
        "study_type": "Input-pipeline ablation · frozen checkpoint",
        "checkpoint": str(checkpoint_path.relative_to(PROJECT_ROOT)) if checkpoint_path.is_relative_to(PROJECT_ROOT) else checkpoint_path.name,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_directory": str(data_dir),
        "split_name": split_name,
        "sample_count": len(true_all),
        "detected_count": detected_count,
        "no_face_count": no_face_count,
        "detection_coverage": round(detected_count / len(true_all) * 100, 2),
        "device": str(device),
        "class_names": class_names,
        "variants": variants,
        "method_note": "All variants use the same trained checkpoint, class labels, deterministic evaluation transform and image samples. The matched-subset full-image baseline is compared with tight and context face crops on precisely the samples where the detector found a face. Average model time measures the forward pass after preprocessing and excludes face-detection/crop overhead. No model weights are retrained.",
        "caveat": caveat,
        "not_a_training_ablation": True,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "pipeline_ablation_latest.json"
    csv_path = output_dir / "pipeline_ablation_latest.csv"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["variant", "sample_count", "coverage_percent", "accuracy", "macro_precision", "macro_recall", "macro_f1", "average_inference_ms"])
        for variant in variants:
            metric = variant["metrics"]
            writer.writerow([
                variant["name"], variant["sample_count"], variant["coverage_percent"],
                metric["accuracy"], metric["macro_precision"], metric["macro_recall"],
                metric["macro_f1"], variant["average_inference_ms"],
            ])

    print("\nAblation complete.")
    print(f"Images: {len(true_all)} | detected faces: {detected_count} | coverage: {report['detection_coverage']:.2f}%")
    for variant in variants:
        metric = variant["metrics"]
        print(
            f"{variant['name']}: accuracy={metric['accuracy']:.2f}% | "
            f"macro-F1={metric['macro_f1']:.2f}% | n={variant['sample_count']}"
        )
    print(f"JSON report: {json_path}")
    print(f"CSV report:  {csv_path}")
    print("NOTE:", caveat)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
