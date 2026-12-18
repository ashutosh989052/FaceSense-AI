from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def build_model(
    num_classes: int,
    pretrained: bool = True
):

    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")

    weights = (
        ResNet18_Weights.DEFAULT
        if pretrained else None
    )

    model = resnet18(weights=weights)

    model.fc = nn.Sequential(
        nn.Dropout(p=0.25),
        nn.Linear(model.fc.in_features, num_classes)
    )

    return model


def save_checkpoint(
    path,
    model,
    class_names,
    *,
    epoch,
    best_val_accuracy,
    best_val_macro_f1,
    image_size,
    imagenet_normalize,
    optimizer=None,
    metrics=None,
    training_config=None
):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    model_to_save = (
        model.module
        if hasattr(model, "module")
        else model
    )

    payload = {
        "format_version": 2,
        "architecture": "resnet18",

        "model_state_dict": model_to_save.state_dict(),

        "class_names": list(class_names),

        "epoch": int(epoch),

        "best_val_accuracy": float(best_val_accuracy),

        "best_val_macro_f1": float(best_val_macro_f1),

        "image_size": image_size,

        "imagenet_normalize": bool(imagenet_normalize),

        "metrics": metrics or {},

        "training_config": training_config or {}
    }

    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def load_checkpoint(path, device):

    path = Path(path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    try:
        payload = torch.load(
            path,
            map_location=device,
            weights_only=False
        )
    except TypeError:
        payload = torch.load(
            path,
            map_location=device
        )

    if not isinstance(payload, dict):
        raise ValueError("Invalid checkpoint.")

    if "model_state_dict" not in payload:
        raise ValueError("Missing model weights.")

    class_names = payload.get("class_names")

    if not isinstance(class_names, list) or len(class_names) < 2:
        raise ValueError("Invalid checkpoint class names.")

    state_dict = payload["model_state_dict"]

    # V2 checkpoint: Dropout + Linear classifier.
    if "fc.1.weight" in state_dict:

        model = resnet18(weights=None)

        model.fc = nn.Sequential(
            nn.Dropout(p=0.25),
            nn.Linear(
                model.fc.in_features,
                len(class_names)
            )
        )

    # Previous CLI checkpoint: plain Linear classifier.
    else:

        model = resnet18(weights=None)

        model.fc = nn.Linear(
            model.fc.in_features,
            len(class_names)
        )

    model.load_state_dict(state_dict, strict=True)

    model.to(device)
    model.eval()

    return model, payload