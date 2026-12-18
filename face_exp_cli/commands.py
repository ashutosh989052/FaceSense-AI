from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import (
    build_transforms,
    get_dataset_dirs,
    load_test_dataset,
    load_training_datasets,
    load_datasets_for_inspection,
    make_eval_loader,
    make_loaders,
)

from .engine import (
    configure_gpu_performance,
    evaluate_model,
    resolve_device,
    train_model,
    write_confusion_csv,
)

from .model import build_model, load_checkpoint


def check_environment(args):

    import PIL
    import torchvision

    print("Environment check")
    print("PyTorch:", torch.__version__)
    print("Torchvision:", torchvision.__version__)
    print("NumPy:", np.__version__)
    print("Pillow:", PIL.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA build:", torch.version.cuda)
    print("cuDNN:", torch.backends.cudnn.version())

    if torch.cuda.is_available():

        device = torch.device("cuda")

        print("GPU:", torch.cuda.get_device_name(device))

        print(
            "GPU memory:",
            round(
                torch.cuda.get_device_properties(
                    device
                ).total_memory / 1024**3,
                2
            ),
            "GB"
        )

        x = torch.randn(
            2, 3, 224, 224,
            device=device
        )

        model = torch.nn.Conv2d(
            3, 16, kernel_size=3, padding=1
        ).to(device)

        model(x).mean().backward()

        torch.cuda.synchronize(device)

        print("CUDA forward/backward: SUCCESS")

    else:
        print("CUDA unavailable. CPU mode available.")


def inspect_dataset(args):

    root, train_dir, test_dir = get_dataset_dirs(
        args.data_root
    )

    train_ds, test_ds = load_datasets_for_inspection(
        args.data_root
    )

    train_counts = Counter(train_ds.targets)
    test_counts = Counter(test_ds.targets)

    print("Dataset root:", root)

    print("Training images:", len(train_ds))
    print("Test images:", len(test_ds))

    print("Classes:", train_ds.classes)

    print("\nClass distribution:")

    print(f"{'Class':<16}{'Train':>10}{'Test':>10}")

    print("-" * 36)

    for index, name in enumerate(train_ds.classes):

        print(
            f"{name:<16}"
            f"{train_counts.get(index, 0):>10}"
            f"{test_counts.get(index, 0):>10}"
        )

    print("\nDataset structure: OK")


def train_command(args):

    if args.epochs < 1:
        raise ValueError("Epochs must be positive.")

    if args.backbone_lr <= 0 or args.head_lr <= 0:
        raise ValueError("Learning rates must be positive.")

    if args.weight_decay < 0:
        raise ValueError("Weight decay cannot be negative.")

    if not 0 <= args.label_smoothing < 1:
        raise ValueError("Label smoothing must be in [0, 1).")

    if args.patience < 0:
        raise ValueError("Patience cannot be negative.")

    if args.min_delta < 0:
        raise ValueError("min_delta cannot be negative.")

    # Reproducibility.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Backward compatibility with the old --learning-rate option.
    if args.learning_rate is not None:

        print(
            "NOTICE: --learning-rate is an alias for --head-lr."
        )

        args.head_lr = args.learning_rate

    device = resolve_device(args.device)

    (
        train_ds,
        val_ds,
        class_names,
        train_class_counts,
        val_class_counts
    ) = load_training_datasets(
        args.data_root,
        image_size=args.image_size,
        imagenet_normalize=args.imagenet_normalize,
        val_fraction=args.val_fraction,
        seed=args.seed
    )

    train_loader, val_loader = make_loaders(
        train_ds,
        val_ds,
        batch_size=args.batch_size,
        workers=args.workers,
        device_type=device.type,
        seed=args.seed
    )

    print("\nDataset split")

    print("Classes:", class_names)

    print("Training samples:", len(train_ds))

    print("Validation samples:", len(val_ds))

    print("\nTraining class counts:")

    for name, count in zip(
        class_names,
        train_class_counts
    ):
        print(f"{name:<14} {count:>8}")

    print("\nValidation class counts:")

    for name, count in zip(
        class_names,
        val_class_counts
    ):
        print(f"{name:<14} {count:>8}")

    print("\nTest dataset will remain untouched during training.")

    model = build_model(
        num_classes=len(class_names),
        pretrained=not args.no_pretrained
    )

    train_model(
        model,
        train_loader,
        val_loader,
        device,
        class_names,

        train_class_counts=train_class_counts,

        epochs=args.epochs,

        backbone_lr=args.backbone_lr,

        head_lr=args.head_lr,

        weight_decay=args.weight_decay,

        grad_clip=args.grad_clip,

        label_smoothing=args.label_smoothing,

        class_weighting=args.class_weighting,

        patience=args.patience,

        min_delta=args.min_delta,

        output_dir=args.output_dir,

        image_size=args.image_size,

        imagenet_normalize=args.imagenet_normalize,

        seed=args.seed,

        amp=args.amp,

        channels_last=args.channels_last,

        cudnn_benchmark=args.cudnn_benchmark
    )


def evaluate_command(args):

    device = resolve_device(args.device)

    configure_gpu_performance(
        device,
        args.cudnn_benchmark
    )

    model, checkpoint = load_checkpoint(
        args.checkpoint,
        device
    )

    if device.type == "cuda" and args.channels_last:

        model = model.to(
            memory_format=torch.channels_last
        )

    test_ds = load_test_dataset(
        args.data_root,

        image_size=checkpoint.get(
            "image_size",
            224
        ),

        imagenet_normalize=checkpoint.get(
            "imagenet_normalize",
            True
        )
    )

    if test_ds.classes != checkpoint["class_names"]:

        raise ValueError(
            "Dataset classes do not match the checkpoint.\n"
            f"Checkpoint: {checkpoint['class_names']}\n"
            f"Dataset: {test_ds.classes}"
        )

    loader = make_eval_loader(
        test_ds,
        batch_size=args.batch_size,
        workers=args.workers,
        device_type=device.type
    )

    metrics, confusion = evaluate_model(
        model,
        loader,
        device,
        checkpoint["class_names"],
        amp=args.amp,
        channels_last=args.channels_last
    )

    output = Path(args.output)

    write_confusion_csv(
        output,
        checkpoint["class_names"],
        confusion
    )

    print("\nConfusion matrix saved:", output.resolve())

    metrics_path = output.with_name(
        output.stem + "_metrics.csv"
    )

    with metrics_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(["metric", "value"])

        for key, value in metrics.items():
            writer.writerow([key, value])

    print("Metrics saved:", metrics_path.resolve())


def predict_command(args):

    if args.top_k < 1:
        raise ValueError("top_k must be positive.")

    device = resolve_device(args.device)

    configure_gpu_performance(
        device,
        cudnn_benchmark=False
    )

    model, checkpoint = load_checkpoint(
        args.checkpoint,
        device
    )

    if device.type == "cuda" and args.channels_last:

        model = model.to(
            memory_format=torch.channels_last
        )

    image_path = Path(
        args.image
    ).expanduser().resolve()

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image = Image.open(image_path).convert("RGB")

    _, eval_transform = build_transforms(
        image_size=checkpoint.get("image_size", 224),
        imagenet_normalize=checkpoint.get(
            "imagenet_normalize",
            True
        )
    )

    tensor = eval_transform(image).unsqueeze(0).to(
        device,
        non_blocking=device.type == "cuda"
    )

    if device.type == "cuda" and args.channels_last:

        tensor = tensor.contiguous(
            memory_format=torch.channels_last
        )

    with torch.inference_mode():

        if args.amp and device.type == "cuda":

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):
                logits = model(tensor)

        else:
            logits = model(tensor)

        probabilities = torch.softmax(
            logits.float(),
            dim=1
        )[0]

    top_k = min(
        args.top_k,
        len(checkpoint["class_names"])
    )

    values, indices = torch.topk(
        probabilities,
        k=top_k
    )

    print("\nImage:", image_path)

    print(
        "Predicted expression:",
        checkpoint["class_names"][int(indices[0])].upper()
    )

    print("\nTop predictions:")

    for value, index in zip(
        values.tolist(),
        indices.tolist()
    ):

        print(
            f"{checkpoint['class_names'][index]:<14} "
            f"{value:.2%}"
        )

    print(
        "\nNote: The model estimates visible facial expressions; "
        "it does not measure internal emotional states."
    )