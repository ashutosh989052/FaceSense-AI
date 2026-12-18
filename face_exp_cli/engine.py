from __future__ import annotations

import csv
import time
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from .model import save_checkpoint


def resolve_device(requested):

    if requested == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")

        return torch.device("cuda")

    return torch.device("cpu")


def configure_gpu_performance(
    device,
    cudnn_benchmark=True
):

    if device.type != "cuda":
        return

    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)

    torch.backends.cuda.matmul.allow_tf32 = True

    torch.backends.cudnn.allow_tf32 = True


def compute_class_weights(
    class_counts,
    device,
    mode="sqrt-inverse"
):

    if mode == "none":
        return None

    counts = torch.tensor(
        class_counts,
        dtype=torch.float32,
        device=device
    )

    if counts.numel() < 2 or torch.any(counts <= 0):
        raise ValueError("Every class needs training examples.")

    weights = counts.sum() / (
        counts.numel() * counts
    )

    if mode == "sqrt-inverse":
        weights = torch.sqrt(weights)

    elif mode != "inverse":
        raise ValueError("Unknown class-weighting method.")

    weights = weights / weights.mean()

    return weights


def _autocast(device, enabled):

    from contextlib import nullcontext

    if enabled and device.type == "cuda":
        return torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        )

    return nullcontext()


def _prepare_batch(
    images,
    labels,
    device,
    channels_last
):

    images = images.to(
        device,
        non_blocking=device.type == "cuda"
    )

    labels = labels.to(
        device,
        non_blocking=device.type == "cuda"
    )

    if channels_last and device.type == "cuda":
        images = images.contiguous(
            memory_format=torch.channels_last
        )

    return images, labels


def _metrics_from_confusion(
    confusion,
    total_loss,
    total_samples
):

    confusion = confusion.to(torch.float64)

    true_positive = confusion.diag()

    support = confusion.sum(dim=1)

    predicted = confusion.sum(dim=0)

    precision = true_positive / predicted.clamp_min(1.0)

    recall = true_positive / support.clamp_min(1.0)

    f1 = (
        2 * precision * recall
        / (precision + recall).clamp_min(1e-12)
    )

    present = support > 0

    return {
        "loss": float(
            (total_loss / max(total_samples, 1)).item()
        ),
        "accuracy": float(
            (true_positive.sum() / max(total_samples, 1)).item()
        ),
        "macro_precision": float(
            precision[present].mean().item()
        ),
        "macro_recall": float(
            recall[present].mean().item()
        ),
        "macro_f1": float(
            f1[present].mean().item()
        ),
        "samples": int(total_samples)
    }

class CUDAPrefetcher:

    def __init__(
        self,
        loader,
        device,
        channels_last=True
    ):
        self.loader = iter(loader)
        self.device = device
        self.channels_last = channels_last

        self.stream = torch.cuda.Stream(device=device)

        self.next_images = None
        self.next_labels = None

        self.data_wait_seconds = 0.0

        self.preload()

    def preload(self):

        start = time.perf_counter()

        try:
            images, labels = next(self.loader)

        except StopIteration:
            self.next_images = None
            self.next_labels = None
            return

        self.data_wait_seconds += (
            time.perf_counter() - start
        )

        with torch.cuda.stream(self.stream):

            self.next_images = images.to(
                self.device,
                non_blocking=True
            )

            self.next_labels = labels.to(
                self.device,
                non_blocking=True
            )

            if self.channels_last:

                self.next_images = self.next_images.contiguous(
                    memory_format=torch.channels_last
                )

    def __iter__(self):
        return self

    def __next__(self):

        if self.next_images is None:
            raise StopIteration

        current_stream = torch.cuda.current_stream(
            self.device
        )

        current_stream.wait_stream(self.stream)

        images = self.next_images
        labels = self.next_labels

        images.record_stream(current_stream)
        labels.record_stream(current_stream)

        self.preload()

        return images, labels
    
def run_epoch(
    model,
    loader,
    device,
    criterion,
    *,
    optimizer=None,
    grad_clip=1.0,
    label="Train",
    scaler=None,
    amp=False,
    channels_last=False
):

    training = optimizer is not None

    use_amp = amp and device.type == "cuda"

    model.train(training)

    dataset = loader.dataset

    while hasattr(dataset, "dataset"):
        dataset = dataset.dataset

    num_classes = len(dataset.classes)

    total_loss = torch.zeros(
        (),
        device=device,
        dtype=torch.float32
    )

    confusion = torch.zeros(
        (num_classes, num_classes),
        device=device,
        dtype=torch.int64
    )

    total_samples = 0

    if device.type == "cuda":

        iterator = CUDAPrefetcher(
            loader,
            device,
            channels_last
        )

    else:
        iterator = iter(loader)

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    start_time = time.perf_counter()

    for images, labels in tqdm(
        iterator,
        total=len(loader),
        desc=label,
        leave=False
    ):

        if device.type != "cuda":

            images = images.to(device)
            labels = labels.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            with _autocast(device, use_amp):

                logits = model(images)

                loss = criterion(logits, labels)

            if training:

                if use_amp and scaler is not None:

                    scaler.scale(loss).backward()

                    if grad_clip and grad_clip > 0:

                        scaler.unscale_(optimizer)

                        nn.utils.clip_grad_norm_(
                            model.parameters(),
                            grad_clip
                        )

                    scaler.step(optimizer)
                    scaler.update()

                else:

                    loss.backward()

                    if grad_clip and grad_clip > 0:

                        nn.utils.clip_grad_norm_(
                            model.parameters(),
                            grad_clip
                        )

                    optimizer.step()

        batch_size = labels.size(0)

        predictions = logits.detach().argmax(dim=1)

        total_loss += (
            loss.detach().float() * batch_size
        )

        flat = labels * num_classes + predictions

        confusion += torch.bincount(
            flat,
            minlength=num_classes * num_classes
        ).reshape(num_classes, num_classes)

        total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError("DataLoader returned no samples.")

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    elapsed = max(
        time.perf_counter() - start_time,
        1e-9
    )

    metrics = _metrics_from_confusion(
        confusion,
        total_loss,
        total_samples
    )

    metrics["seconds"] = elapsed

    metrics["images_per_second"] = (
        total_samples / elapsed
    )

    metrics["loader_wait_seconds"] = (
        iterator.data_wait_seconds
        if device.type == "cuda"
        else 0.0
    )

    return metrics, confusion.detach().cpu()


def _write_history(path, history):

    if not history:
        return

    with Path(path).open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0].keys())
        )

        writer.writeheader()
        writer.writerows(history)


def write_confusion_csv(
    path,
    class_names,
    confusion
):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "actual/predicted",
            *class_names
        ])

        for name, row in zip(
            class_names,
            confusion.tolist()
        ):
            writer.writerow([name, *row])


def _make_optimizer(
    model,
    backbone_lr,
    head_lr,
    weight_decay
):

    backbone_parameters = []
    head_parameters = []

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:
            continue

        if name.startswith("fc."):
            head_parameters.append(parameter)
        else:
            backbone_parameters.append(parameter)

    if not backbone_parameters or not head_parameters:
        raise RuntimeError("ResNet18 parameter groups are missing.")

    return torch.optim.AdamW(
        [
            {
                "params": backbone_parameters,
                "lr": backbone_lr
            },
            {
                "params": head_parameters,
                "lr": head_lr
            }
        ],
        weight_decay=weight_decay
    )


def train_model(
    model,
    train_loader,
    val_loader,
    device,
    class_names,
    *,
    train_class_counts,
    epochs,
    backbone_lr,
    head_lr,
    weight_decay,
    grad_clip,
    label_smoothing,
    class_weighting,
    patience,
    min_delta,
    output_dir,
    image_size,
    imagenet_normalize,
    seed,
    amp=True,
    channels_last=True,
    cudnn_benchmark=True
):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    configure_gpu_performance(
        device,
        cudnn_benchmark
    )

    use_amp = bool(amp and device.type == "cuda")

    if device.type == "cuda" and channels_last:
        model = model.to(
            device=device,
            memory_format=torch.channels_last
        )
    else:
        model = model.to(device)

    class_weights = compute_class_weights(
        train_class_counts,
        device,
        mode=class_weighting
    )

    train_criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=label_smoothing
    )

    val_criterion = nn.CrossEntropyLoss()

    optimizer = _make_optimizer(
        model,
        backbone_lr,
        head_lr,
        weight_decay
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(epochs, 1)
    )

    scaler = (
        torch.amp.GradScaler("cuda")
        if use_amp else None
    )

    best_macro_f1 = -1.0
    best_accuracy = -1.0
    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    training_config = {
        "epochs_requested": epochs,
        "backbone_lr": backbone_lr,
        "head_lr": head_lr,
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "class_weighting": class_weighting,
        "train_class_counts": train_class_counts,
        "val_fraction": (
            len(val_loader.dataset)
            / (
                len(train_loader.dataset)
                + len(val_loader.dataset)
            )
        ),
        "seed": seed,
        "amp": use_amp,
        "channels_last": channels_last
    }

    print("\n========== RESNET18 V2 ==========")

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device))

        print(
            "VRAM:",
            round(
                torch.cuda.get_device_properties(
                    device
                ).total_memory / (1024 ** 3),
                2
            ),
            "GB"
        )

    print("Training images:", len(train_loader.dataset))

    print("Validation images:", len(val_loader.dataset))

    print("Batch size:", train_loader.batch_size)

    print("Workers:", train_loader.num_workers)

    print("Backbone LR:", backbone_lr)

    print("Classifier LR:", head_lr)

    print("Class weighting:", class_weighting)

    print("AMP:", use_amp)

    print("Checkpoint selection: Validation Macro F1")

    print("Test dataset: NOT USED during training")

    print("==================================\n")

    for epoch in range(1, epochs + 1):

        train_metrics, _ = run_epoch(
            model,
            train_loader,
            device,
            train_criterion,
            optimizer=optimizer,
            grad_clip=grad_clip,
            label=f"Epoch {epoch}/{epochs} train",
            scaler=scaler,
            amp=use_amp,
            channels_last=channels_last
        )

        val_metrics, val_confusion = run_epoch(
            model,
            val_loader,
            device,
            val_criterion,
            label=f"Epoch {epoch}/{epochs} validation",
            amp=use_amp,
            channels_last=channels_last
        )

        backbone_lr_now = optimizer.param_groups[0]["lr"]

        head_lr_now = optimizer.param_groups[1]["lr"]

        scheduler.step()

        record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_precision": val_metrics["macro_precision"],
            "val_macro_recall": val_metrics["macro_recall"],
            "val_macro_f1": val_metrics["macro_f1"],
            "backbone_lr": backbone_lr_now,
            "head_lr": head_lr_now,
            "train_images_per_second": train_metrics["images_per_second"],
            "train_seconds": train_metrics["seconds"]
        }

        history.append(record)

        print(
            f"\nEpoch {epoch}/{epochs} | "
            f"Train accuracy: {record['train_accuracy']:.2%} | "
            f"Validation accuracy: {record['val_accuracy']:.2%} | "
            f"Validation macro-F1: {record['val_macro_f1']:.2%} | "
            f"Speed: {record['train_images_per_second']:.1f} images/sec"
        )

        improved = (
            val_metrics["macro_f1"]
            > best_macro_f1 + min_delta
        )

        if improved:

            best_macro_f1 = val_metrics["macro_f1"]

            best_accuracy = val_metrics["accuracy"]

            best_epoch = epoch

            epochs_without_improvement = 0

            save_checkpoint(
                output_dir / "best_model.pth",
                model,
                class_names,
                epoch=epoch,
                best_val_accuracy=best_accuracy,
                best_val_macro_f1=best_macro_f1,
                image_size=image_size,
                imagenet_normalize=imagenet_normalize,
                optimizer=optimizer,
                metrics=record,
                training_config=training_config
            )

            write_confusion_csv(
                output_dir / "best_validation_confusion_matrix.csv",
                class_names,
                val_confusion
            )

            print("New best validation macro-F1. Checkpoint saved.")

        else:
            epochs_without_improvement += 1

        save_checkpoint(
            output_dir / "last_checkpoint.pth",
            model,
            class_names,
            epoch=epoch,
            best_val_accuracy=best_accuracy,
            best_val_macro_f1=max(best_macro_f1, 0.0),
            image_size=image_size,
            imagenet_normalize=imagenet_normalize,
            optimizer=optimizer,
            metrics=record,
            training_config=training_config
        )

        _write_history(
            output_dir / "history.csv",
            history
        )

        if device.type == "cuda":

            allocated = (
                torch.cuda.memory_allocated(device)
                / (1024 ** 3)
            )

            reserved = (
                torch.cuda.memory_reserved(device)
                / (1024 ** 3)
            )

            print(
                f"GPU memory: {allocated:.2f} GB allocated / "
                f"{reserved:.2f} GB reserved"
            )

        if (
            patience > 0
            and epochs_without_improvement >= patience
        ):

            print(
                f"\nEarly stopping after {patience} "
                "epochs without macro-F1 improvement."
            )

            break

    print("\n========== TRAINING COMPLETE ==========")

    print("Best epoch:", best_epoch)

    print(f"Best validation accuracy: {best_accuracy:.2%}")

    print(f"Best validation macro-F1: {best_macro_f1:.2%}")

    print("Best checkpoint:", output_dir / "best_model.pth")

    return history


def evaluate_model(
    model,
    loader,
    device,
    class_names,
    amp=True,
    channels_last=True
):

    criterion = nn.CrossEntropyLoss()

    metrics, confusion = run_epoch(
        model,
        loader,
        device,
        criterion,
        optimizer=None,
        label="Final test evaluation",
        amp=amp,
        channels_last=channels_last
    )

    print("\n========== FINAL TEST RESULTS ==========")

    print(f"Test images: {metrics['samples']:,}")

    print(f"Loss: {metrics['loss']:.4f}")

    print(f"Accuracy: {metrics['accuracy']:.2%}")

    print(f"Macro precision: {metrics['macro_precision']:.2%}")

    print(f"Macro recall: {metrics['macro_recall']:.2%}")

    print(f"Macro F1: {metrics['macro_f1']:.2%}")

    print(
        f"Throughput: {metrics['images_per_second']:.1f} images/sec"
    )

    confusion_f = confusion.to(torch.float64)

    tp = confusion_f.diag()
    support = confusion_f.sum(dim=1)
    predicted = confusion_f.sum(dim=0)

    precision = tp / predicted.clamp_min(1.0)
    recall = tp / support.clamp_min(1.0)

    f1 = (
        2 * precision * recall
        / (precision + recall).clamp_min(1e-12)
    )

    print("\nPer-class metrics:")

    for i, name in enumerate(class_names):

        print(
            f"{name:<14} "
            f"Precision: {precision[i].item():6.2%} | "
            f"Recall: {recall[i].item():6.2%} | "
            f"F1: {f1[i].item():6.2%} | "
            f"Support: {int(support[i].item())}"
        )

    print("========================================")

    return metrics, confusion