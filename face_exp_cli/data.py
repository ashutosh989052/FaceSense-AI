from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(
    image_size: Optional[int] = 224,
    imagenet_normalize: bool = True,
):
    """Create separate training and evaluation transforms."""

    if image_size is not None and image_size < 1:
        raise ValueError("image_size must be positive or None")

    resize = []
    if image_size is not None:
        resize.append(transforms.Resize((image_size, image_size)))

    normalize = []
    if imagenet_normalize:
        normalize.append(
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD
            )
        )

    train_transform = transforms.Compose([
        *resize,

        transforms.RandomHorizontalFlip(p=0.5),

        transforms.RandomRotation(
            degrees=12,
            interpolation=transforms.InterpolationMode.BILINEAR,
            fill=(0, 0, 0)
        ),

        transforms.ColorJitter(
            brightness=0.12,
            contrast=0.12,
            saturation=0.08,
            hue=0.02
        ),

        transforms.ToTensor(),
        *normalize
    ])

    eval_transform = transforms.Compose([
        *resize,
        transforms.ToTensor(),
        *normalize
    ])

    return train_transform, eval_transform


def get_dataset_dirs(data_root):

    root = Path(data_root).expanduser().resolve()

    train_dir = root / "train"
    test_dir = root / "test"

    missing = [
        str(path)
        for path in (train_dir, test_dir)
        if not path.is_dir()
    ]

    if missing:
        raise FileNotFoundError(
            "Dataset must contain train/ and test/ folders. "
            + ", ".join(missing)
        )

    return root, train_dir, test_dir


def stratified_split_indices(
    targets,
    val_fraction=0.15,
    seed=42
):
    """Create deterministic stratified train/validation indices."""

    if not 0.05 <= val_fraction <= 0.40:
        raise ValueError(
            "Validation fraction must be between 0.05 and 0.40"
        )

    by_class = {}

    for index, target in enumerate(targets):
        by_class.setdefault(int(target), []).append(index)

    rng = random.Random(seed)

    train_indices = []
    val_indices = []

    for class_id, indices in sorted(by_class.items()):

        if len(indices) < 2:
            raise ValueError(
                f"Class {class_id} has fewer than two training images."
            )

        shuffled = indices.copy()
        rng.shuffle(shuffled)

        val_count = max(
            1,
            int(round(len(shuffled) * val_fraction))
        )

        val_count = min(val_count, len(shuffled) - 1)

        val_indices.extend(shuffled[:val_count])
        train_indices.extend(shuffled[val_count:])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    return train_indices, val_indices


def _count_targets(targets, num_classes):

    counts = Counter(int(x) for x in targets)

    return [
        counts.get(i, 0)
        for i in range(num_classes)
    ]


def load_training_datasets(
    data_root,
    image_size=224,
    imagenet_normalize=True,
    val_fraction=0.15,
    seed=42
):
    """
    Load Dataset/train and create a stratified validation split.

    Dataset/test is deliberately not loaded during training.
    """

    _, train_dir, _ = get_dataset_dirs(data_root)

    train_transform, eval_transform = build_transforms(
        image_size,
        imagenet_normalize
    )

    augmented_train = datasets.ImageFolder(
        str(train_dir),
        transform=train_transform
    )

    clean_train = datasets.ImageFolder(
        str(train_dir),
        transform=eval_transform
    )

    if augmented_train.classes != clean_train.classes:
        raise RuntimeError("Training class order mismatch.")

    if len(augmented_train) == 0:
        raise ValueError("Training dataset is empty.")

    train_indices, val_indices = stratified_split_indices(
        augmented_train.targets,
        val_fraction,
        seed
    )

    train_subset = Subset(
        augmented_train,
        train_indices
    )

    val_subset = Subset(
        clean_train,
        val_indices
    )

    num_classes = len(augmented_train.classes)

    train_counts = _count_targets(
        [augmented_train.targets[i] for i in train_indices],
        num_classes
    )

    val_counts = _count_targets(
        [augmented_train.targets[i] for i in val_indices],
        num_classes
    )

    return (
        train_subset,
        val_subset,
        list(augmented_train.classes),
        train_counts,
        val_counts
    )


def load_test_dataset(
    data_root,
    image_size=224,
    imagenet_normalize=True
):
    """Load the independent test dataset."""

    _, _, test_dir = get_dataset_dirs(data_root)

    _, eval_transform = build_transforms(
        image_size,
        imagenet_normalize
    )

    test_dataset = datasets.ImageFolder(
        str(test_dir),
        transform=eval_transform
    )

    if len(test_dataset) == 0:
        raise ValueError("Test dataset is empty.")

    return test_dataset


def load_datasets_for_inspection(data_root):

    _, train_dir, test_dir = get_dataset_dirs(data_root)

    train_dataset = datasets.ImageFolder(str(train_dir))
    test_dataset = datasets.ImageFolder(str(test_dir))

    if train_dataset.classes != test_dataset.classes:
        raise ValueError("Train/test class folders do not match.")

    return train_dataset, test_dataset

def seed_worker(worker_id):
    import random
    import numpy as np
    import torch

    worker_seed = torch.initial_seed() % (2**32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.set_num_threads(1)
    
def make_loaders(
    train_dataset,
    val_dataset,
    batch_size=64,
    workers=6,
    device_type="cpu",
    seed=42
):
    import torch
    from torch.utils.data import DataLoader

    if batch_size < 1:
        raise ValueError("Batch size must be positive.")

    if workers < 0:
        raise ValueError("Workers cannot be negative.")

    generator = torch.Generator()
    generator.manual_seed(seed)

    common = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": device_type == "cuda",
        "persistent_workers": workers > 0,
        "worker_init_fn": seed_worker
    }

    if workers > 0:
        common["prefetch_factor"] = 3

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        drop_last=True,
        **common
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        drop_last=False,
        **common
    )

    return train_loader, val_loader


def make_eval_loader(
    dataset,
    batch_size=64,
    workers=4,
    device_type="cpu"
):

    if batch_size < 1:
        raise ValueError("Batch size must be positive.")

    if workers < 0:
        raise ValueError("Workers cannot be negative.")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device_type == "cuda",
        persistent_workers=workers > 0,
        prefetch_factor=2 if workers > 0 else None
    )