from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms

from src.utils.repro import resolve_existing_path

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

ALL_CIFAR10C_CORRUPTIONS = [
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
]

DEV_CORRUPTIONS = [
    "gaussian_noise",
    "motion_blur",
    "brightness",
    "frost",
    "jpeg_compression",
]

FINAL_CORRUPTIONS = [name for name in ALL_CIFAR10C_CORRUPTIONS if name not in DEV_CORRUPTIONS]


def resolve_cifar10_root(data_root: str | Path) -> Path:
    root = Path(data_root)
    return resolve_existing_path(
        [
            root / "cifar10",
            root / "cifar-10-python",
        ]
    )


def resolve_cifar10c_root(data_root: str | Path) -> Path:
    root = Path(data_root)
    return resolve_existing_path(
        [
            root / "cifar10_c",
            root / "CIFAR-10-C",
        ]
    )


def cifar_eval_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )


def cifar_train_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )


def build_cifar10_train_val(
    data_root: str | Path,
    val_size: int,
    seed: int,
) -> Tuple[Subset, Subset]:
    cifar_root = resolve_cifar10_root(data_root)
    train_dataset = datasets.CIFAR10(root=str(cifar_root), train=True, download=False, transform=cifar_train_transform())
    val_dataset = datasets.CIFAR10(root=str(cifar_root), train=True, download=False, transform=cifar_eval_transform())
    total = len(train_dataset)
    indices = np.arange(total)
    rng = np.random.RandomState(seed)
    rng.shuffle(indices)
    val_indices = indices[:val_size].tolist()
    train_indices = indices[val_size:].tolist()
    return Subset(train_dataset, train_indices), Subset(val_dataset, val_indices)


def build_cifar10_test(data_root: str | Path):
    cifar_root = resolve_cifar10_root(data_root)
    return datasets.CIFAR10(root=str(cifar_root), train=False, download=False, transform=cifar_eval_transform())


def load_cifar10c_corruption(
    data_root: str | Path,
    corruption: str,
    severity: int,
) -> tuple[np.ndarray, np.ndarray]:
    if corruption not in ALL_CIFAR10C_CORRUPTIONS:
        raise ValueError(f"Unknown CIFAR-10-C corruption: {corruption}")
    if severity not in {1, 2, 3, 4, 5}:
        raise ValueError(f"Severity must be 1-5, got {severity}.")

    cifar10c_root = resolve_cifar10c_root(data_root)
    labels = np.load(cifar10c_root / "labels.npy")
    images = np.load(cifar10c_root / f"{corruption}.npy", mmap_mode="r")
    start = (severity - 1) * 10_000
    end = severity * 10_000
    return np.asarray(images[start:end]).copy(), np.asarray(labels[start:end]).copy()


def numpy_images_to_tensor(images: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(CIFAR10_MEAN, dtype=tensor.dtype).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD, dtype=tensor.dtype).view(1, 3, 1, 1)
    return (tensor - mean) / std

