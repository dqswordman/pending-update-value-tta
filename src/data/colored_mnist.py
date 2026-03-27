from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data.mnist_idx import load_mnist_raw


MNIST_MEAN = (0.1307, 0.1307, 0.1307)
MNIST_STD = (0.3081, 0.3081, 0.3081)


@dataclass
class ColoredMNISTConfig:
    train_correlation: float = 0.9
    val_correlation: float = 0.8
    test_correlation_a: float = 0.9
    test_correlation_b: float = 0.1
    label_noise: float = 0.25
    color_noise: float = 0.02
    test_color_noise_a: float | None = None
    test_color_noise_b: float | None = None
    seed: int = 0


def _normalize(images: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(images).float()
    mean = torch.tensor(MNIST_MEAN, dtype=tensor.dtype).view(1, 3, 1, 1)
    std = torch.tensor(MNIST_STD, dtype=tensor.dtype).view(1, 3, 1, 1)
    return (tensor - mean) / std


def _binary_labels(labels: np.ndarray) -> np.ndarray:
    return (labels >= 5).astype(np.int64)


def _flip_with_probability(values: np.ndarray, probability: float, rng: np.random.RandomState) -> np.ndarray:
    flips = rng.rand(len(values)) < probability
    return np.where(flips, 1 - values, values)


def _colorize(images: np.ndarray, color_bits: np.ndarray, color_noise: float, rng: np.random.RandomState) -> np.ndarray:
    images = images.astype(np.float32) / 255.0
    rgb = np.zeros((len(images), 3, 28, 28), dtype=np.float32)
    jitter = rng.normal(scale=color_noise, size=(len(images), 3, 1, 1)).astype(np.float32)

    red_mask = color_bits == 0
    green_mask = ~red_mask
    rgb[red_mask, 0] = images[red_mask]
    rgb[green_mask, 1] = images[green_mask]
    rgb += jitter
    return np.clip(rgb, 0.0, 1.0)


def build_colored_split(
    images: np.ndarray,
    labels: np.ndarray,
    correlation: float,
    label_noise: float,
    color_noise: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    rng = np.random.RandomState(seed)
    binary_labels = _binary_labels(labels)
    noisy_labels = _flip_with_probability(binary_labels, label_noise, rng)
    color_bits = _flip_with_probability(noisy_labels.copy(), 1.0 - correlation, rng)
    colored_images = _colorize(images, color_bits, color_noise=color_noise, rng=rng)
    metadata = {
        "binary_labels": binary_labels,
        "noisy_labels": noisy_labels,
        "color_bits": color_bits.astype(np.int64),
        "regime_name": f"corr_{correlation:.2f}",
    }
    return _normalize(colored_images), torch.from_numpy(noisy_labels).long(), metadata


def build_colored_mnist_data(
    data_root: str,
    config: ColoredMNISTConfig,
) -> dict:
    train_images, train_labels, test_images, test_labels = load_mnist_raw(data_root)
    rng = np.random.RandomState(config.seed)
    indices = rng.permutation(len(train_labels))
    val_size = 10_000
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    train_x, train_y, train_meta = build_colored_split(
        train_images[train_indices],
        train_labels[train_indices],
        correlation=config.train_correlation,
        label_noise=config.label_noise,
        color_noise=config.color_noise,
        seed=config.seed + 11,
    )
    val_x, val_y, val_meta = build_colored_split(
        train_images[val_indices],
        train_labels[val_indices],
        correlation=config.val_correlation,
        label_noise=config.label_noise,
        color_noise=config.color_noise,
        seed=config.seed + 23,
    )
    test_a_x, test_a_y, test_a_meta = build_colored_split(
        test_images,
        test_labels,
        correlation=config.test_correlation_a,
        label_noise=config.label_noise,
        color_noise=float(config.test_color_noise_a if config.test_color_noise_a is not None else config.color_noise),
        seed=config.seed + 37,
    )
    test_b_x, test_b_y, test_b_meta = build_colored_split(
        test_images,
        test_labels,
        correlation=config.test_correlation_b,
        label_noise=config.label_noise,
        color_noise=float(config.test_color_noise_b if config.test_color_noise_b is not None else config.color_noise),
        seed=config.seed + 41,
    )
    return {
        "train": (train_x, train_y, train_meta),
        "val": (val_x, val_y, val_meta),
        "test_a": (test_a_x, test_a_y, test_a_meta),
        "test_b": (test_b_x, test_b_y, test_b_meta),
    }


def make_loader(images: torch.Tensor, labels: torch.Tensor, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    dataset = TensorDataset(images, labels)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def build_stream_dataset(
    splits: Sequence[tuple[torch.Tensor, torch.Tensor, dict]],
    order: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    images = torch.cat([splits[index][0] for index in order], dim=0)
    labels = torch.cat([splits[index][1] for index in order], dim=0)
    regime_ids = np.concatenate(
        [np.full(len(splits[index][1]), fill_value=index, dtype=np.int64) for index in order],
        axis=0,
    )
    return images, labels, {"regime_ids": regime_ids}
