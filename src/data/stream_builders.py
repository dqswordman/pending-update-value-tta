from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

from src.data.cifar import ALL_CIFAR10C_CORRUPTIONS, FINAL_CORRUPTIONS, load_cifar10c_corruption, numpy_images_to_tensor


@dataclass
class StreamBatch:
    images: torch.Tensor
    labels: torch.Tensor
    group_ids: torch.Tensor | None
    metadata: dict


def iter_tensor_batches(
    images: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    metadata: dict | None = None,
    group_ids: torch.Tensor | None = None,
):
    total = len(labels)
    for batch_index, start in enumerate(range(0, total, batch_size)):
        end = min(total, start + batch_size)
        batch_meta = dict(metadata or {})
        batch_meta.update({"batch_index": batch_index, "start": start, "end": end})
        yield StreamBatch(
            images=images[start:end],
            labels=labels[start:end],
            group_ids=group_ids[start:end] if group_ids is not None else None,
            metadata=batch_meta,
        )


def _sample_window(
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    start_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    end_index = start_index + batch_size
    return images[start_index:end_index], labels[start_index:end_index]


def build_cifar10c_mixed_stream(
    data_root: str | Path,
    batch_size: int,
    num_batches: int,
    seed: int,
    corruption_pool: list[str] | None = None,
    severity_pool: list[int] | None = None,
) -> list[StreamBatch]:
    rng = np.random.RandomState(seed)
    corruption_pool = corruption_pool or FINAL_CORRUPTIONS
    severity_pool = severity_pool or [1, 2, 3, 4, 5]

    batches: list[StreamBatch] = []
    for batch_index in range(num_batches):
        corruption = str(rng.choice(corruption_pool))
        severity = int(rng.choice(severity_pool))
        images_np, labels_np = load_cifar10c_corruption(data_root, corruption=corruption, severity=severity)
        start = int(rng.randint(0, len(labels_np) - batch_size))
        images_slice, labels_slice = _sample_window(images_np, labels_np, batch_size=batch_size, start_index=start)
        batches.append(
            StreamBatch(
                images=numpy_images_to_tensor(images_slice).contiguous(),
                labels=torch.from_numpy(labels_slice).long(),
                group_ids=None,
                metadata={
                    "batch_index": batch_index,
                    "stream_type": "mixed",
                    "corruption": corruption,
                    "severity": severity,
                    "start": start,
                    "end": start + batch_size,
                },
            )
        )
    return batches


def build_cifar10c_drifting_stream(
    data_root: str | Path,
    batch_size: int,
    corruption_order: list[str] | None,
    severity_schedule: list[int],
    windows_per_state: int,
) -> list[StreamBatch]:
    corruption_order = corruption_order or FINAL_CORRUPTIONS[:4]
    schedule: list[tuple[str, int]] = []
    for severity in severity_schedule:
        for corruption in corruption_order:
            schedule.extend([(corruption, int(severity))] * windows_per_state)

    state_rng = np.random.RandomState(0)
    states = {}
    for corruption, severity in {(c, s) for c, s in schedule}:
        states[(corruption, severity)] = load_cifar10c_corruption(data_root, corruption=corruption, severity=severity)

    batches: list[StreamBatch] = []
    offsets = {(corruption, severity): 0 for corruption, severity in states}
    for batch_index, (corruption, severity) in enumerate(schedule):
        images_np, labels_np = states[(corruption, severity)]
        start = offsets[(corruption, severity)]
        if start + batch_size >= len(labels_np):
            start = int(state_rng.randint(0, len(labels_np) - batch_size))
        offsets[(corruption, severity)] = start + batch_size
        images_slice, labels_slice = _sample_window(images_np, labels_np, batch_size=batch_size, start_index=start)
        batches.append(
            StreamBatch(
                images=numpy_images_to_tensor(images_slice).contiguous(),
                labels=torch.from_numpy(labels_slice).long(),
                group_ids=None,
                metadata={
                    "batch_index": batch_index,
                    "stream_type": "drifting",
                    "corruption": corruption,
                    "severity": int(severity),
                    "start": start,
                    "end": start + batch_size,
                },
            )
        )
    return batches


def build_cifar10c_regime_switch_stream(
    data_root: str | Path,
    batch_size: int,
    schedule: list[dict],
) -> list[StreamBatch]:
    batches: list[StreamBatch] = []
    state_rng = np.random.RandomState(0)
    states = {}
    for item in schedule:
        corruption = str(item["corruption"])
        severity = int(item["severity"])
        states[(corruption, severity)] = load_cifar10c_corruption(data_root, corruption=corruption, severity=severity)

    offsets = {(corruption, severity): 0 for corruption, severity in states}
    batch_index = 0
    for regime_index, item in enumerate(schedule):
        corruption = str(item["corruption"])
        severity = int(item["severity"])
        windows = int(item["windows"])
        images_np, labels_np = states[(corruption, severity)]
        for _ in range(windows):
            start = offsets[(corruption, severity)]
            if start + batch_size >= len(labels_np):
                start = int(state_rng.randint(0, len(labels_np) - batch_size))
            offsets[(corruption, severity)] = start + batch_size
            images_slice, labels_slice = _sample_window(images_np, labels_np, batch_size=batch_size, start_index=start)
            batches.append(
                StreamBatch(
                    images=numpy_images_to_tensor(images_slice).contiguous(),
                    labels=torch.from_numpy(labels_slice).long(),
                    group_ids=None,
                    metadata={
                        "batch_index": batch_index,
                        "stream_type": "regime_switch",
                        "regime_index": regime_index,
                        "corruption": corruption,
                        "severity": severity,
                        "start": start,
                        "end": start + batch_size,
                    },
                )
            )
            batch_index += 1
    return batches


def build_classic_cifar10c_subset() -> list[str]:
    return [name for name in ALL_CIFAR10C_CORRUPTIONS if name in FINAL_CORRUPTIONS or name in ["gaussian_noise", "motion_blur", "brightness", "frost", "jpeg_compression"]]


def tensor_dataset_from_arrays(images: torch.Tensor, labels: torch.Tensor) -> TensorDataset:
    return TensorDataset(images, labels)
