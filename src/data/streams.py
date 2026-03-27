from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class WindowBatch:
    index: int
    images: np.ndarray
    labels: np.ndarray
    is_id: np.ndarray


def build_stationary_stream(images: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    is_id = np.ones(len(labels), dtype=bool)
    return images, labels, is_id


def build_contamination_stream(
    id_images: np.ndarray,
    id_labels: np.ndarray,
    ood_images: np.ndarray,
    ratio: float,
    seed: int,
    total_length: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not 0.0 <= ratio <= 0.5:
        raise ValueError(f"Contamination ratio must be in [0, 0.5], got {ratio}.")

    total_length = int(total_length or len(id_labels))
    n_ood = int(round(total_length * ratio))
    n_id = total_length - n_ood

    rng = np.random.RandomState(seed)
    if n_id > len(id_labels):
        raise ValueError("Not enough ID samples to construct the requested stream.")

    id_block = np.asarray(id_images[:n_id]).copy()
    label_block = np.asarray(id_labels[:n_id]).copy()
    if n_ood:
        replace = n_ood > len(ood_images)
        ood_indices = rng.choice(len(ood_images), size=n_ood, replace=replace)
        ood_block = np.asarray(ood_images[ood_indices]).copy()
        images = np.concatenate([id_block, ood_block], axis=0)
        labels = np.concatenate([label_block, -np.ones(n_ood, dtype=np.int64)], axis=0)
        is_id = np.concatenate([np.ones(n_id, dtype=bool), np.zeros(n_ood, dtype=bool)], axis=0)
    else:
        images = id_block
        labels = label_block
        is_id = np.ones(n_id, dtype=bool)

    permutation = rng.permutation(total_length)
    return images[permutation], labels[permutation], is_id[permutation]


def iter_windows(
    images: np.ndarray,
    labels: np.ndarray,
    is_id: np.ndarray,
    window_size: int,
):
    for index, start in enumerate(range(0, len(labels), window_size)):
        end = min(start + window_size, len(labels))
        yield WindowBatch(
            index=index,
            images=images[start:end],
            labels=labels[start:end],
            is_id=is_id[start:end],
        )

