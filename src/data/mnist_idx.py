from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def _resolve_idx_file(root: Path, candidates: list[str]) -> Path:
    for name in candidates:
        path = root / name
        if path.is_file():
            return path
        if path.is_dir():
            nested = path / name
            if nested.is_file():
                return nested
    joined = ", ".join(candidates)
    raise FileNotFoundError(f"Could not find any of {joined} in {root}")


def _read_idx(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        magic = struct.unpack(">I", handle.read(4))[0]
        dims = magic & 0xFF
        shape = tuple(struct.unpack(">I", handle.read(4))[0] for _ in range(dims))
        data = np.frombuffer(handle.read(), dtype=np.uint8)
    return data.reshape(shape)


def load_mnist_raw(data_root: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    root = Path(data_root)
    raw_root = root / "mnist" / "raw"
    if not raw_root.exists():
        raise FileNotFoundError(f"Expected MNIST raw directory at {raw_root}")

    train_images = _read_idx(
        _resolve_idx_file(raw_root, ["train-images-idx3-ubyte", "train-images.idx3-ubyte"])
    )
    train_labels = _read_idx(
        _resolve_idx_file(raw_root, ["train-labels-idx1-ubyte", "train-labels.idx1-ubyte"])
    )
    test_images = _read_idx(
        _resolve_idx_file(raw_root, ["t10k-images-idx3-ubyte", "t10k-images.idx3-ubyte"])
    )
    test_labels = _read_idx(
        _resolve_idx_file(raw_root, ["t10k-labels-idx1-ubyte", "t10k-labels.idx1-ubyte"])
    )
    return train_images, train_labels, test_images, test_labels
