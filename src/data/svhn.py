from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from src.utils.io import ensure_dir
from src.utils.repro import resolve_existing_path


def resolve_svhn_root(data_root: str | Path) -> Path:
    root = Path(data_root)
    return resolve_existing_path(
        [
            root / "svhn",
            root / "SVHN",
        ]
    )


@lru_cache(maxsize=None)
def _list_pngs(root_str: str, split: str) -> tuple[str, ...]:
    root = Path(root_str)
    candidates = [
        root / split / split,
        root / split,
    ]
    split_root = resolve_existing_path(candidates)
    files = sorted(str(path) for path in split_root.rglob("*.png"))
    if not files:
        raise FileNotFoundError(f"No PNG files found under {split_root}.")
    return tuple(files)


def _read_png(path: str) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize((32, 32))
    return np.asarray(image, dtype=np.uint8)


def build_svhn_cache(
    data_root: str | Path,
    split: str = "test",
    cache_root: str | Path = "artifacts/cache",
) -> np.ndarray:
    svhn_root = resolve_svhn_root(data_root)
    cache_dir = ensure_dir(cache_root)
    cache_path = cache_dir / f"svhn_{split}_uint8.npy"
    if cache_path.exists():
        return np.load(cache_path, mmap_mode="r")

    file_list = _list_pngs(str(svhn_root), split)
    images = np.stack([_read_png(path) for path in file_list], axis=0)
    np.save(cache_path, images)
    return np.load(cache_path, mmap_mode="r")


def sample_svhn_images(
    data_root: str | Path,
    count: int,
    seed: int,
    split: str = "test",
    cache_root: str | Path = "artifacts/cache",
) -> np.ndarray:
    cached = build_svhn_cache(data_root, split=split, cache_root=cache_root)
    rng = np.random.RandomState(seed)
    replace = count > len(cached)
    indices = rng.choice(len(cached), size=count, replace=replace)
    return np.asarray(cached[indices]).copy()

