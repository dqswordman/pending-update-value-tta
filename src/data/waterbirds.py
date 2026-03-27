from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


WATERBIRDS_MEAN = (0.485, 0.456, 0.406)
WATERBIRDS_STD = (0.229, 0.224, 0.225)


@dataclass
class WaterbirdsSample:
    image_path: Path
    label: int
    split: int
    place: int
    group: int


def waterbirds_train_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.15)),
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(WATERBIRDS_MEAN, WATERBIRDS_STD),
        ]
    )


def waterbirds_eval_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.15)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(WATERBIRDS_MEAN, WATERBIRDS_STD),
        ]
    )


def read_waterbirds_metadata(data_root: str | Path) -> list[WaterbirdsSample]:
    root = Path(data_root) / "waterbirds"
    metadata_path = root / "metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing Waterbirds metadata at {metadata_path}")

    samples: list[WaterbirdsSample] = []
    with metadata_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            label = int(row["y"])
            place = int(row["place"])
            group = label * 2 + place
            samples.append(
                WaterbirdsSample(
                    image_path=root / row["img_filename"],
                    label=label,
                    split=int(row["split"]),
                    place=place,
                    group=group,
                )
            )
    return samples


class WaterbirdsDataset(Dataset):
    def __init__(self, samples: list[WaterbirdsSample], transform: transforms.Compose):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = Image.open(sample.image_path).convert("RGB")
        return self.transform(image), sample.label, sample.group


def build_waterbirds_loaders(
    data_root: str | Path,
    image_size: int,
    batch_size: int,
    eval_batch_size: int,
    num_workers: int,
) -> dict:
    samples = read_waterbirds_metadata(data_root)
    train = [sample for sample in samples if sample.split == 0]
    val = [sample for sample in samples if sample.split == 1]
    test = [sample for sample in samples if sample.split == 2]

    train_ds = WaterbirdsDataset(train, waterbirds_train_transform(image_size))
    val_ds = WaterbirdsDataset(val, waterbirds_eval_transform(image_size))
    test_ds = WaterbirdsDataset(test, waterbirds_eval_transform(image_size))

    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
    }
    return {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, **loader_kwargs),
        "val": DataLoader(val_ds, batch_size=eval_batch_size, shuffle=False, **loader_kwargs),
        "test": DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False, **loader_kwargs),
    }
