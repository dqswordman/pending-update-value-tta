from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


CELEBA_MEAN = (0.485, 0.456, 0.406)
CELEBA_STD = (0.229, 0.224, 0.225)


def celeba_train_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.15)),
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CELEBA_MEAN, CELEBA_STD),
        ]
    )


def celeba_eval_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.15)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(CELEBA_MEAN, CELEBA_STD),
        ]
    )


class CelebAGroupDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        *,
        split: str,
        image_size: int,
        label_attr: str = "Blond_Hair",
        spurious_attr: str = "Male",
        train: bool,
    ):
        transform = celeba_train_transform(image_size) if train else celeba_eval_transform(image_size)
        self.dataset = datasets.CelebA(
            root=str(Path(data_root) / "celeba"),
            split=split,
            target_type="attr",
            download=False,
            transform=transform,
        )
        attr_names = list(self.dataset.attr_names)
        if label_attr not in attr_names:
            raise KeyError(f"Missing CelebA label attribute '{label_attr}'.")
        if spurious_attr not in attr_names:
            raise KeyError(f"Missing CelebA spurious attribute '{spurious_attr}'.")
        self.label_index = attr_names.index(label_attr)
        self.spurious_index = attr_names.index(spurious_attr)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        image, attrs = self.dataset[index]
        label = int(attrs[self.label_index].item())
        spurious = int(attrs[self.spurious_index].item())
        group = label * 2 + spurious
        return image, torch.tensor(label, dtype=torch.long), torch.tensor(group, dtype=torch.long)


def build_celeba_loaders(
    data_root: str | Path,
    image_size: int,
    batch_size: int,
    eval_batch_size: int,
    num_workers: int,
    label_attr: str = "Blond_Hair",
    spurious_attr: str = "Male",
) -> dict:
    train_ds = CelebAGroupDataset(
        data_root,
        split="train",
        image_size=image_size,
        label_attr=label_attr,
        spurious_attr=spurious_attr,
        train=True,
    )
    val_ds = CelebAGroupDataset(
        data_root,
        split="valid",
        image_size=image_size,
        label_attr=label_attr,
        spurious_attr=spurious_attr,
        train=False,
    )
    test_ds = CelebAGroupDataset(
        data_root,
        split="test",
        image_size=image_size,
        label_attr=label_attr,
        spurious_attr=spurious_attr,
        train=False,
    )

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
