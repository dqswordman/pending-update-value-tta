from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cifar import build_cifar10_test
from src.data.colored_mnist import ColoredMNISTConfig, build_colored_mnist_data, make_loader
from src.data.stream_builders import build_cifar10c_mixed_stream
from src.data.waterbirds import build_waterbirds_loaders
from src.models.feature_models import ModelSpec, build_model
from src.utils.config import load_yaml
from src.utils.repro import default_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run minimum dry-run checks for all datasets and protocols.")
    parser.add_argument("--config", default="configs/dryrun.yaml")
    return parser.parse_args()


def _run_forward(model, batch, device: torch.device) -> tuple[int, int]:
    images = batch[0].to(device, non_blocking=True)
    labels = batch[1]
    with torch.no_grad():
        logits = model(images)
    return logits.shape[0], logits.shape[1]


def main() -> None:
    config = load_yaml(parse_args().config)
    device = default_device()

    colored_cfg = load_yaml(config["tasks"]["colored_mnist_source"])
    colored_data = build_colored_mnist_data(
        str(ROOT / colored_cfg["paths"]["data_root"]),
        ColoredMNISTConfig(**colored_cfg["dataset"]["colored_mnist"]),
    )
    colored_loader = make_loader(*colored_data["train"][:2], batch_size=32, shuffle=False, num_workers=0)
    colored_model = build_model(ModelSpec(dataset="colored_mnist", num_classes=2, pretrained=False)).to(device)
    colored_shape = _run_forward(colored_model, next(iter(colored_loader)), device)

    cifar_cfg = load_yaml(config["tasks"]["cifar10_source"])
    cifar_loader = torch.utils.data.DataLoader(build_cifar10_test(ROOT / cifar_cfg["paths"]["data_root"]), batch_size=32, shuffle=False, num_workers=0)
    cifar_model = build_model(ModelSpec(dataset="cifar10", num_classes=10, pretrained=False)).to(device)
    cifar_shape = _run_forward(cifar_model, next(iter(cifar_loader)), device)

    cifar_smoke_cfg = load_yaml(config["tasks"]["cifar10c_smoke"])
    stream = build_cifar10c_mixed_stream(
        ROOT / cifar_smoke_cfg["paths"]["data_root"],
        batch_size=32,
        num_batches=1,
        seed=0,
        corruption_pool=cifar_smoke_cfg["stream"]["corruptions"],
        severity_pool=cifar_smoke_cfg["stream"]["severities"],
    )
    cifar_stream_shape = tuple(stream[0].images.shape)

    waterbirds_cfg = load_yaml(config["tasks"]["waterbirds_source"])
    waterbirds_loaders = build_waterbirds_loaders(
        ROOT / waterbirds_cfg["paths"]["data_root"],
        image_size=int(waterbirds_cfg["dataset"]["image_size"]),
        batch_size=8,
        eval_batch_size=8,
        num_workers=0,
    )
    waterbirds_model = build_model(ModelSpec(dataset="waterbirds", num_classes=2, pretrained=False)).to(device)
    waterbirds_batch = next(iter(waterbirds_loaders["train"]))
    waterbirds_shape = _run_forward(waterbirds_model, waterbirds_batch[:2], device)

    print(
        {
            "colored_mnist_forward": colored_shape,
            "cifar10_forward": cifar_shape,
            "cifar10c_stream_batch": cifar_stream_shape,
            "waterbirds_forward": waterbirds_shape,
        }
    )


if __name__ == "__main__":
    main()
