from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cifar import build_cifar10_test, build_cifar10_train_val
from src.data.celeba import build_celeba_loaders
from src.data.colored_mnist import ColoredMNISTConfig, build_colored_mnist_data, make_loader
from src.data.waterbirds import build_waterbirds_loaders
from src.models.feature_models import ModelSpec, build_model
from src.training.supervised import compute_class_prototypes, compute_fisher_diagonal, evaluate_classifier
from src.utils.config import load_yaml
from src.utils.io import ensure_dir, save_resolved_config, write_json
from src.utils.repro import default_device, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a source model for the configured dataset.")
    parser.add_argument("--config", default="configs/cifar10_source.yaml")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def _build_loaders(config: dict) -> tuple[dict[str, DataLoader], int]:
    dataset_cfg = config["dataset"]
    training_cfg = config["training"]
    data_root = ROOT / config["paths"]["data_root"]
    num_workers = int(training_cfg.get("num_workers", 4))
    batch_size = int(training_cfg["batch_size"])
    eval_batch_size = int(training_cfg.get("eval_batch_size", batch_size))

    if dataset_cfg["name"] == "cifar10":
        train_dataset, val_dataset = build_cifar10_train_val(
            data_root,
            val_size=int(training_cfg.get("val_size", 5000)),
            seed=int(config["seed"]),
        )
        test_dataset = build_cifar10_test(data_root)
        loader_kwargs = {
            "num_workers": num_workers,
            "pin_memory": torch.cuda.is_available(),
            "persistent_workers": num_workers > 0,
        }
        loaders = {
            "train": DataLoader(train_dataset, batch_size=batch_size, shuffle=True, **loader_kwargs),
            "val": DataLoader(val_dataset, batch_size=eval_batch_size, shuffle=False, **loader_kwargs),
            "test": DataLoader(test_dataset, batch_size=eval_batch_size, shuffle=False, **loader_kwargs),
        }
        return loaders, 10

    if dataset_cfg["name"] == "colored_mnist":
        colored_cfg = ColoredMNISTConfig(**dataset_cfg["colored_mnist"])
        splits = build_colored_mnist_data(str(data_root), colored_cfg)
        loaders = {
            "train": make_loader(*splits["train"][:2], batch_size=batch_size, shuffle=True, num_workers=num_workers),
            "val": make_loader(*splits["val"][:2], batch_size=eval_batch_size, shuffle=False, num_workers=num_workers),
            "test": make_loader(*splits["test_a"][:2], batch_size=eval_batch_size, shuffle=False, num_workers=num_workers),
        }
        return loaders, 2

    if dataset_cfg["name"] == "waterbirds":
        loaders = build_waterbirds_loaders(
            data_root,
            image_size=int(dataset_cfg.get("image_size", 224)),
            batch_size=batch_size,
            eval_batch_size=eval_batch_size,
            num_workers=num_workers,
        )
        return loaders, 2

    if dataset_cfg["name"] == "celeba":
        loaders = build_celeba_loaders(
            data_root,
            image_size=int(dataset_cfg.get("image_size", 224)),
            batch_size=batch_size,
            eval_batch_size=eval_batch_size,
            num_workers=num_workers,
            label_attr=str(dataset_cfg.get("label_attr", "Blond_Hair")),
            spurious_attr=str(dataset_cfg.get("spurious_attr", "Male")),
        )
        return loaders, 2

    raise KeyError(f"Unsupported dataset: {dataset_cfg['name']}")


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
        if config.get("dataset", {}).get("name") == "colored_mnist":
            config.setdefault("dataset", {}).setdefault("colored_mnist", {})["seed"] = args.seed

    seed = int(config.get("seed", 0))
    config["seed"] = seed
    set_global_seed(seed)
    device = default_device()
    dataset_cfg = config["dataset"]
    training_cfg = config["training"]
    optimizer_cfg = config["optimizer"]

    loaders, num_classes = _build_loaders(config)
    dataset_name = str(dataset_cfg["name"])

    model = build_model(
        ModelSpec(
            dataset=dataset_name,
            num_classes=num_classes,
            pretrained=bool(dataset_cfg.get("pretrained", True)),
        )
    ).to(device)

    if str(optimizer_cfg.get("name", "sgd")).lower() == "adamw":
        optimizer = optim.AdamW(
            model.parameters(),
            lr=float(optimizer_cfg["lr"]),
            weight_decay=float(optimizer_cfg.get("weight_decay", 0.0)),
        )
    else:
        optimizer = optim.SGD(
            model.parameters(),
            lr=float(optimizer_cfg["lr"]),
            momentum=float(optimizer_cfg.get("momentum", 0.9)),
            weight_decay=float(optimizer_cfg.get("weight_decay", 0.0)),
            nesterov=bool(optimizer_cfg.get("nesterov", True)),
        )

    scheduler_name = str(training_cfg.get("scheduler", "cosine")).lower()
    if scheduler_name == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(training_cfg["epochs"]))
    else:
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(training_cfg.get("step_size", max(1, int(training_cfg["epochs"]) // 3))),
            gamma=float(training_cfg.get("gamma", 0.1)),
        )

    criterion = nn.CrossEntropyLoss()
    amp_enabled = bool(training_cfg.get("amp", True) and device.type == "cuda")

    checkpoint_dir = ensure_dir(ROOT / config["paths"]["checkpoint_root"] / dataset_name / f"seed{seed}")
    raw_dir = ensure_dir(ROOT / "outputs" / "raw" / "source_train" / dataset_name / f"seed{seed}")

    best_metric = -1.0
    history_rows = []
    start = time.time()

    for epoch in range(1, int(training_cfg["epochs"]) + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_examples = 0
        for batch in loaders["train"]:
            images = batch[0].to(device, non_blocking=True)
            labels = batch[1].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)
            total_correct += int((logits.argmax(dim=1) == labels).sum().item())
            total_examples += len(labels)

        scheduler.step()
        train_loss = total_loss / max(total_examples, 1)
        train_acc = total_correct / max(total_examples, 1)
        val_result = evaluate_classifier(model, loaders["val"], device)
        test_result = evaluate_classifier(model, loaders["test"], device)
        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_result.loss,
                "val_accuracy": val_result.accuracy,
                "test_loss": test_result.loss,
                "test_accuracy": test_result.accuracy,
                "lr": scheduler.get_last_lr()[0],
            }
        )
        if val_result.accuracy >= best_metric:
            best_metric = val_result.accuracy
            torch.save(
                {
                    "seed": seed,
                    "dataset": dataset_name,
                    "model_state": model.state_dict(),
                    "config": config,
                    "val_accuracy": val_result.accuracy,
                    "test_accuracy": test_result.accuracy,
                },
                checkpoint_dir / "best.pt",
            )

    checkpoint = torch.load(checkpoint_dir / "best.pt", map_location="cpu")
    model.load_state_dict(checkpoint["model_state"])
    model = model.to(device)

    prototype_loader = loaders["val"]
    prototypes = compute_class_prototypes(model, prototype_loader, device, num_classes=num_classes)
    fisher_diag, fisher_reference = compute_fisher_diagonal(
        model,
        loaders["train"],
        device,
        max_batches=int(training_cfg.get("fisher_batches", 8)),
    )
    final_test = evaluate_classifier(model, loaders["test"], device)

    final_payload = {
        "seed": seed,
        "dataset": dataset_name,
        "num_classes": num_classes,
        "model_state": model.state_dict(),
        "config": config,
        "val_accuracy": float(best_metric),
        "test_accuracy": float(final_test.accuracy),
        "prototypes": prototypes,
        "fisher_diag": fisher_diag,
        "fisher_reference": fisher_reference,
    }
    torch.save(final_payload, checkpoint_dir / "best.pt")

    runtime = time.time() - start
    pd.DataFrame(history_rows).to_csv(raw_dir / "history.csv", index=False)
    save_resolved_config(raw_dir, config)
    save_resolved_config(checkpoint_dir, config)
    write_json(
        raw_dir / "summary.json",
        {
            "seed": seed,
            "dataset": dataset_name,
            "best_val_accuracy": float(best_metric),
            "test_accuracy": float(final_test.accuracy),
            "test_error": float(1.0 - final_test.accuracy),
            "runtime_sec": float(runtime),
            "checkpoint_path": str(checkpoint_dir / "best.pt"),
            "peak_memory_mb": float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0,
        },
    )
    print(
        {
            "dataset": dataset_name,
            "seed": seed,
            "best_val_accuracy": round(best_metric, 4),
            "test_accuracy": round(final_test.accuracy, 4),
            "checkpoint": str(checkpoint_dir / "best.pt"),
        }
    )


if __name__ == "__main__":
    main()
