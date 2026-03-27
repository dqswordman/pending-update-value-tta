from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.methods.online_adapters import collect_adaptation_params


@dataclass
class EvalResult:
    loss: float
    accuracy: float


@torch.no_grad()
def evaluate_classifier(model: nn.Module, loader: DataLoader, device: torch.device) -> EvalResult:
    criterion = nn.CrossEntropyLoss()
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        labels = batch[1].to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += float(loss.item()) * len(labels)
        total_correct += int((logits.argmax(dim=1) == labels).sum().item())
        total_examples += len(labels)
    return EvalResult(
        loss=total_loss / max(total_examples, 1),
        accuracy=total_correct / max(total_examples, 1),
    )


@torch.no_grad()
def compute_class_prototypes(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int) -> torch.Tensor:
    model.eval()
    prototype_sums: list[torch.Tensor | None] = [None for _ in range(num_classes)]
    counts = torch.zeros(num_classes, dtype=torch.long)
    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        labels = batch[1].to(device, non_blocking=True)
        features = model.forward_features(images)
        for class_id in range(num_classes):
            mask = labels == class_id
            if mask.any():
                feature_sum = features[mask].sum(dim=0).detach().cpu()
                prototype_sums[class_id] = feature_sum if prototype_sums[class_id] is None else prototype_sums[class_id] + feature_sum
                counts[class_id] += int(mask.sum().item())
    prototypes = []
    feature_dim = next(item for item in prototype_sums if item is not None).shape[0]
    for class_id in range(num_classes):
        if prototype_sums[class_id] is None or counts[class_id].item() == 0:
            prototypes.append(torch.zeros(feature_dim))
        else:
            prototypes.append(prototype_sums[class_id] / counts[class_id].item())
    return torch.stack(prototypes, dim=0)


def compute_fisher_diagonal(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    max_batches: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    model = copy.deepcopy(model).to(device)
    model.train()
    params, names = collect_adaptation_params(model)
    for parameter in model.parameters():
        parameter.grad = None
    fisher = {name: torch.zeros_like(param.detach().cpu()) for name, param in zip(names, params)}
    reference = {}
    criterion = nn.CrossEntropyLoss()

    for batch_index, batch in enumerate(loader):
        if batch_index >= max_batches:
            break
        images = batch[0].to(device, non_blocking=True)
        labels = batch[1].to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        for name, parameter in zip(names, params):
            if parameter.grad is not None:
                fisher[name] += parameter.grad.detach().cpu() ** 2
                reference[name] = parameter.detach().cpu().clone()
        model.zero_grad(set_to_none=True)

    denom = float(max(1, min(max_batches, batch_index + 1)))
    fisher = {name: value / denom for name, value in fisher.items()}
    return fisher, reference
