from __future__ import annotations

from pathlib import Path

import torch

from src.models.feature_models import ModelSpec, build_model


def load_source_checkpoint(checkpoint_path: str | Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    dataset = str(checkpoint["dataset"])
    num_classes = int(checkpoint["num_classes"])
    model = build_model(
        ModelSpec(
            dataset=dataset,
            num_classes=num_classes,
            pretrained=False if dataset != "waterbirds" else bool(checkpoint["config"]["dataset"].get("pretrained", True)),
        )
    )
    model.load_state_dict(checkpoint["model_state"])
    model = model.to(device)
    source_stats = {
        "prototypes": checkpoint.get("prototypes"),
        "fisher_diag": checkpoint.get("fisher_diag"),
        "fisher_reference": checkpoint.get("fisher_reference"),
    }
    return model, checkpoint, source_stats
