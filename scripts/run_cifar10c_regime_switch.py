from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.stream_builders import build_cifar10c_regime_switch_stream
from src.experiment.online_eval import run_prequential_stream
from src.experiment.source_utils import load_source_checkpoint
from src.methods.online_adapters import build_method
from src.utils.config import load_yaml
from src.utils.io import ensure_dir, save_resolved_config
from src.utils.repro import default_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run abrupt regime-switch CIFAR-10-C reset validation.")
    parser.add_argument("--config", default="configs/upgrade/cifar10c_regime_switch_20260326.yaml")
    return parser.parse_args()


def main() -> None:
    config = load_yaml(parse_args().config)
    device = default_device()
    output_root = ensure_dir(ROOT / "outputs" / "raw" / "cifar10c" / config["study"]["name"])
    checkpoint_path = ROOT / str(config["paths"]["source_checkpoint_pattern"]).format(seed=config["seed"])
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing source checkpoint: {checkpoint_path}")

    stream_batches = build_cifar10c_regime_switch_stream(
        ROOT / config["paths"]["data_root"],
        batch_size=int(config["runtime"]["batch_size"]),
        schedule=config["stream"]["schedule"],
    )

    summaries = []
    detail_frames = []
    for variant in config["variants"]:
        variant_name = variant["name"]
        method_name = variant["method"]
        model, _, source_stats = load_source_checkpoint(checkpoint_path, device)
        method_cfg = copy.deepcopy(config["methods"]["defaults"])
        method_cfg.update(config["methods"].get(method_name, {}))
        method_cfg.update(variant.get("overrides", {}))
        method_cfg["num_classes"] = 10
        method_cfg["seed"] = int(config["seed"])
        method = build_method(method_name, model, device, method_cfg, source_stats=source_stats)
        summary, frame = run_prequential_stream(method, stream_batches, compute_same_batch=True)
        summary.update({"variant": variant_name, "seed": int(config["seed"])})
        frame["variant"] = variant_name
        frame.to_csv(output_root / f"{variant_name}.csv", index=False)
        summaries.append(summary)
        detail_frames.append(frame)

    summary_df = pd.DataFrame(summaries)
    detail_df = pd.concat(detail_frames, ignore_index=True)
    summary_df.to_csv(output_root / "summary.csv", index=False)
    detail_df.to_csv(output_root / "all_batches.csv", index=False)
    save_resolved_config(output_root, config)
    print({"summary": str(output_root / "summary.csv"), "batches": str(output_root / "all_batches.csv")})


if __name__ == "__main__":
    main()
