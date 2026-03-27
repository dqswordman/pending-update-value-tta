from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.stream_builders import build_cifar10c_drifting_stream, build_cifar10c_mixed_stream
from src.experiment.online_eval import run_prequential_stream
from src.experiment.source_utils import load_source_checkpoint
from src.methods.online_adapters import build_method
from src.utils.config import load_yaml
from src.utils.io import ensure_dir, save_resolved_config
from src.utils.repro import default_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CIFAR-10-C ablations for the action-value proxy.")
    parser.add_argument("--config", default="configs/ablations.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    device = default_device()
    output_root = ensure_dir(ROOT / "outputs" / "raw" / "ablations" / config["study"]["name"])
    checkpoint_path = ROOT / str(config["paths"]["source_checkpoint_pattern"]).format(seed=config["seed"])
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing source checkpoint: {checkpoint_path}")

    streams = {
        "mixed": build_cifar10c_mixed_stream(
            ROOT / config["paths"]["data_root"],
            batch_size=int(config["runtime"]["batch_size"]),
            num_batches=int(config["stream"]["mixed_batches"]),
            seed=int(config["seed"]),
            corruption_pool=config["stream"]["corruptions"],
            severity_pool=config["stream"]["severities"],
        ),
        "drifting": build_cifar10c_drifting_stream(
            ROOT / config["paths"]["data_root"],
            batch_size=int(config["runtime"]["batch_size"]),
            corruption_order=config["stream"]["drifting_corruptions"],
            severity_schedule=config["stream"]["drifting_severities"],
            windows_per_state=int(config["stream"]["windows_per_state"]),
        ),
    }

    summaries = []
    detail_frames = []
    for stream_name, stream_batches in streams.items():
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
            summary.update({"stream_name": stream_name, "variant": variant_name, "seed": int(config["seed"])})
            frame["stream_name"] = stream_name
            frame["variant"] = variant_name
            frame.to_csv(output_root / f"{stream_name}_{variant_name}.csv", index=False)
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
