from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.colored_mnist import ColoredMNISTConfig, build_colored_mnist_data, build_stream_dataset
from src.data.stream_builders import iter_tensor_batches
from src.experiment.online_eval import run_prequential_stream
from src.experiment.source_utils import load_source_checkpoint
from src.methods.online_adapters import build_method
from src.utils.config import load_yaml
from src.utils.io import ensure_dir, save_resolved_config
from src.utils.repro import default_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ColoredMNIST separation and stream study.")
    parser.add_argument("--config", default="configs/colored_mnist_eval.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    device = default_device()
    output_root = ensure_dir(ROOT / "outputs" / "raw" / "colored_mnist" / config["study"]["name"])
    checkpoint_path = ROOT / config["paths"]["source_checkpoint"]
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing ColoredMNIST source checkpoint: {checkpoint_path}")

    _, _, _ = load_source_checkpoint(checkpoint_path, device)  # sanity check once
    dataset = build_colored_mnist_data(
        str(ROOT / config["paths"]["data_root"]),
        ColoredMNISTConfig(**config["dataset"]["colored_mnist"]),
    )
    split_lookup = [dataset["test_a"], dataset["test_b"]]
    images, labels, meta = build_stream_dataset(split_lookup, order=config["stream"]["order"])
    stream_batches = list(
        iter_tensor_batches(
            images,
            labels,
            batch_size=int(config["runtime"]["batch_size"]),
            metadata={"study": config["study"]["name"], "stream_type": "synthetic"},
        )
    )
    for batch in stream_batches:
        batch.metadata["regime_id"] = int(meta["regime_ids"][batch.metadata["start"]])

    summaries = []
    detail_frames = []
    for method_name in config["methods"]["names"]:
        model, _, source_stats = load_source_checkpoint(checkpoint_path, device)
        method_cfg = copy.deepcopy(config["methods"]["defaults"])
        method_cfg.update(config["methods"].get(method_name, {}))
        method_cfg["num_classes"] = 2
        method = build_method(method_name, model, device, method_cfg, source_stats=source_stats)
        summary, frame = run_prequential_stream(method, stream_batches, compute_same_batch=True)
        frame.to_csv(output_root / f"{method_name}_batch_metrics.csv", index=False)
        summaries.append(summary)
        detail_frames.append(frame.assign(method=method_name))

    summary_df = pd.DataFrame(summaries)
    detail_df = pd.concat(detail_frames, ignore_index=True)
    summary_df.to_csv(output_root / "summary.csv", index=False)
    detail_df.to_csv(output_root / "all_batches.csv", index=False)

    fixed_rows = []
    fixed_cfg = copy.deepcopy(config["methods"]["defaults"])
    for regime_id, key in enumerate(["test_a", "test_b"]):
        regime_images, regime_labels, _ = dataset[key]
        regime_batches = list(
            iter_tensor_batches(
                regime_images,
                regime_labels,
                batch_size=int(config["runtime"]["batch_size"]),
                metadata={"study": config["study"]["name"], "analysis_type": "fixed_source_separation", "regime_id": regime_id},
            )
        )
        for batch in regime_batches:
            model, _, source_stats = load_source_checkpoint(checkpoint_path, device)
            fixed_method = build_method("tent", model, device, {**fixed_cfg, "num_classes": 2}, source_stats=source_stats)
            analysis = fixed_method.analyze_candidate(batch.images, batch.labels)
            fixed_rows.append(
                {
                    "regime_id": regime_id,
                    "batch_index": batch.metadata["batch_index"],
                    "current_entropy": analysis.current_entropy,
                    "current_max_prob": analysis.current_max_prob,
                    "true_holdout_gain": analysis.true_holdout_gain,
                    "beneficial": int(analysis.true_holdout_gain > 0.0),
                    "harmful": int(analysis.true_holdout_gain < 0.0),
                }
            )

    fixed_df = pd.DataFrame(fixed_rows)
    fixed_df.to_csv(output_root / "fixed_source_separation.csv", index=False)
    fixed_summary = (
        fixed_df.groupby("regime_id")
        .agg(
            current_entropy_mean=("current_entropy", "mean"),
            current_entropy_std=("current_entropy", "std"),
            current_max_prob_mean=("current_max_prob", "mean"),
            current_max_prob_std=("current_max_prob", "std"),
            true_holdout_gain_mean=("true_holdout_gain", "mean"),
            true_holdout_gain_std=("true_holdout_gain", "std"),
            beneficial_rate=("beneficial", "mean"),
            harmful_rate=("harmful", "mean"),
        )
        .reset_index()
    )
    fixed_summary["entropy_gap_vs_regime0"] = np.abs(
        fixed_summary["current_entropy_mean"] - fixed_summary.loc[fixed_summary["regime_id"] == 0, "current_entropy_mean"].iloc[0]
    )
    fixed_summary["max_prob_gap_vs_regime0"] = np.abs(
        fixed_summary["current_max_prob_mean"] - fixed_summary.loc[fixed_summary["regime_id"] == 0, "current_max_prob_mean"].iloc[0]
    )
    fixed_summary.to_csv(output_root / "fixed_source_separation_summary.csv", index=False)
    save_resolved_config(output_root, config)
    print(
        {
            "summary": str(output_root / "summary.csv"),
            "batches": str(output_root / "all_batches.csv"),
            "fixed_separation": str(output_root / "fixed_source_separation_summary.csv"),
        }
    )


if __name__ == "__main__":
    main()
