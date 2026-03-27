from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.celeba import build_celeba_loaders
from src.data.stream_builders import StreamBatch, build_cifar10c_drifting_stream, build_cifar10c_mixed_stream
from src.data.waterbirds import build_waterbirds_loaders
from src.experiment.online_eval import run_prequential_stream
from src.experiment.source_utils import load_source_checkpoint
from src.methods.online_adapters import build_method
from src.utils.config import load_yaml
from src.utils.io import ensure_dir, save_resolved_config
from src.utils.repro import default_device


DEFAULT_GRIDS = {
    2: {
        "entropy_gate": np.linspace(0.02, 0.68, 18).tolist(),
        "maxprob_gate": np.linspace(0.52, 0.99, 18).tolist(),
    },
    10: {
        "entropy_gate": np.linspace(0.15, 2.20, 18).tolist(),
        "maxprob_gate": np.linspace(0.10, 0.95, 18).tolist(),
    },
}

THRESHOLD_KEYS = {
    "entropy_gate": "entropy_threshold",
    "maxprob_gate": "maxprob_threshold",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run budget-matched entropy/maxprob/random gate baselines.")
    parser.add_argument("--dataset", choices=["cifar10c", "waterbirds", "celeba"], required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--target-summary", required=True)
    parser.add_argument("--study-name", required=True)
    parser.add_argument("--target-method", default="ours")
    return parser.parse_args()


def build_stream_units(dataset_name: str, config: dict) -> list[dict]:
    data_root = ROOT / config["paths"]["data_root"]
    if dataset_name == "cifar10c":
        units = []
        for seed in config["seeds"]:
            units.append(
                {
                    "key": {"seed": int(seed), "stream_name": "mixed"},
                    "checkpoint_path": ROOT / str(config["paths"]["source_checkpoint_pattern"]).format(seed=seed),
                    "num_classes": 10,
                    "stream_batches": build_cifar10c_mixed_stream(
                        data_root,
                        batch_size=int(config["runtime"]["batch_size"]),
                        num_batches=int(config["stream"]["mixed_batches"]),
                        seed=int(seed),
                        corruption_pool=config["stream"]["corruptions"],
                        severity_pool=config["stream"]["severities"],
                    ),
                }
            )
            units.append(
                {
                    "key": {"seed": int(seed), "stream_name": "drifting"},
                    "checkpoint_path": ROOT / str(config["paths"]["source_checkpoint_pattern"]).format(seed=seed),
                    "num_classes": 10,
                    "stream_batches": build_cifar10c_drifting_stream(
                        data_root,
                        batch_size=int(config["runtime"]["batch_size"]),
                        corruption_order=config["stream"]["drifting_corruptions"],
                        severity_schedule=config["stream"]["drifting_severities"],
                        windows_per_state=int(config["stream"]["windows_per_state"]),
                    ),
                }
            )
        return units

    if dataset_name == "waterbirds":
        loaders = build_waterbirds_loaders(
            data_root,
            image_size=int(config["dataset"].get("image_size", 224)),
            batch_size=int(config["runtime"]["batch_size"]),
            eval_batch_size=int(config["runtime"]["batch_size"]),
            num_workers=int(config["runtime"].get("num_workers", 4)),
        )
        stream_batches = []
        for batch_index, batch in enumerate(loaders["test"]):
            images, labels, groups = batch
            stream_batches.append(
                StreamBatch(
                    images=images,
                    labels=labels.long(),
                    group_ids=groups.long(),
                    metadata={"batch_index": batch_index, "stream_type": "waterbirds_test"},
                )
            )
        return [
            {
                "key": {},
                "checkpoint_path": ROOT / config["paths"]["source_checkpoint"],
                "num_classes": 2,
                "stream_batches": stream_batches,
            }
        ]

    if dataset_name == "celeba":
        loaders = build_celeba_loaders(
            data_root,
            image_size=int(config["dataset"].get("image_size", 224)),
            batch_size=int(config["runtime"]["batch_size"]),
            eval_batch_size=int(config["runtime"]["batch_size"]),
            num_workers=int(config["runtime"].get("num_workers", 4)),
            label_attr=str(config["dataset"].get("label_attr", "Blond_Hair")),
            spurious_attr=str(config["dataset"].get("spurious_attr", "Male")),
        )
        stream_batches = []
        for batch_index, batch in enumerate(loaders["test"]):
            images, labels, groups = batch
            stream_batches.append(
                StreamBatch(
                    images=images,
                    labels=labels.long(),
                    group_ids=groups.long(),
                    metadata={"batch_index": batch_index, "stream_type": "celeba_test"},
                )
            )
        return [
            {
                "key": {},
                "checkpoint_path": ROOT / config["paths"]["source_checkpoint"],
                "num_classes": 2,
                "stream_batches": stream_batches,
            }
        ]

    raise KeyError(f"Unsupported dataset for budget matching: {dataset_name}")


def evaluate_method(
    checkpoint_path: Path,
    device,
    method_name: str,
    method_cfg: dict,
    num_classes: int,
    stream_batches,
) -> tuple[dict, pd.DataFrame]:
    model, _, source_stats = load_source_checkpoint(checkpoint_path, device)
    cfg = copy.deepcopy(method_cfg)
    cfg["num_classes"] = int(num_classes)
    method = build_method(method_name, model, device, cfg, source_stats=source_stats)
    return run_prequential_stream(method, stream_batches, compute_same_batch=True)


def pick_best_threshold(
    checkpoint_path: Path,
    device,
    method_name: str,
    threshold_values: list[float],
    threshold_key: str,
    base_cfg: dict,
    num_classes: int,
    stream_batches,
    target_commit_ratio: float,
) -> tuple[float, dict, pd.DataFrame, list[dict]]:
    candidates = []
    best_payload = None
    best_key = None
    for threshold in threshold_values:
        cfg = copy.deepcopy(base_cfg)
        cfg[threshold_key] = float(threshold)
        summary, frame = evaluate_method(checkpoint_path, device, method_name, cfg, num_classes, stream_batches)
        delta = abs(float(summary["commit_ratio"]) - float(target_commit_ratio))
        tie_break = -float(summary["average_stream_accuracy"])
        record = {
            "method": method_name,
            "threshold_key": threshold_key,
            "threshold_value": float(threshold),
            "target_commit_ratio": float(target_commit_ratio),
            "observed_commit_ratio": float(summary["commit_ratio"]),
            "commit_ratio_abs_error": float(delta),
            "average_stream_accuracy": float(summary["average_stream_accuracy"]),
            "num_commits": int(summary["num_commits"]),
        }
        candidates.append(record)
        candidate_key = (round(delta, 8), round(tie_break, 8))
        if best_key is None or candidate_key < best_key:
            best_key = candidate_key
            best_payload = (float(threshold), summary, frame)
    assert best_payload is not None
    return best_payload[0], best_payload[1], best_payload[2], candidates


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    target_summary = pd.read_csv(ROOT / args.target_summary)
    device = default_device()
    output_root = ensure_dir(ROOT / "outputs" / "raw" / args.dataset / args.study_name)

    units = build_stream_units(args.dataset, config)
    results = []
    detail_frames = []
    calibration_rows = []

    for unit in units:
        target_rows = target_summary[target_summary["method"] == args.target_method].copy()
        for key, value in unit["key"].items():
            target_rows = target_rows[target_rows[key] == value]
        if target_rows.empty:
            raise KeyError(f"No target row found for key {unit['key']} in {args.target_summary}")
        if len(target_rows) != 1:
            raise ValueError(f"Expected exactly one target row for key {unit['key']}, found {len(target_rows)}")
        target_commit_ratio = float(target_rows.iloc[0]["commit_ratio"])

        defaults = copy.deepcopy(config["methods"]["defaults"])
        defaults["num_classes"] = int(unit["num_classes"])
        if "seed" in unit["key"]:
            defaults["seed"] = int(unit["key"]["seed"])

        for gate_name in ["entropy_gate", "maxprob_gate"]:
            method_cfg = copy.deepcopy(defaults)
            method_cfg.update(config["methods"].get(gate_name, {}))
            grid = DEFAULT_GRIDS[int(unit["num_classes"])][gate_name]
            threshold_key = THRESHOLD_KEYS[gate_name]
            chosen_threshold, summary, frame, candidates = pick_best_threshold(
                unit["checkpoint_path"],
                device,
                gate_name,
                threshold_values=grid,
                threshold_key=threshold_key,
                base_cfg=method_cfg,
                num_classes=int(unit["num_classes"]),
                stream_batches=unit["stream_batches"],
                target_commit_ratio=target_commit_ratio,
            )
            summary.update(unit["key"])
            summary["target_commit_ratio"] = target_commit_ratio
            summary["matched_threshold"] = chosen_threshold
            results.append(summary)
            detail_frames.append(frame.assign(method=gate_name, matched_threshold=chosen_threshold, target_commit_ratio=target_commit_ratio, **unit["key"]))
            for row in candidates:
                row.update(unit["key"])
            calibration_rows.extend(candidates)

        random_cfg = copy.deepcopy(defaults)
        random_cfg.update(config["methods"].get("random_gate", {}))
        random_cfg["budget_ratio"] = target_commit_ratio
        summary, frame = evaluate_method(
            unit["checkpoint_path"],
            device,
            "random_gate",
            random_cfg,
            int(unit["num_classes"]),
            unit["stream_batches"],
        )
        summary.update(unit["key"])
        summary["target_commit_ratio"] = target_commit_ratio
        summary["matched_threshold"] = target_commit_ratio
        results.append(summary)
        detail_frames.append(frame.assign(method="random_gate", matched_threshold=target_commit_ratio, target_commit_ratio=target_commit_ratio, **unit["key"]))

    summary_df = pd.DataFrame(results)
    detail_df = pd.concat(detail_frames, ignore_index=True)
    calibration_df = pd.DataFrame(calibration_rows)
    summary_df.to_csv(output_root / "summary.csv", index=False)
    detail_df.to_csv(output_root / "all_batches.csv", index=False)
    calibration_df.to_csv(output_root / "threshold_search.csv", index=False)
    save_resolved_config(output_root, config)
    print(
        {
            "summary": str(output_root / "summary.csv"),
            "batches": str(output_root / "all_batches.csv"),
            "threshold_search": str(output_root / "threshold_search.csv"),
        }
    )


if __name__ == "__main__":
    main()
