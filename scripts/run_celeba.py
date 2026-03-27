from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.celeba import build_celeba_loaders
from src.data.stream_builders import StreamBatch
from src.experiment.online_eval import run_prequential_stream
from src.experiment.source_utils import load_source_checkpoint
from src.methods.online_adapters import build_method
from src.utils.config import load_yaml
from src.utils.io import ensure_dir, save_resolved_config
from src.utils.repro import default_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CelebA hair/gender stream experiments.")
    parser.add_argument("--config", default="configs/celeba_eval.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    device = default_device()
    checkpoint_path = ROOT / config["paths"]["source_checkpoint"]
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing CelebA checkpoint: {checkpoint_path}")
    output_root = ensure_dir(ROOT / "outputs" / "raw" / "celeba" / config["study"]["name"])

    loaders = build_celeba_loaders(
        ROOT / config["paths"]["data_root"],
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
                metadata={"batch_index": batch_index, "study": config["study"]["name"], "stream_type": "celeba_test"},
            )
        )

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
    save_resolved_config(output_root, config)
    print({"summary": str(output_root / "summary.csv"), "batches": str(output_root / "all_batches.csv")})


if __name__ == "__main__":
    main()
