from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.io import ensure_dir

METHOD_ORDER = {
    "source": 0,
    "tent": 1,
    "eata": 2,
    "deyo": 3,
    "come": 4,
    "ours": 5,
    "entropy_gate": 6,
    "maxprob_gate": 7,
    "random_gate": 8,
}

METHOD_LABELS = {
    "source": "Source",
    "tent": "TENT",
    "eata": "EATA",
    "deyo": "DeYO",
    "come": "COME",
    "ours": "Ours",
    "entropy_gate": "Entropy Gate",
    "maxprob_gate": "MaxProb Gate",
    "random_gate": "Random Gate",
}

DATASET_LABELS = {
    "colored_mnist": "ColoredMNIST",
    "cifar10": "CIFAR-10",
    "waterbirds": "Waterbirds",
    "celeba": "CelebA",
}

SCORE_LABELS = {
    "proxy_value": "Proxy",
    "current_entropy": "Entropy",
    "uncertainty_from_maxprob": "1 - MaxProb",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build upgraded tables for the action-centric TTA paper.")
    parser.add_argument("--outputs-root", default="outputs")
    return parser.parse_args()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def escape_tex_text(value: object) -> object:
    if not isinstance(value, str):
        return value
    return (
        value.replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def save_frame(frame: pd.DataFrame, csv_path: Path, tex_path: Path) -> None:
    frame.to_csv(csv_path, index=False)
    tex_frame = frame.copy()
    tex_frame.columns = [escape_tex_text(column) for column in tex_frame.columns]
    for column in tex_frame.columns:
        tex_frame[column] = tex_frame[column].map(escape_tex_text)
    tex_path.write_text(tex_frame.to_latex(index=False, escape=False), encoding="utf-8")


def fmt_mean_std(mean: float, std: float | None = None, *, scale: float = 1.0, digits: int = 2) -> str:
    if std is None or pd.isna(std):
        return f"{mean * scale:.{digits}f}"
    return f"{mean * scale:.{digits}f} $\\pm$ {std * scale:.{digits}f}"


def weighted_mean(frame: pd.DataFrame, value_col: str, weight_col: str) -> float:
    return float((frame[value_col] * frame[weight_col]).sum() / frame[weight_col].sum())


def pct(series: pd.Series) -> pd.Series:
    return series.astype(float) * 100.0


def build_source_table(outputs_root: Path, processed_root: Path, tables_root: Path) -> None:
    rows = []
    for summary_path in sorted((outputs_root / "raw" / "source_train").glob("*/*/summary.json")):
        payload = read_json(summary_path)
        rows.append(payload)
    frame = pd.DataFrame(rows).sort_values(["dataset", "seed"]).reset_index(drop=True)
    frame["dataset_label"] = frame["dataset"].map(DATASET_LABELS)
    frame.to_csv(processed_root / "source_model_summary.csv", index=False)

    display = pd.DataFrame(
        {
            "Dataset": frame["dataset_label"],
            "Seed": frame["seed"],
            "Val Acc.": pct(frame["best_val_accuracy"]).map(lambda x: f"{x:.2f}"),
            "Test Acc.": pct(frame["test_accuracy"]).map(lambda x: f"{x:.2f}"),
            "Runtime (s)": frame["runtime_sec"].map(lambda x: f"{x:.1f}"),
            "Peak Mem. (MB)": frame["peak_memory_mb"].map(lambda x: f"{x:.1f}"),
        }
    )
    save_frame(display, tables_root / "source_model_table.csv", tables_root / "source_model_table.tex")


def build_colored_tables(outputs_root: Path, processed_root: Path, tables_root: Path) -> None:
    seed_runs = [
        ("seed0", outputs_root / "raw" / "colored_mnist" / "separation_onestep_seed0_20260326"),
        ("seed1", outputs_root / "raw" / "colored_mnist" / "separation_onestep_seed1_20260326"),
        ("seed2", outputs_root / "raw" / "colored_mnist" / "separation_onestep_seed2_20260326"),
    ]
    frames = []
    for seed_name, run_dir in seed_runs:
        summary = pd.read_csv(run_dir / "summary.csv")
        summary["seed"] = seed_name
        frames.append(summary)
    stream_summary = pd.concat(frames, ignore_index=True)
    grouped = (
        stream_summary.groupby("method")
        .agg(
            average_stream_accuracy_mean=("average_stream_accuracy", "mean"),
            average_stream_accuracy_std=("average_stream_accuracy", "std"),
            commit_ratio_mean=("commit_ratio", "mean"),
            harmful_update_rate_mean=("harmful_update_rate", "mean"),
            beneficial_update_precision_mean=("beneficial_update_precision", "mean"),
        )
        .reset_index()
        .sort_values("method", key=lambda s: s.map(METHOD_ORDER))
    )
    grouped.to_csv(processed_root / "colored_mnist_stream_summary.csv", index=False)

    stream_display = pd.DataFrame(
        {
            "Method": grouped["method"].map(METHOD_LABELS),
            "Preq. Acc.": [fmt_mean_std(m, s, scale=100.0) for m, s in zip(grouped["average_stream_accuracy_mean"], grouped["average_stream_accuracy_std"])],
            "Commit %": pct(grouped["commit_ratio_mean"]).map(lambda x: f"{x:.2f}"),
            "Harmful %": pct(grouped["harmful_update_rate_mean"]).map(lambda x: f"{x:.2f}"),
            "Beneficial Precision %": pct(grouped["beneficial_update_precision_mean"]).map(lambda x: f"{x:.2f}"),
        }
    )
    save_frame(stream_display, tables_root / "colored_mnist_stream_table.csv", tables_root / "colored_mnist_stream_table.tex")

    fixed_main = pd.read_csv(seed_runs[0][1] / "fixed_source_separation_summary.csv").sort_values("regime_id").reset_index(drop=True)
    fixed_main.to_csv(processed_root / "colored_mnist_fixed_separation_summary.csv", index=False)
    fixed_display = pd.DataFrame(
        {
            "Regime": fixed_main["regime_id"].map({0: "Regime A", 1: "Regime B"}),
            "Entropy Mean": fixed_main["current_entropy_mean"].map(lambda x: f"{x:.4f}"),
            "MaxProb Mean": fixed_main["current_max_prob_mean"].map(lambda x: f"{x:.6f}"),
            "True Gain Mean": fixed_main["true_holdout_gain_mean"].map(lambda x: f"{x:.4f}"),
            "Beneficial %": pct(fixed_main["beneficial_rate"]).map(lambda x: f"{x:.2f}"),
            "Harmful %": pct(fixed_main["harmful_rate"]).map(lambda x: f"{x:.2f}"),
        }
    )
    save_frame(fixed_display, tables_root / "colored_mnist_separation_table.csv", tables_root / "colored_mnist_separation_table.tex")

    robustness_specs = [
        ("BN one-step seed0", outputs_root / "raw" / "colored_mnist" / "separation_onestep_seed0_20260326" / "fixed_source_separation_summary.csv"),
        ("BN one-step seed1", outputs_root / "raw" / "colored_mnist" / "separation_onestep_seed1_20260326" / "fixed_source_separation_summary.csv"),
        ("BN one-step seed2", outputs_root / "raw" / "colored_mnist" / "separation_onestep_seed2_20260326" / "fixed_source_separation_summary.csv"),
        ("Last-layer seed0", outputs_root / "raw" / "colored_mnist" / "separation_lastlayer_seed0_20260326" / "fixed_source_separation_summary.csv"),
        ("Reverse-order seed0", outputs_root / "raw" / "colored_mnist" / "separation_reverse_seed0_20260326" / "fixed_source_separation_summary.csv"),
    ]
    robustness_rows = []
    for label, path in robustness_specs:
        frame = pd.read_csv(path).sort_values("regime_id").reset_index(drop=True)
        robustness_rows.append(
            {
                "Run": label,
                "Entropy Gap": abs(float(frame.loc[1, "current_entropy_mean"] - frame.loc[0, "current_entropy_mean"])),
                "MaxProb Gap": abs(float(frame.loc[1, "current_max_prob_mean"] - frame.loc[0, "current_max_prob_mean"])),
                "Gain A": float(frame.loc[0, "true_holdout_gain_mean"]),
                "Gain B": float(frame.loc[1, "true_holdout_gain_mean"]),
                "Sign Flip": "Yes" if float(frame.loc[0, "true_holdout_gain_mean"]) * float(frame.loc[1, "true_holdout_gain_mean"]) < 0 else "No",
            }
        )
    robustness = pd.DataFrame(robustness_rows)
    robustness.to_csv(processed_root / "colored_mnist_robustness_summary.csv", index=False)
    robustness_display = robustness.copy()
    for column in ["Entropy Gap", "MaxProb Gap", "Gain A", "Gain B"]:
        robustness_display[column] = robustness_display[column].map(lambda x: f"{x:.4f}")
    save_frame(robustness_display, tables_root / "colored_mnist_robustness_table.csv", tables_root / "colored_mnist_robustness_table.tex")


def build_cifar_tables(outputs_root: Path, processed_root: Path, tables_root: Path) -> None:
    raw_root = outputs_root / "raw" / "cifar10c" / "prequential_upgrade_main"
    summary = pd.read_csv(raw_root / "summary.csv")
    all_batches = pd.read_csv(raw_root / "all_batches.csv")
    all_batches["batch_size"] = all_batches["end"] - all_batches["start"]

    same_batch = (
        all_batches.groupby(["stream_name", "method", "seed"])[["same_batch_post_accuracy", "batch_size"]]
        .apply(lambda group: weighted_mean(group, "same_batch_post_accuracy", "batch_size"))
        .rename("same_batch_accuracy")
        .reset_index()
    )
    merged = summary.merge(same_batch, on=["stream_name", "method", "seed"], how="left")
    grouped = (
        merged.groupby(["stream_name", "method"])
        .agg(
            preq_mean=("average_stream_accuracy", "mean"),
            preq_std=("average_stream_accuracy", "std"),
            same_batch_mean=("same_batch_accuracy", "mean"),
            same_batch_std=("same_batch_accuracy", "std"),
            commit_mean=("commit_ratio", "mean"),
            harmful_mean=("harmful_update_rate", "mean"),
            beneficial_precision_mean=("beneficial_update_precision", "mean"),
        )
        .reset_index()
        .sort_values(["stream_name", "method"], key=lambda s: s.map(METHOD_ORDER) if s.name == "method" else s)
    )
    grouped.to_csv(processed_root / "cifar10c_protocol_summary.csv", index=False)

    display = pd.DataFrame(
        {
            "Stream": grouped["stream_name"].str.title(),
            "Method": grouped["method"].map(METHOD_LABELS),
            "Preq. Acc.": [fmt_mean_std(m, s, scale=100.0) for m, s in zip(grouped["preq_mean"], grouped["preq_std"])],
            "Same-Batch Acc.": [fmt_mean_std(m, s, scale=100.0) for m, s in zip(grouped["same_batch_mean"], grouped["same_batch_std"])],
            "Commit %": pct(grouped["commit_mean"]).map(lambda x: f"{x:.2f}"),
            "Harmful %": pct(grouped["harmful_mean"]).map(lambda x: f"{x:.2f}"),
            "Beneficial Precision %": pct(grouped["beneficial_precision_mean"]).map(lambda x: f"{x:.2f}"),
        }
    )
    save_frame(display, tables_root / "cifar10c_main_table.csv", tables_root / "cifar10c_main_table.tex")

    budget = pd.read_csv(outputs_root / "raw" / "cifar10c" / "budget_matched_upgrade_main" / "summary.csv")
    ours = summary[summary["method"] == "ours"].copy()
    ours["matched_threshold"] = math.nan
    budget_full = pd.concat([ours, budget], ignore_index=True)
    budget_grouped = (
        budget_full.groupby(["stream_name", "method"])
        .agg(
            preq_mean=("average_stream_accuracy", "mean"),
            preq_std=("average_stream_accuracy", "std"),
            commit_mean=("commit_ratio", "mean"),
            harmful_mean=("harmful_update_rate", "mean"),
        )
        .reset_index()
        .sort_values(["stream_name", "method"], key=lambda s: s.map(METHOD_ORDER) if s.name == "method" else s)
    )
    budget_grouped.to_csv(processed_root / "cifar10c_budget_summary.csv", index=False)
    budget_display = pd.DataFrame(
        {
            "Stream": budget_grouped["stream_name"].str.title(),
            "Method": budget_grouped["method"].map(METHOD_LABELS),
            "Preq. Acc.": [fmt_mean_std(m, s, scale=100.0) for m, s in zip(budget_grouped["preq_mean"], budget_grouped["preq_std"])],
            "Commit %": pct(budget_grouped["commit_mean"]).map(lambda x: f"{x:.2f}"),
            "Harmful %": pct(budget_grouped["harmful_mean"]).map(lambda x: f"{x:.2f}"),
        }
    )
    save_frame(budget_display, tables_root / "cifar10c_budget_table.csv", tables_root / "cifar10c_budget_table.tex")

    ablation = pd.read_csv(outputs_root / "raw" / "ablations" / "cifar10c_proxy_ablations" / "summary.csv")
    ablation_grouped = (
        ablation.groupby(["stream_name", "variant"])
        .agg(
            average_stream_accuracy=("average_stream_accuracy", "mean"),
            commit_ratio=("commit_ratio", "mean"),
            harmful_update_rate=("harmful_update_rate", "mean"),
            beneficial_update_precision=("beneficial_update_precision", "mean"),
            num_commits=("num_commits", "mean"),
        )
        .reset_index()
    )
    ablation_grouped.to_csv(processed_root / "cifar10c_ablation_summary.csv", index=False)
    ablation_display = ablation_grouped.copy()
    variant_labels = {
        "ours_full": "Ours (full)",
        "ours_no_consistency": "w/o consistency",
        "ours_no_entropy": "w/o entropy",
        "ours_no_anchor": "w/o anchor",
        "entropy_only": "Entropy-only",
        "maxprob_only": "MaxProb-only",
        "random_budget": "Random",
    }
    ablation_display["Stream"] = ablation_display["stream_name"].str.title()
    ablation_display["Variant"] = ablation_display["variant"].map(variant_labels)
    ablation_display["Preq. Acc."] = pct(ablation_display["average_stream_accuracy"]).map(lambda x: f"{x:.2f}")
    ablation_display["Commit %"] = pct(ablation_display["commit_ratio"]).map(lambda x: f"{x:.2f}")
    ablation_display["Harmful %"] = pct(ablation_display["harmful_update_rate"]).map(lambda x: f"{x:.2f}")
    ablation_display["Beneficial Precision %"] = pct(ablation_display["beneficial_update_precision"]).map(lambda x: f"{x:.2f}")
    ablation_display["Commits"] = ablation_display["num_commits"].map(lambda x: f"{x:.1f}")
    ablation_display = ablation_display[["Stream", "Variant", "Preq. Acc.", "Commit %", "Harmful %", "Beneficial Precision %", "Commits"]]
    save_frame(ablation_display, tables_root / "cifar10c_ablation_table.csv", tables_root / "cifar10c_ablation_table.tex")

    lastlayer = pd.read_csv(outputs_root / "raw" / "cifar10c" / "prequential_lastlayer_validation" / "summary.csv")
    lastlayer_grouped = (
        lastlayer.groupby(["stream_name", "method"])
        .agg(
            preq_mean=("average_stream_accuracy", "mean"),
            preq_std=("average_stream_accuracy", "std"),
            commit_mean=("commit_ratio", "mean"),
            harmful_mean=("harmful_update_rate", "mean"),
        )
        .reset_index()
        .sort_values(["stream_name", "method"], key=lambda s: s.map(METHOD_ORDER) if s.name == "method" else s)
    )
    lastlayer_grouped.to_csv(processed_root / "cifar10c_lastlayer_summary.csv", index=False)
    lastlayer_display = pd.DataFrame(
        {
            "Stream": lastlayer_grouped["stream_name"].str.title(),
            "Method": lastlayer_grouped["method"].map(METHOD_LABELS),
            "Preq. Acc.": [fmt_mean_std(m, s, scale=100.0) for m, s in zip(lastlayer_grouped["preq_mean"], lastlayer_grouped["preq_std"])],
            "Commit %": pct(lastlayer_grouped["commit_mean"]).map(lambda x: f"{x:.2f}"),
            "Harmful %": pct(lastlayer_grouped["harmful_mean"]).map(lambda x: f"{x:.2f}"),
        }
    )
    save_frame(lastlayer_display, tables_root / "cifar10c_lastlayer_table.csv", tables_root / "cifar10c_lastlayer_table.tex")

    regime_summary = pd.read_csv(outputs_root / "raw" / "cifar10c" / "regime_switch_reset_20260326" / "summary.csv")
    regime_batches = pd.read_csv(outputs_root / "raw" / "cifar10c" / "regime_switch_reset_20260326" / "all_batches.csv")
    reset_ratio = regime_batches.groupby("variant")["reset"].mean().rename("reset_ratio").reset_index()
    regime = regime_summary.merge(reset_ratio, on="variant", how="left")
    regime.to_csv(processed_root / "cifar10c_regime_switch_summary.csv", index=False)
    regime_display = pd.DataFrame(
        {
            "Variant": regime["variant"].map(
                {
                    "source": "Source",
                    "tent": "TENT",
                    "ours_reset": "Ours + reset",
                    "ours_no_reset": "Ours no reset",
                }
            ),
            "Preq. Acc.": pct(regime["average_stream_accuracy"]).map(lambda x: f"{x:.2f}"),
            "Commit %": pct(regime["commit_ratio"]).map(lambda x: f"{x:.2f}"),
            "Reset %": pct(regime["reset_ratio"]).map(lambda x: f"{x:.2f}"),
            "Harmful %": pct(regime["harmful_update_rate"]).map(lambda x: f"{x:.2f}"),
        }
    )
    save_frame(regime_display, tables_root / "cifar10c_regime_switch_table.csv", tables_root / "cifar10c_regime_switch_table.tex")


def build_spurious_tables(outputs_root: Path, processed_root: Path, tables_root: Path) -> None:
    waterbirds = pd.read_csv(outputs_root / "raw" / "waterbirds" / "spurious_upgrade_main" / "summary.csv")
    waterbirds["dataset"] = "Waterbirds"
    celeba = pd.read_csv(outputs_root / "raw" / "celeba" / "spurious_upgrade_main" / "summary.csv")
    celeba["dataset"] = "CelebA"
    combined = pd.concat([waterbirds, celeba], ignore_index=True)
    combined = combined.sort_values(["dataset", "method"], key=lambda s: s.map(METHOD_ORDER) if s.name == "method" else s)
    combined.to_csv(processed_root / "spurious_main_summary.csv", index=False)

    display = pd.DataFrame(
        {
            "Dataset": combined["dataset"],
            "Method": combined["method"].map(METHOD_LABELS),
            "Preq. Acc.": pct(combined["average_stream_accuracy"]).map(lambda x: f"{x:.2f}"),
            "Worst-Group Acc.": pct(combined["worst_group_accuracy"]).map(lambda x: f"{x:.2f}"),
            "Commit %": pct(combined["commit_ratio"]).map(lambda x: f"{x:.2f}"),
            "Harmful %": pct(combined["harmful_update_rate"]).map(lambda x: f"{x:.2f}"),
        }
    )
    save_frame(display, tables_root / "spurious_main_table.csv", tables_root / "spurious_main_table.tex")

    budget_rows = []
    for dataset_name in ["waterbirds", "celeba"]:
        frame = pd.read_csv(outputs_root / "raw" / dataset_name / "budget_matched_upgrade_main" / "summary.csv")
        frame["dataset"] = "Waterbirds" if dataset_name == "waterbirds" else "CelebA"
        budget_rows.append(frame)
    budget = pd.concat(budget_rows, ignore_index=True).sort_values(["dataset", "method"], key=lambda s: s.map(METHOD_ORDER) if s.name == "method" else s)
    budget.to_csv(processed_root / "spurious_budget_summary.csv", index=False)
    budget_display = pd.DataFrame(
        {
            "Dataset": budget["dataset"],
            "Method": budget["method"].map(METHOD_LABELS),
            "Preq. Acc.": pct(budget["average_stream_accuracy"]).map(lambda x: f"{x:.2f}"),
            "Worst-Group Acc.": pct(budget["worst_group_accuracy"]).map(lambda x: f"{x:.2f}"),
            "Commit %": pct(budget["commit_ratio"]).map(lambda x: f"{x:.2f}"),
        }
    )
    save_frame(budget_display, tables_root / "spurious_budget_table.csv", tables_root / "spurious_budget_table.tex")


def build_mechanism_tables(outputs_root: Path, processed_root: Path, tables_root: Path) -> None:
    cifar = pd.read_csv(outputs_root / "processed" / "upgrade" / "cifar10c_ours_mechanisms.csv")
    waterbirds = pd.read_csv(outputs_root / "processed" / "upgrade" / "waterbirds_ours_mechanisms.csv")
    celeba = pd.read_csv(outputs_root / "processed" / "upgrade" / "celeba_ours_mechanisms.csv")

    mechanism_rows = []
    for stream_name, grouped in cifar.groupby("stream_name"):
        entry = grouped.mean(numeric_only=True)
        for score_key, score_label in SCORE_LABELS.items():
            mechanism_rows.append(
                {
                    "Dataset": f"CIFAR-10-C {stream_name.title()}",
                    "Score": score_label,
                    "Spearman": float(entry[f"{score_key}_spearman"]),
                    "AUROC": float(entry[f"{score_key}_beneficial_harmful_auroc"]),
                }
            )
    for dataset_name, frame in [("Waterbirds", waterbirds), ("CelebA", celeba)]:
        entry = frame.iloc[0]
        for score_key, score_label in SCORE_LABELS.items():
            mechanism_rows.append(
                {
                    "Dataset": dataset_name,
                    "Score": score_label,
                    "Spearman": float(entry[f"{score_key}_spearman"]),
                    "AUROC": float(entry[f"{score_key}_beneficial_harmful_auroc"]),
                }
            )
    mechanism = pd.DataFrame(mechanism_rows)
    mechanism.to_csv(processed_root / "mechanism_summary.csv", index=False)
    mechanism_display = mechanism.copy()
    mechanism_display["Spearman"] = mechanism_display["Spearman"].map(lambda x: f"{x:.3f}")
    mechanism_display["AUROC"] = mechanism_display["AUROC"].map(lambda x: f"{x:.3f}")
    save_frame(mechanism_display, tables_root / "mechanism_table.csv", tables_root / "mechanism_table.tex")

    oracle_rows = []
    for dataset_label, path, group_cols in [
        ("CIFAR-10-C", outputs_root / "processed" / "upgrade" / "cifar10c_method_mechanisms.csv", ["stream_name", "method"]),
        ("Waterbirds", outputs_root / "processed" / "upgrade" / "waterbirds_method_mechanisms.csv", ["method"]),
        ("CelebA", outputs_root / "processed" / "upgrade" / "celeba_method_mechanisms.csv", ["method"]),
    ]:
        frame = pd.read_csv(path)
        frame = frame[frame["method"] != "source"].copy()
        grouped = frame.groupby(group_cols).mean(numeric_only=True).reset_index()
        for _, row in grouped.iterrows():
            dataset_name = dataset_label if "stream_name" not in row.index else f"{dataset_label} {str(row['stream_name']).title()}"
            oracle_rows.append(
                {
                    "Dataset": dataset_name,
                    "Method": METHOD_LABELS.get(str(row["method"]), str(row["method"])),
                    "Avg Oracle Regret": float(row["avg_oracle_regret"]),
                }
            )
    oracle = pd.DataFrame(oracle_rows)
    oracle.to_csv(processed_root / "oracle_regret_summary.csv", index=False)
    oracle_display = oracle.copy()
    oracle_display["Avg Oracle Regret"] = oracle_display["Avg Oracle Regret"].map(lambda x: f"{x:.4f}")
    save_frame(oracle_display, tables_root / "oracle_regret_table.csv", tables_root / "oracle_regret_table.tex")


def build_compute_table(outputs_root: Path, processed_root: Path, tables_root: Path) -> None:
    frame = pd.read_csv(processed_root / "source_model_summary.csv")
    compute = (
        frame.groupby("dataset")
        .agg(
            seeds=("seed", "count"),
            runtime_sec_mean=("runtime_sec", "mean"),
            peak_memory_mb_mean=("peak_memory_mb", "mean"),
        )
        .reset_index()
    )
    compute["dataset"] = compute["dataset"].map(DATASET_LABELS)
    compute.to_csv(processed_root / "compute_summary.csv", index=False)
    display = pd.DataFrame(
        {
            "Dataset": compute["dataset"],
            "Seeds": compute["seeds"],
            "Mean Runtime (s)": compute["runtime_sec_mean"].map(lambda x: f"{x:.1f}"),
            "Mean Peak Mem. (MB)": compute["peak_memory_mb_mean"].map(lambda x: f"{x:.1f}"),
        }
    )
    save_frame(display, tables_root / "compute_table.csv", tables_root / "compute_table.tex")


def main() -> None:
    args = parse_args()
    outputs_root = ROOT / args.outputs_root
    processed_root = ensure_dir(outputs_root / "processed")
    ensure_dir(processed_root / "upgrade")
    tables_root = ensure_dir(outputs_root / "tables")

    build_source_table(outputs_root, processed_root, tables_root)
    build_colored_tables(outputs_root, processed_root, tables_root)
    build_cifar_tables(outputs_root, processed_root, tables_root)
    build_spurious_tables(outputs_root, processed_root, tables_root)
    build_mechanism_tables(outputs_root, processed_root, tables_root)
    build_compute_table(outputs_root, processed_root, tables_root)


if __name__ == "__main__":
    main()
