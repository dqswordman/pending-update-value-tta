from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.io import ensure_dir

METHOD_ORDER = ["source", "tent", "eata", "deyo", "come", "ours"]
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
METHOD_COLORS = {
    "source": "#4D4D4D",
    "tent": "#1F77B4",
    "eata": "#2CA02C",
    "deyo": "#FF7F0E",
    "come": "#8C564B",
    "ours": "#C62828",
    "entropy_gate": "#5E81AC",
    "maxprob_gate": "#4C956C",
    "random_gate": "#8D99AE",
}
METHOD_HATCHES = {
    "source": "",
    "tent": "//",
    "eata": "\\\\",
    "deyo": "xx",
    "come": "..",
    "ours": "++",
    "entropy_gate": "//",
    "maxprob_gate": "xx",
    "random_gate": "oo",
}
METHOD_MARKERS = {
    "source": "o",
    "tent": "s",
    "eata": "^",
    "deyo": "D",
    "come": "P",
    "ours": "X",
}
SCORE_COLORS = {
    "Proxy": "#C62828",
    "Entropy": "#5E81AC",
    "1 - MaxProb": "#4C956C",
}
SCORE_HATCHES = {
    "Proxy": "",
    "Entropy": "//",
    "1 - MaxProb": "xx",
}
VARIANT_COLORS = {
    "ours_full": "#C62828",
    "ours_no_consistency": "#D95F02",
    "ours_no_entropy": "#7570B3",
    "ours_no_anchor": "#1B9E77",
    "entropy_only": "#5E81AC",
    "maxprob_only": "#4C956C",
    "random_budget": "#8D99AE",
}
VARIANT_HATCHES = {
    "ours_full": "",
    "ours_no_consistency": "//",
    "ours_no_entropy": "\\\\",
    "ours_no_anchor": "xx",
    "entropy_only": "..",
    "maxprob_only": "oo",
    "random_budget": "++",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate upgraded figures for the action-centric TTA paper.")
    parser.add_argument("--outputs-root", default="outputs")
    return parser.parse_args()


def save_figure(fig: plt.Figure, path_root: Path) -> None:
    fig.tight_layout()
    fig.savefig(path_root.with_suffix(".png"), dpi=450, bbox_inches="tight", facecolor="white")
    fig.savefig(path_root.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def draw_method_bars(
    ax: plt.Axes,
    order: list[str],
    values: list[float],
    errors: Optional[list[float]],
    ylabel: str,
    ylim: Optional[tuple[float, float]] = None,
) -> None:
    positions = list(range(len(order)))
    bars = ax.bar(
        positions,
        values,
        color=[METHOD_COLORS[name] for name in order],
        edgecolor="black",
        linewidth=1.0,
    )
    for bar, name in zip(bars, order):
        bar.set_hatch(METHOD_HATCHES.get(name, ""))
    if errors is not None:
        ax.errorbar(
            positions,
            values,
            yerr=errors,
            fmt="none",
            ecolor="black",
            elinewidth=1.1,
            capsize=3,
            zorder=3,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels([METHOD_LABELS[name] for name in order], rotation=22, ha="right")
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)


def draw_variant_bars(
    ax: plt.Axes,
    order: list[str],
    labels: dict[str, str],
    values: list[float],
    ylabel: str,
) -> None:
    positions = list(range(len(order)))
    bars = ax.bar(
        positions,
        values,
        color=[VARIANT_COLORS[name] for name in order],
        edgecolor="black",
        linewidth=1.0,
    )
    for bar, name in zip(bars, order):
        bar.set_hatch(VARIANT_HATCHES.get(name, ""))
    ax.set_xticks(positions)
    ax.set_xticklabels([labels[name] for name in order], rotation=24, ha="right")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)


def plot_colored_separation(outputs_root: Path, figures_root: Path) -> None:
    fixed = pd.read_csv(outputs_root / "raw" / "colored_mnist" / "separation_onestep_seed0_20260326" / "fixed_source_separation.csv")
    fixed["Regime"] = fixed["regime_id"].map({0: "Regime A", 1: "Regime B"})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    sns.boxplot(data=fixed, x="Regime", y="current_entropy", hue="Regime", ax=axes[0], palette=["#9ECAE1", "#FDD0A2"], width=0.55, legend=False)
    sns.stripplot(data=fixed, x="Regime", y="current_entropy", ax=axes[0], color="black", size=2.3, alpha=0.30)
    axes[0].set_title("Matched Current Entropy")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Current Entropy")

    sns.boxplot(data=fixed, x="Regime", y="true_holdout_gain", hue="Regime", ax=axes[1], palette=["#9ECAE1", "#FDD0A2"], width=0.55, legend=False)
    sns.stripplot(data=fixed, x="Regime", y="true_holdout_gain", ax=axes[1], color="black", size=2.3, alpha=0.30)
    axes[1].axhline(0.0, color="#444444", linewidth=1.0, linestyle="--")
    axes[1].set_title("Opposite One-Step Update Value")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("True Holdout Gain")
    save_figure(fig, figures_root / "colored_mnist_separation")


def plot_colored_robustness(outputs_root: Path, figures_root: Path) -> None:
    robustness = pd.read_csv(outputs_root / "processed" / "colored_mnist_robustness_summary.csv")
    fig, ax = plt.subplots(1, 1, figsize=(10.8, 4.6))
    positions = range(len(robustness))
    ax.scatter(positions, robustness["Gain A"], color="#1F77B4", s=60, label="Regime A")
    ax.scatter(positions, robustness["Gain B"], color="#D95F02", s=60, label="Regime B")
    for x, (_, row) in zip(positions, robustness.iterrows()):
        ax.plot([x, x], [row["Gain A"], row["Gain B"]], color="#777777", linewidth=1.3, alpha=0.9)
        ax.text(x, max(row["Gain A"], row["Gain B"]) + 0.002, row["Sign Flip"], ha="center", va="bottom", fontsize=8)
    ax.axhline(0.0, color="#444444", linewidth=1.0, linestyle="--")
    ax.set_xticks(list(positions))
    ax.set_xticklabels(robustness["Run"], rotation=25, ha="right")
    ax.set_ylabel("Mean True Gain")
    ax.set_title("Synthetic Separation Across Seeds and Operators")
    ax.legend(loc="upper right", frameon=True)
    save_figure(fig, figures_root / "colored_mnist_robustness")


def plot_cifar_main(outputs_root: Path, figures_root: Path) -> None:
    summary = pd.read_csv(outputs_root / "processed" / "cifar10c_protocol_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.4))

    for axis, stream in zip(axes[:2], ["mixed", "drifting"]):
        subset = summary[summary["stream_name"] == stream].copy()
        subset["method"] = pd.Categorical(subset["method"], METHOD_ORDER)
        subset = subset.sort_values("method")
        draw_method_bars(
            axis,
            METHOD_ORDER,
            subset["preq_mean"].tolist(),
            subset["preq_std"].fillna(0.0).tolist(),
            "Accuracy",
            ylim=(0.55 if stream == "mixed" else 0.62, 0.80),
        )
        axis.scatter(range(len(subset)), subset["same_batch_mean"], color="white", edgecolors="black", s=42, zorder=4)
        axis.set_title(f"CIFAR-10-C {stream.title()}")
        axis.set_xlabel("")
        axis.text(0.02, 0.97, "hatch/color: method\nwhite dot: same-batch", transform=axis.transAxes, va="top", ha="left", fontsize=8)

    scatter = summary.copy()
    for stream in ["mixed", "drifting"]:
        subset = scatter[scatter["stream_name"] == stream]
        face = "white" if stream == "mixed" else "black"
        for _, row in subset.iterrows():
            axes[2].scatter(
                row["commit_mean"],
                row["harmful_mean"],
                s=105,
                marker=METHOD_MARKERS[row["method"]],
                facecolors=face,
                edgecolors="black",
                linewidths=1.2,
                zorder=3,
            )
    axes[2].set_title("Commit Density vs Harmful Rate")
    axes[2].set_xlabel("Commit Ratio")
    axes[2].set_ylabel("Harmful Update Rate")
    axes[2].set_xlim(-0.02, 1.05)
    axes[2].set_ylim(-0.01, 0.35)
    axes[2].grid(axis="both", linestyle="--", alpha=0.45)
    method_handles = [
        Line2D([0], [0], marker=METHOD_MARKERS[name], linestyle="None", color="black", markerfacecolor="white", markersize=7, label=METHOD_LABELS[name])
        for name in METHOD_ORDER
    ]
    stream_handles = [
        Line2D([0], [0], marker="o", linestyle="None", color="black", markerfacecolor="white", markersize=7, label="Mixed"),
        Line2D([0], [0], marker="o", linestyle="None", color="black", markerfacecolor="black", markersize=7, label="Drifting"),
    ]
    method_legend = axes[2].legend(handles=method_handles, title="Method", loc="upper left", fontsize=8, title_fontsize=9, frameon=True)
    axes[2].add_artist(method_legend)
    axes[2].legend(handles=stream_handles, title="Stream", loc="lower right", fontsize=8, title_fontsize=9, frameon=True)
    save_figure(fig, figures_root / "cifar10c_main")


def plot_cifar_budget(outputs_root: Path, figures_root: Path) -> None:
    summary = pd.read_csv(outputs_root / "processed" / "cifar10c_budget_summary.csv")
    method_order = ["ours", "entropy_gate", "maxprob_gate", "random_gate"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0), sharey=False)
    for axis, stream in zip(axes, ["mixed", "drifting"]):
        subset = summary[summary["stream_name"] == stream].copy()
        subset["method"] = pd.Categorical(subset["method"], method_order)
        subset = subset.sort_values("method")
        draw_method_bars(
            axis,
            method_order,
            subset["preq_mean"].tolist(),
            subset["preq_std"].fillna(0.0).tolist(),
            "Accuracy",
        )
        axis.set_title(f"{stream.title()} Budget-Matched")
        axis.set_xlabel("")
    save_figure(fig, figures_root / "cifar10c_budget")


def plot_cifar_protocol_gap(outputs_root: Path, figures_root: Path) -> None:
    summary = pd.read_csv(outputs_root / "processed" / "cifar10c_protocol_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), sharey=True)
    for axis, stream in zip(axes, ["mixed", "drifting"]):
        subset = summary[summary["stream_name"] == stream].copy()
        subset["method"] = pd.Categorical(subset["method"], METHOD_ORDER)
        subset = subset.sort_values("method")
        for x, (_, row) in enumerate(subset.iterrows()):
            axis.plot([x, x], [row["preq_mean"], row["same_batch_mean"]], color="#666666", linewidth=1.4)
            axis.scatter(x, row["preq_mean"], s=55, color=METHOD_COLORS[row["method"]], zorder=3)
            axis.scatter(x, row["same_batch_mean"], s=55, facecolors="white", edgecolors=METHOD_COLORS[row["method"]], linewidth=1.5, zorder=3)
        axis.set_title(stream.title())
        axis.set_xticks(range(len(subset)))
        axis.set_xticklabels([METHOD_LABELS[name] for name in METHOD_ORDER], rotation=25, ha="right")
        axis.set_ylabel("Accuracy")
    save_figure(fig, figures_root / "cifar10c_protocol_gap")


def plot_cifar_ablation(outputs_root: Path, figures_root: Path) -> None:
    summary = pd.read_csv(outputs_root / "processed" / "cifar10c_ablation_summary.csv")
    variant_order = ["ours_full", "ours_no_consistency", "ours_no_entropy", "ours_no_anchor", "entropy_only", "maxprob_only", "random_budget"]
    variant_labels = {
        "ours_full": "Ours",
        "ours_no_consistency": "w/o cons.",
        "ours_no_entropy": "w/o ent.",
        "ours_no_anchor": "w/o anchor",
        "entropy_only": "Entropy",
        "maxprob_only": "MaxProb",
        "random_budget": "Random",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.2))
    for axis, stream in zip(axes, ["mixed", "drifting"]):
        subset = summary[summary["stream_name"] == stream].copy()
        subset["variant"] = pd.Categorical(subset["variant"], variant_order)
        subset = subset.sort_values("variant")
        draw_variant_bars(
            axis,
            variant_order,
            variant_labels,
            subset["average_stream_accuracy"].tolist(),
            "Prequential Accuracy",
        )
        axis.set_title(f"{stream.title()} ablations")
        axis.set_xlabel("")
    save_figure(fig, figures_root / "cifar10c_ablation")


def plot_spurious_main(outputs_root: Path, figures_root: Path) -> None:
    summary = pd.read_csv(outputs_root / "processed" / "spurious_main_summary.csv")
    datasets = ["Waterbirds", "CelebA"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.4), sharex="col")
    for row_idx, dataset in enumerate(datasets):
        subset = summary[summary["dataset"] == dataset].copy()
        subset["method"] = pd.Categorical(subset["method"], METHOD_ORDER)
        subset = subset.sort_values("method")
        draw_method_bars(
            axes[row_idx, 0],
            METHOD_ORDER,
            subset["average_stream_accuracy"].tolist(),
            None,
            "Accuracy",
        )
        draw_method_bars(
            axes[row_idx, 1],
            METHOD_ORDER,
            subset["worst_group_accuracy"].tolist(),
            None,
            "Accuracy",
        )
        axes[row_idx, 0].set_title(f"{dataset} Average Accuracy")
        axes[row_idx, 1].set_title(f"{dataset} Worst-Group Accuracy")
        for axis in axes[row_idx]:
            axis.set_xlabel("")
    save_figure(fig, figures_root / "spurious_main")


def plot_mechanism(outputs_root: Path, figures_root: Path) -> None:
    summary = pd.read_csv(outputs_root / "processed" / "mechanism_summary.csv")
    score_order = ["Proxy", "Entropy", "1 - MaxProb"]
    datasets = ["CIFAR-10-C Mixed", "CIFAR-10-C Drifting", "Waterbirds", "CelebA"]
    dataset_labels = ["CIFAR-10-C\nMixed", "CIFAR-10-C\nDrifting", "Waterbirds", "CelebA"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    x_positions = list(range(len(datasets)))
    width = 0.24
    offsets = [-width, 0.0, width]
    for axis, metric in zip(axes, ["AUROC", "Spearman"]):
        for offset, score in zip(offsets, score_order):
            values = [
                float(summary[(summary["Dataset"] == dataset) & (summary["Score"] == score)][metric].iloc[0])
                for dataset in datasets
            ]
            bars = axis.bar(
                [x + offset for x in x_positions],
                values,
                width=width,
                label=score,
                color=SCORE_COLORS[score],
                edgecolor="black",
                linewidth=1.0,
            )
            for bar in bars:
                bar.set_hatch(SCORE_HATCHES[score])
        axis.set_xlabel("")
        axis.set_xticks(x_positions)
        axis.set_xticklabels(dataset_labels)
        axis.set_title(f"{metric} vs True One-Step Gain")
        axis.grid(axis="y", linestyle="--", alpha=0.45)
        axis.set_axisbelow(True)
    axes[0].legend(loc="upper right", frameon=True, fontsize=8)
    save_figure(fig, figures_root / "mechanism_auroc")


def plot_regime_switch(outputs_root: Path, figures_root: Path) -> None:
    frame = pd.read_csv(outputs_root / "raw" / "cifar10c" / "regime_switch_reset_20260326" / "all_batches.csv")
    fig, ax = plt.subplots(1, 1, figsize=(11.8, 4.2))
    palette = {
        "source": METHOD_COLORS["source"],
        "tent": METHOD_COLORS["tent"],
        "ours_reset": METHOD_COLORS["ours"],
        "ours_no_reset": "#B56576",
    }
    labels = {
        "source": "Source",
        "tent": "TENT",
        "ours_reset": "Ours + reset",
        "ours_no_reset": "Ours no reset",
    }
    for variant, subset in frame.groupby("variant"):
        ax.plot(subset["batch_index"], subset["prequential_accuracy"], marker="o", markersize=3, linewidth=1.6, color=palette[variant], label=labels[variant])
    regimes = frame[frame["variant"] == "source"][["batch_index", "regime_index"]].drop_duplicates().sort_values("batch_index")
    for regime_index, subset in regimes.groupby("regime_index"):
        start = subset["batch_index"].min() - 0.5
        end = subset["batch_index"].max() + 0.5
        if regime_index % 2 == 1:
            ax.axvspan(start, end, color="#EEEEEE", alpha=0.6, linewidth=0)
    ax.set_xlabel("Batch Index")
    ax.set_ylabel("Prequential Accuracy")
    ax.set_title("Abrupt Regime-Switch Stream")
    ax.legend(loc="lower right", frameon=True)
    save_figure(fig, figures_root / "regime_switch_reset")


def main() -> None:
    args = parse_args()
    outputs_root = ROOT / args.outputs_root
    figures_root = ensure_dir(outputs_root / "figures")
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.18)
    plt.rcParams["hatch.linewidth"] = 0.9
    plt.rcParams["axes.linewidth"] = 0.9

    plot_colored_separation(outputs_root, figures_root)
    plot_colored_robustness(outputs_root, figures_root)
    plot_cifar_main(outputs_root, figures_root)
    plot_cifar_budget(outputs_root, figures_root)
    plot_cifar_protocol_gap(outputs_root, figures_root)
    plot_cifar_ablation(outputs_root, figures_root)
    plot_spurious_main(outputs_root, figures_root)
    plot_mechanism(outputs_root, figures_root)
    plot_regime_switch(outputs_root, figures_root)


if __name__ == "__main__":
    main()
