from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


SCORE_COLUMNS = {
    "proxy_value": "proxy_value",
    "current_entropy": "current_entropy",
    "uncertainty_from_maxprob": "uncertainty_from_maxprob",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate batch-level mechanism statistics from adaptation runs.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--group-cols", nargs="*", default=["method"])
    parser.add_argument("--filter-method", default=None)
    return parser.parse_args()


def safe_corr(frame: pd.DataFrame, a: str, b: str, method: str) -> float:
    if frame[a].nunique() <= 1 or frame[b].nunique() <= 1:
        return float("nan")
    return float(frame[a].corr(frame[b], method=method))


def binary_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    positives = int(labels.sum())
    negatives = int(len(labels) - positives)
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = pd.Series(scores).rank(method="average").to_numpy(dtype=np.float64)
    sum_ranks_pos = float(ranks[labels == 1].sum())
    return float((sum_ranks_pos - positives * (positives + 1) / 2.0) / (positives * negatives))


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(Path(args.input))
    if args.filter_method:
        frame = frame[frame["method"] == args.filter_method].copy()

    if "current_max_prob" not in frame.columns:
        raise KeyError("Expected current_max_prob in batch metrics.")
    frame["uncertainty_from_maxprob"] = 1.0 - frame["current_max_prob"]
    frame["oracle_positive_gain"] = frame["true_holdout_gain"].clip(lower=0.0)
    frame["chosen_gain"] = frame["committed"] * frame["true_holdout_gain"]
    frame["oracle_regret"] = frame["oracle_positive_gain"] - frame["chosen_gain"]

    rows = []
    for key, group in frame.groupby(args.group_cols, dropna=False):
        key_tuple = key if isinstance(key, tuple) else (key,)
        row = dict(zip(args.group_cols, key_tuple))
        nonzero = group[group["true_holdout_gain"] != 0.0].copy()
        beneficial_mask = (nonzero["true_holdout_gain"] > 0.0).to_numpy(dtype=np.int64)
        harmful_mask = (nonzero["true_holdout_gain"] < 0.0).to_numpy(dtype=np.int64)

        row.update(
            {
                "num_batches": int(len(group)),
                "commit_ratio": float(group["committed"].mean()),
                "beneficial_rate": float((group["true_holdout_gain"] > 0.0).mean()),
                "harmful_rate": float((group["true_holdout_gain"] < 0.0).mean()),
                "mean_true_gain": float(group["true_holdout_gain"].mean()),
                "mean_positive_gain": float(group.loc[group["true_holdout_gain"] > 0.0, "true_holdout_gain"].mean()) if (group["true_holdout_gain"] > 0.0).any() else float("nan"),
                "mean_negative_gain": float(group.loc[group["true_holdout_gain"] < 0.0, "true_holdout_gain"].mean()) if (group["true_holdout_gain"] < 0.0).any() else float("nan"),
                "avg_oracle_regret": float(group["oracle_regret"].mean()),
                "total_oracle_regret": float(group["oracle_regret"].sum()),
            }
        )
        for score_name, column in SCORE_COLUMNS.items():
            row[f"{score_name}_pearson"] = safe_corr(group, column, "true_holdout_gain", "pearson")
            row[f"{score_name}_spearman"] = safe_corr(group, column, "true_holdout_gain", "spearman")
            if len(nonzero) > 0:
                scores = nonzero[column].to_numpy(dtype=np.float64)
                row[f"{score_name}_beneficial_harmful_auroc"] = binary_auc(scores, beneficial_mask)
                row[f"{score_name}_harmful_beneficial_auroc"] = binary_auc(-scores, harmful_mask)
            else:
                row[f"{score_name}_beneficial_harmful_auroc"] = float("nan")
                row[f"{score_name}_harmful_beneficial_auroc"] = float("nan")
        rows.append(row)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print({"output": str(output), "rows": len(rows)})


if __name__ == "__main__":
    main()
