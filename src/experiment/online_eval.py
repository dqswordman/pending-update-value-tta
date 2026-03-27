from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from src.methods.online_adapters import OnlineTTAMethod, entropy_mean


def _accuracy(probs: torch.Tensor, labels: torch.Tensor) -> float:
    return float((probs.argmax(dim=1) == labels.cpu()).float().mean().item())


def _group_accuracy(correct: np.ndarray, group_ids: np.ndarray) -> dict[int, float]:
    result = {}
    for group in sorted(np.unique(group_ids)):
        mask = group_ids == group
        result[int(group)] = float(correct[mask].mean()) if mask.any() else float("nan")
    return result


def run_prequential_stream(
    method: OnlineTTAMethod,
    stream_batches,
    *,
    compute_same_batch: bool = True,
) -> tuple[dict, pd.DataFrame]:
    rows: list[dict] = []
    total_correct = 0
    total_seen = 0
    commit_count = 0
    harmful_count = 0
    beneficial_commits = 0
    beneficial_opportunities = 0
    group_correct: dict[int, list[int]] = defaultdict(list)

    for batch in stream_batches:
        images = batch.images
        labels = batch.labels
        pre_probs = method.predict(images)
        analysis = method.analyze_candidate(images, labels)
        action = method.adapt_on_batch(images)
        post_probs = method.predict(images) if compute_same_batch else pre_probs

        pre_predictions = pre_probs.argmax(dim=1).numpy()
        correct = (pre_predictions == labels.cpu().numpy()).astype(np.int64)
        total_correct += int(correct.sum())
        total_seen += len(labels)

        if batch.group_ids is not None:
            groups = batch.group_ids.cpu().numpy()
            for group_id, correct_bit in zip(groups, correct):
                group_correct[int(group_id)].append(int(correct_bit))

        committed = int(action.get("committed", 0))
        commit_count += committed
        harmful_count += int(committed and analysis.true_holdout_gain < 0.0)
        beneficial_commits += int(committed and analysis.true_holdout_gain > 0.0)
        beneficial_opportunities += int(analysis.true_holdout_gain > 0.0)

        rows.append(
            {
                **batch.metadata,
                "method": method.method_name,
                "prequential_accuracy": _accuracy(pre_probs, labels),
                "prequential_error": 1.0 - _accuracy(pre_probs, labels),
                "same_batch_post_accuracy": _accuracy(post_probs, labels),
                "batch_entropy": entropy_mean(pre_probs),
                "batch_max_prob": float(pre_probs.max(dim=1).values.mean().item()),
                "action": action.get("action", "skip"),
                "committed": committed,
                "reset": int(action.get("reset", 0)),
                "selected_fraction": float(action.get("selected_fraction", 0.0)),
                "proxy_value": float(action.get("proxy_value", analysis.proxy_value)),
                "predicted_value_name": analysis.predicted_value_name,
                "true_holdout_gain": float(analysis.true_holdout_gain),
                "beneficial": int(analysis.true_holdout_gain > 0.0),
                "harmful": int(analysis.true_holdout_gain < 0.0),
                "current_entropy": float(analysis.current_entropy),
                "current_max_prob": float(analysis.current_max_prob),
                "consistency_gain": float(analysis.consistency_gain),
                "entropy_drop": float(analysis.entropy_drop),
                "anchor_drift_penalty": float(analysis.anchor_drift_penalty),
            }
        )

    frame = pd.DataFrame(rows)
    summary = {
        "method": method.method_name,
        "average_stream_accuracy": float(total_correct / total_seen) if total_seen else 0.0,
        "cumulative_error": int(total_seen - total_correct),
        "average_stream_error": float(1.0 - (total_correct / total_seen)) if total_seen else 0.0,
        "commit_ratio": float(commit_count / len(frame)) if len(frame) else 0.0,
        "harmful_update_rate": float(harmful_count / commit_count) if commit_count else 0.0,
        "beneficial_update_precision": float(beneficial_commits / commit_count) if commit_count else 0.0,
        "beneficial_update_recall": float(beneficial_commits / beneficial_opportunities) if beneficial_opportunities else 0.0,
        "num_batches": int(len(frame)),
        "num_commits": int(commit_count),
    }
    if group_correct:
        group_acc = {group: float(np.mean(bits)) for group, bits in group_correct.items()}
        summary["worst_group_accuracy"] = float(min(group_acc.values()))
        for group, accuracy in sorted(group_acc.items()):
            summary[f"group_{group}_accuracy"] = accuracy
    return summary, frame
