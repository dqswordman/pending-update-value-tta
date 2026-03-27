from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SyntheticConfig:
    n_samples: int = 4000
    feature_shift: float = 0.55
    noise_std: float = 0.9
    candidate_step: float = 0.8


def generate_dual_environment(
    env_sign: int,
    seed: int,
    config: SyntheticConfig,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    labels = rng.randint(0, 2, size=config.n_samples)
    signed = 2 * labels - 1
    x1 = signed + rng.normal(scale=config.noise_std, size=config.n_samples)
    x2 = env_sign * config.feature_shift * signed + rng.normal(scale=config.noise_std, size=config.n_samples)
    features = np.stack([x1, x2], axis=1)
    return features.astype(np.float32), labels.astype(np.int64)


def frozen_weights() -> np.ndarray:
    return np.array([1.0, 0.0], dtype=np.float32)


def zero_bit_candidate(step: float) -> np.ndarray:
    weights = np.array([1.0, step], dtype=np.float32)
    return weights / np.linalg.norm(weights)


def predict_linear(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    logits = features @ weights
    return (logits >= 0.0).astype(np.int64)


def select_queries(
    features: np.ndarray,
    labels: np.ndarray,
    weights_before: np.ndarray,
    weights_after: np.ndarray,
    query_rate: float,
    seed: int,
    feedback_noise: float = 0.0,
) -> dict:
    rng = np.random.RandomState(seed)
    n_queries = int(round(len(labels) * query_rate))
    if n_queries <= 0:
        return {
            "n_queries": 0,
            "delta": 0.0,
            "accept": False,
        }

    margins = np.abs(features @ weights_before)
    query_indices = np.argsort(margins)[:n_queries]
    before = predict_linear(features[query_indices], weights_before) == labels[query_indices]
    after = predict_linear(features[query_indices], weights_after) == labels[query_indices]
    before_bits = before.astype(np.int64)
    after_bits = after.astype(np.int64)

    if feedback_noise > 0:
        before_flip = rng.rand(n_queries) < feedback_noise
        after_flip = rng.rand(n_queries) < feedback_noise
        before_bits = np.where(before_flip, 1 - before_bits, before_bits)
        after_bits = np.where(after_flip, 1 - after_bits, after_bits)

    delta = float(after_bits.mean() - before_bits.mean())
    return {
        "n_queries": n_queries,
        "delta": delta,
        "accept": delta > 0.0,
    }
