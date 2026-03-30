from __future__ import annotations

import numpy as np


def normalize_windows(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Apply per-window z-score normalization.
    """
    if X.ndim != 2:
        raise ValueError(f"Expected X with shape (n_samples, window_len), got {X.shape}")

    X = X.astype(np.float32, copy=False)
    means = X.mean(axis=1, keepdims=True)
    stds = X.std(axis=1, keepdims=True)
    return (X - means) / (stds + eps)


def summarize_window_stats(name: str, X: np.ndarray) -> str:
    """
    Return compact summary string for global mean/std and per-window mean/std trends.
    """
    if X.size == 0:
        return f"{name}: empty array"

    global_mean = float(X.mean())
    global_std = float(X.std())
    per_window_means = X.mean(axis=1)
    per_window_stds = X.std(axis=1)

    return (
        f"{name}: global_mean={global_mean:.5f}, global_std={global_std:.5f}, "
        f"window_mean_avg={float(per_window_means.mean()):.5f}, "
        f"window_std_avg={float(per_window_stds.mean()):.5f}"
    )
