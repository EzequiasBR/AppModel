from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def log_loss_binary(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-8) -> float:
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.asarray(y_prob, dtype=float).reshape(-1)
    p = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.asarray(y_prob, dtype=float).reshape(-1)
    return float(np.mean((p - y) ** 2))


def auc_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.asarray(y_prob, dtype=float).reshape(-1)
    try:
        return float(roc_auc_score(y, p))
    except Exception:
        return float("nan")


def hits_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> int:
    y = np.asarray(y_true, dtype=float).reshape(-1)
    s = np.asarray(y_score, dtype=float).reshape(-1)
    k = int(max(1, min(int(k), y.size)))
    idx = np.argsort(s)[-k:]
    return int(np.sum(y[idx] > 0.5))

