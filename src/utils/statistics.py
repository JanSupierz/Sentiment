from scipy.stats import binomtest
import numpy as np

def mcnemar_pvalue(y_true: np.ndarray, probs_a: np.ndarray, probs_b: np.ndarray) -> float:
    """Exact two-sided McNemar test on paired binary predictions."""
    preds_a = (probs_a > 0.5).astype(int)
    preds_b = (probs_b > 0.5).astype(int)

    correct_a = preds_a == y_true
    correct_b = preds_b == y_true

    b = int(np.sum(correct_a & ~correct_b))  # A right, B wrong
    c = int(np.sum(~correct_a & correct_b))  # A wrong, B right
    n = b + c

    if n == 0:
        return 1.0
    return float(binomtest(min(b, c), n=n, p=0.5, alternative="two-sided").pvalue)

def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Adjust p-values for multiple many-to-one comparisons."""
    m = len(p_values)
    if m == 0:
        return []

    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0

    for rank, idx in enumerate(order):
        val = (m - rank) * p_values[idx]
        running_max = max(running_max, val)
        adjusted[idx] = min(1.0, running_max)

    return adjusted.tolist()

import numpy as np


def compute_aurc(y_true: np.ndarray, probs: np.ndarray) -> float:
  """Area Under the Risk-Coverage curve (im niższe, tym lepiej)."""
  preds = (probs > 0.5).astype(int)
  errors = (preds != y_true).astype(float)
  conf = np.maximum(probs, 1.0 - probs)

  order = np.argsort(-conf, kind="mergesort")
  cum_errors = np.cumsum(errors[order])
  risks = cum_errors / np.arange(1, len(y_true) + 1)
  return float(np.mean(risks))


def paired_bootstrap_aurc_pvalue(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> float:
  """Szybki dwustronny sparowany test bootstrapowy dla AURC (pre-sorting)."""
  rng = np.random.default_rng(seed)
  n = len(y_true)

  # Sortujemy raz przed pętlą
  order_a = np.argsort(-np.maximum(probs_a, 1.0 - probs_a), kind="mergesort")
  order_b = np.argsort(-np.maximum(probs_b, 1.0 - probs_b), kind="mergesort")

  err_a = ((probs_a > 0.5).astype(int) != y_true).astype(np.float64)[order_a]
  err_b = ((probs_b > 0.5).astype(int) != y_true).astype(np.float64)[order_b]

  # Wagi harmoniczne: AURC = dot(sorted_errors, weights)
  inv_k = 1.0 / np.arange(1, n + 1, dtype=np.float64)
  weights = np.cumsum(inv_k[::-1])[::-1] / n

  deltas = np.empty(n_resamples, dtype=np.float64)
  for i in range(n_resamples):
    w = np.bincount(rng.integers(0, n, size=n), minlength=n)
    aurc_a = np.dot(np.repeat(err_a, w[order_a]), weights)
    aurc_b = np.dot(np.repeat(err_b, w[order_b]), weights)
    deltas[i] = aurc_a - aurc_b

  p_pos = (np.sum(deltas >= 0) + 1) / (n_resamples + 1)
  p_neg = (np.sum(deltas <= 0) + 1) / (n_resamples + 1)
  return float(min(1.0, 2.0 * min(p_pos, p_neg)))