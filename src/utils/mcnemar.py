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