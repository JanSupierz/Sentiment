import numpy as np

from scipy.optimize import brentq
from scipy.stats import norm

def _tango_z_stat(n: int, b: int, c: int, delta: float) -> float:
    """
    Restricted-MLE score statistic (Nam 1997 / Tango 1998) for H0: p10 - p01 = delta.
    b = base right & cand wrong; c = base wrong & cand right.
    """
    d_hat = (b - c) / n
    a_coef = 2.0 * n
    b_coef = 2.0 * n * delta - b * (1.0 + delta) - c * (1.0 - delta)
    c_coef = -c * delta * (1.0 - delta)

    disc = max(0.0, b_coef * b_coef - 4.0 * a_coef * c_coef)
    p01_tilde = (-b_coef + np.sqrt(disc)) / (2.0 * a_coef)

    var_h0 = (2.0 * p01_tilde + delta * (1.0 - delta)) / n
    if var_h0 <= 0.0:
        return 0.0 if d_hat == delta else float(np.sign(d_hat - delta) * np.inf)
    return float((d_hat - delta) / np.sqrt(var_h0))


def _tango_loss_ucb(n: int, b: int, c: int, alpha: float = 0.05) -> float:
    """
    One-sided (1 - alpha) upper confidence bound on accuracy loss Acc(0) - Acc(Z),
    obtained by inverting Tango's score test.
    """
    target = -norm.ppf(1.0 - alpha)
    d_hat = (b - c) / n
    lo = max(-1.0 + 1e-9, d_hat)
    hi = 1.0 - 1e-9

    if _tango_z_stat(n, b, c, hi) >= target:
        return 1.0
    if _tango_z_stat(n, b, c, lo) <= target:
        return lo
    return float(brentq(lambda d: _tango_z_stat(n, b, c, d) - target, lo, hi, xtol=1e-9))


def tango_noninferiority_test(
    y_true: np.ndarray,
    base_probs: np.ndarray,
    cand_probs: np.ndarray,
    delta: float = 0.005,
    alpha: float = 0.05,
) -> dict:
    """
    One-sided paired non-inferiority score test (Nam 1997 / Tango 1998).

    H0: Acc(Z=0) - Acc(Z) >= delta  (pruning is UNSAFE)
    H1: Acc(Z=0) - Acc(Z) <  delta  (pruning is SAFE within margin delta)
    """
    if not (0.0 < delta < 1.0):
        raise ValueError(f"Non-inferiority margin delta must be in (0, 1), got {delta}")

    base_correct = (base_probs > 0.5).astype(int) == y_true
    cand_correct = (cand_probs > 0.5).astype(int) == y_true

    n = len(y_true)
    b = int(np.sum(base_correct & ~cand_correct))  # Z=0 right, Z wrong
    c = int(np.sum(~base_correct & cand_correct))  # Z=0 wrong, Z right

    d_hat = (b - c) / n  # observed accuracy drop: Acc(0) - Acc(Z)
    z_stat = _tango_z_stat(n, b, c, delta)
    p_value = float(norm.cdf(z_stat))
    ucb_loss = _tango_loss_ucb(n, b, c, alpha=alpha)

    return {
        "acc_change": -d_hat,  # Acc(Z) - Acc(0); negative = drop
        "ucb_loss": ucb_loss,  # 95% worst-case drop; < delta iff p_ni < alpha
        "z_stat": z_stat,
        "p_ni": p_value,
        "raw_safe": p_value < alpha,
    }