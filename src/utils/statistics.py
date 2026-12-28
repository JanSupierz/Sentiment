import numpy as np
from scipy.stats import binomtest, norm


def mcnemar_test(
    y_true: np.ndarray, probs_base: np.ndarray, probs_cand: np.ndarray
) -> tuple[float, int, int]:
    """Exact two-sided McNemar test returning (pvalue, n01_gains, n10_losses)."""
    base_ok = (probs_base > 0.5).astype(int) == y_true
    cand_ok = (probs_cand > 0.5).astype(int) == y_true

    n01 = int(np.sum((~base_ok) & cand_ok))  # base wrong, cand right (gains)
    n10 = int(np.sum(base_ok & (~cand_ok)))  # base right, cand wrong (losses)
    n = n01 + n10

    if n == 0:
        return 1.0, n01, n10
    pvalue = float(
        binomtest(min(n01, n10), n=n, p=0.5, alternative="two-sided").pvalue
    )
    return pvalue, n01, n10


def mcnemar_pvalue(
    y_true: np.ndarray, probs_a: np.ndarray, probs_b: np.ndarray
) -> float:
    """Exact two-sided McNemar test on paired binary predictions."""
    pvalue, _, _ = mcnemar_test(y_true, probs_a, probs_b)
    return pvalue


def paired_accuracy_non_inferiority(
    y_true: np.ndarray,
    probs_base: np.ndarray,
    probs_cand: np.ndarray,
    margin_pp: float = 1.0,
    alpha: float = 0.05,
) -> dict:
    """One-sided paired Wald non-inferiority test with matching two-sided (1-alpha) CI.

    Tests H0: (Acc_cand - Acc_base) <= -margin_pp
    vs.   H1: (Acc_cand - Acc_base) >  -margin_pp.

    Evaluating the one-sided p-value at alpha/2 (e.g., 0.025 for alpha=0.05)
    is strictly equivalent to checking whether the lower bound of the two-sided
    (1 - alpha) confidence interval lies strictly above -margin_pp.
    """
    if margin_pp <= 0.0:
        raise ValueError(f"margin_pp must be positive, got {margin_pp}.")

    n = len(y_true)
    base_ok = (probs_base > 0.5).astype(int) == y_true
    cand_ok = (probs_cand > 0.5).astype(int) == y_true

    n01 = int(np.sum((~base_ok) & cand_ok))  # base wrong, cand right
    n10 = int(np.sum(base_ok & (~cand_ok)))  # base right, cand wrong

    diff = (n01 - n10) / n
    var = ((n01 + n10) - ((n01 - n10) ** 2) / n) / (n ** 2)
    se = float(np.sqrt(max(0.0, var)))

    z_crit = float(norm.ppf(1.0 - alpha / 2.0))
    delta_pp = diff * 100.0
    se_pp = se * 100.0
    ci_low_pp = delta_pp - z_crit * se_pp
    ci_high_pp = delta_pp + z_crit * se_pp

    if se_pp == 0.0:
        p_ni = 0.0 if delta_pp > -margin_pp else 1.0
    else:
        z_ni = (delta_pp + margin_pp) / se_pp
        p_ni = float(norm.sf(z_ni))

    return {
        "delta_acc_pp": float(delta_pp),
        "se_pp": float(se_pp),
        "ci_low_pp": float(ci_low_pp),
        "ci_high_pp": float(ci_high_pp),
        "margin_pp": float(margin_pp),
        "p_non_inferiority": p_ni,
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Adjust p-values for multiple comparisons."""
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


def compute_aurc(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Area Under the Risk-Coverage curve (lower is better)."""
    preds = (probs > 0.5).astype(int)
    errors = (preds != y_true).astype(float)
    conf = np.maximum(probs, 1.0 - probs)

    order = np.argsort(-conf, kind="mergesort")
    cum_errors = np.cumsum(errors[order])
    risks = cum_errors / np.arange(1, len(y_true) + 1)
    return float(np.mean(risks))


def compute_eaurc(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Exact discrete Excess AURC: AURC - optimal oracle AURC for the same error rate."""
    n = len(y_true)
    aurc = compute_aurc(y_true, probs)
    n_errors = int(np.sum((probs > 0.5).astype(int) != y_true))
    if n_errors == 0:
        return 0.0

    n_correct = n - n_errors
    k = np.arange(n_correct + 1, n + 1, dtype=np.float64)
    opt_aurc = float(np.sum((k - n_correct) / k) / n)
    return max(0.0, float(aurc - opt_aurc))


def _two_sided_bootstrap_p(deltas: np.ndarray) -> float:
    n_resamples = len(deltas)
    p_pos = (np.sum(deltas >= 0) + 1) / (n_resamples + 1)
    p_neg = (np.sum(deltas <= 0) + 1) / (n_resamples + 1)
    return float(min(1.0, 2.0 * min(p_pos, p_neg)))


def paired_bootstrap_aurc_eaurc_pvalues(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_resamples: int = 20000,
    seed: int = 42,
) -> tuple[float, float]:
    """Fast two-sided paired bootstrap p-values for both AURC and E-AURC."""
    rng = np.random.default_rng(seed)
    n = len(y_true)

    order_a = np.argsort(-np.maximum(probs_a, 1.0 - probs_a), kind="mergesort")
    order_b = np.argsort(-np.maximum(probs_b, 1.0 - probs_b), kind="mergesort")

    err_idx_a = np.flatnonzero(((probs_a > 0.5).astype(int) != y_true)[order_a])
    err_idx_b = np.flatnonzero(((probs_b > 0.5).astype(int) != y_true)[order_b])

    # Harmonic weights & their prefix sums
    inv_k = 1.0 / np.arange(1, n + 1, dtype=np.float64)
    weights = np.cumsum(inv_k[::-1])[::-1] / n
    w_cumsum = np.concatenate(([0.0], np.cumsum(weights)))

    # Exact discrete oracle AURC lookup for m = 0..n errors
    opt_aurc_by_m = np.concatenate(([0.0], np.cumsum(weights[::-1])))

    aurc_deltas = np.empty(n_resamples, dtype=np.float64)
    eaurc_deltas = np.empty(n_resamples, dtype=np.float64)

    for i in range(n_resamples):
        w = np.bincount(rng.integers(0, n, size=n), minlength=n)

        w_a = w[order_a]
        end_a = np.cumsum(w_a)
        w_a_err = w_a[err_idx_a]
        e_a = end_a[err_idx_a]
        aurc_a = float(np.sum(w_cumsum[e_a] - w_cumsum[e_a - w_a_err]))
        m_a = int(np.sum(w_a_err))

        w_b = w[order_b]
        end_b = np.cumsum(w_b)
        w_b_err = w_b[err_idx_b]
        e_b = end_b[err_idx_b]
        aurc_b = float(np.sum(w_cumsum[e_b] - w_cumsum[e_b - w_b_err]))
        m_b = int(np.sum(w_b_err))

        aurc_deltas[i] = aurc_a - aurc_b
        eaurc_deltas[i] = (aurc_a - opt_aurc_by_m[m_a]) - (
            aurc_b - opt_aurc_by_m[m_b]
        )

    return _two_sided_bootstrap_p(aurc_deltas), _two_sided_bootstrap_p(eaurc_deltas)


def paired_bootstrap_aurc_pvalue(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_resamples: int = 20000,
    seed: int = 42,
) -> float:
    """Fast two-sided paired bootstrap test for AURC (pre-sorting)."""
    p_aurc, _ = paired_bootstrap_aurc_eaurc_pvalues(
        y_true, probs_a, probs_b, n_resamples=n_resamples, seed=seed
    )
    return p_aurc


def compare_paired_predictions(
    y_true: np.ndarray,
    probs_base: np.ndarray,
    probs_cand: np.ndarray,
    n_resamples: int = 20000,
    seed: int = 42,
) -> dict:
    """Compute paired Acc, AURC, and E-AURC deltas with McNemar & bootstrap p-values."""
    base_acc = float(np.mean((probs_base > 0.5).astype(int) == y_true) * 100.0)
    cand_acc = float(np.mean((probs_cand > 0.5).astype(int) == y_true) * 100.0)

    base_aurc = float(compute_aurc(y_true, probs_base) * 100.0)
    cand_aurc = float(compute_aurc(y_true, probs_cand) * 100.0)

    base_eaurc = float(compute_eaurc(y_true, probs_base) * 100.0)
    cand_eaurc = float(compute_eaurc(y_true, probs_cand) * 100.0)

    p_mc, n01, n10 = mcnemar_test(y_true, probs_base, probs_cand)
    p_aurc, p_eaurc = paired_bootstrap_aurc_eaurc_pvalues(
        y_true, probs_base, probs_cand, n_resamples=n_resamples, seed=seed
    )

    return {
        "base_acc": base_acc,
        "cand_acc": cand_acc,
        "delta_acc": cand_acc - base_acc,
        "n01": n01,
        "n10": n10,
        "p_mcnemar": p_mc,
        "base_aurc": base_aurc,
        "cand_aurc": cand_aurc,
        "delta_aurc": cand_aurc - base_aurc,
        "p_aurc": p_aurc,
        "base_eaurc": base_eaurc,
        "cand_eaurc": cand_eaurc,
        "delta_eaurc": cand_eaurc - base_eaurc,
        "p_eaurc": p_eaurc,
    }


def format_pvalue(
    p: float,
    delta: float = 0.0,
    show_direction: bool = True,
    one_sided: bool = False,
) -> str:
    """Format p-value with significance stars.

    Two-sided thresholds: 0.05 (*), 0.01 (**), 0.001 (***).
    One-sided thresholds: 0.025 (*), 0.005 (**), 0.0005 (***)
    (strictly matching two-sided 95%, 99%, and 99.9% confidence intervals).
    """
    t1, t2, t3 = (0.025, 0.005, 0.0005) if one_sided else (0.05, 0.01, 0.001)
    if p < t3:
        stars = "***"
    elif p < t2:
        stars = "**"
    elif p < t1:
        stars = "*"
    else:
        stars = ""

    arrow = (" ↑" if delta > 0 else " ↓") if (stars and show_direction) else ""
    val = "< 0.0001" if p < 1e-4 else f"{p:.4f}"
    return f"{val}{stars}{arrow}"