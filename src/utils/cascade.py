from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from src.utils.constants import CUSTOM_FAMILIES, MODE_TO_YAML_KEY
from src.utils.paths import PROJECT_ROOT

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd


def compute_certainty(probs: np.ndarray) -> np.ndarray:
    """Predictive certainty c(X) = max(p, 1 - p) in [0.5, 1.0]."""
    import numpy as np

    return np.maximum(probs, 1.0 - probs)


def probs_to_preds(probs: np.ndarray) -> np.ndarray:
    """Hard binary decision rule: positive iff p > 0.5."""
    return (probs > 0.5).astype(int)


def get_certain_mask(
    base_probs: np.ndarray,
    certainty_threshold: float,
) -> np.ndarray:
    """Single source of truth for cascade routing (True = resolved locally)."""
    certainty = compute_certainty(base_probs)
    return certainty > certainty_threshold


def apply_cascade(
    base_probs: np.ndarray,
    bert_probs: np.ndarray,
    certainty_threshold: float,
) -> tuple[np.ndarray, float]:
    """Combine classical and BERT probabilities; returns (casc_probs, delegated_ratio)."""
    import numpy as np

    certain_mask = get_certain_mask(base_probs, certainty_threshold)
    casc_probs = np.where(certain_mask, base_probs, bert_probs)
    return casc_probs, float((~certain_mask).mean())


def cascade_config_path(short_name: str) -> Path:
    return PROJECT_ROOT / "configs" / short_name / "cascade.yaml"


def load_cascade_config(short_name: str) -> dict:
    """Load frozen certainty thresholds from configs/{short_name}/cascade.yaml."""
    import yaml

    path = cascade_config_path(short_name)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing cascade config: {path}. Run cascade optimization first."
        )
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_cascade_config(
    short_name: str,
    family_thresholds: dict[tuple[str, str], dict[str, float]],
) -> Path:
    """Save optimal OOF certainty thresholds to configs/{short_name}/cascade.yaml."""
    import yaml

    path = cascade_config_path(short_name)
    config: dict[str, dict] = {}
    for model_key, feat_key, _ in CUSTOM_FAMILIES:
        thr = family_thresholds.get((model_key, feat_key))
        if not thr:
            continue
        config.setdefault(model_key, {})[feat_key] = {
            "threshold_max": thr["threshold_max"],
            "threshold_one_se": thr["threshold_one_se"],
        }

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, default_flow_style=False)
    return path


def get_cascade_threshold(
    cascade_cfg: dict,
    model_key: str,
    feat_key: str,
    mode: str,
    short_name: str = "",
) -> float:
    yaml_key = MODE_TO_YAML_KEY[mode]
    feat_cfg = (cascade_cfg.get(model_key) or {}).get(feat_key)
    if not feat_cfg or yaml_key not in feat_cfg:
        cfg_label = (
            f"configs/{short_name}/cascade.yaml" if short_name else "cascade.yaml"
        )
        raise KeyError(
            f"Missing '{yaml_key}' for ({model_key}, {feat_key}) in {cfg_label}."
        )
    return float(feat_cfg[yaml_key])


def sweep_exact_cascade(
    base_probs: np.ndarray,
    bert_preds: np.ndarray,
    y_true: np.ndarray,
) -> pd.DataFrame:
    """Exact vectorized sweep across all unique certainty thresholds (tie-aware)."""
    import numpy as np
    import pandas as pd

    n_samples = len(y_true)
    certainty = compute_certainty(base_probs)
    base_preds = probs_to_preds(base_probs)

    order = np.argsort(certainty, kind="mergesort")
    sorted_cert = certainty[order]
    sorted_base_ok = (base_preds[order] == y_true[order]).astype(np.int64)
    sorted_bert_ok = (bert_preds[order] == y_true[order]).astype(np.int64)

    cum_base_ok = np.concatenate(([0], np.cumsum(sorted_base_ok)))
    cum_bert_ok = np.concatenate(([0], np.cumsum(sorted_bert_ok)))
    total_base_ok = int(cum_base_ok[-1])

    thresholds = np.unique(sorted_cert)
    if thresholds.size == 0 or thresholds[0] > 0.5:
        thresholds = np.concatenate(([0.5], thresholds))
    if thresholds[-1] < 1.0:
        thresholds = np.concatenate((thresholds, [1.0]))

    split_idx = np.searchsorted(sorted_cert, thresholds, side="right")

    n_delegated = split_idx
    n_retained = n_samples - split_idx
    delegated = n_delegated / n_samples
    coverage = n_retained / n_samples

    base_ok_retained = total_base_ok - cum_base_ok[split_idx]
    bert_ok_delegated = cum_bert_ok[split_idx]

    local_acc = np.divide(
        base_ok_retained,
        n_retained,
        out=np.ones_like(coverage, dtype=float),
        where=n_retained > 0,
    )
    hybrid_acc = (base_ok_retained + bert_ok_delegated) / n_samples

    return pd.DataFrame({
        "Certainty_Threshold": thresholds,
        "Coverage": coverage,
        "Delegated": delegated,
        "Local_Accuracy": local_acc,
        "Hybrid_Accuracy": hybrid_acc,
    })


def select_threshold(
    curve_df: pd.DataFrame,
    n_samples: int,
    use_1se: bool = False,
) -> pd.Series:
    """Select either Max-Acc peak or 1-SE cost-optimal operating point."""
    import numpy as np

    max_acc = float(curve_df["Hybrid_Accuracy"].max())
    if not use_1se:
        candidates = curve_df[curve_df["Hybrid_Accuracy"] == max_acc]
        return candidates.loc[candidates["Delegated"].idxmin()]

    se = np.sqrt(max_acc * (1.0 - max_acc) / n_samples)
    candidates = curve_df[curve_df["Hybrid_Accuracy"] >= (max_acc - se)]
    return candidates.loc[candidates["Delegated"].idxmin()]


def validate_threshold_oof(
    base_probs: np.ndarray,
    bert_preds: np.ndarray,
    y_true: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    use_1se: bool = False,
) -> dict:
    """Cross-validate threshold selection strictly on train folds (diagnostic)."""
    import numpy as np

    base_preds = probs_to_preds(base_probs)
    fold_stats = []

    for train_idx, val_idx in folds:
        tr_curve = sweep_exact_cascade(
            base_probs[train_idx], bert_preds[train_idx], y_true[train_idx]
        )
        chosen = select_threshold(tr_curve, len(train_idx), use_1se=use_1se)
        c = float(chosen["Certainty_Threshold"])

        certain_mask = get_certain_mask(base_probs[val_idx], c)
        hybrid_preds = np.where(
            certain_mask, base_preds[val_idx], bert_preds[val_idx]
        )

        fold_stats.append((
            c,
            float((~certain_mask).mean()),
            float((hybrid_preds == y_true[val_idx]).mean()),
        ))

    arr = np.asarray(fold_stats)
    return {
        "certainty_mean": round(float(arr[:, 0].mean()), 6),
        "certainty_std": round(float(arr[:, 0].std(ddof=1)), 6),
        "delegated_mean": round(float(arr[:, 1].mean()), 4),
        "delegated_std": round(float(arr[:, 1].std(ddof=1)), 4),
        "hybrid_acc_mean": round(float(arr[:, 2].mean()), 4),
        "hybrid_acc_std": round(float(arr[:, 2].std(ddof=1)), 4),
    }