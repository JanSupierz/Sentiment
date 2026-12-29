import argparse
import json
from pathlib import Path

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import yaml

from src.models.base_model import BaseModel
from src.utils.splits import load_cv_splits
from src.utils.paths import PROJECT_ROOT, RESULTS_DIR

ALLOWED_FAMILIES = {
    ("linear_svm", "cTF-IDF"): "SVM / cTF-IDF",
    ("linear_svm", "cBoW"): "SVM / cBoW",
    ("lr", "cTF-IDF"): "LR / cTF-IDF",
    ("lr", "cBoW"): "LR / cBoW",
}

# Kolor + grubość = model (SVM grubszy pod spodem, LR cieńszy na wierzchu)
# Styl linii = cechy (cTF-IDF ciągła, cBoW przerywana)
FAMILY_STYLES = {
    "SVM / cTF-IDF": {
        "color": "#0072B2",
        "linestyle": "-",
        "linewidth": 3.0,
        "alpha": 0.55,
        "zorder": 3,
    },
    "SVM / cBoW": {
        "color": "#0072B2",
        "linestyle": "--",
        "linewidth": 2.6,
        "alpha": 0.55,
        "zorder": 3,
    },
    "LR / cTF-IDF": {
        "color": "#D55E00",
        "linestyle": "-",
        "linewidth": 1.4,
        "alpha": 0.95,
        "zorder": 4,
    },
    "LR / cBoW": {
        "color": "#D55E00",
        "linestyle": "--",
        "linewidth": 1.35,
        "alpha": 0.95,
        "zorder": 4,
    },
}

ALLOWED_TOKEN_TYPE = "tokens_lower"
Z_SCORES = [1]  # zamrożony próg z ablacji CV

BERT_EXP = "bert"
CLASSICAL_EXP = "custom"


def save_cascade_config_yaml(
    short_name: str,
    family_thresholds: dict[tuple[str, str], dict[str, float]],
) -> Path:
    """Save optimal OOF certainty thresholds for all families to configs/{short_name}/cascade.yaml."""
    config_path = PROJECT_ROOT / "configs" / short_name / "cascade.yaml"
    config: dict[str, dict] = {}

    for model_key, feat_key in ALLOWED_FAMILIES:
        thr = family_thresholds.get((model_key, feat_key))
        if not thr:
            continue

        model_cfg = config.setdefault(model_key, {})
        model_cfg[feat_key] = {
            "threshold_max": thr["threshold_max"],
            "threshold_one_se": thr["threshold_one_se"],
        }

    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, default_flow_style=False)

    return config_path


def load_runs(
    exp_dir: Path,
    exp_name: str,
    short_name: str,
    seed: int,
    filter_classical: bool = False,
) -> list[dict]:
    """Load OOF prediction runs matching dataset, seed, and optional classical filters."""
    raw_dir = exp_dir / "raw_predictions"
    settings_dir = exp_dir / "settings"
    runs = []

    for csv_path in sorted(raw_dir.glob("*.csv")):
        settings_path = settings_dir / f"{csv_path.stem}.json"
        with open(settings_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        settings = data.get("settings", data)

        if (
            settings.get("dataset") != short_name
            or int(settings.get("seed")) != seed
        ):
            continue

        model_name = csv_path.stem.rsplit("_", 1)[0]
        feat = settings.get("features", settings.get("variant"))

        if filter_classical:
            if (model_name, feat) not in ALLOWED_FAMILIES:
                continue
            if settings.get("token_type") != ALLOWED_TOKEN_TYPE:
                continue

            z_raw = settings.get("Z-pruning", settings.get("Z-prunning"))
            if z_raw is not None and float(z_raw) not in Z_SCORES:
                continue

            fam_label = ALLOWED_FAMILIES[(model_name, feat)]
            z_suffix = (
                f" (Z={float(z_raw):g})"
                if z_raw is not None and len(Z_SCORES) > 1
                else ""
            )
            run_label = f"{fam_label}{z_suffix}"
        else:
            run_label = f"{exp_name}/{csv_path.stem}"

        probs = pd.read_csv(csv_path)["probability"].to_numpy(dtype=float)
        runs.append({
            "label": run_label,
            "model_key": model_name,
            "feat_key": feat,
            "probs": probs,
            "settings": settings,
        })

    return runs


def sweep_exact_cascade(
    base_probs: np.ndarray,
    bert_preds: np.ndarray,
    y_true: np.ndarray,
) -> pd.DataFrame:
    """Exact vectorized sweep across all unique certainty thresholds (tie-aware)."""
    n_samples = len(y_true)
    certainty = np.maximum(base_probs, 1.0 - base_probs)
    base_preds = (base_probs > 0.5).astype(int)

    order = np.argsort(certainty, kind="mergesort")
    sorted_cert = certainty[order]
    sorted_base_ok = (base_preds[order] == y_true[order]).astype(np.int64)
    sorted_bert_ok = (bert_preds[order] == y_true[order]).astype(np.int64)

    cum_base_ok = np.concatenate(([0], np.cumsum(sorted_base_ok)))
    cum_bert_ok = np.concatenate(([0], np.cumsum(sorted_bert_ok)))
    total_base_ok = int(cum_base_ok[-1])

    unique_vals, first_idx = np.unique(sorted_cert, return_index=True)
    interior = unique_vals < 1.0
    thresholds = unique_vals[interior]
    split_idx = first_idx[interior]

    if thresholds.size == 0 or thresholds[0] > 0.5:
        thresholds = np.concatenate(([0.5], thresholds))
        split_idx = np.concatenate(([0], split_idx))

    thresholds = np.concatenate((thresholds, [1.0]))
    split_idx = np.concatenate((split_idx, [n_samples]))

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
    base_preds = (base_probs > 0.5).astype(int)
    fold_stats = []

    for train_idx, val_idx in folds:
        tr_curve = sweep_exact_cascade(
            base_probs[train_idx], bert_preds[train_idx], y_true[train_idx]
        )
        chosen = select_threshold(tr_curve, len(train_idx), use_1se=use_1se)
        c = float(chosen["Certainty_Threshold"])

        val_cert = np.maximum(base_probs[val_idx], 1.0 - base_probs[val_idx])
        if c >= 1.0:
            certain_mask = np.zeros_like(val_cert, dtype=bool)
        else:
            certain_mask = val_cert >= c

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


def build_cascade_probs(
    base_probs: np.ndarray,
    bert_probs: np.ndarray,
    certainty_threshold: float,
) -> np.ndarray:
    """Combine classical and BERT probabilities using a fixed certainty cutoff."""
    certainty = np.maximum(base_probs, 1.0 - base_probs)
    if certainty_threshold >= 1.0:
        certain_mask = np.zeros_like(certainty, dtype=bool)
    else:
        certain_mask = certainty >= certainty_threshold
    return np.where(certain_mask, base_probs, bert_probs)


def _get_style(model_label: str) -> dict:
    for fam_key, style in FAMILY_STYLES.items():
        if model_label.startswith(fam_key):
            return style
    return {
        "color": "#666666",
        "linestyle": "-",
        "linewidth": 1.6,
        "alpha": 0.9,
        "zorder": 3,
    }


def _downsample_curve_for_plot(
    sub: pd.DataFrame,
    max_points: int = 600,
) -> pd.DataFrame:
    """Downsample an exact sweep curve for crisp, lightweight vector PDFs."""
    n = len(sub)
    if n <= max_points:
        return sub

    half = max_points // 2
    del_grid = np.linspace(0.0, 1.0, half)
    cert_grid = np.linspace(0.5, 1.0, half)

    del_idx = np.searchsorted(
        sub["Delegated"].to_numpy(), del_grid, side="left"
    )
    cert_idx = np.searchsorted(
        sub["Certainty_Threshold"].to_numpy(), cert_grid, side="left"
    )
    peak_idx = int(np.argmax(sub["Hybrid_Accuracy"].to_numpy()))

    keep = np.unique(
        np.clip(
            np.concatenate(([0, peak_idx, n - 1], del_idx, cert_idx)),
            0,
            n - 1,
        )
    )
    return sub.iloc[keep]


def plot_cascade_metrics(
    curve_df: pd.DataFrame,
    bert_global_acc: float,
    max_row: pd.Series,
    se_row: pd.Series,
    out_path: Path,
) -> None:
    """Plot publication-ready 3-panel cascade figure combining SVM & LR."""
    if curve_df.empty:
        raise ValueError("No cascade data available to plot.")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 9.5,
        "pdf.fonttype": 42,
    })

    ordered_models = [
        m
        for fam in FAMILY_STYLES
        for m in sorted(curve_df["Model"].unique())
        if m.startswith(fam)
    ]

    winner_name = str(max_row["Model"])
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.1))

    for model_label in ordered_models:
        sub = _downsample_curve_for_plot(
            curve_df[curve_df["Model"] == model_label]
        )
        st = _get_style(model_label)
        plot_kw = {
            "color": st["color"],
            "linestyle": st["linestyle"],
            "linewidth": st["linewidth"],
            "alpha": st["alpha"],
            "zorder": st["zorder"],
        }

        ax1.plot(sub["Certainty_Threshold"], sub["Local_Accuracy"], **plot_kw)
        ax2.plot(sub["Certainty_Threshold"], sub["Delegated"], **plot_kw)
        ax3.plot(sub["Delegated"], sub["Hybrid_Accuracy"], **plot_kw)

    # Panel (a)
    ax1.set_title("(a) Local Accuracy on Retained Data", fontweight="bold", pad=7)
    ax1.set_xlabel("Certainty threshold (%)")
    ax1.set_ylabel("Local accuracy (%)")
    ax1.set_xlim(0.5, 1.0)
    ymin, _ = ax1.get_ylim()
    ax1.set_ylim(ymin, 1.002)

    # Panel (b)
    ax2.set_title("(b) Workload Deferral Curve", fontweight="bold", pad=7)
    ax2.set_xlabel("Certainty threshold (%)")
    ax2.set_ylabel("Data delegated to BERT (%)")
    ax2.set_xlim(0.5, 1.0)
    ax2.set_ylim(0.0, 1.0)

    # Panel (c)
    ax3.axhline(
        bert_global_acc,
        color="#333333",
        linestyle=":",
        linewidth=1.4,
        zorder=2,
    )
    ax3.plot(
        max_row["Delegated"],
        max_row["Hybrid_Accuracy"],
        marker="*",
        markersize=12,
        color="#E69F00",
        markeredgecolor="#222222",
        markeredgewidth=0.8,
        zorder=10,
    )
    ax3.plot(
        se_row["Delegated"],
        se_row["Hybrid_Accuracy"],
        marker="D",
        markersize=6.5,
        color="#56B4E9",
        markeredgecolor="#222222",
        markeredgewidth=0.8,
        zorder=10,
    )
    ax3.set_title("(c) Combined Cascade Accuracy", fontweight="bold", pad=7)
    ax3.set_xlabel("Data delegated to BERT (%)")
    ax3.set_ylabel("Cascade accuracy (%)")
    ax3.set_xlim(0.0, 1.0)

    y3_min, y3_max = ax3.get_ylim()
    y3_span = max(y3_max - y3_min, 1e-4)
    ax3.set_ylim(
        y3_min,
        max(y3_max, float(max_row["Hybrid_Accuracy"]) + 0.08 * y3_span),
    )

    for ax in (ax1, ax2, ax3):
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=1))
        ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.55, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", labelsize=9.2)

    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))

    model_handles = [
        Line2D(
            [],
            [],
            color=_get_style(m)["color"],
            linestyle=_get_style(m)["linestyle"],
            linewidth=_get_style(m)["linewidth"],
            alpha=_get_style(m)["alpha"],
            label=m,
        )
        for m in ordered_models
    ]

    ref_handles = [
        Line2D(
            [],
            [],
            color="#333333",
            linestyle=":",
            linewidth=1.4,
            label=f"BERT baseline ({bert_global_acc:.2%})",
        ),
        Line2D(
            [],
            [],
            color="none",
            marker="*",
            markersize=11,
            markerfacecolor="#E69F00",
            markeredgecolor="#222222",
            markeredgewidth=0.8,
            label=(
                f"Max-Acc — {winner_name} ({max_row['Hybrid_Accuracy']:.2%}, "
                f"{max_row['Delegated']:.1%} del.)"
            ),
        ),
        Line2D(
            [],
            [],
            color="none",
            marker="D",
            markersize=6.2,
            markerfacecolor="#56B4E9",
            markeredgecolor="#222222",
            markeredgewidth=0.8,
            label=(
                f"1-SE — {winner_name} ({se_row['Hybrid_Accuracy']:.2%}, "
                f"{se_row['Delegated']:.1%} del.)"
            ),
        ),
    ]

    fig.tight_layout(rect=[0.0, 0.16, 1.0, 1.0], w_pad=2.2)

    leg1 = fig.legend(
        handles=model_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.125),
        ncol=len(model_handles),
        frameon=False,
        columnspacing=1.8,
        handlelength=2.2,
        handletextpad=0.6,
    )
    leg2 = fig.legend(
        handles=ref_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.055),
        ncol=3,
        frameon=False,
        columnspacing=1.6,
        handletextpad=0.5,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_path.with_suffix(".png"),
        dpi=300,
        bbox_inches="tight",
        bbox_extra_artists=(leg1, leg2),
    )
    fig.savefig(
        out_path.with_suffix(".pdf"),
        bbox_inches="tight",
        bbox_extra_artists=(leg1, leg2),
    )
    plt.close(fig)
    print(f"Saved cascade figure to: {out_path}.png / .pdf")


def main(short_name: str, seed: int, n_splits: int = 5) -> None:
    cv_dir = RESULTS_DIR / short_name / f"cv{n_splits}"
    exp_name = f"{short_name}/cv{n_splits}/cascade"
    fig_dir = RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    dev_ds, folds = load_cv_splits(
        short_name=short_name, seed=seed, n_splits=n_splits
    )
    eval_slice = folds[0][1] if n_splits == 1 else slice(None)
    y_true = np.asarray(dev_ds["label"], dtype=np.int32)[eval_slice]
    n_samples = len(y_true)

    bert_runs = load_runs(
        cv_dir / BERT_EXP, BERT_EXP, short_name, seed, filter_classical=False
    )
    if not bert_runs:
        raise FileNotFoundError(
            f"No BERT run found for dataset={short_name}, seed={seed} "
            f"in {cv_dir / BERT_EXP}"
        )

    bert_probs = bert_runs[-1]["probs"]
    bert_preds = (bert_probs > 0.5).astype(int)
    bert_global_acc = float((bert_preds == y_true).mean())

    classical_runs = load_runs(
        cv_dir / CLASSICAL_EXP,
        CLASSICAL_EXP,
        short_name,
        seed,
        filter_classical=True,
    )
    if not classical_runs:
        raise RuntimeError(
            f"No classical '{ALLOWED_TOKEN_TYPE}' runs found for "
            f"dataset={short_name}, seed={seed} in {cv_dir / CLASSICAL_EXP}"
        )

    all_results = []
    runs_by_label: dict[str, dict] = {}
    curves_by_label: dict[str, pd.DataFrame] = {}
    family_thresholds: dict[tuple[str, str], dict[str, float]] = {}

    for run in classical_runs:
        label = run["label"]
        model_key = run["model_key"]
        feat_key = run["feat_key"]
        base_probs = run["probs"]
        base_settings = run["settings"]

        metrics_df = sweep_exact_cascade(base_probs, bert_preds, y_true)
        curves_by_label[label] = metrics_df
        runs_by_label[label] = run

        plot_df = metrics_df.copy()
        plot_df["Model"] = label
        all_results.append(plot_df)

        fam_max_row = select_threshold(metrics_df, n_samples, use_1se=False)
        fam_1se_row = select_threshold(metrics_df, n_samples, use_1se=True)

        thr_max = round(float(fam_max_row["Certainty_Threshold"]), 6)
        thr_1se = round(float(fam_1se_row["Certainty_Threshold"]), 6)
        family_thresholds[(model_key, feat_key)] = {
            "threshold_max": thr_max,
            "threshold_one_se": thr_1se,
        }

        z_val = base_settings.get("Z-pruning", base_settings.get("Z-prunning"))
        for mode_name, row, c_thr in [
            ("max_acc", fam_max_row, thr_max),
            ("one_se", fam_1se_row, thr_1se),
        ]:
            casc_probs = build_cascade_probs(base_probs, bert_probs, c_thr)
            clf = BaseModel(
                name="cascade",
                settings={
                    "dataset": short_name,
                    "seed": seed,
                    "base_model": model_key,
                    "features": feat_key,
                    "token_type": base_settings.get("token_type"),
                    "Z-pruning": z_val,
                    "C": base_settings.get("C"),
                    "mode": mode_name,
                    "certainty_threshold": c_thr,
                    "delegated_ratio": round(float(row["Delegated"]), 4),
                },
            )
            clf.save_evaluation(y_true, casc_probs, name=exp_name)

    curve_df = pd.concat(all_results, ignore_index=True)

    # Zapisz progi delegacji dla wszystkich 4 rodzin do configs/{short_name}/cascade.yaml
    config_path = save_cascade_config_yaml(short_name, family_thresholds)

    # Wybierz zwycięzcę do podsumowania i wykresu
    max_row = select_threshold(curve_df, n_samples, use_1se=False)
    winner_name = str(max_row["Model"])
    winner_probs = runs_by_label[winner_name]["probs"]
    se_row = select_threshold(curves_by_label[winner_name], n_samples, use_1se=True)

    if n_splits > 1:
        cv_max = validate_threshold_oof(
            winner_probs, bert_preds, y_true, folds, use_1se=False
        )
        cv_1se = validate_threshold_oof(
            winner_probs, bert_preds, y_true, folds, use_1se=True
        )
        cv_max_str = f" | CV folds: {cv_max['hybrid_acc_mean']:.2%} ± {cv_max['hybrid_acc_std']:.2%}"
        cv_1se_str = f" | CV folds: {cv_1se['hybrid_acc_mean']:.2%} ± {cv_1se['hybrid_acc_std']:.2%}"
    else:
        cv_max_str = ""
        cv_1se_str = ""

    print(
        f"\nCASCADE OPTIMIZATION WINNER: {winner_name} "
        f"(BERT baseline: {bert_global_acc:.2%})"
    )
    print(
        f"[Max-Acc] OOF Acc: {max_row['Hybrid_Accuracy']:.2%} "
        f"({max_row['Hybrid_Accuracy'] - bert_global_acc:+.2%}) | "
        f"Cutoff: {max_row['Certainty_Threshold']:.2%} | "
        f"Delegated: {max_row['Delegated']:.2%}{cv_max_str}"
    )
    print(
        f"[1-SE]    OOF Acc: {se_row['Hybrid_Accuracy']:.2%} "
        f"({se_row['Hybrid_Accuracy'] - bert_global_acc:+.2%}) | "
        f"Cutoff: {se_row['Certainty_Threshold']:.2%} | "
        f"Delegated: {se_row['Delegated']:.2%}{cv_1se_str}"
    )
    print(f"-> Saved cascade OOF evaluations to: {RESULTS_DIR / exp_name}")
    print(f"-> Saved cascade thresholds config to: {config_path}\n")

    fig_path = fig_dir / f"cascade_{short_name}_seed{seed}_cv{n_splits}"
    plot_cascade_metrics(
        curve_df=curve_df,
        bert_global_acc=bert_global_acc,
        max_row=max_row,
        se_row=se_row,
        out_path=fig_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"]
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_splits", type=int, default=5)
    args = parser.parse_args()

    main(
        short_name=args.short_name,
        seed=args.seed,
        n_splits=args.n_splits,
    )