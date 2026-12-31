import argparse
from pathlib import Path

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from src.models.base_model import BaseModel
from src.utils.artifacts import (
    get_feature_name,
    get_z_pruning,
    load_settings,
    matches_run,
    model_key_from_stem,
)
from src.utils.cascade import (
    apply_cascade,
    probs_to_preds,
    save_cascade_config,
    select_threshold,
    sweep_exact_cascade,
    validate_threshold_oof,
)
from src.utils.constants import (
    BERT_EXP,
    CUSTOM_EXP,
    CUSTOM_FAMILY_LABELS,
    FROZEN_TOKEN_TYPE,
    FROZEN_Z,
)
from src.utils.paths import RESULTS_DIR
from src.utils.splits import load_cv_splits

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

Z_SCORES = [FROZEN_Z]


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
        settings = load_settings(settings_dir / f"{csv_path.stem}.json")
        if not matches_run(settings, short_name, seed):
            continue

        model_name = model_key_from_stem(csv_path.stem)
        feat = get_feature_name(settings)

        if filter_classical:
            if (model_name, feat) not in CUSTOM_FAMILY_LABELS:
                continue
            if settings.get("token_type") != FROZEN_TOKEN_TYPE:
                continue

            z_val = get_z_pruning(settings)
            if z_val is not None and z_val not in Z_SCORES:
                continue

            fam_label = CUSTOM_FAMILY_LABELS[(model_name, feat)]
            z_suffix = (
                f" (Z={z_val:g})"
                if z_val is not None and len(Z_SCORES) > 1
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
        full_sub = curve_df[curve_df["Model"] == model_label]
        sub = _downsample_curve_for_plot(full_sub)

        local_src = full_sub[
            (full_sub["Certainty_Threshold"] < 1.0)
            & full_sub["Local_Accuracy"].notna()
        ]
        sub_local = (
            _downsample_curve_for_plot(local_src)
            if not local_src.empty
            else local_src
        )

        st = _get_style(model_label)
        plot_kw = {
            "color": st["color"],
            "linestyle": st["linestyle"],
            "linewidth": st["linewidth"],
            "alpha": st["alpha"],
            "zorder": st["zorder"],
        }

        ax1.plot(
            sub_local["Certainty_Threshold"],
            sub_local["Local_Accuracy"],
            **plot_kw,
        )
        ax2.plot(sub["Certainty_Threshold"], sub["Delegated"], **plot_kw)
        ax3.plot(sub["Delegated"], sub["Hybrid_Accuracy"], **plot_kw)

    ax1.set_title("(a) Base-Model Local Accuracy", fontweight="bold", pad=7)
    ax1.set_xlabel("Certainty threshold (%)")
    ax1.set_ylabel("Local accuracy (%)")
    ax1.set_xlim(0.5, 1.0)
    ymin, _ = ax1.get_ylim()
    ax1.set_ylim(ymin, 1.002)

    ax2.set_title("(b) Workload Deferral Curve", fontweight="bold", pad=7)
    ax2.set_xlabel("Certainty threshold (%)")
    ax2.set_ylabel("Data delegated to BERT (%)")
    ax2.set_xlim(0.5, 1.0)
    ax2.set_ylim(0.0, 1.0)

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
    bert_preds = probs_to_preds(bert_probs)
    bert_global_acc = float((bert_preds == y_true).mean())

    classical_runs = load_runs(
        cv_dir / CUSTOM_EXP,
        CUSTOM_EXP,
        short_name,
        seed,
        filter_classical=True,
    )
    if not classical_runs:
        raise RuntimeError(
            f"No classical '{FROZEN_TOKEN_TYPE}' runs found for "
            f"dataset={short_name}, seed={seed} in {cv_dir / CUSTOM_EXP}"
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

        z_val = get_z_pruning(base_settings)
        for mode_name, c_thr in [
            ("max_acc", thr_max),
            ("one_se", thr_1se),
        ]:
            casc_probs, delegated_ratio = apply_cascade(
                base_probs, bert_probs, c_thr
            )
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
                    "delegated_ratio": round(delegated_ratio, 4),
                },
            )
            clf.save_evaluation(y_true, casc_probs, name=exp_name)

    curve_df = pd.concat(all_results, ignore_index=True)
    config_path = save_cascade_config(short_name, family_thresholds)

    max_row = select_threshold(curve_df, n_samples, use_1se=False)
    winner_name = str(max_row["Model"])
    winner_probs = runs_by_label[winner_name]["probs"]
    se_row = select_threshold(
        curves_by_label[winner_name], n_samples, use_1se=True
    )

    if n_splits > 1:
        cv_max = validate_threshold_oof(
            winner_probs, bert_preds, y_true, folds, use_1se=False
        )
        cv_1se = validate_threshold_oof(
            winner_probs, bert_preds, y_true, folds, use_1se=True
        )
        cv_max_str = (
            f" | CV folds: {cv_max['hybrid_acc_mean']:.2%} ± {cv_max['hybrid_acc_std']:.2%}"
        )
        cv_1se_str = (
            f" | CV folds: {cv_1se['hybrid_acc_mean']:.2%} ± {cv_1se['hybrid_acc_std']:.2%}"
        )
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