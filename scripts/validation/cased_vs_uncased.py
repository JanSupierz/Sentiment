import argparse
import json
from pathlib import Path

from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.utils.splits import load_cv_splits
from src.utils.paths import RESULTS_DIR
from src.utils.statistics import compute_aurc

FAMILIES = [
    ("lr", "BoW", "LR / BoW"),
    ("lr", "TF-IDF", "LR / TF-IDF"),
    ("linear_svm", "BoW", "SVM / BoW"),
    ("linear_svm", "TF-IDF", "SVM / TF-IDF"),
]

REPRESENTATIONS = [
    ("text_clean", False, "cased"),
    ("text_clean", True, "uncased"),
    ("text_expanded", False, "expanded"),
    ("text_expanded", True, "both"),
]

# Styl wariantów względem baseline (cased): paleta bezpieczna dla daltonistów
VARIANT_STYLES = {
    "expanded": {
        "label": "Expansion",
        "color": "#E69F00",
        "offset": -0.24,
    },
    "uncased": {
        "label": "Lowercasing",
        "color": "#0072B2",
        "offset": 0.0,
    },
    "both": {
        "label": "Both",
        "color": "#009E73",
        "offset": 0.24,
    },
}


class _VerticalDashedMarker:
    """Marker object representing a vertical dashed baseline in the legend."""

    def __init__(self, color: str = "#333333", linewidth: float = 1.2):
        self.color = color
        self.linewidth = linewidth


class _VerticalDashedHandler(HandlerBase):
    """Draw a vertical dashed line inside a legend slot."""

    def create_artists(
        self,
        legend,
        orig_handle,
        xdescent,
        ydescent,
        width,
        height,
        fontsize,
        trans,
    ):
        x_mid = xdescent + 0.5 * width
        line = Line2D(
            [x_mid, x_mid],
            [ydescent - 0.15 * height, ydescent + 1.15 * height],
            color=orig_handle.color,
            linestyle="--",
            dashes=(3.2, 2.0),
            linewidth=orig_handle.linewidth,
            transform=trans,
        )
        return [line]


def load_experiment_runs(
    exp_dir: Path, short_name: str, seed: int
) -> dict[tuple, dict]:
    """Load per-run CV predictions matching the dataset and seed."""
    settings_dir = exp_dir / "settings"
    preds_dir = exp_dir / "raw_predictions"
    runs = {}

    for settings_path in settings_dir.glob("*.json"):
        with open(settings_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        if cfg.get("dataset") != short_name or cfg.get("seed") != seed:
            continue

        run_id = settings_path.stem
        model_name = run_id.rsplit("_", 1)[0]
        pred_df = pd.read_csv(preds_dir / f"{run_id}.csv")

        key = (
            model_name,
            cfg["features"],
            cfg["text_representation"],
            cfg["lowercase"],
        )
        runs[key] = {
            "y_true": pred_df["true_label"].to_numpy(),
            "probs": pred_df["probability"].to_numpy(),
        }

    return runs


def compute_fold_arrays(
    y_true: np.ndarray,
    probs: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Compute per-fold AURC, Accuracy, and Macro F1 arrays."""
    preds = (probs > 0.5).astype(int)

    return {
        "aurc": np.array([
            compute_aurc(y_true[val_idx], probs[val_idx]) * 100
            for _, val_idx in folds
        ]),
        "acc": np.array([
            accuracy_score(y_true[val_idx], preds[val_idx]) * 100
            for _, val_idx in folds
        ]),
        "f1": np.array([
            f1_score(y_true[val_idx], preds[val_idx], average="macro") * 100
            for _, val_idx in folds
        ]),
    }


def build_representation_table(
    cv_runs: dict[tuple, dict],
    folds: list[tuple[np.ndarray, np.ndarray]],
    n_splits: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build summary table and paired fold-level AURC deltas vs. cased baseline."""
    summary_rows = []
    delta_rows = []
    n_folds = len(folds)

    for model_key, feat_key, family_label in FAMILIES:
        base_key = (model_key, feat_key, "text_clean", False)
        base_arrays = (
            compute_fold_arrays(
                cv_runs[base_key]["y_true"], cv_runs[base_key]["probs"], folds
            )
            if base_key in cv_runs
            else None
        )

        for rep_key, is_lower, rep_label in REPRESENTATIONS:
            key = (model_key, feat_key, rep_key, is_lower)
            if key not in cv_runs:
                continue

            arr = compute_fold_arrays(
                cv_runs[key]["y_true"], cv_runs[key]["probs"], folds
            )

            summary_rows.append({
                "Model / Features": family_label,
                "Representation": rep_label,
                f"{n_splits}-fold CV AURC (x1e-2, ↓)": (
                    f"{np.mean(arr['aurc']):.2f} ± {np.std(arr['aurc'], ddof=1):.2f}"
                ),
                f"{n_splits}-fold CV Acc (%, ↑)": (
                    f"{np.mean(arr['acc']):.2f} ± {np.std(arr['acc'], ddof=1):.2f}"
                ),
                f"{n_splits}-fold CV Macro F1 (%, ↑)": (
                    f"{np.mean(arr['f1']):.2f} ± {np.std(arr['f1'], ddof=1):.2f}"
                ),
            })

            if rep_label != "cased" and base_arrays is not None:
                d_aurc = arr["aurc"] - base_arrays["aurc"]
                delta_rows.append({
                    "family": family_label,
                    "variant": rep_label,
                    "delta_aurc_mean": float(np.mean(d_aurc)),
                    "delta_aurc_se": float(
                        np.std(d_aurc, ddof=1) / np.sqrt(n_folds)
                    ),
                })

    return pd.DataFrame(summary_rows), pd.DataFrame(delta_rows)


def plot_preprocessing_ablation(
    delta_df: pd.DataFrame,
    out_path: Path,
    n_splits: int = 5,
) -> None:
    """Plot paired fold-level AURC deltas vs. cased baseline (grouped bars)."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
    })

    family_labels = [label for _, _, label in FAMILIES]
    y_map = {label: i for i, label in enumerate(family_labels)}

    fig, ax = plt.subplots(figsize=(6.8, 4.1))

    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.1, zorder=3)

    for i in range(len(family_labels) - 1):
        ax.axhline(i + 0.5, color="#e6e6e6", linewidth=0.9, zorder=0)

    bar_height = 0.21
    for variant_key, style in VARIANT_STYLES.items():
        sub = delta_df[delta_df["variant"] == variant_key]
        if sub.empty:
            continue

        y_pos = np.array([y_map[f] + style["offset"] for f in sub["family"]])
        means = sub["delta_aurc_mean"].to_numpy()
        ses = sub["delta_aurc_se"].to_numpy()

        ax.barh(
            y_pos,
            means,
            height=bar_height,
            color=style["color"],
            alpha=0.88,
            edgecolor="none",
            zorder=2,
        )
        ax.errorbar(
            means,
            y_pos,
            xerr=ses,
            fmt="none",
            ecolor="#222222",
            elinewidth=1.25,
            capsize=2.6,
            capthick=1.15,
            zorder=4,
        )

    if not delta_df.empty:
        low = min(
            0.0,
            float(
                (delta_df["delta_aurc_mean"] - delta_df["delta_aurc_se"]).min()
            ),
        )
        high = max(
            0.0,
            float(
                (delta_df["delta_aurc_mean"] + delta_df["delta_aurc_se"]).max()
            ),
        )
        span = max(high - low, 1e-6)
        right_pad = 0.02 * span if np.isclose(high, 0.0) else 0.06 * span
        ax.set_xlim(low - 0.06 * span, high + right_pad)

    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 4, 5, 10]))
    ax.tick_params(axis="x", labelsize=9.5)

    ax.set_yticks(range(len(family_labels)))
    ax.set_yticklabels(family_labels)
    ax.set_ylim(-0.55, len(family_labels) - 0.45)
    ax.invert_yaxis()

    ax.set_xlabel(
        r"$\Delta$ CV AURC vs. cased ($\times 10^{-2}$, $\leftarrow$ better)"
    )
    ax.grid(True, axis="x", linestyle=":", linewidth=0.6, alpha=0.55, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    variant_handles = [
        Patch(
            facecolor=style["color"],
            alpha=0.88,
            edgecolor="none",
            label=style["label"],
        )
        for style in VARIANT_STYLES.values()
    ]

    err_handle = ax.errorbar(
        [np.nan],
        [np.nan],
        xerr=[0.0],
        fmt="none",
        ecolor="#222222",
        elinewidth=1.25,
        capsize=2.6,
        capthick=1.15,
        label=rf"$\pm 1$ SE (paired, {n_splits}-fold CV)",
    )

    baseline_handle = _VerticalDashedMarker(color="#333333", linewidth=1.2)
    ref_handles = [baseline_handle, err_handle]

    fig.tight_layout(rect=[0.0, 0.14, 1.0, 1.0])

    leg1 = fig.legend(
        handles=variant_handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.12),
        ncol=len(variant_handles),
        frameon=False,
        columnspacing=1.5,
        handletextpad=0.5,
    )
    leg2 = fig.legend(
        handles=ref_handles,
        labels=["Baseline (cased = 0)", rf"$\pm 1$ SE (paired, {n_splits}-fold CV)"],
        handler_map={_VerticalDashedMarker: _VerticalDashedHandler()},
        loc="upper center",
        bbox_to_anchor=(0.54, 0.055),
        ncol=2,
        frameon=False,
        columnspacing=1.8,
        handletextpad=0.5,
        handlelength=1.4,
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


def main(short_name: str, seed: int, n_splits: int = 5) -> None:
    exp_dir = RESULTS_DIR / short_name / f"cv{n_splits}" / "cased_vs_uncased"
    cv_runs = load_experiment_runs(exp_dir, short_name, seed)
    folds = load_cv_splits(
        short_name=short_name, seed=seed, n_splits=n_splits
    )[1]

    summary_df, delta_df = build_representation_table(
        cv_runs, folds, n_splits=n_splits
    )

    out_dir = RESULTS_DIR / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = (
        out_dir / f"cased_vs_uncased_{short_name}_seed{seed}_cv{n_splits}.csv"
    )
    summary_df.to_csv(out_path, index=False)

    fig_path = (
        RESULTS_DIR
        / "figures"
        / f"cased_vs_uncased_{short_name}_seed{seed}_cv{n_splits}"
    )
    plot_preprocessing_ablation(delta_df, fig_path, n_splits=n_splits)

    print(f"Saved table:  {out_path}")
    print(f"Saved figure: {fig_path}.png / .pdf\n")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"]
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_splits", type=int, default=5)
    args = parser.parse_args()

    main(args.short_name, args.seed, n_splits=args.n_splits)