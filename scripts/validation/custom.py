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
    ("lr", "cBoW", "LR / cBoW"),
    ("lr", "cTF-IDF", "LR / cTF-IDF"),
    ("linear_svm", "cBoW", "SVM / cBoW"),
    ("linear_svm", "cTF-IDF", "SVM / cTF-IDF"),
]

FEATURE_BASELINE_MAP = {
    "cBoW": "BoW",
    "cTF-IDF": "TF-IDF",
}

# Zwycięzca z poprzedniego kroku (cased_vs_uncased)
BASELINE_EXP = "cased_vs_uncased"
BASELINE_REP = "text_expanded"
BASELINE_LOWER = True

# Wybrane progi Z wyświetlane pionowo pod sobą
Z_SCORES = [0, 1, 2, 3]

# Paleta bezpieczna dla daltonistów (Okabe-Ito)
TOKEN_STYLES = {
    "tokens_lower": {
        "label": "Uncased",
        "color": "#0072B2",
        "bar_offset": -0.27,
    },
    "tokens_filtered": {
        "label": "Filtered",
        "color": "#E69F00",
        "bar_offset": -0.09,
    },
    "tokens_lemmatized": {
        "label": "Lemmatized",
        "color": "#009E73",
        "bar_offset": 0.09,
    },
    "tokens_stemmed": {
        "label": "Stemmed",
        "color": "#D55E00",
        "bar_offset": 0.27,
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


def load_baseline_runs(
    exp_dir: Path, short_name: str, seed: int
) -> dict[tuple[str, str], dict]:
    """Load previous-step baseline runs (text_expanded + lowercase=True)."""
    settings_dir = exp_dir / "settings"
    preds_dir = exp_dir / "raw_predictions"
    runs = {}

    for settings_path in settings_dir.glob("*.json"):
        with open(settings_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        if (
            cfg.get("dataset") != short_name
            or cfg.get("seed") != seed
            or cfg.get("text_representation") != BASELINE_REP
            or cfg.get("lowercase") != BASELINE_LOWER
        ):
            continue

        run_id = settings_path.stem
        model_name = run_id.rsplit("_", 1)[0]
        pred_df = pd.read_csv(preds_dir / f"{run_id}.csv")

        runs[(model_name, cfg["features"])] = {
            "y_true": pred_df["true_label"].to_numpy(),
            "probs": pred_df["probability"].to_numpy(),
        }

    return runs


def load_custom_runs(
    exp_dir: Path, short_name: str, seed: int
) -> dict[tuple[str, str, str, float], dict]:
    """Load per-run CV predictions for custom tokenization & Z-pruning."""
    settings_dir = exp_dir / "settings"
    preds_dir = exp_dir / "raw_predictions"
    runs = {}

    for settings_path in settings_dir.glob("*.json"):
        with open(settings_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        if cfg.get("dataset") != short_name or cfg.get("seed") != seed:
            continue

        z_raw = cfg.get("Z-pruning", cfg.get("Z-prunning"))
        feat = cfg.get("features", cfg.get("variant"))
        token_type = cfg.get("token_type")
        if z_raw is None or feat is None or token_type not in TOKEN_STYLES:
            continue

        z_val = float(z_raw)
        if z_val not in Z_SCORES:
            continue

        run_id = settings_path.stem
        model_name = run_id.rsplit("_", 1)[0]
        pred_df = pd.read_csv(preds_dir / f"{run_id}.csv")

        runs[(model_name, feat, token_type, z_val)] = {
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


def _format_mean_std(values: np.ndarray) -> str:
    return f"{np.mean(values):.2f} ± {np.std(values, ddof=1):.2f}"


def build_combined_table(
    cv_runs: dict[tuple[str, str, str, float], dict],
    baseline_runs: dict[tuple[str, str], dict],
    folds: list[tuple[np.ndarray, np.ndarray]],
    n_splits: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare all custom tokenization + Z-pruning variants against sklearn baseline."""
    summary_rows = []
    delta_rows = []
    n_folds = len(folds)
    available_z = [float(z) for z in Z_SCORES if any(k[3] == float(z) for k in cv_runs)]

    for model_key, feat_key, family_label in FAMILIES:
        base_key = (model_key, FEATURE_BASELINE_MAP[feat_key])
        if base_key not in baseline_runs:
            raise ValueError(
                f"Missing previous-step baseline for {base_key} "
                f"({BASELINE_EXP}, {BASELINE_REP}, lowercase={BASELINE_LOWER})"
            )

        base_run = baseline_runs[base_key]
        base_arr = compute_fold_arrays(
            base_run["y_true"], base_run["probs"], folds
        )

        summary_rows.append({
            "Model / Features": family_label,
            "Tokenization": "Baseline (sklearn)",
            "Z": "-",
            f"{n_splits}-fold CV AURC (x1e-2, ↓)": _format_mean_std(
                base_arr["aurc"]
            ),
            f"{n_splits}-fold CV Acc (%, ↑)": _format_mean_std(base_arr["acc"]),
            f"{n_splits}-fold CV Macro F1 (%, ↑)": _format_mean_std(
                base_arr["f1"]
            ),
            "Δ AURC vs. baseline (x1e-2)": "0.00 ± 0.00",
        })

        for z_val in available_z:
            for tok_key, style in TOKEN_STYLES.items():
                key = (model_key, feat_key, tok_key, z_val)
                if key not in cv_runs:
                    continue

                run = cv_runs[key]
                if not np.array_equal(base_run["y_true"], run["y_true"]):
                    raise ValueError(
                        f"Mismatched true_label ordering between {base_key} and {key}"
                    )

                arr = compute_fold_arrays(run["y_true"], run["probs"], folds)
                d_aurc = arr["aurc"] - base_arr["aurc"]
                d_mean = float(np.mean(d_aurc))
                d_se = float(np.std(d_aurc, ddof=1) / np.sqrt(n_folds))

                summary_rows.append({
                    "Model / Features": family_label,
                    "Tokenization": style["label"],
                    "Z": f"{z_val:g}",
                    f"{n_splits}-fold CV AURC (x1e-2, ↓)": _format_mean_std(
                        arr["aurc"]
                    ),
                    f"{n_splits}-fold CV Acc (%, ↑)": _format_mean_std(
                        arr["acc"]
                    ),
                    f"{n_splits}-fold CV Macro F1 (%, ↑)": _format_mean_std(
                        arr["f1"]
                    ),
                    "Δ AURC vs. baseline (x1e-2)": f"{d_mean:+.2f} ± {d_se:.2f}",
                })

                delta_rows.append({
                    "family": family_label,
                    "token_type": tok_key,
                    "z": z_val,
                    "delta_aurc_mean": d_mean,
                    "delta_aurc_se": d_se,
                })

    return pd.DataFrame(summary_rows), pd.DataFrame(delta_rows)


def plot_combined_ablation(
    delta_df: pd.DataFrame,
    out_path: Path,
    n_splits: int = 5,
) -> None:
    """Plot stacked horizontal bar panels (one per family) across Z thresholds."""
    if delta_df.empty:
        raise ValueError("No data available to plot.")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
    })

    family_labels = [label for _, _, label in FAMILIES]
    z_values = [
        float(z) for z in Z_SCORES if float(z) in delta_df["z"].unique()
    ]
    z_labels = [rf"$Z = {z:g}$" for z in z_values]
    y_map = {z: i for i, z in enumerate(z_values)}

    fig, axes = plt.subplots(
        len(family_labels),
        1,
        figsize=(7.0, 2.45 * len(family_labels) + 0.6),
        sharex=True,
        squeeze=False,
    )
    axes = axes[:, 0]

    low = min(
        0.0,
        float((delta_df["delta_aurc_mean"] - delta_df["delta_aurc_se"]).min()),
    )
    high = max(
        0.0,
        float((delta_df["delta_aurc_mean"] + delta_df["delta_aurc_se"]).max()),
    )
    span = max(high - low, 1e-6)
    right_pad = 0.02 * span if np.isclose(high, 0.0) else 0.06 * span
    x_lim = (low - 0.06 * span, high + right_pad)

    bar_height = 0.17

    for ax, fam_label in zip(axes, family_labels):
        fam_df = delta_df[delta_df["family"] == fam_label]
        ax.set_title(fam_label, loc="left", fontweight="bold", pad=4)

        ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.1, zorder=3)
        for i in range(len(z_values) - 1):
            ax.axhline(i + 0.5, color="#e6e6e6", linewidth=0.9, zorder=0)

        for tok_key, style in TOKEN_STYLES.items():
            sub = fam_df[fam_df["token_type"] == tok_key]
            if sub.empty:
                continue

            y_pos = np.array(
                [y_map[z] + style["bar_offset"] for z in sub["z"]]
            )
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
                elinewidth=1.15,
                capsize=2.2,
                capthick=1.05,
                zorder=4,
            )

        ax.set_xlim(*x_lim)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 4, 5, 10]))
        ax.tick_params(axis="x", labelsize=9.5)

        ax.set_yticks(range(len(z_values)))
        ax.set_yticklabels(z_labels)
        ax.set_ylim(-0.55, len(z_values) - 0.45)
        ax.invert_yaxis()

        ax.grid(True, axis="x", linestyle=":", linewidth=0.6, alpha=0.55, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    bottom_ax = axes[-1]
    bottom_ax.set_xlabel(
        r"$\Delta$ CV AURC vs. sklearn baseline ($\times 10^{-2}$, $\leftarrow$ better)"
    )

    token_handles = [
        Patch(
            facecolor=style["color"],
            alpha=0.88,
            edgecolor="none",
            label=style["label"],
        )
        for style in TOKEN_STYLES.values()
    ]

    err_handle = bottom_ax.errorbar(
        [np.nan],
        [np.nan],
        xerr=[0.0],
        fmt="none",
        ecolor="#222222",
        elinewidth=1.15,
        capsize=2.2,
        capthick=1.05,
        label=rf"$\pm 1$ SE (paired, {n_splits}-fold CV)",
    )

    baseline_handle = _VerticalDashedMarker(color="#333333", linewidth=1.2)
    ref_handles = [baseline_handle, err_handle]

    leg1 = bottom_ax.legend(
        handles=token_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.26),
        ncol=len(token_handles),
        frameon=False,
        columnspacing=1.4,
        handletextpad=0.5,
    )
    bottom_ax.add_artist(leg1)
    leg2 = bottom_ax.legend(
        handles=ref_handles,
        labels=[
            "Baseline (sklearn = 0)",
            rf"$\pm 1$ SE (paired, {n_splits}-fold CV)",
        ],
        handler_map={_VerticalDashedMarker: _VerticalDashedHandler()},
        loc="upper center",
        bbox_to_anchor=(0.5, -0.41),
        ncol=2,
        frameon=False,
        columnspacing=1.8,
        handletextpad=0.5,
        handlelength=1.4,
    )

    fig.tight_layout(h_pad=1.0)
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
    cv_root = RESULTS_DIR / short_name / f"cv{n_splits}"
    baseline_dir = cv_root / BASELINE_EXP
    custom_dir = cv_root / "custom"

    baseline_runs = load_baseline_runs(baseline_dir, short_name, seed)
    if not baseline_runs:
        raise ValueError(
            f"No baseline runs found in {baseline_dir} "
            f"for dataset={short_name}, seed={seed}"
        )

    cv_runs = load_custom_runs(custom_dir, short_name, seed)
    if not cv_runs:
        raise ValueError(
            f"No custom runs found in {custom_dir} "
            f"for dataset={short_name}, seed={seed}"
        )

    folds = load_cv_splits(
        short_name=short_name, seed=seed, n_splits=n_splits
    )[1]

    tables_dir = RESULTS_DIR / "tables"
    figures_dir = RESULTS_DIR / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"{short_name}_seed{seed}_cv{n_splits}"

    summary_df, delta_df = build_combined_table(
        cv_runs, baseline_runs, folds, n_splits=n_splits
    )
    table_path = tables_dir / f"custom_ablation_{suffix}.csv"
    fig_path = figures_dir / f"custom_ablation_{suffix}"

    summary_df.to_csv(table_path, index=False)
    plot_combined_ablation(delta_df, fig_path, n_splits=n_splits)

    print(f"Saved table:  {table_path}")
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