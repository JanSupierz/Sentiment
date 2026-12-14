import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
import yaml

from src.preprocessing.splits import load_cv_splits
from src.utils.paths import FIGURES_DIR, RESULTS_DIR

sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)


@dataclass(frozen=True)
class PlotConfig:
    title_size: int = 22
    subtitle_size: int = 18
    label_size: int = 15
    tick_size: int = 15
    legend_size: int = 15


def _clean_model_label(name: str) -> str:
    name = name.replace("linear_svm", "SVM").replace("logreg", "LR")
    return re.sub(r"(?<![a-zA-Z])lr(?![a-zA-Z])", "LR", name)


def load_runs(exp_dir: Path, exp_name: str, short_name: str, seed: int) -> list[tuple[str, np.ndarray, dict]]:
    raw_dir = exp_dir / "raw_predictions"
    settings_dir = exp_dir / "settings"
    runs = []

    for csv_path in sorted(raw_dir.glob("*.csv")):
        with open(settings_dir / f"{csv_path.stem}.json", "r") as f:
            data = json.load(f)
        settings = data.get("settings", data)

        if settings.get("dataset") != short_name or int(settings.get("seed")) != seed:
            continue

        probs = pd.read_csv(csv_path)["probability"].to_numpy(dtype=float)
        runs.append((f"{exp_name}/{csv_path.stem}", probs, settings))

    return runs


def sweep_exact_cascade(base_probs: np.ndarray, bert_preds: np.ndarray, y_true: np.ndarray) -> pd.DataFrame:
    certainty_thresholds = np.linspace(0.500, 1.0, 200)
    base_preds = (base_probs > 0.5).astype(int)

    results = []
    for c in certainty_thresholds:
        lower_bound = 1.0 - c
        if c >= 1.0:
            certain_mask = np.zeros_like(base_probs, dtype=bool)
        else:
            certain_mask = (base_probs >= c) | (base_probs <= lower_bound)

        delegated_mask = ~certain_mask
        cov = float(certain_mask.mean())
        delegated = 1.0 - cov

        local_acc = float((base_preds[certain_mask] == y_true[certain_mask]).mean()) if cov > 0 else 1.0
        base_correct = (base_preds[certain_mask] == y_true[certain_mask]).sum()
        bert_correct = (bert_preds[delegated_mask] == y_true[delegated_mask]).sum()
        hybrid_acc = float((base_correct + bert_correct) / len(y_true))

        results.append((c, cov, delegated, local_acc, hybrid_acc))

    return pd.DataFrame(
        results,
        columns=["Certainty_Threshold", "Coverage", "Delegated", "Local_Accuracy", "Hybrid_Accuracy"],
    )


def select_threshold(curve_df: pd.DataFrame, n_samples: int, use_1se: bool = False) -> pd.Series:
    best_row = curve_df.loc[curve_df["Hybrid_Accuracy"].idxmax()]
    if not use_1se:
        return best_row

    max_acc = float(best_row["Hybrid_Accuracy"])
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
    base_preds = (base_probs > 0.5).astype(int)
    fold_stats = []

    for train_idx, val_idx in folds:
        tr_curve = sweep_exact_cascade(base_probs[train_idx], bert_preds[train_idx], y_true[train_idx])
        chosen = select_threshold(tr_curve, len(train_idx), use_1se=use_1se)
        c = float(chosen["Certainty_Threshold"])

        val_probs = base_probs[val_idx]
        certain_mask = (val_probs >= c) | (val_probs <= (1.0 - c))
        hybrid_preds = np.where(certain_mask, base_preds[val_idx], bert_preds[val_idx])

        fold_stats.append((
            c,
            float((~certain_mask).mean()),
            float((hybrid_preds == y_true[val_idx]).mean()),
        ))

    arr = np.asarray(fold_stats)
    return {
        "certainty_mean": round(float(arr[:, 0].mean()), 4),
        "certainty_std": round(float(arr[:, 0].std(ddof=1)), 4),
        "delegated_mean": round(float(arr[:, 1].mean()), 4),
        "delegated_std": round(float(arr[:, 1].std(ddof=1)), 4),
        "hybrid_acc_mean": round(float(arr[:, 2].mean()), 4),
        "hybrid_acc_std": round(float(arr[:, 2].std(ddof=1)), 4),
    }


def build_cascade_probs(base_probs: np.ndarray, bert_probs: np.ndarray, certainty_threshold: float) -> np.ndarray:
    lower_bound = 1.0 - certainty_threshold
    if certainty_threshold >= 1.0:
        certain_mask = np.zeros_like(base_probs, dtype=bool)
    else:
        certain_mask = (base_probs >= certainty_threshold) | (base_probs <= lower_bound)
    return np.where(certain_mask, base_probs, bert_probs)


def plot_cascade_metrics(
    df_subset: pd.DataFrame,
    model_name_label: str,
    bert_global_acc: float,
    n_samples: int,
    fig_dir: Path,
    style: PlotConfig,
) -> None:
    if df_subset.empty:
        print(f"Skipping plots for {model_name_label}: no data found.")
        return

    best_row = select_threshold(df_subset, n_samples, use_1se=False)
    winner_curve = df_subset[df_subset["Model"] == best_row["Model"]]
    se_row = select_threshold(winner_curve, n_samples, use_1se=True)

    top_models = (
        df_subset.groupby("Model")["Hybrid_Accuracy"]
        .max()
        .sort_values(ascending=False)
        .head(4)
        .index.tolist()
    )
    plot_df = df_subset[df_subset["Model"].isin(top_models)].copy()
    plot_df["Model"] = plot_df["Model"].map(_clean_model_label)
    clean_top_models = [_clean_model_label(m) for m in top_models]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(24, 7))
    palette = dict(zip(clean_top_models, sns.color_palette("tab10", len(clean_top_models))))

    sns.lineplot(
        data=plot_df, x="Certainty_Threshold", y="Local_Accuracy", hue="Model",
        style="Model", dashes=True, alpha=0.8, palette=palette, ax=ax1, linewidth=2.5, legend=False,
    )
    ax1.set_title("1. Local Accuracy on Retained Data", fontsize=style.subtitle_size)
    ax1.set_xlabel("Model Prediction Certainty (%)", fontsize=style.label_size)
    ax1.set_ylabel("Local Accuracy (%)", fontsize=style.label_size)
    ax1.set_xlim(0.5, 1.0)
    ymin, _ = ax1.get_ylim()
    ax1.set_ylim(ymin, 1.0)

    sns.lineplot(
        data=plot_df, x="Certainty_Threshold", y="Delegated", hue="Model",
        style="Model", dashes=True, alpha=0.8, palette=palette, ax=ax2, linewidth=2.5, legend=False,
    )
    ax2.set_title("2. Workload Management (Deferral Curve)", fontsize=style.subtitle_size)
    ax2.set_xlabel("Model Prediction Certainty (%)", fontsize=style.label_size)
    ax2.set_ylabel("Data Delegated to BERT (%)", fontsize=style.label_size)
    ax2.set_xlim(0.5, 1.0)
    ax2.set_ylim(0.0, 1.0)

    sns.lineplot(
        data=plot_df, x="Delegated", y="Hybrid_Accuracy", hue="Model",
        style="Model", dashes=True, alpha=0.8, palette=palette, ax=ax3, linewidth=2.5,
    )
    ax3.axhline(
        bert_global_acc, color="black", linestyle="--", linewidth=2,
        label=f"BERT Baseline ({bert_global_acc:.1%})",
    )
    ax3.plot(
        best_row["Delegated"], best_row["Hybrid_Accuracy"], marker="*", markersize=18,
        color="gold", markeredgecolor="black", zorder=10,
        label=f"Max-Acc Peak ({best_row['Hybrid_Accuracy']:.1%})",
    )
    ax3.plot(
        se_row["Delegated"], se_row["Hybrid_Accuracy"], marker="D", markersize=10,
        color="deepskyblue", markeredgecolor="black", zorder=10,
        label=f"1-SE Cost-Optimal ({se_row['Hybrid_Accuracy']:.1%})",
    )
    ax3.set_title("3. Global System Optimization Score", fontsize=style.subtitle_size)
    ax3.set_xlabel("Data Delegated to BERT (%)", fontsize=style.label_size)
    ax3.set_ylabel("Combined Cascade Accuracy (%)", fontsize=style.label_size)
    ax3.set_xlim(0.0, 1.0)
    ax3.legend(fontsize=style.legend_size, loc="lower right")

    for ax in (ax1, ax2, ax3):
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        ax.tick_params(axis="both", which="major", labelsize=style.tick_size)

    plt.tight_layout()
    plot_path = fig_dir / f"{model_name_label.lower()}_accuracy_coverage_tradeoff.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {model_name_label} trade-off graphs to: {plot_path}")


def main(short_name: str, seed: int, n_splits: int, experiments: list[str], bert_name: str = "bert") -> None:
    cv_dir = RESULTS_DIR / f"cv{n_splits}"
    exp_tag = "_".join(experiments)
    out_dir = cv_dir / "cascade" / short_name / exp_tag
    fig_dir = FIGURES_DIR / short_name / f"cv{n_splits}" / exp_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    dev_ds, folds = load_cv_splits(short_name=short_name, seed=seed, n_splits=n_splits)
    y_true = np.asarray(dev_ds["label"], dtype=np.int32)
    n_samples = len(y_true)

    bert_runs = load_runs(cv_dir / bert_name, bert_name, short_name, seed)
    if not bert_runs:
        raise FileNotFoundError(f"No BERT run found for dataset={short_name}, seed={seed} in {cv_dir / bert_name}")

    bert_label, bert_probs, _ = bert_runs[-1]
    bert_preds = (bert_probs > 0.5).astype(int)
    bert_global_acc = float((bert_preds == y_true).mean())

    all_results = []
    probs_by_model = {}
    settings_by_model = {}

    for exp in experiments:
        for label, base_probs, settings in load_runs(cv_dir / exp, exp, short_name, seed):
            metrics_df = sweep_exact_cascade(base_probs, bert_preds, y_true)
            metrics_df["Model"] = label
            all_results.append(metrics_df)
            probs_by_model[label] = base_probs
            settings_by_model[label] = settings

    if not all_results:
        raise RuntimeError(f"No classical runs found for dataset={short_name}, seed={seed} in {experiments}")

    curve_df = pd.concat(all_results, ignore_index=True)

    # Select winner based on peak Hybrid Accuracy, then extract both Max-Acc and 1-SE operating points
    max_row = select_threshold(curve_df, n_samples, use_1se=False)
    winner_name = str(max_row["Model"])
    winner_probs = probs_by_model[winner_name]
    winner_curve = curve_df[curve_df["Model"] == winner_name]
    se_row = select_threshold(winner_curve, n_samples, use_1se=True)

    cv_max = validate_threshold_oof(winner_probs, bert_preds, y_true, folds, use_1se=False)
    cv_1se = validate_threshold_oof(winner_probs, bert_preds, y_true, folds, use_1se=True)

    # Save OOF cascade probabilities for downstream McNemar & table scripts
    for mode_name, row in [("max_acc", max_row), ("1se", se_row)]:
        casc_probs = build_cascade_probs(winner_probs, bert_probs, float(row["Certainty_Threshold"]))
        pd.DataFrame({"probability": casc_probs}).to_csv(out_dir / f"cascade_oof_{mode_name}.csv", index=False)

    best_params = {
        "dataset": short_name,
        "seed": seed,
        "n_splits": n_splits,
        "base_model": winner_name,
        "bert_model": bert_label,
        "settings": settings_by_model[winner_name],
        "bert_baseline_acc": round(bert_global_acc, 4),
        "cascade": {
            "delegation_threshold": round(1.0 - float(se_row["Certainty_Threshold"]), 4),
            "max_acc": {
                "certainty_threshold": round(float(max_row["Certainty_Threshold"]), 4),
                "delegation_threshold": round(1.0 - float(max_row["Certainty_Threshold"]), 4),
                "delegated_ratio": round(float(max_row["Delegated"]), 4),
                "oof_hybrid_acc": round(float(max_row["Hybrid_Accuracy"]), 4),
                "cv_folds": cv_max,
            },
            "one_se": {
                "certainty_threshold": round(float(se_row["Certainty_Threshold"]), 4),
                "delegation_threshold": round(1.0 - float(se_row["Certainty_Threshold"]), 4),
                "delegated_ratio": round(float(se_row["Delegated"]), 4),
                "oof_hybrid_acc": round(float(se_row["Hybrid_Accuracy"]), 4),
                "cv_folds": cv_1se,
            },
        },
    }
    out_yaml = out_dir / "best_params.yaml"
    with open(out_yaml, "w") as f:
        yaml.safe_dump(best_params, f, sort_keys=False)

    print(f"\nCASCADE OPTIMIZATION WINNER: {winner_name} (BERT baseline: {bert_global_acc:.2%})")
    print(
        f"[Max-Acc] OOF Acc: {max_row['Hybrid_Accuracy']:.2%} ({max_row['Hybrid_Accuracy'] - bert_global_acc:+.2%}) | "
        f"Cutoff: {max_row['Certainty_Threshold']:.1%} | Delegated: {max_row['Delegated']:.2%} | "
        f"CV folds: {cv_max['hybrid_acc_mean']:.2%} ± {cv_max['hybrid_acc_std']:.2%}"
    )
    print(
        f"[1-SE]    OOF Acc: {se_row['Hybrid_Accuracy']:.2%} ({se_row['Hybrid_Accuracy'] - bert_global_acc:+.2%}) | "
        f"Cutoff: {se_row['Certainty_Threshold']:.1%} | Delegated: {se_row['Delegated']:.2%} | "
        f"CV folds: {cv_1se['hybrid_acc_mean']:.2%} ± {cv_1se['hybrid_acc_std']:.2%}"
    )
    print(f"-> Saved optimal config & OOF predictions to: {out_dir}\n")

    style = PlotConfig()
    plot_cascade_metrics(
        curve_df[curve_df["Model"].str.contains("svm", case=False, na=False)],
        "SVM", bert_global_acc, n_samples, fig_dir, style,
    )
    plot_cascade_metrics(
        curve_df[curve_df["Model"].str.contains("lr", case=False, na=False)],
        "LR", bert_global_acc, n_samples, fig_dir, style,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--bert_name", type=str, default="bert")
    parser.add_argument("--experiments", nargs="+", required=True)
    args = parser.parse_args()

    main(args.short_name, args.seed, args.n_splits, args.experiments, args.bert_name)