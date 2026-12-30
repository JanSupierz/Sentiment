import argparse
import json
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import yaml

from src.utils.paths import RESULTS_DIR
from src.utils.splits import load_cv_splits
from src.utils.statistics import compute_aurc

FAMILIES = [
    ("lr", "BoW", "LR / BoW"),
    ("lr", "TF-IDF", "LR / TF-IDF"),
    ("linear_svm", "BoW", "SVM / BoW"),
    ("linear_svm", "TF-IDF", "SVM / TF-IDF"),
]

C_VALUES = [float(2**k) for k in range(-9, 10)]  # 2^-9 -> 2^9
BASELINE_C = 1.0
DEFAULT_CONFIG_DIR = Path("configs")
CONFIG_FILENAME = "traditional.yaml"

# Consistent visual style: color = model family, linestyle = feature type
PLOT_STYLES = {
    "SVM / TF-IDF": {"color": "#0072B2", "linestyle": "-", "marker": "o"},
    "LR / TF-IDF": {"color": "#D55E00", "linestyle": "-", "marker": "s"},
    "SVM / BoW": {"color": "#56B4E9", "linestyle": "--", "marker": "^"},
    "LR / BoW": {"color": "#E69F00", "linestyle": "--", "marker": "D"},
}


def _format_c_power_of_two(c_val: float) -> str:
  """Format C as '2^k' when it is an integer power of two."""
  if c_val > 0:
    exp = np.log2(c_val)
    if np.isclose(exp, round(exp)):
      return f"2^{int(round(exp))}"
  return f"{c_val:g}"


def save_best_config_yaml(
    metrics_df: pd.DataFrame,
    config_path: Path,
) -> None:
  """Save the selected C* (1-SE for CV, min AURC for holdout) to YAML."""
  if config_path.exists():
    with open(config_path, "r", encoding="utf-8") as f:
      loaded = yaml.safe_load(f)
      config = loaded if isinstance(loaded, dict) else {}
  else:
    config = {}

  for model_key, feat_key, family_label in FAMILIES:
    sub = metrics_df[metrics_df["family"] == family_label]
    if sub.empty or not sub["is_selected"].any():
      continue

    chosen = sub[sub["is_selected"]].iloc[0]
    model_cfg = config.setdefault(model_key, {})
    model_cfg[feat_key] = {"C": float(chosen["c_val"])}

  config_path.parent.mkdir(parents=True, exist_ok=True)
  with open(config_path, "w", encoding="utf-8") as f:
    yaml.safe_dump(config, f, sort_keys=False, default_flow_style=False)


def load_experiment_runs(
    exp_dir: Path, short_name: str, seed: int
) -> dict[tuple, dict]:
  """Load per-run predictions matching dataset, seed, and C sweep."""
  settings_dir = exp_dir / "settings"
  preds_dir = exp_dir / "raw_predictions"
  runs = {}

  for settings_path in sorted(
      settings_dir.glob("*.json"), key=lambda p: p.stat().st_mtime
  ):
    with open(settings_path, "r", encoding="utf-8") as f:
      cfg = json.load(f)

    if cfg.get("dataset") != short_name or cfg.get("seed") != seed:
      continue
    if "C" not in cfg or "features" not in cfg:
      continue

    run_id = settings_path.stem
    pred_path = preds_dir / f"{run_id}.csv"
    if not pred_path.exists():
      continue

    model_name = run_id.rsplit("_", 1)[0]
    pred_df = pd.read_csv(pred_path)

    key = (model_name, cfg["features"], float(cfg["C"]))
    runs[key] = {
        "y_true": pred_df["true_label"].to_numpy(),
        "probs": pred_df["probability"].to_numpy(),
    }

  return runs


def compute_metrics(
    cv_runs: dict[tuple, dict],
    folds: list[tuple[np.ndarray, np.ndarray] | None],
) -> pd.DataFrame:
  """Compute CV (1-SE selection) or holdout (min AURC selection) metrics."""
  n_folds = len(folds)
  is_holdout = n_folds == 1
  records = []

  for model_key, feat_key, family_label in FAMILIES:
    family_records = []

    for c_val in C_VALUES:
      key = (model_key, feat_key, c_val)
      if key not in cv_runs:
        continue

      cv_data = cv_runs[key]
      y_cv = cv_data["y_true"]
      probs_cv = cv_data["probs"]
      preds_cv = (probs_cv > 0.5).astype(int)

      if is_holdout:
        fold_aurcs = [compute_aurc(y_cv, probs_cv)]
        fold_accs = [accuracy_score(y_cv, preds_cv)]
        fold_f1s = [f1_score(y_cv, preds_cv, average="macro")]
        aurc_std = acc_std = f1_std = 0.0
      else:
        fold_aurcs = [
            compute_aurc(y_cv[val_idx], probs_cv[val_idx])
            for _, val_idx in folds
        ]
        fold_accs = [
            accuracy_score(y_cv[val_idx], preds_cv[val_idx])
            for _, val_idx in folds
        ]
        fold_f1s = [
            f1_score(y_cv[val_idx], preds_cv[val_idx], average="macro")
            for _, val_idx in folds
        ]
        aurc_std = float(np.std(fold_aurcs, ddof=1) * 100)
        acc_std = float(np.std(fold_accs, ddof=1) * 100)
        f1_std = float(np.std(fold_f1s, ddof=1) * 100)

      aurc_mean = float(np.mean(fold_aurcs) * 100)
      aurc_se = 0.0 if is_holdout else float(aurc_std / np.sqrt(n_folds))

      family_records.append({
          "family": family_label,
          "c_val": c_val,
          "n_folds": n_folds,
          "cv_aurc_mean": aurc_mean,
          "cv_aurc_std": aurc_std,
          "cv_aurc_se": aurc_se,
          "cv_acc_mean": float(np.mean(fold_accs) * 100),
          "cv_acc_std": acc_std,
          "cv_f1_mean": float(np.mean(fold_f1s) * 100),
          "cv_f1_std": f1_std,
          "is_within_1se": False,
          "is_selected": False,
      })

    if not family_records:
      continue

    fam_df = pd.DataFrame(family_records)

    # Empirical minimum AURC (break ties by higher ACC, then smaller C)
    min_idx = (
        fam_df.dropna(subset=["cv_aurc_mean"])
        .sort_values(
            by=["cv_aurc_mean", "cv_acc_mean", "c_val"],
            ascending=[True, False, True],
        )
        .index[0]
    )

    if is_holdout:
      # Holdout validation (cv1): no cross-fold SE, pick minimum directly
      fam_df.loc[min_idx, "is_selected"] = True
    else:
      threshold_1se = float(
          fam_df.loc[min_idx, "cv_aurc_mean"]
          + fam_df.loc[min_idx, "cv_aurc_se"]
      )
      fam_df["is_within_1se"] = fam_df["cv_aurc_mean"] <= threshold_1se + 1e-12

      # Classic 1-SE rule: select the strongest regularization (smallest C)
      # whose CV AURC is within one standard error of the minimum
      selected_idx = (
          fam_df[fam_df["is_within_1se"]]
          .sort_values(by="c_val", ascending=True)
          .index[0]
      )
      fam_df.loc[selected_idx, "is_selected"] = True

    records.extend(fam_df.to_dict(orient="records"))

  return pd.DataFrame(records)


def build_summary_table(
    metrics_df: pd.DataFrame, n_splits: int | None = None
) -> pd.DataFrame:
  """Build minimal 4-row summary table for CV or holdout validation."""
  if n_splits is None:
    n_splits = (
        int(metrics_df["n_folds"].iloc[0])
        if not metrics_df.empty and "n_folds" in metrics_df.columns
        else 5
    )
  is_holdout = n_splits == 1
  rows = []

  for _, _, family_label in FAMILIES:
    sub = metrics_df[metrics_df["family"] == family_label]
    if sub.empty or not sub["is_selected"].any():
      continue

    chosen = sub[sub["is_selected"]].iloc[0]
    if is_holdout:
      rows.append({
          "Model / Features": family_label,
          "C*": _format_c_power_of_two(chosen["c_val"]),
          "Val AURC (x1e-2, ↓)": f"{chosen['cv_aurc_mean']:.2f}",
          "Val Acc (%, ↑)": f"{chosen['cv_acc_mean']:.2f}",
          "Val Macro F1 (%, ↑)": f"{chosen['cv_f1_mean']:.2f}",
      })
    else:
      rows.append({
          "Model / Features": family_label,
          "C*": _format_c_power_of_two(chosen["c_val"]),
          "CV AURC (x1e-2, ↓)": (
              f"{chosen['cv_aurc_mean']:.2f} ± {chosen['cv_aurc_std']:.2f}"
          ),
          "CV Acc (%, ↑)": (
              f"{chosen['cv_acc_mean']:.2f} ± {chosen['cv_acc_std']:.2f}"
          ),
          "CV Macro F1 (%, ↑)": (
              f"{chosen['cv_f1_mean']:.2f} ± {chosen['cv_f1_std']:.2f}"
          ),
      })

  return pd.DataFrame(rows)


def plot_regularization_sensitivity(
    metrics_df: pd.DataFrame,
    out_path: Path,
    short_name: str,
    n_splits: int = 5,
) -> None:
  """Plot AURC sensitivity over C for CV (1-SE) or holdout (min AURC)."""
  is_holdout = n_splits == 1

  plt.rcParams.update({
      "font.family": "sans-serif",
      "font.size": 10,
      "axes.titlesize": 11,
      "axes.labelsize": 10,
      "legend.fontsize": 9,
  })

  fig, ax = plt.subplots(figsize=(8.2, 4.4))

  ax.axvline(
      BASELINE_C,
      color="#666666",
      linestyle=":",
      linewidth=1.2,
      zorder=1,
  )

  legend_handles = [
      Line2D(
          [],
          [],
          color="#666666",
          linestyle=":",
          linewidth=1.2,
          label="Default ($C = 1$)",
      )
  ]

  for _, _, family_label in FAMILIES:
    sub = metrics_df[metrics_df["family"] == family_label].sort_values("c_val")
    if sub.empty or not sub["is_selected"].any():
      continue

    style = PLOT_STYLES[family_label]
    x = sub["c_val"].to_numpy()
    y = sub["cv_aurc_mean"].to_numpy()
    chosen_row = sub[sub["is_selected"]].iloc[0]

    # Plot line only; markers are drawn separately below
    ax.plot(
        x,
        y,
        color=style["color"],
        linestyle=style["linestyle"],
        linewidth=1.8,
        zorder=2,
    )

    if is_holdout:
      non_sel_mask = ~sub["is_selected"]
      if non_sel_mask.any():
        ax.scatter(
            sub.loc[non_sel_mask, "c_val"],
            sub.loc[non_sel_mask, "cv_aurc_mean"],
            color=style["color"],
            edgecolor="none",
            marker=style["marker"],
            s=28,
            zorder=3,
        )
    else:
      se = sub["cv_aurc_se"].to_numpy()
      # Shaded band representing +/- 1 standard error across CV folds
      ax.fill_between(
          x, y - se, y + se, color=style["color"], alpha=0.18, zorder=1
      )

      # Points outside 1-SE -> filled markers
      out_mask = ~sub["is_within_1se"]
      if out_mask.any():
        ax.scatter(
            sub.loc[out_mask, "c_val"],
            sub.loc[out_mask, "cv_aurc_mean"],
            color=style["color"],
            edgecolor="none",
            marker=style["marker"],
            s=28,
            zorder=3,
        )

      # Points within 1-SE (excluding selected C*) -> unfilled (hollow) markers
      in_mask = sub["is_within_1se"] & (~sub["is_selected"])
      if in_mask.any():
        ax.scatter(
            sub.loc[in_mask, "c_val"],
            sub.loc[in_mask, "cv_aurc_mean"],
            facecolor="white",
            edgecolor=style["color"],
            linewidth=1.4,
            marker=style["marker"],
            s=32,
            zorder=4,
        )

    # Highlight the selected C* with a star marker
    ax.scatter(
        chosen_row["c_val"],
        chosen_row["cv_aurc_mean"],
        color=style["color"],
        edgecolor="black",
        linewidth=0.9,
        marker="*",
        s=165,
        zorder=5,
    )

    legend_handles.append(
        Line2D(
            [],
            [],
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=5,
            linewidth=1.8,
            label=family_label,
        )
    )

  if is_holdout:
    legend_handles.append(
        Line2D(
            [],
            [],
            color="none",
            marker="*",
            markerfacecolor="#444444",
            markeredgecolor="black",
            markeredgewidth=0.8,
            markersize=10,
            label=r"Selected $C^*$ (min AURC)",
        )
    )
  else:
    # Proxy handles for the +/- 1 SE band and marker semantics
    legend_handles.extend([
        Patch(facecolor="#666666", alpha=0.22, label=r"$\pm 1$ SE (CV)"),
        Line2D(
            [],
            [],
            color="none",
            marker="o",
            markerfacecolor="#444444",
            markeredgecolor="none",
            markersize=5.5,
            label="Outside 1-SE",
        ),
        Line2D(
            [],
            [],
            color="none",
            marker="o",
            markerfacecolor="white",
            markeredgecolor="#444444",
            markeredgewidth=1.4,
            markersize=5.5,
            label="Within 1-SE",
        ),
        Line2D(
            [],
            [],
            color="none",
            marker="*",
            markerfacecolor="#444444",
            markeredgecolor="black",
            markeredgewidth=0.8,
            markersize=10,
            label=r"Selected $C^*$ (1-SE rule)",
        ),
    ])

  ax.set_xscale("log", base=2)
  unique_c = sorted(metrics_df["c_val"].unique())
  ax.set_xticks(unique_c)
  ax.set_xticklabels([rf"$2^{{{int(round(np.log2(c)))}}}$" for c in unique_c])

  ax.set_xlabel("Inverse Regularization Strength ($C$, $\\log_2$ scale)")
  if is_holdout:
    ax.set_ylabel(r"Validation AURC ($\times 10^{-2}$, $\downarrow$)")
    ax.set_title(
        f"Regularization Sensitivity — AURC ({short_name.upper()}, "
        "Holdout Validation)"
    )
  else:
    ax.set_ylabel(rf"{n_splits}-fold CV AURC ($\times 10^{{-2}}$, $\downarrow$)")
    ax.set_title(
        f"Regularization Sensitivity — AURC ({short_name.upper()}, "
        f"{n_splits}-fold CV, 1-SE Rule)"
    )

  ax.grid(True, which="major", linestyle="--", linewidth=0.5, alpha=0.45)
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)
  ax.legend(
      handles=legend_handles,
      frameon=True,
      facecolor="white",
      framealpha=0.9,
      loc="upper right",
  )

  fig.tight_layout()
  out_path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
  fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
  plt.close(fig)


def main(short_name: str, seed: int, n_splits: int = 5) -> None:
  cv_runs = load_experiment_runs(
      RESULTS_DIR / f"{short_name}/cv{n_splits}" / "regularization",
      short_name,
      seed,
  )
  folds = (
      [None]
      if n_splits == 1
      else load_cv_splits(short_name=short_name, seed=seed, n_splits=n_splits)[
          1
      ]
  )

  metrics_df = compute_metrics(cv_runs, folds)
  summary_df = build_summary_table(metrics_df, n_splits=n_splits)

  tables_dir = RESULTS_DIR / "tables"
  tables_dir.mkdir(parents=True, exist_ok=True)
  table_path = (
      tables_dir / f"regularization_{short_name}_seed{seed}_cv{n_splits}.csv"
  )
  summary_df.to_csv(table_path, index=False)

  fig_path = (
      RESULTS_DIR
      / "figures"
      / f"regularization_{short_name}_seed{seed}_cv{n_splits}"
  )
  plot_regularization_sensitivity(
      metrics_df, fig_path, short_name, n_splits=n_splits
  )

  print(f"Saved table:       {table_path}")
  print(f"Saved figure:      {fig_path}.png / .pdf\n")

  config_path = DEFAULT_CONFIG_DIR / short_name / CONFIG_FILENAME
  save_best_config_yaml(metrics_df, config_path)
  print(f"\nSaved best config: {config_path}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"]
  )
  parser.add_argument("--seed", type=int, required=True)
  parser.add_argument("--n_splits", type=int, default=5)
  args = parser.parse_args()

  main(args.short_name, args.seed, n_splits=args.n_splits)