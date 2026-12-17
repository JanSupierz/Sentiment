import argparse
import json
from pathlib import Path

from matplotlib.colors import to_rgba
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import yaml

from src.preprocessing.splits import load_cv_splits
from src.utils.paths import RESULTS_DIR
from src.utils.statistics import holm_bonferroni, mcnemar_pvalue

FAMILIES = [
    ("lr", "BoW", "LR / BoW"),
    ("lr", "TF-IDF", "LR / TF-IDF"),
    ("linear_svm", "BoW", "SVM / BoW"),
    ("linear_svm", "TF-IDF", "SVM / TF-IDF"),
]

C_VALUES = [float(2**k) for k in range(-8, 6)]  # 2^-8 -> 2^5
BASELINE_C = 1.0

# Spójny styl wizualny: kolor = model, linia ciągła/przerywana = TF-IDF/BoW
PLOT_STYLES = {
    "SVM / TF-IDF": {"color": "#0072B2", "linestyle": "-", "marker": "o"},
    "LR / TF-IDF": {"color": "#D55E00", "linestyle": "-", "marker": "s"},
    "SVM / BoW": {"color": "#56B4E9", "linestyle": "--", "marker": "^"},
    "LR / BoW": {"color": "#E69F00", "linestyle": "--", "marker": "D"},
}


def save_best_config(
    metrics_df: pd.DataFrame,
    mode: str,
    config_path: Path = Path("configs/traditional.yaml"),
    alpha: float = 0.05,
) -> None:
  """Zapisuje C* do configs/traditional.yaml tylko jeśli jest istotnie lepsze od C=1."""
  score_col = "cv_mean" if mode in ("cv", "both") else "stat_acc"

  if config_path.exists():
    with open(config_path, "r", encoding="utf-8") as f:
      config = yaml.safe_load(f) or {}
  else:
    config = {}

  for model_key, feat_key, family_label in FAMILIES:
    sub = metrics_df[metrics_df["family"] == family_label]
    if sub.empty:
      continue

    sig = sub[
        (~sub["is_baseline"])
        & (sub["delta"] > 0)
        & (sub["adj_pval"] < alpha)
    ]

    if not sig.empty:
      best_c = float(sig.loc[sig[score_col].idxmax(), "c_val"])
    else:
      best_c = BASELINE_C

    model_cfg = config.setdefault(model_key, {})
    feat_cfg = model_cfg.setdefault(feat_key, {})
    feat_cfg["C"] = best_c

  config_path.parent.mkdir(parents=True, exist_ok=True)
  with open(config_path, "w", encoding="utf-8") as f:
    yaml.safe_dump(config, f, sort_keys=False, default_flow_style=False)


def format_pvalue(p: float, delta: float) -> str:
  if p < 0.001:
    stars = "***"
  elif p < 0.01:
    stars = "**"
  elif p < 0.05:
    stars = "*"
  else:
    stars = ""

  arrow = (" ↑" if delta > 0 else " ↓") if stars else ""
  val = "< 0.0001" if p < 1e-4 else f"{p:.4f}"
  return f"{val}{stars}{arrow}"


def load_experiment_runs(
    exp_dir: Path, short_name: str, seed: int
) -> dict[tuple, dict]:
  settings_dir = exp_dir / "settings"
  preds_dir = exp_dir / "raw_predictions"
  runs = {}

  for settings_path in settings_dir.glob("*.json"):
    with open(settings_path, "r", encoding="utf-8") as f:
      cfg = json.load(f)

    if cfg.get("dataset") != short_name or cfg.get("seed") != seed:
      continue
    if "C" not in cfg:
      continue

    run_id = settings_path.stem
    model_name = run_id.rsplit("_", 1)[0]
    pred_df = pd.read_csv(preds_dir / f"{run_id}.csv")

    key = (model_name, cfg["features"], float(cfg["C"]))
    runs[key] = {
        "y_true": pred_df["true_label"].to_numpy(),
        "probs": pred_df["probability"].to_numpy(),
    }

  return runs


def compute_metrics(
    cv_runs: dict[tuple, dict] | None,
    test_runs: dict[tuple, dict] | None,
    folds: list[tuple[np.ndarray, np.ndarray]] | None,
) -> pd.DataFrame:
  """Zwraca numeryczny DataFrame ze wszystkimi metrykami i p-value."""
  use_cv = cv_runs is not None
  stat_runs = test_runs if test_runs is not None else cv_runs
  records = []

  for model_key, feat_key, family_label in FAMILIES:
    baseline_stat = stat_runs[(model_key, feat_key, BASELINE_C)]
    y_stat = baseline_stat["y_true"]
    baseline_probs = baseline_stat["probs"]
    baseline_acc = (
        accuracy_score(y_stat, (baseline_probs > 0.5).astype(int)) * 100
    )

    raw_pvals = []
    family_records = []

    for c_val in C_VALUES:
      if (model_key, feat_key, c_val) not in stat_runs:
        continue

      rec = {
          "family": family_label,
          "c_val": c_val,
          "cv_mean": np.nan,
          "cv_std": np.nan,
      }

      if use_cv:
        cv_data = cv_runs[(model_key, feat_key, c_val)]
        y_cv = cv_data["y_true"]
        preds_cv = (cv_data["probs"] > 0.5).astype(int)
        fold_accs = [
            accuracy_score(y_cv[val_idx], preds_cv[val_idx])
            for _, val_idx in folds
        ]
        rec["cv_mean"] = float(np.mean(fold_accs) * 100)
        rec["cv_std"] = float(np.std(fold_accs, ddof=1) * 100)

      stat_data = stat_runs[(model_key, feat_key, c_val)]
      preds_stat = (stat_data["probs"] > 0.5).astype(int)
      stat_acc = accuracy_score(y_stat, preds_stat) * 100
      stat_f1 = f1_score(y_stat, preds_stat, average="macro") * 100

      is_baseline = bool(np.isclose(c_val, BASELINE_C))
      if not is_baseline:
        raw_pvals.append(
            mcnemar_pvalue(y_stat, baseline_probs, stat_data["probs"])
        )

      rec.update({
          "stat_acc": float(stat_acc),
          "stat_f1": float(stat_f1),
          "delta": float(stat_acc - baseline_acc),
          "is_baseline": is_baseline,
      })
      family_records.append(rec)

    adj_iter = iter(holm_bonferroni(raw_pvals))
    for rec in family_records:
      rec["adj_pval"] = np.nan if rec["is_baseline"] else float(next(adj_iter))
      records.append(rec)

  return pd.DataFrame(records)


def build_full_table(
    metrics_df: pd.DataFrame, mode: str, n_splits: int = 5
) -> pd.DataFrame:
  """Pełna tabela dla wszystkich wartości C (np. do Appendixu)."""
  use_cv = mode in ("cv", "both")
  use_test = mode in ("test", "both")
  rows = []

  for _, r in metrics_df.iterrows():
    row = {
        "Model / Features": r["family"],
        "C": f"{r['c_val']:g}",
    }
    if use_cv:
      row[f"{n_splits}-fold CV Acc (%)"] = f"{r['cv_mean']:.2f} ± {r['cv_std']:.2f}"

    if use_test:
      row["Test Acc (%)"] = f"{r['stat_acc']:.2f}"
      row["Macro F1 (%)"] = f"{r['stat_f1']:.2f}"
    else:
      row["OOF Macro F1 (%)"] = f"{r['stat_f1']:.2f}"

    row["Adj. p-val"] = (
        "-" if r["is_baseline"] else format_pvalue(r["adj_pval"], r["delta"])
    )
    rows.append(row)

  return pd.DataFrame(rows)


def build_compact_table(
    metrics_df: pd.DataFrame, mode: str, n_splits: int = 5
) -> pd.DataFrame:
  """Kompaktowa tabela 4-wierszowa: Default (C=1) vs. Tuned (C*) do tekstu głównego."""
  use_cv = mode in ("cv", "both")
  score_col = "cv_mean" if use_cv else "stat_acc"
  rows = []

  for _, _, family_label in FAMILIES:
    sub = metrics_df[metrics_df["family"] == family_label]
    base = sub[sub["is_baseline"]].iloc[0]
    best = sub.loc[sub[score_col].idxmax()]

    if use_cv:
      default_str = f"{base['cv_mean']:.2f} ± {base['cv_std']:.2f}"
      tuned_str = f"{best['cv_mean']:.2f} ± {best['cv_std']:.2f}"
      delta = best["cv_mean"] - base["cv_mean"]
    else:
      default_str = f"{base['stat_acc']:.2f}"
      tuned_str = f"{best['stat_acc']:.2f}"
      delta = best["stat_acc"] - base["stat_acc"]

    pval_str = (
        "-"
        if best["is_baseline"]
        else format_pvalue(best["adj_pval"], best["delta"])
    )

    rows.append({
        "Model / Features": family_label,
        "Default (C=1)": default_str,
        "Best C*": f"{best['c_val']:g}",
        f"Tuned {'CV' if use_cv else 'Test'} Acc (%)": tuned_str,
        "Delta (p.p.)": f"{delta:+.2f}",
        "Adj. p-val": pval_str,
    })

  return pd.DataFrame(rows)

def plot_regularization_sensitivity(
    metrics_df: pd.DataFrame,
    out_path: Path,
    short_name: str,
    mode: str,
    n_splits: int = 5,
    alpha: float = 0.05,
) -> None:
  """Generuje wykres wrażliwości parametru C w jakości publikacyjnej (PNG + PDF)."""
  use_cv = mode in ("cv", "both")
  y_col = "cv_mean" if use_cv else "stat_acc"

  plt.rcParams.update({
      "font.family": "sans-serif",
      "font.size": 10,
      "axes.titlesize": 11,
      "axes.labelsize": 10,
      "legend.fontsize": 9,
  })

  fig, ax = plt.subplots(figsize=(7.2, 4.4))

  ax.axvline(
      BASELINE_C,
      color="#666666",
      linestyle=":",
      linewidth=1.2,
      zorder=1,
      label="Default (C = 1)",
  )

  for _, _, family_label in FAMILIES:
    sub = metrics_df[metrics_df["family"] == family_label].sort_values("c_val")
    style = PLOT_STYLES[family_label]
    x = sub["c_val"].to_numpy()
    y = sub[y_col].to_numpy()

    sig_better = sub[
        (~sub["is_baseline"])
        & (sub["delta"] > 0)
        & (sub["adj_pval"] < alpha)
    ]
    has_sig_best = not sig_better.empty
    best_row = sig_better.loc[sig_better[y_col].idxmax()] if has_sig_best else None

    line_alpha = 1.0 if has_sig_best else 0.4
    band_alpha = 0.14 if has_sig_best else 0.05
    lw = 2.0 if has_sig_best else 1.5
    label = family_label if has_sig_best else f"{family_label} (n.s.)"

    ax.plot(
        x,
        y,
        label=label,
        color=style["color"],
        linestyle=style["linestyle"],
        linewidth=lw,
        alpha=line_alpha,
        zorder=3 if has_sig_best else 2,
    )

    if use_cv:
      std = sub["cv_std"].to_numpy()
      ax.fill_between(
          x, y - std, y + std, color=style["color"], alpha=band_alpha, zorder=1
      )

    # 1. Baseline (C = 1) -> pusty kwadrat
    base_mask = sub["is_baseline"]
    ax.scatter(
        sub.loc[base_mask, "c_val"],
        sub.loc[base_mask, y_col],
        facecolor="white",
        edgecolor=style["color"],
        linewidth=1.3,
        marker="s",
        s=42,
        alpha=line_alpha,
        zorder=4 if has_sig_best else 3,
    )

    # 2. Nieistotne (n.s.) -> puste kółko
    ns_mask = (~sub["is_baseline"]) & (sub["adj_pval"] >= alpha)
    if ns_mask.any():
      ax.scatter(
          sub.loc[ns_mask, "c_val"],
          sub.loc[ns_mask, y_col],
          facecolor="white",
          edgecolor=style["color"],
          linewidth=1.1,
          marker="o",
          s=34,
          alpha=line_alpha,
          zorder=4 if has_sig_best else 3,
      )

    # 3. Istotne (p_adj < alpha), bez wybranej gwiazdki -> pełne kółko
    sig_mask = (~sub["is_baseline"]) & (sub["adj_pval"] < alpha)
    if has_sig_best:
      sig_mask &= ~np.isclose(sub["c_val"], best_row["c_val"])

    if sig_mask.any():
      ax.scatter(
          sub.loc[sig_mask, "c_val"],
          sub.loc[sig_mask, y_col],
          color=style["color"],
          edgecolor="none",
          marker="o",
          s=48,
          alpha=line_alpha,
          zorder=4 if has_sig_best else 3,
      )

    # 4. Wybrane optymalne C* -> gwiazdka
    if has_sig_best:
      ax.scatter(
          best_row["c_val"],
          best_row[y_col],
          color=style["color"],
          edgecolor="black",
          linewidth=0.9,
          marker="*",
          s=165,
          zorder=5,
      )

  ax.scatter(
      [],
      [],
      facecolor="white",
      edgecolor="#444444",
      linewidth=1.3,
      marker="s",
      s=38,
      label="Baseline ($C = 1$)",
  )
  ax.scatter(
      [],
      [],
      facecolor="white",
      edgecolor="#444444",
      linewidth=1.1,
      marker="o",
      s=34,
      label="Not significant (n.s.)",
  )
  ax.scatter(
      [],
      [],
      color="#444444",
      edgecolor="none",
      marker="o",
      s=45,
      label=r"Significant ($p_{\mathrm{adj}} < 0.05$)",
  )
  ax.scatter(
      [],
      [],
      color="#444444",
      edgecolor="black",
      marker="*",
      s=120,
      label=r"Selected $C^*$ ($p_{\mathrm{adj}} < 0.05, \Delta > 0$)",
  )

  ax.set_xscale("log", base=2)
  unique_c = sorted(metrics_df["c_val"].unique())
  ax.set_xticks(unique_c)
  ax.set_xticklabels([rf"$2^{{{int(round(np.log2(c)))}}}$" for c in unique_c])

  ax.set_xlabel("Inverse Regularization Strength ($C$, $\\log_2$ scale)")
  ylabel = (
      f"{n_splits}-fold CV Accuracy (%)" if use_cv else "Test Accuracy (%)"
  )
  ax.set_ylabel(ylabel)
  ax.set_title(f"Regularization Sensitivity ({short_name.upper()})")

  ax.grid(True, which="major", linestyle="--", linewidth=0.5, alpha=0.45)
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)
  ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower right")

  fig.tight_layout()
  out_path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
  fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
  plt.close(fig)

def main(short_name: str, seed: int, mode: str, n_splits: int = 5):
  use_cv = mode in ("cv", "both")
  use_test = mode in ("test", "both")

  cv_runs = (
      load_experiment_runs(
          RESULTS_DIR / f"cv{n_splits}" / "regularization", short_name, seed
      )
      if use_cv
      else None
  )
  test_runs = (
      load_experiment_runs(
          RESULTS_DIR / "test" / "regularization", short_name, seed
      )
      if use_test
      else None
  )
  folds = (
      load_cv_splits(short_name=short_name, seed=seed, n_splits=n_splits)[1]
      if use_cv
      else None
  )

  metrics_df = compute_metrics(cv_runs, test_runs, folds)
  full_df = build_full_table(metrics_df, mode, n_splits)
  compact_df = build_compact_table(metrics_df, mode, n_splits)

  tables_dir = RESULTS_DIR / "tables"
  tables_dir.mkdir(parents=True, exist_ok=True)
  full_path = tables_dir / f"regularization_{short_name}_seed{seed}_{mode}.csv"
  compact_path = (
      tables_dir / f"regularization_compact_{short_name}_seed{seed}_{mode}.csv"
  )
  full_df.to_csv(full_path, index=False)
  compact_df.to_csv(compact_path, index=False)

  fig_path = (
      RESULTS_DIR
      / "figures"
      / f"regularization_{short_name}_seed{seed}_{mode}"
  )
  plot_regularization_sensitivity(
      metrics_df, fig_path, short_name, mode, n_splits
  )

  print(f"Saved full table:    {full_path}")
  print(f"Saved compact table: {compact_path}")
  print(f"Saved figure:        {fig_path}.png / .pdf\n")
  print("=== COMPACT SUMMARY (Main Text) ===")
  print(compact_df.to_string(index=False))

  if use_cv:
    config_path = Path("configs/traditional.yaml")
    save_best_config(metrics_df, mode, config_path)
    print(f"Saved best config:   {config_path}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"]
  )
  parser.add_argument("--seed", type=int, required=True)
  parser.add_argument(
      "--mode", type=str, required=True, choices=["cv", "test", "both"]
  )
  args = parser.parse_args()

  main(args.short_name, args.seed, args.mode)