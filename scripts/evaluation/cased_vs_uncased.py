import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.preprocessing.splits import load_cv_splits
from src.utils.paths import RESULTS_DIR
from src.utils.statistics import (
    compute_aurc,
    holm_bonferroni,
    mcnemar_pvalue,
    paired_bootstrap_aurc_pvalue,
)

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


def compare_tfidf_vs_bow(
    stat_runs: dict[tuple, dict],
    rep_key: str = "text_expanded",
    is_lower: bool = True,
) -> pd.DataFrame:
  """Porównuje TF-IDF vs BoW dla LR i SVM na wybranej reprezentacji."""
  models = [("lr", "LR"), ("linear_svm", "SVM")]
  rows = []
  raw_acc_pvals = []
  raw_aurc_pvals = []

  for model_key, model_label in models:
    bow = stat_runs[(model_key, "BoW", rep_key, is_lower)]
    tfidf = stat_runs[(model_key, "TF-IDF", rep_key, is_lower)]
    y_true = bow["y_true"]

    bow_acc = accuracy_score(y_true, (bow["probs"] > 0.5).astype(int)) * 100
    tfidf_acc = accuracy_score(y_true, (tfidf["probs"] > 0.5).astype(int)) * 100
    bow_aurc = compute_aurc(y_true, bow["probs"]) * 100
    tfidf_aurc = compute_aurc(y_true, tfidf["probs"]) * 100

    raw_acc_pvals.append(mcnemar_pvalue(y_true, bow["probs"], tfidf["probs"]))
    raw_aurc_pvals.append(
        paired_bootstrap_aurc_pvalue(y_true, bow["probs"], tfidf["probs"])
    )

    rows.append({
        "Model": model_label,
        "BoW Acc (%)": f"{bow_acc:.2f}",
        "TF-IDF Acc (%)": f"{tfidf_acc:.2f}",
        "Delta Acc (p.p.)": f"{tfidf_acc - bow_acc:+.2f}",
        "BoW AURC (x1e-2)": f"{bow_aurc:.2f}",
        "TF-IDF AURC (x1e-2)": f"{tfidf_aurc:.2f}",
        "Delta AURC": f"{tfidf_aurc - bow_aurc:+.2f}",
        "_delta_acc": tfidf_acc - bow_acc,
        "_delta_aurc": tfidf_aurc - bow_aurc,
    })

  adj_acc = holm_bonferroni(raw_acc_pvals)
  adj_aurc = holm_bonferroni(raw_aurc_pvals)

  for r, p_acc, p_aurc in zip(rows, adj_acc, adj_aurc):
    d_acc = r.pop("_delta_acc")
    d_aurc = r.pop("_delta_aurc")
    r["Adj. p-val (Acc)"] = format_pvalue(p_acc, d_acc)
    r["Adj. p-val (AURC)"] = format_pvalue(p_aurc, d_aurc)

  return pd.DataFrame(rows)


def main(short_name: str, seed: int, mode: str, n_splits: int = 5):
  use_cv = mode in ("cv", "both")
  use_test = mode in ("test", "both")

  cv_runs = (
      load_experiment_runs(
          RESULTS_DIR / f"cv{n_splits}" / "cased_vs_uncased", short_name, seed
      )
      if use_cv
      else None
  )
  test_runs = (
      load_experiment_runs(
          RESULTS_DIR / "test" / "cased_vs_uncased", short_name, seed
      )
      if use_test
      else None
  )

  folds = (
      load_cv_splits(short_name=short_name, seed=seed, n_splits=n_splits)[1]
      if use_cv
      else None
  )

  stat_runs = test_runs if use_test else cv_runs
  rows = []

  for model_key, feat_key, family_label in FAMILIES:
    baseline_stat = stat_runs[(model_key, feat_key, "text_clean", False)]
    y_stat = baseline_stat["y_true"]
    baseline_probs = baseline_stat["probs"]
    baseline_acc = (
        accuracy_score(y_stat, (baseline_probs > 0.5).astype(int)) * 100
    )
    baseline_aurc = compute_aurc(y_stat, baseline_probs) * 100

    raw_acc_pvals = []
    raw_aurc_pvals = []
    family_rows = []

    for rep_key, is_lower, rep_label in REPRESENTATIONS:
      is_baseline = rep_key == "text_clean" and not is_lower
      row = {
          "Model / Features": family_label,
          "Representation": rep_label,
      }

      if use_cv:
        cv_data = cv_runs[(model_key, feat_key, rep_key, is_lower)]
        y_cv = cv_data["y_true"]
        probs_cv = cv_data["probs"]
        preds_cv = (probs_cv > 0.5).astype(int)

        fold_accs = [
            accuracy_score(y_cv[val_idx], preds_cv[val_idx]) * 100
            for _, val_idx in folds
        ]
        fold_aurcs = [
            compute_aurc(y_cv[val_idx], probs_cv[val_idx]) * 100
            for _, val_idx in folds
        ]
        row[f"{n_splits}-fold CV Acc (%)"] = (
            f"{np.mean(fold_accs):.2f} ± {np.std(fold_accs, ddof=1):.2f}"
        )
        row[f"{n_splits}-fold AURC (x1e-2)"] = (
            f"{np.mean(fold_aurcs):.2f} ± {np.std(fold_aurcs, ddof=1):.2f}"
        )

      stat_data = stat_runs[(model_key, feat_key, rep_key, is_lower)]
      probs_stat = stat_data["probs"]
      preds_stat = (probs_stat > 0.5).astype(int)
      stat_acc = accuracy_score(y_stat, preds_stat) * 100
      stat_f1 = f1_score(y_stat, preds_stat, average="macro") * 100
      stat_aurc = compute_aurc(y_stat, probs_stat) * 100

      if use_test:
        row["Test Acc (%)"] = f"{stat_acc:.2f}"
        row["Macro F1 (%)"] = f"{stat_f1:.2f}"
        row["Test AURC (x1e-2)"] = f"{stat_aurc:.2f}"
      else:
        row["OOF Macro F1 (%)"] = f"{stat_f1:.2f}"

      if not is_baseline:
        raw_acc_pvals.append(
            mcnemar_pvalue(y_stat, baseline_probs, probs_stat)
        )
        raw_aurc_pvals.append(
            paired_bootstrap_aurc_pvalue(y_stat, baseline_probs, probs_stat)
        )

      row["_is_baseline"] = is_baseline
      row["_delta_acc"] = stat_acc - baseline_acc
      row["_delta_aurc"] = stat_aurc - baseline_aurc
      family_rows.append(row)

    adj_acc_iter = iter(holm_bonferroni(raw_acc_pvals))
    adj_aurc_iter = iter(holm_bonferroni(raw_aurc_pvals))
    for r in family_rows:
      is_base = r.pop("_is_baseline")
      delta_acc = r.pop("_delta_acc")
      delta_aurc = r.pop("_delta_aurc")
      r["Adj. p-val (Acc)"] = (
          "-" if is_base else format_pvalue(next(adj_acc_iter), delta_acc)
      )
      r["Adj. p-val (AURC)"] = (
          "-" if is_base else format_pvalue(next(adj_aurc_iter), delta_aurc)
      )
      rows.append(r)

  summary_df = pd.DataFrame(rows)

  out_dir = RESULTS_DIR / "tables"
  out_dir.mkdir(parents=True, exist_ok=True)
  out_path = out_dir / f"cased_vs_uncased_{short_name}_seed{seed}_{mode}.csv"
  summary_df.to_csv(out_path, index=False)

  print(f"Saved: {out_path}\n")
  print(summary_df.to_string(index=False))

  feat_df = compare_tfidf_vs_bow(stat_runs)
  feat_path = out_dir / f"tfidf_vs_bow_{short_name}_seed{seed}_{mode}.csv"
  feat_df.to_csv(feat_path, index=False)

  print(f"\nSaved: {feat_path}\n")
  print("=== TF-IDF vs. BoW (representation: both) ===")
  print(feat_df.to_string(index=False))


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