import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.utils.paths import RESULTS_DIR

_trapz = np.trapezoid


def get_rep_label(settings: dict) -> str:
    is_exp = settings.get("text_representation") == "text_expanded"
    is_low = bool(settings.get("lowercase"))
    if is_exp and is_low:
        return "both"
    if is_exp:
        return "expanded"
    if is_low:
        return "uncased"
    return "cased"


def evaluate_confidence(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> dict:
    preds = (probs > 0.5).astype(int)
    correct = (preds == y_true).astype(int)
    conf = np.maximum(probs, 1.0 - probs)

    order = np.argsort(-conf)
    sorted_errors = 1.0 - correct[order]
    n = len(y_true)
    cum_errors = np.cumsum(sorted_errors)
    coverages = np.arange(1, n + 1) / n
    risks = cum_errors / np.arange(1, n + 1)
    aurc = float(_trapz(risks, coverages))

    acc_50 = float(1.0 - risks[int(0.5 * n) - 1])
    acc_70 = float(1.0 - risks[int(0.7 * n) - 1])
    fail_auroc = float(roc_auc_score(correct, conf))
    brier = float(brier_score_loss(y_true, probs))

    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if np.any(mask):
            ece += (mask.sum() / n) * abs(correct[mask].mean() - conf[mask].mean())

    return {
        "Acc (%)": round(float(correct.mean()) * 100, 2),
        "AURC (↓)": round(aurc * 100, 2),
        "Acc@50%": round(acc_50 * 100, 2),
        "Acc@70%": round(acc_70 * 100, 2),
        "Fail AUROC (↑)": round(fail_auroc, 4),
        "Brier (↓)": round(brier, 4),
        "ECE (↓)": round(float(ece), 4),
    }


def main(short_name: str, seed: int, mode: str, exp: str, rep_filter: str):
    prefix = "cv5" if mode == "cv" else "test"
    exp_dir = RESULTS_DIR / prefix / exp
    settings_dir = exp_dir / "settings"
    preds_dir = exp_dir / "raw_predictions"

    rows = []
    for json_path in sorted(settings_dir.glob("*.json")):
        with open(json_path, encoding="utf-8") as f:
            s = json.load(f)

        if s.get("dataset") != short_name or s.get("seed") != seed:
            continue

        rep = get_rep_label(s)
        if rep_filter != "all" and rep != rep_filter:
            continue

        csv_path = preds_dir / f"{json_path.stem}.csv"
        if not csv_path.exists():
            continue

        df = pd.read_csv(csv_path)
        model_name = json_path.stem.rsplit("_", 1)[0]
        metrics = evaluate_confidence(df["true_label"].to_numpy(), df["probability"].to_numpy())

        rows.append({
            "Model / Features": f"{model_name} / {s.get('features')}",
            "Rep": rep,
            **metrics,
        })

    if not rows:
        print(f"Brak wyników w {exp_dir} dla {short_name} (seed={seed}, rep={rep_filter}).")
        return

    res_df = pd.DataFrame(rows).sort_values("AURC (↓)").reset_index(drop=True)
    print(f"\n=== {short_name.upper()} | {prefix}/{exp} | seed={seed} ===")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"])
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--mode", type=str, default="cv", choices=["cv", "test"])
    parser.add_argument("--exp", type=str, default="cased_vs_uncased")
    parser.add_argument("--rep", type=str, default="both", choices=["cased", "uncased", "expanded", "both", "all"])
    args = parser.parse_args()

    main(args.short_name, args.seed, args.mode, args.exp, args.rep)