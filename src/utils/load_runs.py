import json

import pandas as pd

from pathlib import Path

def load_runs(base_dir: Path) -> dict:
    settings_dir = base_dir / "settings"
    reports_dir = base_dir / "classification_reports"
    preds_dir = base_dir / "raw_predictions"

    runs = {}
    for settings_path in sorted(settings_dir.glob("*.json")):
        stem = settings_path.stem
        with open(settings_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        # Infer model name from settings["model"] or filename prefix (e.g. "linear_svm_HASH")
        model_key = cfg.get("model") or stem.rsplit("_", 1)[0]

        report_df = pd.read_csv(reports_dir / f"{stem}.csv", index_col=0)
        accuracy = float(report_df.loc["accuracy", "f1-score"])

        raw_df = pd.read_csv(preds_dir / f"{stem}.csv")

        key = (
            cfg["dataset"],
            cfg["seed"],
            bool(cfg["lowercase"]),
            model_key,
            cfg["features"],
            cfg["text_representation"],
        )
        runs[key] = {
            "accuracy": accuracy,
            "y_true": raw_df["true_label"].to_numpy(),
            "probs": raw_df["probability"].to_numpy(),
        }

    return runs