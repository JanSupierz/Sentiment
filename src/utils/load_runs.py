import json
from pathlib import Path

import pandas as pd


def load_runs(base_dir: str | Path) -> list[dict]:
    base_dir = Path(base_dir)
    settings_dir = base_dir / "settings"
    reports_dir = base_dir / "classification_reports"
    preds_dir = base_dir / "raw_predictions"

    runs = []
    for settings_path in sorted(settings_dir.glob("*.json")):
        stem = settings_path.stem
        with open(settings_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        report_df = pd.read_csv(reports_dir / f"{stem}.csv", index_col=0)
        raw_df = pd.read_csv(preds_dir / f"{stem}.csv")

        runs.append({
            **cfg,
            "run_id": stem,
            "model": cfg.get("model") or stem.rsplit("_", 1)[0],
            "accuracy": float(report_df.loc["accuracy", "f1-score"]),
            "y_true": raw_df["true_label"].to_numpy(),
            "probs": raw_df["probability"].to_numpy(),
        })

    return runs