from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from src.utils.constants import (
    ALLOWED_CUSTOM_KEYS,
    FROZEN_TOKEN_TYPE,
    FROZEN_Z,
)

if TYPE_CHECKING:
    import numpy as np
    from src.models.deep import BERTClassifier


def default_workers() -> int:
    try:
        import psutil

        phys = psutil.cpu_count(logical=False)
        if phys:
            return max(1, int(phys))
    except ImportError:
        pass
    return max(1, (os.cpu_count() or 2) - 1)


def dir_or_files_size_mb(paths: list[Path]) -> float:
    total_bytes = 0
    for path in paths:
        if path.is_dir():
            total_bytes += sum(
                f.stat().st_size for f in path.rglob("*") if f.is_file()
            )
        elif path.is_file():
            total_bytes += path.stat().st_size
    return total_bytes / (1024.0 ** 2)


def load_settings(json_path: Path) -> dict:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("settings", data)


def matches_run(cfg: dict, short_name: str, seed: int) -> bool:
    return (
        cfg.get("dataset") == short_name
        and cfg.get("seed") is not None
        and int(cfg["seed"]) == seed
    )


def get_z_pruning(cfg: dict) -> float | None:
    raw = cfg.get("Z-pruning", cfg.get("Z-prunning"))
    return None if raw is None else float(raw)


def get_feature_name(cfg: dict) -> str | None:
    return cfg.get("features", cfg.get("variant"))


def model_key_from_stem(stem: str) -> str:
    return stem.rsplit("_", 1)[0]


def is_frozen_custom_run(
    model_key: str,
    feat_key: str | None,
    tok_type: str | None,
    z_val: float | None,
) -> bool:
    return (
        (model_key, feat_key) in ALLOWED_CUSTOM_KEYS
        and tok_type == FROZEN_TOKEN_TYPE
        and z_val is not None
        and z_val == FROZEN_Z
    )


def read_predictions_csv(pred_path: Path) -> dict[str, np.ndarray]:
    import numpy as np
    import pandas as pd

    df = pd.read_csv(pred_path)
    return {
        "y_true": df["true_label"].to_numpy(dtype=np.int32),
        "probs": df["probability"].to_numpy(dtype=float),
    }


def iter_model_files(model_dir: Path) -> list[Path]:
    if not model_dir.exists():
        raise FileNotFoundError(f"Missing model directory: {model_dir}")
    return [
        p
        for p in sorted(model_dir.glob("*.joblib"))
        if not p.name.endswith("_pipeline.joblib")
    ]


def find_matching_bert_runs(
    models_root: Path, short_name: str, seed: int
) -> list[tuple[Path, dict]]:
    bert_root = models_root / "bert"
    if not bert_root.exists():
        raise FileNotFoundError(f"Missing BERT directory: {bert_root}")

    matched: list[tuple[Path, dict]] = []
    for run_dir in sorted(p for p in bert_root.iterdir() if p.is_dir()):
        settings_path = run_dir / "settings.json"
        if not settings_path.exists():
            continue
        settings = load_settings(settings_path)
        if matches_run(settings, short_name, seed):
            matched.append((run_dir, settings))
    return matched


def load_bert_artifact(
    models_root: Path, short_name: str, seed: int
) -> tuple[BERTClassifier, float]:
    from src.models.deep import BERTClassifier

    matched_dirs = find_matching_bert_runs(models_root, short_name, seed)
    if not matched_dirs:
        raise FileNotFoundError(
            f"No saved BERT model found in {models_root / 'bert'} "
            f"for {short_name}, seed={seed}"
        )

    run_dir, settings = matched_dirs[-1]
    model = BERTClassifier(
        model_name=str(run_dir),
        max_len=int(settings.get("max_len", 512)),
        name="bert",
        settings=settings,
    )
    disk_mb = dir_or_files_size_mb([run_dir])
    return model, disk_mb


def load_custom_artifacts(
    models_root: Path, short_name: str, seed: int
) -> dict[tuple[str, str], dict]:
    import joblib
    from src.models.base_model import BaseModel

    custom_dir = models_root / "custom"
    artifacts: dict[tuple[str, str], dict] = {}

    for model_path in iter_model_files(custom_dir):
        settings = load_settings(model_path.with_suffix(".json"))
        if not matches_run(settings, short_name, seed):
            continue

        model_key = model_key_from_stem(model_path.stem)
        feat_key = get_feature_name(settings)
        tok_type = settings.get("token_type")
        z_val = get_z_pruning(settings)

        if not is_frozen_custom_run(model_key, feat_key, tok_type, z_val):
            continue

        pipe_path = custom_dir / f"{model_path.stem}_pipeline.joblib"
        artifacts[(model_key, feat_key)] = {
            "clf": BaseModel.load(model_path),
            "pipe": joblib.load(pipe_path),
            "disk_mb": dir_or_files_size_mb(
                [model_path, pipe_path, model_path.with_suffix(".json")]
            ),
        }

    return artifacts