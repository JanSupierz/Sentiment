import argparse
import gc
import os
from pathlib import Path
import random

import numpy as np
import torch
import yaml

from src.models.deep import BERTClassifier
from src.utils.preprocessing import get_text_clean
from src.utils.splits import load_cv_splits


def set_seed(seed: int) -> None:
    """Set all RNG seeds for reproducible BERT initialization and training."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main(
    short_name: str,
    seed: int,
    n_splits: int = 5,
) -> None:
    with open(Path("configs") / "bert.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    bert_cfg = cfg["bert"]["basic"]

    dev_ds, folds = load_cv_splits(
        short_name=short_name, seed=seed, n_splits=n_splits
    )
    eval_slice = folds[0][1] if n_splits == 1 else slice(None)

    texts = [
        get_text_clean(t)
        for batch in dev_ds.select_columns(["text"]).iter(batch_size=10_000)
        for t in batch["text"]
    ]
    y_all = np.asarray(dev_ds["label"], dtype=np.int32)
    del dev_ds

    oof_probs = np.full(len(y_all), np.nan, dtype=float)

    epochs = int(bert_cfg["epochs"])
    patience = int(bert_cfg["patience"])
    batch_size = int(bert_cfg["batch_size"])
    grad_accum = int(bert_cfg["gradient_accumulation_steps"])
    warmup_ratio = float(bert_cfg["warmup_ratio"])
    lr = float(bert_cfg["learning_rate"])

    settings = {
        "dataset": short_name,
        "seed": seed,
        "n_splits": n_splits,
        "model_name": bert_cfg["model_name"],
        "max_len": int(bert_cfg["max_len"]),
        "batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "warmup_ratio": warmup_ratio,
        "lr": lr,
        "epochs": epochs,
        "patience": patience,
        "text_representation": "text_clean",
    }

    exp_name = f"{short_name}/cv{n_splits}/bert"

    for fold_idx, (train_idx, val_idx) in enumerate(folds, start=1):
        print(f"\n>>> BERT Fold {fold_idx}/{n_splits} ({short_name}) <<<")
        set_seed(seed + fold_idx)

        X_train = [texts[i] for i in train_idx]
        y_train = y_all[train_idx]
        X_val = [texts[i] for i in val_idx]

        model = BERTClassifier(
            model_name=bert_cfg["model_name"],
            max_len=int(bert_cfg["max_len"]),
            name="bert",
            settings=settings,
        )

        model.train(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            patience=patience,
            warmup_ratio=warmup_ratio,
            gradient_accumulation_steps=grad_accum,
        )

        oof_probs[val_idx] = model.predict_proba(X_val)

        if fold_idx == n_splits:
            eval_probs = oof_probs[eval_slice]
            if np.isnan(eval_probs).any():
                raise ValueError(
                    "Found NaN values in oof_probs for eval_slice; "
                    "check CV fold coverage before saving."
                )
            model.save_evaluation(
                y_all[eval_slice], eval_probs, name=exp_name
            )

        del X_train, X_val, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"]
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_splits", type=int, default=5)
    args = parser.parse_args()

    main(args.short_name, args.seed, args.n_splits)