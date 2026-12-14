import argparse
import gc

import numpy as np
import torch
import yaml

from src.models.deep import BERTClassifier
from src.preprocessing.splits import load_cv_splits
from src.preprocessing.utils import get_text_clean
from src.utils.paths import PROJECT_ROOT


def main(
    short_name: str,
    seed: int,
    n_splits: int = 5,
    config_path: str = "configs/config.yaml",
):
    with open(PROJECT_ROOT / config_path, "r") as f:
        cfg = yaml.safe_load(f)
    bert_cfg = cfg["bert"]["basic"]

    dev_ds, folds = load_cv_splits(short_name=short_name, seed=seed, n_splits=n_splits)

    texts = [get_text_clean(t) for t in dev_ds["text"]]
    y_all = np.asarray(dev_ds["label"], dtype=np.int32)
    oof_probs = np.empty(len(y_all), dtype=float)

    settings = {
        "dataset": short_name,
        "seed": seed,
        "n_splits": n_splits,
        "model_name": bert_cfg["model_name"],
        "max_len": bert_cfg["max_len"],
        "batch_size": bert_cfg["batch_size"],
        "gradient_accumulation_steps": bert_cfg["gradient_accumulation_steps"],
        "warmup_ratio": float(bert_cfg["warmup_ratio"]),
        "lr": float(bert_cfg["learning_rate"]),
    }

    for fold_idx, (train_idx, val_idx) in enumerate(folds, start=1):
        print(f"\n>>> BERT Fold {fold_idx}/{n_splits} ({short_name}) <<<")

        X_train = [texts[i] for i in train_idx]
        y_train = y_all[train_idx]
        X_val = [texts[i] for i in val_idx]

        model = BERTClassifier(
            model_name=bert_cfg["model_name"],
            max_len=bert_cfg["max_len"],
            name="bert",
            settings=settings,
        )

        model.train(
            X_train,
            y_train,
            epochs=bert_cfg["epochs"],
            batch_size=bert_cfg["batch_size"],
            lr=float(bert_cfg["learning_rate"]),
            patience=bert_cfg["patience"],
            warmup_ratio=float(bert_cfg["warmup_ratio"]),
            gradient_accumulation_steps=bert_cfg["gradient_accumulation_steps"],
        )

        oof_probs[val_idx] = model.predict_proba(X_val)

        if fold_idx == n_splits:
            model.save_evaluation(y_all, oof_probs, name=f"cv{n_splits}/bert")

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_splits", type=int, required=True)
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    main(args.short_name, args.seed, args.n_splits, args.config)