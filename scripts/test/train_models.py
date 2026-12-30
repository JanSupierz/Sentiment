import argparse
import gc
import json
import os
from pathlib import Path
import random

import joblib
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
import torch
from tqdm.auto import tqdm
import yaml

from src.features.sentiment import SentimentFeatures
from src.features.vectorizer import build_count_matrix, build_pruned_vocabulary
from src.models.classic import LinearSVMClassifier, LogisticRegressionClassifier
from src.models.deep import BERTClassifier
from src.utils.paths import PROJECT_ROOT, RESULTS_DIR
from src.utils.preprocessing import (
    get_or_build_tokens,
    get_text_clean,
    get_text_expanded,
)
from src.utils.splits import load_test_fold

TEXT_REPRESENTATIONS = {
    "text_clean": get_text_clean,
    "text_expanded": get_text_expanded,
}

MODEL_REGISTRY = {
    "linear_svm": LinearSVMClassifier,
    "lr": LogisticRegressionClassifier,
}

FEATURE_CONFIG_MAP = {
    "cBoW": "BoW",
    "cTF-IDF": "TF-IDF",
}

FROZEN_TOKEN_TYPE = "tokens_lower"
TEST_Z_SCORES = [0, 1]


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_cased_models(
    dataset,
    train_idx: np.ndarray,
    y_train: np.ndarray,
    model_config: dict,
    short_name: str,
    seed: int,
    models_root: Path,
) -> None:
    """Train & save H1/H2 sklearn models matching cased_vs_uncased ablation."""
    out_dir = models_root / "cased_vs_uncased"
    out_dir.mkdir(parents=True, exist_ok=True)

    casing_options = [True, False]
    total = (
        len(TEXT_REPRESENTATIONS)
        * len(casing_options)
        * 2
        * len(MODEL_REGISTRY)
    )

    with tqdm(total=total, desc="Train cased_vs_uncased", ncols=95) as pbar:
        for rep_name, text_fn in TEXT_REPRESENTATIONS.items():
            train_texts = [
                text_fn(t) for t in dataset.select(train_idx)["text"]
            ]

            for is_lower in casing_options:
                base_settings = {
                    "dataset": short_name,
                    "seed": seed,
                    "text_representation": rep_name,
                    "lowercase": is_lower,
                }

                vocab = build_pruned_vocabulary(
                    train_texts,
                    lowercase=is_lower,
                )
                vectorizer = CountVectorizer(
                    ngram_range=(1, 3),
                    lowercase=is_lower,
                    vocabulary=vocab,
                    dtype=np.int32,
                )
                X_train = vectorizer.fit_transform(train_texts)
                del vocab

                # --- BoW Phase ---
                for model_name, ModelClass in MODEL_REGISTRY.items():
                    c_val = model_config[model_name]["BoW"]["C"]
                    clf = ModelClass(
                        settings={
                            **base_settings,
                            "features": "BoW",
                            "C": c_val,
                        }
                    )
                    clf.train(X_train, y_train)
                    clf.save(out_dir / clf.run_id)
                    joblib.dump(
                        {
                            "type": "sklearn",
                            "vectorizer": vectorizer,
                            "tfidf": None,
                        },
                        out_dir / f"{clf.run_id}_pipeline.joblib",
                    )
                    pbar.update(1)

                # --- TF-IDF Phase ---
                tfidf = TfidfTransformer()
                X_train = tfidf.fit_transform(X_train)
                gc.collect()

                for model_name, ModelClass in MODEL_REGISTRY.items():
                    c_val = model_config[model_name]["TF-IDF"]["C"]
                    clf = ModelClass(
                        settings={
                            **base_settings,
                            "features": "TF-IDF",
                            "C": c_val,
                        }
                    )
                    clf.train(X_train, y_train)
                    clf.save(out_dir / clf.run_id)
                    joblib.dump(
                        {
                            "type": "sklearn",
                            "vectorizer": vectorizer,
                            "tfidf": tfidf,
                        },
                        out_dir / f"{clf.run_id}_pipeline.joblib",
                    )
                    pbar.update(1)

                del vectorizer, tfidf, X_train
                gc.collect()

            del train_texts
            gc.collect()


def train_custom_models(
    dataset,
    train_idx: np.ndarray,
    y_train: np.ndarray,
    model_config: dict,
    short_name: str,
    seed: int,
    models_root: Path,
) -> None:
    """Train & save H2-H5 custom models (tokens_lower, Z in {0, 1})."""
    out_dir = models_root / "custom"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_texts = list(dataset["text"])
    token_reps = get_or_build_tokens(
        short_name=short_name,
        texts=raw_texts,
        split_name="test",
        token_types=[FROZEN_TOKEN_TYPE],
    )
    all_tokens = token_reps.pop(FROZEN_TOKEN_TYPE)
    del raw_texts, token_reps

    train_tokens = [all_tokens[i] for i in train_idx]
    X_train_base, vectorizer = build_count_matrix(train_tokens)
    sf = SentimentFeatures().fit(X_train_base, y_train)
    del all_tokens, train_tokens
    gc.collect()

    total = len(TEST_Z_SCORES) * len(FEATURE_CONFIG_MAP) * len(MODEL_REGISTRY)
    with tqdm(total=total, desc="Train custom (Z=0,1)", ncols=95) as pbar:
        for z_idx, z in enumerate(TEST_Z_SCORES):
            z_keep_indices = sf.filter_by_zscore(z)
            if not z_keep_indices:
                raise RuntimeError(f"0 features kept for Z={z}.")

            X_train_filtered = X_train_base[:, z_keep_indices]
            if z_idx == len(TEST_Z_SCORES) - 1:
                del X_train_base, sf
                gc.collect()

            base_settings = {
                "dataset": short_name,
                "seed": seed,
                "token_type": FROZEN_TOKEN_TYPE,
                "Z-pruning": z,
            }

            # --- cBoW Phase ---
            for model_name, ModelClass in MODEL_REGISTRY.items():
                c_val = model_config[model_name][FEATURE_CONFIG_MAP["cBoW"]][
                    "C"
                ]
                clf = ModelClass(
                    settings={**base_settings, "features": "cBoW", "C": c_val}
                )
                clf.train(X_train_filtered, y_train)
                clf.save(out_dir / clf.run_id)
                joblib.dump(
                    {
                        "type": "custom",
                        "vectorizer": vectorizer,
                        "z_keep_indices": z_keep_indices,
                        "tfidf": None,
                    },
                    out_dir / f"{clf.run_id}_pipeline.joblib",
                )
                pbar.update(1)

            # --- cTF-IDF Phase ---
            tfidf = TfidfTransformer()
            X_train_filtered = tfidf.fit_transform(X_train_filtered)
            gc.collect()

            for model_name, ModelClass in MODEL_REGISTRY.items():
                c_val = model_config[model_name][FEATURE_CONFIG_MAP["cTF-IDF"]][
                    "C"
                ]
                clf = ModelClass(
                    settings={
                        **base_settings,
                        "features": "cTF-IDF",
                        "C": c_val,
                    }
                )
                clf.train(X_train_filtered, y_train)
                clf.save(out_dir / clf.run_id)
                joblib.dump(
                    {
                        "type": "custom",
                        "vectorizer": vectorizer,
                        "z_keep_indices": z_keep_indices,
                        "tfidf": tfidf,
                    },
                    out_dir / f"{clf.run_id}_pipeline.joblib",
                )
                pbar.update(1)

            del X_train_filtered, tfidf
            gc.collect()

    del vectorizer
    gc.collect()


def train_bert_model(
    dataset,
    train_idx: np.ndarray,
    y_train: np.ndarray,
    bert_cfg: dict,
    short_name: str,
    seed: int,
    models_root: Path,
) -> None:
    """Train & save DistilBERT on test-fold train split using project config."""
    out_dir = models_root / "bert"
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)

    settings = {
        "dataset": short_name,
        "seed": seed,
        "model_name": bert_cfg["model_name"],
        "max_len": int(bert_cfg["max_len"]),
        "batch_size": int(bert_cfg["batch_size"]),
        "gradient_accumulation_steps": int(
            bert_cfg["gradient_accumulation_steps"]
        ),
        "warmup_ratio": float(bert_cfg["warmup_ratio"]),
        "lr": float(bert_cfg["learning_rate"]),
    }

    model = BERTClassifier(
        model_name=bert_cfg["model_name"],
        max_len=int(bert_cfg["max_len"]),
        name="bert",
        settings=settings,
    )

    X_train = [get_text_clean(t) for t in dataset.select(train_idx)["text"]]
    model.train(
        X_train,
        y_train,
        epochs=int(bert_cfg["epochs"]),
        batch_size=int(bert_cfg["batch_size"]),
        lr=float(bert_cfg["learning_rate"]),
        patience=int(bert_cfg["patience"]),
        warmup_ratio=float(bert_cfg["warmup_ratio"]),
        gradient_accumulation_steps=int(
            bert_cfg["gradient_accumulation_steps"]
        ),
    )

    save_dir = out_dir / model.run_id
    model.save(str(save_dir))
    with open(save_dir / "settings.json", "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2, default=str)

    del model, X_train
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main(
    short_name: str,
    seed: int,
    groups: list[str],
    bert_config_path: str = "configs/bert.yaml",
) -> None:
    trad_cfg_path = PROJECT_ROOT / "configs" / short_name / "traditional.yaml"
    with open(trad_cfg_path, "r", encoding="utf-8") as f:
        model_config = yaml.safe_load(f)

    dataset, folds = load_test_fold(short_name=short_name)
    train_idx = folds[0][0]
    y_train = np.asarray(dataset["label"], dtype=np.int32)[train_idx]

    models_root = RESULTS_DIR / short_name / "test" / "models"
    models_root.mkdir(parents=True, exist_ok=True)

    if "cased" in groups:
        train_cased_models(
            dataset,
            train_idx,
            y_train,
            model_config,
            short_name,
            seed,
            models_root,
        )
    if "custom" in groups:
        train_custom_models(
            dataset,
            train_idx,
            y_train,
            model_config,
            short_name,
            seed,
            models_root,
        )
    if "bert" in groups:
        with open(PROJECT_ROOT / bert_config_path, "r", encoding="utf-8") as f:
            bert_cfg = yaml.safe_load(f)["bert"]["basic"]
        train_bert_model(
            dataset,
            train_idx,
            y_train,
            bert_cfg,
            short_name,
            seed,
            models_root,
        )

    print(f"Saved trained test models to: {models_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"]
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--groups",
        nargs="+",
        default=["cased", "custom", "bert"],
        choices=["cased", "custom", "bert"],
    )
    parser.add_argument("--bert_config", type=str, default="configs/bert.yaml")
    args = parser.parse_args()

    main(
        short_name=args.short_name,
        seed=args.seed,
        groups=args.groups,
        bert_config_path=args.bert_config,
    )