import argparse
import gc
from pathlib import Path

from datasets import Dataset
import numpy as np
from sklearn.feature_extraction.text import TfidfTransformer
from tqdm.auto import tqdm
import yaml

from src.features.sentiment import SentimentFeatures
from src.features.vectorizer import apply_vectorizer, build_count_matrix
from src.models.classic import LinearSVMClassifier, LogisticRegressionClassifier
from src.utils.preprocessing import get_or_build_tokens
from src.utils.splits import load_cv_splits, load_test_fold

MODEL_REGISTRY = {
    "linear_svm": LinearSVMClassifier,
    "lr": LogisticRegressionClassifier,
}

FEATURE_CONFIG_MAP = {
    "cBoW": "BoW",
    "cTF-IDF": "TF-IDF",
}

Z_SCORES = [0, 1, 2, 3]

TOKEN_TYPES = [
    "tokens_lower",
    "tokens_filtered",
    "tokens_lemmatized",
    "tokens_stemmed",
]


def main(
    dataset: Dataset,
    folds: list[tuple[np.ndarray, np.ndarray]],
    eval_slice: np.ndarray | slice,
    short_name: str,
    seed: int,
    exp_name: str,
    split_name: str,
    token_types: list[str] = TOKEN_TYPES,
    z_scores: list[int] = Z_SCORES,
):
    config_path = Path("configs") / short_name / "traditional.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        model_config = yaml.safe_load(f)

    raw_texts = list(dataset["text"])
    y_all = np.asarray(dataset["label"])

    token_reps = get_or_build_tokens(
        short_name=short_name,
        texts=raw_texts,
        split_name=split_name,
        token_types=token_types,
    )
    token_reps.pop("tokens_cased", None)
    del raw_texts

    total_iters = (
        len(token_types)
        * len(folds)
        * len(z_scores)
        * len(FEATURE_CONFIG_MAP)
        * len(MODEL_REGISTRY)
    )

    with tqdm(total=total_iters, desc=exp_name, ncols=100) as pbar:
        for token_type in token_types:
            all_tokens = token_reps.pop(token_type)

            eval_probs = {
                (z, feat, model_name): np.full(len(y_all), np.nan, dtype=float)
                for z in z_scores
                for feat in FEATURE_CONFIG_MAP
                for model_name in MODEL_REGISTRY
            }

            for train_idx, val_idx in folds:
                train_tokens = [all_tokens[i] for i in train_idx]
                val_tokens = [all_tokens[i] for i in val_idx]
                y_train = y_all[train_idx]

                # Build base count matrix once per fold
                X_train_base, vectorizer = build_count_matrix(train_tokens)
                X_val_base = apply_vectorizer(val_tokens, vectorizer)
                del train_tokens, val_tokens

                # Fit sentiment feature statistics strictly on train fold
                sf = SentimentFeatures().fit(X_train_base, y_train)

                for z in z_scores:
                    z_keep_indices = sf.filter_by_zscore(z)
                    if not z_keep_indices:
                        pbar.update(
                            len(FEATURE_CONFIG_MAP) * len(MODEL_REGISTRY)
                        )
                        continue

                    X_train_filtered = X_train_base[:, z_keep_indices]
                    X_val_filtered = X_val_base[:, z_keep_indices]

                    base_settings = {
                        "dataset": short_name,
                        "seed": seed,
                        "token_type": token_type,
                        "Z-pruning": z,
                    }

                    # --- cBoW Phase ---
                    for model_name, ModelClass in MODEL_REGISTRY.items():
                        c_val = model_config[model_name][
                            FEATURE_CONFIG_MAP["cBoW"]
                        ]["C"]
                        clf = ModelClass(
                            settings={
                                **base_settings,
                                "features": "cBoW",
                                "C": c_val,
                            },
                        )
                        clf.train(X_train_filtered, y_train)
                        eval_probs[(z, "cBoW", model_name)][val_idx] = (
                            clf.predict_proba(X_val_filtered)
                        )
                        pbar.update(1)

                    # --- cTF-IDF Phase ---
                    tfidf = TfidfTransformer()
                    X_train_tfidf = tfidf.fit_transform(X_train_filtered)
                    X_val_tfidf = tfidf.transform(X_val_filtered)

                    for model_name, ModelClass in MODEL_REGISTRY.items():
                        c_val = model_config[model_name][
                            FEATURE_CONFIG_MAP["cTF-IDF"]
                        ]["C"]
                        clf = ModelClass(
                            settings={
                                **base_settings,
                                "features": "cTF-IDF",
                                "C": c_val,
                            },
                        )
                        clf.train(X_train_tfidf, y_train)
                        eval_probs[(z, "cTF-IDF", model_name)][val_idx] = (
                            clf.predict_proba(X_val_tfidf)
                        )
                        pbar.update(1)

                    del (
                        tfidf,
                        X_train_filtered,
                        X_val_filtered,
                        X_train_tfidf,
                        X_val_tfidf,
                    )

                del X_train_base, X_val_base, vectorizer, sf
                gc.collect()

            for (z, feat, model_name), probs in eval_probs.items():
                if np.isnan(probs[eval_slice]).any():
                    tqdm.write(
                        f"[WARN] Skipped token_type={token_type}, Z={z}, "
                        f"features={feat}, model={model_name} (0 features kept)."
                    )
                    continue

                ModelClass = MODEL_REGISTRY[model_name]
                c_val = model_config[model_name][FEATURE_CONFIG_MAP[feat]]["C"]
                clf = ModelClass(
                    settings={
                        "dataset": short_name,
                        "seed": seed,
                        "token_type": token_type,
                        "Z-pruning": z,
                        "features": feat,
                        "C": c_val,
                    },
                )
                clf.save_evaluation(
                    y_all[eval_slice], probs[eval_slice], name=exp_name
                )

            del all_tokens, eval_probs
            gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"]
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--mode", type=str, required=True, choices=["cv", "test"]
    )
    parser.add_argument(
        "--token_types",
        nargs="+",
        default=TOKEN_TYPES,
        choices=TOKEN_TYPES,
    )
    parser.add_argument(
        "--z_scores",
        nargs="+",
        type=int,
        default=Z_SCORES,
        choices=Z_SCORES,
    )
    args = parser.parse_args()

    if args.mode == "cv":
        n_splits = 5
        dataset, folds = load_cv_splits(
            short_name=args.short_name, seed=args.seed, n_splits=n_splits
        )
        eval_slice = slice(None)
        exp_name = f"{args.mode}{n_splits}"
        split_name = "dev"
    else:
        dataset, folds = load_test_fold(short_name=args.short_name)
        eval_slice = folds[0][1]
        exp_name = "test"
        split_name = "test"

    main(
        dataset=dataset,
        folds=folds,
        eval_slice=eval_slice,
        short_name=args.short_name,
        seed=args.seed,
        exp_name=f"{args.short_name}/{exp_name}/custom",
        split_name=split_name,
        token_types=args.token_types,
        z_scores=args.z_scores,
    )