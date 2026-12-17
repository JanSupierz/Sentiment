import argparse
import gc
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.feature_extraction.text import TfidfTransformer
from tqdm.auto import tqdm

from src.features.sentiment import SentimentFeatures
from src.features.vectorizer import apply_vectorizer, build_count_matrix
from src.models.classic import LinearSVMClassifier, LogisticRegressionClassifier
from src.preprocessing.splits import load_cv_splits
from src.preprocessing.utils import get_or_build_tokens

MODEL_REGISTRY = {
    "linear_svm": LinearSVMClassifier,
    "lr": LogisticRegressionClassifier,
}


def run_fold(
    train_idx,
    val_idx,
    all_tokens,
    y_all,
    z_scores,
    short_name: str,
    seed: int,
    n_splits: int,
    token_type: str,
    pbar: tqdm,
):
    fold_results: dict[tuple[int, str, str], np.ndarray] = {}

    train_tokens = [all_tokens[i] for i in train_idx]
    val_tokens = [all_tokens[i] for i in val_idx]
    y_train = y_all[train_idx]

    # Build base Count matrix once per fold
    X_train_base, vectorizer = build_count_matrix(train_tokens)
    X_val_base = apply_vectorizer(val_tokens, vectorizer)
    del train_tokens, val_tokens

    # Fit sentiment feature statistics on train fold only
    sf = SentimentFeatures()
    sf.fit(X_train_base, y_train)

    for z in z_scores:
        z_keep_indices = sf.filter_by_zscore(z) # We have to adjust alpha - words that only appear in pos or only in neg are excluded by low alpha
        X_train_filtered = X_train_base[:, z_keep_indices]
        X_val_filtered = X_val_base[:, z_keep_indices]

        base_settings = {
            "dataset": short_name,
            "seed": seed,
            "n_splits": n_splits,
            "token_type": token_type,
            "Z-pruning": z,
        }

        # --- cBoW Phase ---
        cbow_settings = {**base_settings, "variant": "cBoW"}
        for model_name, ModelClass in MODEL_REGISTRY.items():
            clf = ModelClass(settings=cbow_settings)
            clf.train(X_train_filtered, y_train)
            fold_results[(z, "cBoW", model_name)] = clf.predict_proba(X_val_filtered)
            pbar.update(1)

        # --- cTF-IDF Phase ---
        tfidf = TfidfTransformer()
        X_train_tfidf = tfidf.fit_transform(X_train_filtered)
        X_val_tfidf = tfidf.transform(X_val_filtered)

        ctfidf_settings = {**base_settings, "variant": "cTF-IDF"}
        for model_name, ModelClass in MODEL_REGISTRY.items():
            clf = ModelClass(settings=ctfidf_settings)
            clf.train(X_train_tfidf, y_train)
            fold_results[(z, "cTF-IDF", model_name)] = clf.predict_proba(X_val_tfidf)
            pbar.update(1)

        del X_train_filtered, X_val_filtered, X_train_tfidf, X_val_tfidf

    del X_train_base, X_val_base, vectorizer, sf
    return val_idx, fold_results


def main(
    short_name: str,
    seed: int,
    n_splits: int = 5,
    fold_workers: int = 2,
):
    dev_ds, folds = load_cv_splits(short_name=short_name, seed=seed, n_splits=n_splits)

    raw_texts = list(dev_ds["text"])
    y_all = np.asarray(dev_ds["label"])
    z_scores = [0, 1, 2, 3, 4]

    token_reps = get_or_build_tokens(short_name=short_name, texts=raw_texts, split_name="dev")
    del raw_texts

    token_types = list(token_reps.keys()) #only uncased and expanded + lemmas, stemming, filtered
    total_iters = (
        len(token_types) * n_splits * len(z_scores) * len(MODEL_REGISTRY) * 2
    )

    with tqdm(total=total_iters, desc=f"{n_splits}-fold CV (custom)", ncols=100) as pbar:
        for token_type in token_types:
            all_tokens = token_reps.pop(token_type)

            oof_probs = {
                (z, variant, model_name): np.empty(len(y_all), dtype=float)
                for z in z_scores
                for variant in ("cBoW", "cTF-IDF")
                for model_name in MODEL_REGISTRY
            }

            with ThreadPoolExecutor(max_workers=fold_workers) as executor:
                futures = [
                    executor.submit(
                        run_fold,
                        train_idx,
                        val_idx,
                        all_tokens,
                        y_all,
                        z_scores,
                        short_name,
                        seed,
                        n_splits,
                        token_type,
                        pbar,
                    )
                    for train_idx, val_idx in folds
                ]
                for future in futures:
                    val_idx, fold_results = future.result()
                    for key, probs in fold_results.items():
                        oof_probs[key][val_idx] = probs

            for (z, variant, model_name), probs in oof_probs.items():
                settings = {
                    "dataset": short_name,
                    "seed": seed,
                    "n_splits": n_splits,
                    "token_type": token_type,
                    "Z-pruning": z,
                    "variant": variant,
                }
                clf = MODEL_REGISTRY[model_name](settings=settings) # read value for model parameter C from configs/traditional.yaml
                clf.save_evaluation(y_all, probs, name=f"cv{n_splits}/custom")

            del all_tokens, oof_probs
            gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_splits", type=int, required=True)
    parser.add_argument("--fold_workers", type=int, default=2)
    args = parser.parse_args()

    main(args.short_name, args.seed, args.n_splits, args.fold_workers)