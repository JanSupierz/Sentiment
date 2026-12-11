import argparse
import gc
from sklearn.feature_extraction.text import TfidfTransformer
from tqdm.auto import tqdm

from src.features.sentiment import SentimentFeatures
from src.features.vectorizer import apply_vectorizer, build_count_matrix
from src.models.classic import LinearSVMClassifier, LogisticRegressionClassifier
from src.preprocessing.splits import load_splits
from src.preprocessing.utils import (
    get_tokens_cased,
    get_tokens_filtered,
    get_tokens_lemmatized,
    get_tokens_lower,
    get_tokens_stemmed,
)

TEXT_REPRESENTATIONS = {
    "tokens_cased": lambda texts: [get_tokens_cased(t) for t in texts],
    "tokens_lower": lambda texts: [get_tokens_lower(t) for t in texts],
    "tokens_filtered": lambda texts: [get_tokens_filtered(t) for t in texts],
    "tokens_lemmatized": lambda texts: [get_tokens_lemmatized(t) for t in texts],
    "tokens_stemmed": lambda texts: [get_tokens_stemmed(t) for t in texts],
}

MODEL_REGISTRY = {
    "linear_svm": LinearSVMClassifier,
    "lr": LogisticRegressionClassifier,
}


def main(short_name: str, seed: int):
    splits = load_splits(short_name, seed)

    raw_train = splits["train"]["text"]
    raw_val = splits["val"]["text"]
    y_train = splits["train"]["label"]
    y_val = splits["val"]["label"]

    z_scores = [0, 1, 2, 3, 4]
    total_iters = len(TEXT_REPRESENTATIONS) * len(z_scores) * len(MODEL_REGISTRY) * 2

    with tqdm(total=total_iters, desc="Feature Variants", ncols=100) as pbar:
        for token_type, tokenize_batch in TEXT_REPRESENTATIONS.items():
            train_tokens = tokenize_batch(raw_train)
            val_tokens = tokenize_batch(raw_val)

            # Build base Count matrix once per tokenization
            X_train_base, vectorizer = build_count_matrix(train_tokens)
            X_val_base = apply_vectorizer(val_tokens, vectorizer)

            # Fit sentiment feature statistics once
            sf = SentimentFeatures()
            sf.fit(X_train_base, y_train)

            for z in z_scores:
                z_keep_indices = list(sf.filter_by_zscore(z))

                if not z_keep_indices or len(z_keep_indices) < 2:
                    print(f"\nWarning: Z-score {z} pruned too many features for {token_type}. Skipping.")
                    pbar.update(len(MODEL_REGISTRY) * 2)
                    continue

                X_train_filtered = X_train_base[:, z_keep_indices]
                X_val_filtered = X_val_base[:, z_keep_indices]

                base_settings = {
                    "dataset": short_name,
                    "seed": seed,
                    "token_type": token_type,
                    "Z-prunning": z,
                }

                # --- cBoW Phase ---
                cbow_settings = {**base_settings, "variant": "cBoW"}
                for ModelClass in MODEL_REGISTRY.values():
                    clf = ModelClass(settings=cbow_settings)
                    clf.train(X_train_filtered, y_train)
                    clf.evaluate(X_val_filtered, y_val, name="val/custom")
                    pbar.update(1)

                # --- cTF-IDF Phase ---
                tfidf = TfidfTransformer()
                X_train_tfidf = tfidf.fit_transform(X_train_filtered)
                X_val_tfidf = tfidf.transform(X_val_filtered)

                ctfidf_settings = {**base_settings, "variant": "cTF-IDF"}
                for ModelClass in MODEL_REGISTRY.values():
                    clf = ModelClass(settings=ctfidf_settings)
                    clf.train(X_train_tfidf, y_train)
                    clf.evaluate(X_val_tfidf, y_val, name="val/custom")
                    pbar.update(1)

                del X_train_filtered, X_val_filtered, X_train_tfidf, X_val_tfidf
                gc.collect()

            del X_train_base, X_val_base, train_tokens, val_tokens
            gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    main(args.short_name, args.seed)