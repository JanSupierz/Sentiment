import argparse
import gc

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from tqdm.auto import tqdm

from src.models.classic import LinearSVMClassifier, LogisticRegressionClassifier
from src.preprocessing.splits import load_cv_splits
from src.preprocessing.utils import get_text_clean, get_text_expanded

TEXT_REPRESENTATIONS = {
    "text_clean": get_text_clean,
    "text_expanded": get_text_expanded,
}

MODEL_REGISTRY = {
    "linear_svm": LinearSVMClassifier,
    "lr": LogisticRegressionClassifier,
}


def main(short_name: str, seed: int, n_splits: int = 5):
    dev_ds, folds = load_cv_splits(short_name=short_name, seed=seed, n_splits=n_splits)

    raw_texts = dev_ds["text"]
    y_all = np.asarray(dev_ds["label"])
    casing_options = [True, False]

    total_iters = (
        len(TEXT_REPRESENTATIONS) * len(casing_options) * n_splits * 2 * len(MODEL_REGISTRY)
    )

    with tqdm(total=total_iters, desc=f"{n_splits}-fold CV", ncols=100) as pbar:
        for rep_name, text_fn in TEXT_REPRESENTATIONS.items():
            texts = [text_fn(t) for t in raw_texts]

            for is_lower in casing_options:
                base_settings = {
                    "dataset": short_name,
                    "seed": seed,
                    "n_splits": n_splits,
                    "text_representation": rep_name,
                    "lowercase": is_lower,
                }

                oof_probs = {
                    (feat, model_name): np.empty(len(y_all), dtype=float)
                    for feat in ("BoW", "TF-IDF")
                    for model_name in MODEL_REGISTRY
                }

                for train_idx, val_idx in folds:
                    train_texts = [texts[i] for i in train_idx]
                    val_texts = [texts[i] for i in val_idx]
                    y_train = y_all[train_idx]

                    vectorizer = CountVectorizer(
                        ngram_range=(1, 3),
                        min_df=10,
                        max_df=0.7,
                        lowercase=is_lower,
                    )
                    X_train = vectorizer.fit_transform(train_texts)
                    X_val = vectorizer.transform(val_texts)
                    del train_texts, val_texts

                    # --- BoW Phase ---
                    for model_name, ModelClass in MODEL_REGISTRY.items():
                        clf = ModelClass(settings={**base_settings, "features": "BoW"})
                        clf.train(X_train, y_train)
                        oof_probs[("BoW", model_name)][val_idx] = clf.predict_proba(X_val)
                        pbar.update(1)

                    # --- TF-IDF Phase ---
                    tfidf = TfidfTransformer()
                    X_train = tfidf.fit_transform(X_train)
                    X_val = tfidf.transform(X_val)

                    for model_name, ModelClass in MODEL_REGISTRY.items():
                        clf = ModelClass(settings={**base_settings, "features": "TF-IDF"})
                        clf.train(X_train, y_train)
                        oof_probs[("TF-IDF", model_name)][val_idx] = clf.predict_proba(X_val)
                        pbar.update(1)

                    del vectorizer, tfidf, X_train, X_val
                    gc.collect()

                for (feat, model_name), probs in oof_probs.items():
                    ModelClass = MODEL_REGISTRY[model_name]
                    clf = ModelClass(settings={**base_settings, "features": feat})
                    clf.save_evaluation(y_all, probs, name=f"cv{n_splits}/cased_vs_uncased")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_splits", type=int, default=5)
    args = parser.parse_args()

    main(args.short_name, args.seed, args.n_splits)