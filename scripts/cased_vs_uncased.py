import argparse
import gc

from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from src.models.classic import LinearSVMClassifier, LogisticRegressionClassifier
from tqdm.auto import tqdm

from src.preprocessing.splits import load_splits
from src.preprocessing.utils import get_text_clean, get_text_expanded

TEXT_REPRESENTATIONS = {
    "text_clean": get_text_clean,
    "text_expanded": get_text_expanded,
}

MODEL_REGISTRY = {
    "linear_svm": LinearSVMClassifier,
    "lr": LogisticRegressionClassifier,
}

def main(short_name: str, seed: int):
    splits = load_splits(short_name=short_name, seed=seed)

    y_train = splits["train"]["label"]
    y_val = splits["val"]["label"]

    casing_options = [True, False]
    total_iters = len(TEXT_REPRESENTATIONS) * len(casing_options) * 2 * len(MODEL_REGISTRY)

    with tqdm(total=total_iters, desc="Training & evaluating", ncols=100) as pbar:
        for rep_name, text_fn in TEXT_REPRESENTATIONS.items():

            train_texts = [text_fn(t) for t in splits["train"]["text"]]
            val_texts = [text_fn(t) for t in splits["val"]["text"]]

            for is_lower in casing_options:

                vectorizer = CountVectorizer(
                    ngram_range=(1, 3),
                    min_df=10,
                    max_df=0.7,
                    lowercase=is_lower
                )

                # Extract features for the current text column and casing
                X_train = vectorizer.fit_transform(train_texts)
                X_val = vectorizer.transform(val_texts)

                settings = {
                    "dataset": short_name,
                    "seed": seed,
                    "text_representation": rep_name,
                    "lowercase": is_lower,
                }

                # --- BoW Phase ---
                for ModelClass in MODEL_REGISTRY.values():
                    clf = ModelClass(settings={**settings, "features": "BoW"})

                    clf.train(X_train, y_train)
                    clf.evaluate(X_val, y_val, name="val/cased_vs_uncased")
                    pbar.update(1)

                # --- TF-IDF Phase ---
                tfidf = TfidfTransformer()
                X_train = tfidf.fit_transform(X_train)
                X_val = tfidf.transform(X_val)
                gc.collect()

                for ModelClass in MODEL_REGISTRY.values():
                    clf = ModelClass(settings={**settings, "features": "TF-IDF"})

                    clf.train(X_train, y_train)
                    clf.evaluate(X_val, y_val, name="val/cased_vs_uncased")
                    pbar.update(1)

                del X_train, X_val
                gc.collect()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"])
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    main(args.short_name, args.seed)