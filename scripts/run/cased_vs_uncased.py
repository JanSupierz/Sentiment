import argparse
import gc
from pathlib import Path

from datasets import Dataset
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from tqdm.auto import tqdm
import yaml

from src.features.vectorizer import build_pruned_vocabulary
from src.models.classic import LinearSVMClassifier, LogisticRegressionClassifier
from src.utils.preprocessing import get_text_clean, get_text_expanded
from src.utils.splits import load_cv_splits

TEXT_REPRESENTATIONS = {
    "text_clean": get_text_clean,
    "text_expanded": get_text_expanded,
}

MODEL_REGISTRY = {
    "linear_svm": LinearSVMClassifier,
    "lr": LogisticRegressionClassifier,
}


def main(
    dataset: Dataset,
    folds: list[tuple[np.ndarray, np.ndarray]],
    eval_slice: np.ndarray | slice,
    short_name: str,
    seed: int,
    exp_name: str,
):
    config_path = Path("configs") / short_name / "traditional.yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        model_config = yaml.safe_load(f)

    y_all = np.asarray(dataset["label"])
    casing_options = [True, False]

    total_iters = len(TEXT_REPRESENTATIONS) * len(casing_options) * len(folds) * 2 * len(MODEL_REGISTRY)

    with tqdm(total=total_iters, desc=exp_name, ncols=100) as pbar:
        for rep_name, text_fn in TEXT_REPRESENTATIONS.items():
            texts = [text_fn(t) for t in dataset["text"]]

            for is_lower in casing_options:
                base_settings = {
                    "dataset": short_name,
                    "seed": seed,
                    "text_representation": rep_name,
                    "lowercase": is_lower,
                }

                eval_probs = {
                    (feat, model_name): np.empty(len(y_all), dtype=float)
                    for feat in ("BoW", "TF-IDF")
                    for model_name in MODEL_REGISTRY
                }

                for train_idx, val_idx in folds:
                    train_texts = [texts[i] for i in train_idx]
                    val_texts = [texts[i] for i in val_idx]
                    y_train = y_all[train_idx]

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
                    X_train = vectorizer.transform(train_texts)
                    X_val = vectorizer.transform(val_texts)
                    del train_texts, val_texts, vocab

                    # --- BoW Phase ---
                    for model_name, ModelClass in MODEL_REGISTRY.items():
                        c_val = model_config[model_name]["BoW"]["C"]
                        clf = ModelClass(
                            settings={
                                **base_settings,
                                "features": "BoW",
                                "C": c_val,
                            },
                        )
                        clf.train(X_train, y_train)
                        eval_probs[("BoW", model_name)][val_idx] = (
                            clf.predict_proba(X_val)
                        )
                        pbar.update(1)

                    # --- TF-IDF Phase ---
                    tfidf = TfidfTransformer()
                    X_train = tfidf.fit_transform(X_train)
                    X_val = tfidf.transform(X_val)

                    for model_name, ModelClass in MODEL_REGISTRY.items():
                        c_val = model_config[model_name]["TF-IDF"]["C"]
                        clf = ModelClass(
                            settings={
                                **base_settings,
                                "features": "TF-IDF",
                                "C": c_val,
                            },
                        )
                        clf.train(X_train, y_train)
                        eval_probs[("TF-IDF", model_name)][val_idx] = (
                            clf.predict_proba(X_val)
                        )
                        pbar.update(1)

                    del vectorizer, tfidf, X_train, X_val
                    gc.collect()

                for (feat, model_name), probs in eval_probs.items():
                    ModelClass = MODEL_REGISTRY[model_name]
                    c_val = model_config[model_name][feat]["C"]
                    clf = ModelClass(
                        settings={
                            **base_settings,
                            "features": feat,
                            "C": c_val,
                        },
                    )
                    clf.save_evaluation(
                        y_all[eval_slice], probs[eval_slice], name=exp_name
                    )

            del texts
            gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"]
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_splits", type=int, default=5)
    args = parser.parse_args()

    n_splits = args.n_splits
    dataset, folds = load_cv_splits(
        short_name=args.short_name, seed=args.seed, n_splits=n_splits
    )
    eval_slice = folds[0][1] if n_splits == 1 else slice(None)
    exp_name = f"cv{n_splits}"

    main(
        dataset=dataset,
        folds=folds,
        eval_slice=eval_slice,
        short_name=args.short_name,
        seed=args.seed,
        exp_name=f"{args.short_name}/{exp_name}/cased_vs_uncased",
    )