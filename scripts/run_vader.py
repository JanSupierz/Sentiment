import argparse
import gc

import numpy as np
from sklearn.feature_extraction.text import TfidfTransformer
from tqdm.auto import tqdm

from src.features.concepts import (
    MIN_VADER_GROUP_FRAC,
    build_vader_concept_count_matrix,
    list_saved_vader_concepts,
    load_sentence_embeddings,
    load_sentence_model_cfg,
    load_vader_concept_centroids,
    load_vader_scores,
    vader_scores_to_groups,
)
from src.models.classic import LinearSVMClassifier, LogisticRegressionClassifier
from src.preprocessing.splits import load_cv_splits

MODEL_REGISTRY = {
    "linear_svm": LinearSVMClassifier,
    "lr": LogisticRegressionClassifier,
}


def main(short_name: str, seed: int, n_splits: int = 5):
    dev_ds, folds = load_cv_splits(short_name=short_name, seed=seed, n_splits=n_splits)

    y_all = np.asarray(dev_ds["label"])
    n_docs = len(y_all)
    del dev_ds

    embedding_model, _ = load_sentence_model_cfg()
    saved_ks = list_saved_vader_concepts(short_name=short_name, seed=seed, n_splits=n_splits)
    embeddings, doc_ids, _ = load_sentence_embeddings(short_name=short_name, split_name="dev")
    vader_scores = load_vader_scores(short_name=short_name, split_name="dev")

    assert len(vader_scores) == len(embeddings), (
        f"Sentence count mismatch: embeddings={len(embeddings)}, vader={len(vader_scores)}"
    )

    vader_split_tag = f"adaptive_min{int(round(MIN_VADER_GROUP_FRAC * 100))}"
    total_iters = len(saved_ks) * n_splits * 2 * len(MODEL_REGISTRY)
    summary: list[tuple[int, str, str, float]] = []

    with tqdm(total=total_iters, desc=f"{n_splits}-fold CV (VADER concepts)", ncols=100) as pbar:
        for k in saved_ks:
            fold_centroids, fold_thresholds = load_vader_concept_centroids(
                short_name=short_name,
                seed=seed,
                n_splits=n_splits,
                n_concepts=k,
            )

            base_settings = {
                "dataset": short_name,
                "seed": seed,
                "n_splits": n_splits,
                "text_representation": "text_clean_cased",
                "embedding_model": embedding_model,
                "vader_split": vader_split_tag,
                "n_concepts": k,
            }

            oof_probs = {
                (feat, model_name): np.empty(n_docs, dtype=float)
                for feat in ("BoW", "TF-IDF")
                for model_name in MODEL_REGISTRY
            }

            for fold_idx, (train_idx, val_idx) in enumerate(folds):
                y_train = y_all[train_idx]
                vader_groups = vader_scores_to_groups(
                    vader_scores, fold_thresholds[fold_idx]
                )

                X_all = build_vader_concept_count_matrix(
                    embeddings=embeddings,
                    doc_ids=doc_ids,
                    vader_groups=vader_groups,
                    n_docs=n_docs,
                    group_centroids=fold_centroids[fold_idx],
                )
                X_train = X_all[train_idx]
                X_val = X_all[val_idx]
                del X_all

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

                del tfidf, X_train, X_val

            for (feat, model_name), probs in oof_probs.items():
                clf = MODEL_REGISTRY[model_name](settings={**base_settings, "features": feat})
                clf.save_evaluation(y_all, probs, name=f"cv{n_splits}/vader_concepts")
                acc = float(np.mean((probs >= 0.5) == y_all))
                summary.append((k, feat, model_name, acc))

            del fold_centroids, fold_thresholds, oof_probs
            gc.collect()

    print(
        f"\nVADER concepts ({vader_split_tag}) | "
        f"Model: {embedding_model} | Dataset: {short_name}"
    )
    print(f"{'k':>6} | {'features':<8} | {'model':<12} | {'accuracy':>8}")
    print("-" * 44)
    for k, feat, model_name, acc in sorted(summary, key=lambda r: -r[3]):
        print(f"{k:>6} | {feat:<8} | {model_name:<12} | {acc:>8.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_splits", type=int, default=5)
    args = parser.parse_args()

    main(args.short_name, args.seed, args.n_splits)