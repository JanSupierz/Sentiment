import argparse
import gc

import numpy as np
from sklearn.feature_extraction.text import TfidfTransformer
from tqdm.auto import tqdm

from src.features.concepts import (
    MIN_VADER_GROUP_FRAC,
    build_concept_count_matrix,
    build_topic_vader_count_matrix,
    build_vader_concept_count_matrix,
    fit_per_topic_vader_thresholds,
    fit_vader_thresholds,
    list_saved_concepts,
    list_saved_vader_concepts,
    load_concept_centroids,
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

TOPIC_VADER_MODES = ("topic_vader", "topic_vader_local")


def main(
    short_name: str,
    seed: int,
    n_splits: int = 5,
    concepts: str = "default",
):
    dev_ds, folds = load_cv_splits(short_name=short_name, seed=seed, n_splits=n_splits)

    y_all = np.asarray(dev_ds["label"])
    n_docs = len(y_all)
    del dev_ds

    embedding_model, _ = load_sentence_model_cfg()
    embeddings, doc_ids, _ = load_sentence_embeddings(short_name=short_name, split_name="dev")

    if concepts == "default":
        saved_ks = list_saved_concepts(short_name=short_name, seed=seed, n_splits=n_splits)
        vader_scores = None
        vader_split_tag = None
    elif concepts == "vader":
        saved_ks = list_saved_vader_concepts(short_name=short_name, seed=seed, n_splits=n_splits)
        vader_scores = load_vader_scores(short_name=short_name, split_name="dev")
        vader_split_tag = f"adaptive_min{int(round(MIN_VADER_GROUP_FRAC * 100))}"
    else:
        # Reuses existing 'default' topic centroids (each topic split into 3 VADER bins)
        saved_ks = [
            k for k in list_saved_concepts(short_name=short_name, seed=seed, n_splits=n_splits)
            if k <= 1024
        ]
        vader_scores = load_vader_scores(short_name=short_name, split_name="dev")
        vader_split_tag = (
            f"{concepts}_min{int(round(MIN_VADER_GROUP_FRAC * 100))}"
        )

    if vader_scores is not None:
        assert len(vader_scores) == len(embeddings), (
            f"Sentence count mismatch: embeddings={len(embeddings)}, vader={len(vader_scores)}"
        )

    total_iters = len(saved_ks) * n_splits * 2 * len(MODEL_REGISTRY)
    summary: list[tuple[int, int, str, str, float]] = []

    with tqdm(total=total_iters, desc=f"{n_splits}-fold CV (concepts:{concepts})", ncols=100) as pbar:
        for k in saved_ks:
            n_features = k * 3 if concepts in TOPIC_VADER_MODES else k
            base_settings = {
                "dataset": short_name,
                "seed": seed,
                "n_splits": n_splits,
                "text_representation": "text_clean_cased",
                "embedding_model": embedding_model,
                "concepts_mode": concepts,
                "n_concepts": n_features,
            }
            if vader_split_tag is not None:
                base_settings["vader_split"] = vader_split_tag

            if concepts == "vader":
                fold_centroids, fold_thresholds = load_vader_concept_centroids(
                    short_name=short_name,
                    seed=seed,
                    n_splits=n_splits,
                    n_concepts=k,
                )
            else:
                fold_centroids = load_concept_centroids(
                    short_name=short_name,
                    seed=seed,
                    n_splits=n_splits,
                    n_concepts=k,
                )
                fold_thresholds = None

            oof_probs = {
                (feat, model_name): np.empty(n_docs, dtype=float)
                for feat in ("BoW", "TF-IDF")
                for model_name in MODEL_REGISTRY
            }

            for fold_idx, (train_idx, val_idx) in enumerate(folds):
                y_train = y_all[train_idx]

                if concepts == "default":
                    X_all = build_concept_count_matrix(
                        embeddings=embeddings,
                        doc_ids=doc_ids,
                        n_docs=n_docs,
                        centroids=fold_centroids[fold_idx],
                    )
                elif concepts == "vader":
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
                else:
                    train_doc_mask = np.zeros(n_docs, dtype=bool)
                    train_doc_mask[train_idx] = True
                    train_sent_mask = train_doc_mask[doc_ids]

                    topic_centroids = fold_centroids[fold_idx]
                    n_topics = len(topic_centroids)

                    if concepts == "topic_vader":
                        g_neg, g_pos = fit_vader_thresholds(
                            vader_scores[train_sent_mask],
                            y_all[doc_ids[train_sent_mask]],
                        )
                        t_neg = np.full(n_topics, g_neg, dtype=np.float32)
                        t_pos = np.full(n_topics, g_pos, dtype=np.float32)
                    else:
                        import faiss
                        c_arr = np.ascontiguousarray(topic_centroids, dtype=np.float32)
                        idx = faiss.IndexFlatIP(c_arr.shape[1])
                        idx.add(c_arr)
                        _, train_topics = idx.search(
                            np.ascontiguousarray(embeddings[train_sent_mask], dtype=np.float32), 1
                        )
                        t_neg, t_pos = fit_per_topic_vader_thresholds(
                            topic_ids=train_topics.ravel(),
                            compound_scores=vader_scores[train_sent_mask],
                            y_sent=y_all[doc_ids[train_sent_mask]],
                            n_topics=n_topics,
                        )

                    X_all = build_topic_vader_count_matrix(
                        embeddings=embeddings,
                        doc_ids=doc_ids,
                        vader_scores=vader_scores,
                        n_docs=n_docs,
                        topic_centroids=topic_centroids,
                        t_neg=t_neg,
                        t_pos=t_pos,
                    )

                X_train = X_all[train_idx]
                X_val = X_all[val_idx]
                del X_all

                for model_name, ModelClass in MODEL_REGISTRY.items():
                    clf = ModelClass(settings={**base_settings, "features": "BoW"})
                    clf.train(X_train, y_train)
                    oof_probs[("BoW", model_name)][val_idx] = clf.predict_proba(X_val)
                    pbar.update(1)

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
                clf.save_evaluation(y_all, probs, name=f"cv{n_splits}/concepts")
                acc = float(np.mean((probs >= 0.5) == y_all))
                summary.append((k, n_features, feat, model_name, acc))

            del fold_centroids, fold_thresholds, oof_probs
            gc.collect()

    print(
        f"\nConcepts ({concepts}) | Model: {embedding_model} | Dataset: {short_name}"
    )
    print(f"{'topics':>6} | {'feats':>6} | {'features':<8} | {'model':<12} | {'accuracy':>8}")
    print("-" * 53)
    for k, n_feats, feat, model_name, acc in sorted(summary, key=lambda r: -r[4]):
        print(f"{k:>6} | {n_feats:>6} | {feat:<8} | {model_name:<12} | {acc:>8.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument(
        "--concepts",
        type=str,
        default="default",
        choices=["default", "vader", "topic_vader", "topic_vader_local"],
    )
    args = parser.parse_args()

    main(args.short_name, args.seed, args.n_splits, args.concepts)