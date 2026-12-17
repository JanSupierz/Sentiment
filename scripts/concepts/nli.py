import argparse
import gc

import numpy as np
from sklearn.feature_extraction.text import TfidfTransformer
from tqdm.auto import tqdm

from src.features.concepts import (
    DEFAULT_QUEST_CLUSTER_FRAC,
    MIN_VADER_GROUP_FRAC,
    POLARITY_QUESTION_GROUPS,
    VADER_GROUPS,
    build_concept_count_matrix,
    build_vader_concept_count_matrix,
    list_saved_concepts,
    list_saved_nli_concepts,
    list_saved_nli_quest_concepts,
    list_saved_vader_concepts,
    load_concept_centroids,
    load_nli_concept_centroids,
    load_nli_model_cfg,
    load_nli_quest_concept_centroids,
    load_nli_scores,
    load_question_mask,
    load_sentence_embeddings,
    load_sentence_model_cfg,
    load_vader_concept_centroids,
    load_vader_scores,
    route_with_questions,
    vader_scores_to_groups,
)
from src.models.classic import LinearSVMClassifier, LogisticRegressionClassifier
from src.preprocessing.splits import load_cv_splits

MODEL_REGISTRY = {
    "linear_svm": LinearSVMClassifier,
    "lr": LogisticRegressionClassifier,
}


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

    nli_model = None
    is_question = None
    if concepts == "default":
        saved_ks = list_saved_concepts(short_name=short_name, seed=seed, n_splits=n_splits)
        router_scores = None
        split_tag = None
    elif concepts == "vader":
        saved_ks = list_saved_vader_concepts(short_name=short_name, seed=seed, n_splits=n_splits)
        router_scores = load_vader_scores(short_name=short_name, split_name="dev")
        split_tag = f"adaptive_min{int(round(MIN_VADER_GROUP_FRAC * 100))}"
    elif concepts == "nli":
        saved_ks = list_saved_nli_concepts(short_name=short_name, seed=seed, n_splits=n_splits)
        router_scores = load_nli_scores(short_name=short_name, split_name="dev")
        nli_model, _ = load_nli_model_cfg()
        split_tag = f"adaptive_min{int(round(MIN_VADER_GROUP_FRAC * 100))}"
    else:
        saved_ks = list_saved_nli_quest_concepts(short_name=short_name, seed=seed, n_splits=n_splits)
        router_scores = load_nli_scores(short_name=short_name, split_name="dev")
        is_question = load_question_mask(short_name=short_name, split_name="dev")
        nli_model, _ = load_nli_model_cfg()
        split_tag = (
            f"adaptive_min{int(round(MIN_VADER_GROUP_FRAC * 100))}"
            f"_q{int(round(DEFAULT_QUEST_CLUSTER_FRAC * 100)):02d}"
        )

    if router_scores is not None:
        assert len(router_scores) == len(embeddings), (
            f"Sentence count mismatch: embeddings={len(embeddings)}, router={len(router_scores)}"
        )
    if is_question is not None:
        assert len(is_question) == len(embeddings)

    groups_order = POLARITY_QUESTION_GROUPS if concepts == "nli_quest" else VADER_GROUPS
    total_iters = len(saved_ks) * n_splits * 2 * len(MODEL_REGISTRY)
    summary: list[tuple[int, str, str, float]] = []

    with tqdm(total=total_iters, desc=f"{n_splits}-fold CV (concepts:{concepts})", ncols=100) as pbar:
        for k in saved_ks:
            base_settings = {
                "dataset": short_name,
                "seed": seed,
                "n_splits": n_splits,
                "text_representation": "text_clean_cased",
                "embedding_model": embedding_model,
                "concepts_mode": concepts,
                "n_concepts": k,
            }
            if split_tag is not None:
                base_settings["router_split"] = split_tag
            if nli_model is not None:
                base_settings["nli_model"] = nli_model

            if concepts == "default":
                fold_centroids = load_concept_centroids(
                    short_name=short_name,
                    seed=seed,
                    n_splits=n_splits,
                    n_concepts=k,
                )
                fold_thresholds = None
            elif concepts == "vader":
                fold_centroids, fold_thresholds = load_vader_concept_centroids(
                    short_name=short_name,
                    seed=seed,
                    n_splits=n_splits,
                    n_concepts=k,
                )
            elif concepts == "nli":
                fold_centroids, fold_thresholds = load_nli_concept_centroids(
                    short_name=short_name,
                    seed=seed,
                    n_splits=n_splits,
                    n_concepts=k,
                )
            else:
                fold_centroids, fold_thresholds = load_nli_quest_concept_centroids(
                    short_name=short_name,
                    seed=seed,
                    n_splits=n_splits,
                    n_concepts=k,
                )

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
                else:
                    if concepts == "nli_quest":
                        groups = route_with_questions(
                            router_scores, is_question, fold_thresholds[fold_idx]
                        )
                    else:
                        groups = vader_scores_to_groups(
                            router_scores, fold_thresholds[fold_idx]
                        )
                    X_all = build_vader_concept_count_matrix(
                        embeddings=embeddings,
                        doc_ids=doc_ids,
                        vader_groups=groups,
                        n_docs=n_docs,
                        group_centroids=fold_centroids[fold_idx],
                        groups_order=groups_order,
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
                summary.append((k, feat, model_name, acc))

            del fold_centroids, fold_thresholds, oof_probs
            gc.collect()

    header_extra = f" ({nli_model})" if nli_model else ""
    print(
        f"\nConcepts ({concepts}{header_extra}) | Model: {embedding_model} | Dataset: {short_name}"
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
    parser.add_argument(
        "--concepts",
        type=str,
        default="default",
        choices=["default", "vader", "nli", "nli_quest"],
    )
    args = parser.parse_args()

    main(args.short_name, args.seed, args.n_splits, args.concepts)