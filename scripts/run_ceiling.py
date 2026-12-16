import argparse
import gc

import numpy as np
from scipy.sparse import csr_matrix
from tqdm.auto import tqdm

from src.features.concepts import (
    MIN_VADER_GROUP_FRAC,
    VADER_GROUPS,
    fit_vader_thresholds,
    load_nli_model_cfg,
    load_nli_scores,
    load_sentence_embeddings,
    load_sentence_model_cfg,
    load_vader_scores,
    vader_scores_to_groups,
)
from src.models.classic import LinearSVMClassifier, LogisticRegressionClassifier
from src.preprocessing.splits import load_cv_splits

MODEL_REGISTRY = {
    "linear_svm": LinearSVMClassifier,
    "lr": LogisticRegressionClassifier,
}

FEATURES_BY_MODE = {
    "default": ("emb_mean", "emb_mean_max"),
    "vader": ("vader_props", "vader_group_sum", "vader_group_sum_props"),
    "nli": ("nli_props", "nli_group_sum", "nli_group_sum_props"),
}


def _l2_normalize(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, 1e-12)


def build_default_doc_matrices(
    embeddings: np.ndarray,
    doc_offsets: np.ndarray,
) -> dict[str, np.ndarray]:
    n_docs = len(doc_offsets) - 1
    dim = embeddings.shape[1]

    X_mean = np.zeros((n_docs, dim), dtype=np.float32)
    X_max = np.zeros((n_docs, dim), dtype=np.float32)

    for i in range(n_docs):
        start, end = int(doc_offsets[i]), int(doc_offsets[i + 1])
        if start < end:
            chunk = embeddings[start:end]
            X_mean[i] = chunk.mean(axis=0)
            X_max[i] = chunk.max(axis=0)

    X_mean = _l2_normalize(X_mean)
    X_max = _l2_normalize(X_max)
    X_mean_max = np.hstack([X_mean, X_max]) / np.sqrt(2.0, dtype=np.float32)

    return {
        "emb_mean": X_mean,
        "emb_mean_max": X_mean_max,
    }


def build_grouped_doc_matrices(
    embeddings: np.ndarray,
    doc_ids: np.ndarray,
    groups: np.ndarray,
    n_docs: int,
    prefix: str,
) -> dict[str, np.ndarray]:
    n_groups = len(VADER_GROUPS)
    n_sents = len(doc_ids)
    flat_idx = doc_ids.astype(np.int64) * n_groups + groups.astype(np.int64)

    agg = csr_matrix(
        (
            np.ones(n_sents, dtype=np.float32),
            (flat_idx, np.arange(n_sents, dtype=np.int64)),
        ),
        shape=(n_docs * n_groups, n_sents),
        dtype=np.float32,
    )
    X_sum = (agg @ embeddings).reshape(n_docs, n_groups * embeddings.shape[1])

    group_counts = (
        np.bincount(flat_idx, minlength=n_docs * n_groups)
        .reshape(n_docs, n_groups)
        .astype(np.float32)
    )
    doc_counts = np.maximum(group_counts.sum(axis=1, keepdims=True), 1.0)

    X_props = group_counts / doc_counts
    X_group_sum = _l2_normalize(X_sum)
    X_group_sum_props = _l2_normalize(np.hstack([X_group_sum, X_props]))

    return {
        f"{prefix}_props": X_props,
        f"{prefix}_group_sum": X_group_sum,
        f"{prefix}_group_sum_props": X_group_sum_props,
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
    embeddings, doc_ids, doc_offsets = load_sentence_embeddings(
        short_name=short_name, split_name="dev"
    )

    features = FEATURES_BY_MODE[concepts]
    base_settings = {
        "dataset": short_name,
        "seed": seed,
        "n_splits": n_splits,
        "text_representation": "text_clean_cased",
        "embedding_model": embedding_model,
        "concepts_mode": concepts,
        "n_concepts": None,
    }

    if concepts == "default":
        doc_reps_global = build_default_doc_matrices(embeddings, doc_offsets)
        router_scores = None
        del embeddings, doc_ids, doc_offsets
        gc.collect()
    else:
        router_scores = (
            load_vader_scores(short_name=short_name, split_name="dev")
            if concepts == "vader"
            else load_nli_scores(short_name=short_name, split_name="dev")
        )
        assert len(router_scores) == len(embeddings), (
            f"Sentence count mismatch: embeddings={len(embeddings)}, router={len(router_scores)}"
        )
        base_settings["router_split"] = f"adaptive_min{int(round(MIN_VADER_GROUP_FRAC * 100))}"
        if concepts == "nli":
            nli_model, _ = load_nli_model_cfg()
            base_settings["nli_model"] = nli_model
        doc_reps_global = None
        del doc_offsets

    oof_probs = {
        (feat, model_name): np.empty(n_docs, dtype=float)
        for feat in features
        for model_name in MODEL_REGISTRY
    }

    total_iters = n_splits * len(features) * len(MODEL_REGISTRY)

    with tqdm(total=total_iters, desc=f"{n_splits}-fold CV (ceiling:{concepts})", ncols=100) as pbar:
        for train_idx, val_idx in folds:
            if concepts == "default":
                doc_reps = doc_reps_global
            else:
                train_doc_mask = np.zeros(n_docs, dtype=bool)
                train_doc_mask[train_idx] = True
                train_sent_mask = train_doc_mask[doc_ids]

                thresholds = fit_vader_thresholds(
                    router_scores[train_sent_mask],
                    y_all[doc_ids[train_sent_mask]],
                )
                groups = vader_scores_to_groups(router_scores, thresholds)
                doc_reps = build_grouped_doc_matrices(
                    embeddings=embeddings,
                    doc_ids=doc_ids,
                    groups=groups,
                    n_docs=n_docs,
                    prefix=concepts,
                )

            y_train = y_all[train_idx]

            for feat in features:
                X_all = doc_reps[feat]
                X_train, X_val = X_all[train_idx], X_all[val_idx]

                for model_name, ModelClass in MODEL_REGISTRY.items():
                    clf = ModelClass(settings={**base_settings, "features": feat})
                    clf.train(X_train, y_train)
                    oof_probs[(feat, model_name)][val_idx] = clf.predict_proba(X_val)
                    pbar.update(1)

            if concepts != "default":
                del doc_reps, groups, train_doc_mask, train_sent_mask
                gc.collect()

    summary: list[tuple[str, str, float]] = []
    for (feat, model_name), probs in oof_probs.items():
        clf = MODEL_REGISTRY[model_name](settings={**base_settings, "features": feat})
        clf.save_evaluation(y_all, probs, name=f"cv{n_splits}/ceiling")
        acc = float(np.mean((probs >= 0.5) == y_all))
        summary.append((feat, model_name, acc))

    print(
        f"\nCeiling ({concepts}) | Model: {embedding_model} | Dataset: {short_name}"
    )
    print(f"{'features':<24} | {'model':<12} | {'accuracy':>8}")
    print("-" * 50)
    for feat, model_name, acc in sorted(summary, key=lambda r: -r[2]):
        print(f"{feat:<24} | {model_name:<12} | {acc:>8.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument(
        "--concepts",
        type=str,
        default="default",
        choices=["default", "vader", "nli"],
    )
    args = parser.parse_args()

    main(args.short_name, args.seed, args.n_splits, args.concepts)