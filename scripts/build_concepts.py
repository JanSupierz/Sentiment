import argparse
import gc
import json

import numpy as np
from tqdm.auto import tqdm

from src.features.concepts import (
    DEFAULT_NLI_HYPOTHESIS,
    DEFAULT_QUEST_CLUSTER_FRAC,
    MIN_VADER_GROUP_FRAC,
    POLARITY_QUESTION_GROUPS,
    VADER_GROUPS,
    allocate_clusters_4groups,
    allocate_clusters_per_group,
    fit_spherical_kmeans,
    fit_vader_grouped_kmeans,
    fit_vader_thresholds,
    get_concepts_dir,
    get_nli_concepts_dir,
    get_nli_quest_concepts_dir,
    get_or_build_nli_scores,
    get_or_build_question_mask,
    get_or_build_sentence_embeddings,
    get_or_build_vader_scores,
    get_vader_concepts_dir,
    load_nli_model_cfg,
    load_sentence_model_cfg,
    route_with_questions,
    vader_scores_to_groups,
)
from src.preprocessing.splits import load_cv_splits

N_CLUSTERS = [128, 256, 512, 1024, 2048, 4096]
NITER = 20


def main(
    short_name: str,
    seed: int,
    n_splits: int = 5,
    concepts: str = "default",
    force: bool = False,
):
    dev_ds, folds = load_cv_splits(short_name=short_name, seed=seed, n_splits=n_splits)

    model_name, _ = load_sentence_model_cfg()
    if concepts == "default":
        out_dir = get_concepts_dir(short_name, seed, n_splits)
    elif concepts == "vader":
        out_dir = get_vader_concepts_dir(short_name, seed, n_splits)
    elif concepts == "nli":
        out_dir = get_nli_concepts_dir(short_name, seed, n_splits)
    else:
        out_dir = get_nli_quest_concepts_dir(short_name, seed, n_splits)

    out_dir.mkdir(parents=True, exist_ok=True)

    pending_ks = [
        k for k in N_CLUSTERS
        if force or not (out_dir / f"k{k}.npz").exists()
    ]
    if not pending_ks:
        print(f"All requested centroids ({concepts}) already exist in {out_dir}")
        return

    y_all = np.asarray(dev_ds["label"])
    raw_texts = list(dev_ds["text"])
    n_docs = len(raw_texts)
    del dev_ds

    embeddings, doc_ids, _ = get_or_build_sentence_embeddings(
        short_name=short_name,
        texts=raw_texts,
        split_name="dev",
    )

    is_question = None
    if concepts == "vader":
        router_scores = get_or_build_vader_scores(
            short_name=short_name,
            texts=raw_texts,
            split_name="dev",
        )
    elif concepts == "nli":
        router_scores = get_or_build_nli_scores(
            short_name=short_name,
            texts=raw_texts,
            split_name="dev",
        )
    elif concepts == "nli_quest":
        router_scores = get_or_build_nli_scores(
            short_name=short_name,
            texts=raw_texts,
            split_name="dev",
        )
        is_question = get_or_build_question_mask(
            short_name=short_name,
            texts=raw_texts,
            split_name="dev",
        )
    else:
        router_scores = None

    if router_scores is not None:
        assert len(router_scores) == len(embeddings), (
            f"Sentence count mismatch: embeddings={len(embeddings)}, router={len(router_scores)}"
        )
    if is_question is not None:
        assert len(is_question) == len(embeddings)

    del raw_texts

    groups_order = POLARITY_QUESTION_GROUPS if concepts == "nli_quest" else VADER_GROUPS
    arrays_by_k: dict[int, dict[str, np.ndarray]] = {k: {} for k in pending_ks}
    fold_thresholds_meta: dict[str, list[float]] = {}
    total_iters = n_splits * len(pending_ks)

    with tqdm(total=total_iters, desc=f"{n_splits}-fold centroids ({concepts})", ncols=100) as pbar:
        for fold_idx, (train_idx, _) in enumerate(folds):
            train_doc_mask = np.zeros(n_docs, dtype=bool)
            train_doc_mask[train_idx] = True
            train_sent_mask = train_doc_mask[doc_ids]

            X_train_embs = np.ascontiguousarray(
                embeddings[train_sent_mask], dtype=np.float32
            )

            if concepts == "default":
                for k in pending_ks:
                    arrays_by_k[k][f"fold_{fold_idx}"] = fit_spherical_kmeans(
                        embeddings=X_train_embs,
                        n_concepts=k,
                        seed=seed + fold_idx,
                        niter=NITER,
                    )
                    pbar.update(1)
            else:
                train_router = router_scores[train_sent_mask]
                train_y_sent = y_all[doc_ids[train_sent_mask]]

                if concepts == "nli_quest":
                    train_q = is_question[train_sent_mask]
                    stmt_mask = ~train_q
                    thresholds = fit_vader_thresholds(
                        train_router[stmt_mask], train_y_sent[stmt_mask]
                    )
                    train_groups = route_with_questions(train_router, train_q, thresholds)
                else:
                    thresholds = fit_vader_thresholds(train_router, train_y_sent)
                    train_groups = vader_scores_to_groups(train_router, thresholds)

                fold_thresholds_meta[f"fold_{fold_idx}"] = list(thresholds)

                stats_parts = []
                for i, name in enumerate(groups_order):
                    g_mask = train_groups == i
                    n_g = int(np.sum(g_mask))
                    pos_g = float(train_y_sent[g_mask].mean()) if n_g > 0 else float("nan")
                    stats_parts.append(f"{name}: n={n_g}, pos={pos_g:.3f}")

                tqdm.write(
                    f"Fold {fold_idx} thresholds=({thresholds[0]:+.3f}, {thresholds[1]:+.3f}) | "
                    + " | ".join(stats_parts)
                )

                thr_arr = np.asarray(thresholds, dtype=np.float32)
                for k in pending_ks:
                    arrays_by_k[k][f"fold_{fold_idx}_thresholds"] = thr_arr
                    k_alloc = (
                        allocate_clusters_4groups(k)
                        if concepts == "nli_quest"
                        else allocate_clusters_per_group(k)
                    )
                    group_centroids = fit_vader_grouped_kmeans(
                        embeddings=X_train_embs,
                        vader_groups=train_groups,
                        total_k=k,
                        seed=seed + fold_idx,
                        niter=NITER,
                        groups_order=groups_order,
                        k_per_group=k_alloc,
                    )
                    for group_name, centroids in group_centroids.items():
                        arrays_by_k[k][f"fold_{fold_idx}_{group_name}"] = centroids
                    pbar.update(1)

                del train_router, train_y_sent, train_groups

            del X_train_embs, train_doc_mask, train_sent_mask
            gc.collect()

    for k, fold_arrays in arrays_by_k.items():
        np.savez(out_dir / f"k{k}.npz", **fold_arrays)

    saved_ks = sorted(int(p.stem[1:]) for p in out_dir.glob("k*.npz"))
    meta = {
        "dataset": short_name,
        "seed": seed,
        "n_splits": n_splits,
        "concepts_mode": concepts,
        "text_representation": "text_clean_cased",
        "model_name": model_name,
        "embedding_dim": int(embeddings.shape[1]),
        "n_docs": n_docs,
        "n_sentences": int(len(embeddings)),
        "niter": NITER,
        "n_concepts_saved": saved_ks,
    }
    if concepts in ("vader", "nli", "nli_quest"):
        meta["min_group_frac"] = MIN_VADER_GROUP_FRAC
        meta["fold_thresholds"] = fold_thresholds_meta
        meta["k_allocation"] = {
            str(k): (
                allocate_clusters_4groups(k)
                if concepts == "nli_quest"
                else allocate_clusters_per_group(k)
            )
            for k in saved_ks
        }
    if concepts in ("nli", "nli_quest"):
        nli_model, _ = load_nli_model_cfg()
        meta["nli_model"] = nli_model
        meta["nli_hypothesis"] = DEFAULT_NLI_HYPOTHESIS
    if concepts == "nli_quest":
        meta["quest_cluster_frac"] = DEFAULT_QUEST_CLUSTER_FRAC

    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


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
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    main(args.short_name, args.seed, args.n_splits, args.concepts, args.force)