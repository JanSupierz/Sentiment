import argparse
import gc
import json

import numpy as np
from tqdm.auto import tqdm

from src.features.concepts import (
    MIN_VADER_GROUP_FRAC,
    VADER_GROUPS,
    allocate_clusters_per_group,
    fit_vader_grouped_kmeans,
    fit_vader_thresholds,
    get_or_build_sentence_embeddings,
    get_or_build_vader_scores,
    get_vader_concepts_dir,
    load_sentence_model_cfg,
    vader_scores_to_groups,
)
from src.preprocessing.splits import load_cv_splits

N_CLUSTERS = [128, 256, 512, 1024, 2048, 4096]
NITER = 20


def main(short_name: str, seed: int, n_splits: int = 5, force: bool = False):
    dev_ds, folds = load_cv_splits(short_name=short_name, seed=seed, n_splits=n_splits)

    model_name, _ = load_sentence_model_cfg()
    out_dir = get_vader_concepts_dir(short_name, seed, n_splits)
    out_dir.mkdir(parents=True, exist_ok=True)

    pending_ks = [
        k for k in N_CLUSTERS
        if force or not (out_dir / f"k{k}.npz").exists()
    ]
    if not pending_ks:
        print(f"All requested VADER centroids already exist in {out_dir}")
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
    vader_scores = get_or_build_vader_scores(
        short_name=short_name,
        texts=raw_texts,
        split_name="dev",
    )
    del raw_texts

    assert len(vader_scores) == len(embeddings), (
        f"Sentence count mismatch: embeddings={len(embeddings)}, vader={len(vader_scores)}"
    )

    arrays_by_k: dict[int, dict[str, np.ndarray]] = {k: {} for k in pending_ks}
    fold_thresholds_meta: dict[str, list[float]] = {}
    total_iters = n_splits * len(pending_ks)

    with tqdm(total=total_iters, desc=f"{n_splits}-fold VADER centroids", ncols=100) as pbar:
        for fold_idx, (train_idx, _) in enumerate(folds):
            train_doc_mask = np.zeros(n_docs, dtype=bool)
            train_doc_mask[train_idx] = True
            train_sent_mask = train_doc_mask[doc_ids]

            X_train_embs = np.ascontiguousarray(
                embeddings[train_sent_mask], dtype=np.float32
            )
            train_vader = vader_scores[train_sent_mask]
            train_y_sent = y_all[doc_ids[train_sent_mask]]

            thresholds = fit_vader_thresholds(train_vader, train_y_sent)
            train_groups = vader_scores_to_groups(train_vader, thresholds)
            fold_thresholds_meta[f"fold_{fold_idx}"] = list(thresholds)

            stats_parts = []
            for i, name in enumerate(VADER_GROUPS):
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
                group_centroids = fit_vader_grouped_kmeans(
                    embeddings=X_train_embs,
                    vader_groups=train_groups,
                    total_k=k,
                    seed=seed + fold_idx,
                    niter=NITER,
                )
                for group_name, centroids in group_centroids.items():
                    arrays_by_k[k][f"fold_{fold_idx}_{group_name}"] = centroids
                pbar.update(1)

            del X_train_embs, train_vader, train_y_sent, train_groups
            del train_doc_mask, train_sent_mask
            gc.collect()

    for k, fold_arrays in arrays_by_k.items():
        np.savez(out_dir / f"k{k}.npz", **fold_arrays)

    saved_ks = sorted(int(p.stem[1:]) for p in out_dir.glob("k*.npz"))
    meta = {
        "dataset": short_name,
        "seed": seed,
        "n_splits": n_splits,
        "text_representation": "text_clean_cased",
        "model_name": model_name,
        "embedding_dim": int(embeddings.shape[1]),
        "n_docs": n_docs,
        "n_sentences": int(len(embeddings)),
        "min_vader_group_frac": MIN_VADER_GROUP_FRAC,
        "fold_thresholds": fold_thresholds_meta,
        "niter": NITER,
        "n_concepts_saved": saved_ks,
        "k_allocation": {str(k): allocate_clusters_per_group(k) for k in saved_ks},
    }
    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    main(args.short_name, args.seed, args.n_splits, args.force)