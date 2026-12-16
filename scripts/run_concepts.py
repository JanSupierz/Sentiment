import argparse
import gc
import json

import numpy as np
from tqdm.auto import tqdm

from src.features.concepts import (
    fit_spherical_kmeans,
    get_concepts_dir,
    get_or_build_sentence_embeddings,
    load_sentence_model_cfg,
)
from src.preprocessing.splits import load_cv_splits

N_CLUSTERS = [128, 256, 512, 1024, 2048, 4096]
NITER = 20


def main(short_name: str, seed: int, n_splits: int = 5, force: bool = False):
    dev_ds, folds = load_cv_splits(short_name=short_name, seed=seed, n_splits=n_splits)

    model_name, _ = load_sentence_model_cfg()
    out_dir = get_concepts_dir(short_name, seed, n_splits)
    out_dir.mkdir(parents=True, exist_ok=True)

    pending_ks = [
        k for k in N_CLUSTERS
        if force or not (out_dir / f"k{k}.npz").exists()
    ]
    if not pending_ks:
        print(f"All requested centroids already exist in {out_dir}")
        return

    raw_texts = list(dev_ds["text"])
    n_docs = len(raw_texts)
    embeddings, doc_ids, _ = get_or_build_sentence_embeddings(
        short_name=short_name,
        texts=raw_texts,
        split_name="dev",
    )
    del raw_texts

    centroids_by_k: dict[int, dict[str, np.ndarray]] = {k: {} for k in pending_ks}
    total_iters = n_splits * len(pending_ks)

    with tqdm(total=total_iters, desc=f"{n_splits}-fold centroids", ncols=100) as pbar:
        for fold_idx, (train_idx, _) in enumerate(folds):
            train_doc_mask = np.zeros(n_docs, dtype=bool)
            train_doc_mask[train_idx] = True
            X_train_embs = np.ascontiguousarray(
                embeddings[train_doc_mask[doc_ids]], dtype=np.float32
            )

            for k in pending_ks:
                centroids_by_k[k][f"fold_{fold_idx}"] = fit_spherical_kmeans(
                    embeddings=X_train_embs,
                    n_concepts=k,
                    seed=seed + fold_idx,
                    niter=NITER,
                )
                pbar.update(1)

            del X_train_embs, train_doc_mask
            gc.collect()

    for k, fold_centroids in centroids_by_k.items():
        np.savez(out_dir / f"k{k}.npz", **fold_centroids)

    meta = {
        "dataset": short_name,
        "seed": seed,
        "n_splits": n_splits,
        "text_representation": "text_clean_cased",
        "model_name": model_name,
        "embedding_dim": int(embeddings.shape[1]),
        "n_docs": n_docs,
        "n_sentences": int(len(embeddings)),
        "niter": NITER,
        "n_concepts_saved": sorted(int(p.stem[1:]) for p in out_dir.glob("k*.npz")),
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