import argparse
from itertools import combinations
from pathlib import Path

import faiss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from tqdm.auto import tqdm

from src.features.concepts import (
    VADER_GROUPS,
    list_saved_concepts,
    list_saved_vader_concepts,
    load_concept_centroids,
    load_sentence_embeddings,
    load_sentence_model_cfg,
    load_vader_concept_centroids,
    load_vader_scores,
    vader_scores_to_groups,
)
from src.preprocessing.splits import load_cv_splits
from src.preprocessing.utils import split_documents_to_sentences

OUT_DIR = Path("results/visualizations/concepts")
INSPECT_K = 64
TOP_SENTENCES = 3
N_SHOW_CONCEPTS = 8
MAX_EVAL_SENTENCES = 50_000


def assign_sentences(
    embeddings: np.ndarray,
    centroids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return nearest centroid id and cosine similarity for each sentence."""
    centroids = np.ascontiguousarray(centroids, dtype=np.float32)
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

    index = faiss.IndexFlatIP(centroids.shape[1])
    index.add(centroids)
    sims, cluster_ids = index.search(embeddings, 1)
    return cluster_ids.ravel(), sims.ravel()


def assign_vader_sentences(
    embeddings: np.ndarray,
    vader_groups: np.ndarray,
    group_centroids: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Assign each sentence to its nearest centroid ONLY within its VADER group."""
    n_sents = len(embeddings)
    cluster_ids = np.full(n_sents, -1, dtype=np.int32)
    sims = np.zeros(n_sents, dtype=np.float32)
    col_offset = 0

    for group_idx, group_name in enumerate(VADER_GROUPS):
        centroids = np.ascontiguousarray(group_centroids[group_name], dtype=np.float32)
        n_c = len(centroids)
        if n_c == 0:
            continue

        mask = vader_groups == group_idx
        if np.any(mask):
            group_embs = np.ascontiguousarray(embeddings[mask], dtype=np.float32)
            index = faiss.IndexFlatIP(centroids.shape[1])
            index.add(centroids)
            group_sims, local_ids = index.search(group_embs, 1)
            cluster_ids[mask] = local_ids.ravel() + col_offset
            sims[mask] = group_sims.ravel()

        col_offset += n_c

    return cluster_ids, sims


def match_folds(
    centroids_a: np.ndarray,
    centroids_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Match centroids between two folds via Hungarian algorithm on cosine similarity."""
    sim_matrix = centroids_a @ centroids_b.T
    row_ind, col_ind = linear_sum_assignment(-sim_matrix)
    matched_sims = sim_matrix[row_ind, col_ind]
    nn_sims = sim_matrix.max(axis=1)
    return sim_matrix, col_ind, matched_sims, nn_sims


def match_vader_folds(
    group_centroids_a: dict[str, np.ndarray],
    group_centroids_b: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Match centroids between two folds separately within each VADER group."""
    full_a = np.vstack([group_centroids_a[g] for g in VADER_GROUPS if len(group_centroids_a[g]) > 0])
    full_b = np.vstack([group_centroids_b[g] for g in VADER_GROUPS if len(group_centroids_b[g]) > 0])
    sim_matrix = full_a @ full_b.T

    col_ind_parts: list[np.ndarray] = []
    matched_sims_parts: list[np.ndarray] = []
    nn_sims_parts: list[np.ndarray] = []
    offset_b = 0

    for g in VADER_GROUPS:
        ca = group_centroids_a[g]
        cb = group_centroids_b[g]
        if len(ca) > 0 and len(cb) > 0:
            sub_sim = ca @ cb.T
            r_ind, c_ind = linear_sum_assignment(-sub_sim)
            col_ind_parts.append(c_ind + offset_b)
            matched_sims_parts.append(sub_sim[r_ind, c_ind])
            nn_sims_parts.append(sub_sim.max(axis=1))
        offset_b += len(cb)

    col_ind = np.concatenate(col_ind_parts)
    matched_sims = np.concatenate(matched_sims_parts)
    nn_sims = np.concatenate(nn_sims_parts)
    return sim_matrix, col_ind, matched_sims, nn_sims


def evaluate_cross_fold_stability(
    fold_centroids: dict,
    eval_embeddings: np.ndarray,
    clusters_mode: str = "default",
    fold_thresholds: dict[int, tuple[float, float]] | None = None,
    eval_vader_scores: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute centroid-level and assignment-level stability across all fold pairs."""
    fold_ids = sorted(fold_centroids.keys())

    if clusters_mode == "default":
        assignments = {
            f: assign_sentences(eval_embeddings, fold_centroids[f])[0]
            for f in fold_ids
        }
    else:
        assert fold_thresholds is not None and eval_vader_scores is not None
        assignments = {}
        for f in fold_ids:
            eval_groups = vader_scores_to_groups(eval_vader_scores, fold_thresholds[f])
            assignments[f] = assign_vader_sentences(
                eval_embeddings, eval_groups, fold_centroids[f]
            )[0]

    hungarian_sims, nn_sims, aris, nmis = [], [], [], []
    for f1, f2 in combinations(fold_ids, 2):
        if clusters_mode == "default":
            _, _, h_sim, nn_sim = match_folds(fold_centroids[f1], fold_centroids[f2])
        else:
            _, _, h_sim, nn_sim = match_vader_folds(fold_centroids[f1], fold_centroids[f2])

        hungarian_sims.append(h_sim)
        nn_sims.append(nn_sim)
        aris.append(adjusted_rand_score(assignments[f1], assignments[f2]))
        nmis.append(normalized_mutual_info_score(assignments[f1], assignments[f2]))

    all_h = np.concatenate(hungarian_sims)
    all_nn = np.concatenate(nn_sims)
    return {
        "hungarian_mean": float(np.mean(all_h)),
        "hungarian_q25": float(np.percentile(all_h, 25)),
        "hungarian_q75": float(np.percentile(all_h, 75)),
        "nn_mean": float(np.mean(all_nn)),
        "ari_mean": float(np.mean(aris)),
        "nmi_mean": float(np.mean(nmis)),
    }


def plot_stability_vs_k(stats_by_k: dict[int, dict[str, float]], out_path: Path):
    ks = sorted(stats_by_k.keys())
    h_mean = [stats_by_k[k]["hungarian_mean"] for k in ks]
    h_q25 = [stats_by_k[k]["hungarian_q25"] for k in ks]
    h_q75 = [stats_by_k[k]["hungarian_q75"] for k in ks]
    nn_mean = [stats_by_k[k]["nn_mean"] for k in ks]
    ari = [stats_by_k[k]["ari_mean"] for k in ks]
    nmi = [stats_by_k[k]["nmi_mean"] for k in ks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(ks, h_mean, marker="o", label="Hungarian 1-to-1 (mean)")
    ax1.fill_between(ks, h_q25, h_q75, alpha=0.2, label="Hungarian IQR (25-75%)")
    ax1.plot(ks, nn_mean, marker="s", linestyle="--", label="Nearest-Neighbor (mean)")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ks)
    ax1.set_xticklabels([str(k) for k in ks])
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel("Liczba konceptów (k)")
    ax1.set_ylabel("Podobieństwo cosinusowe centroidów")
    ax1.set_title("Podobieństwo centroidów między foldami")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(ks, nmi, marker="o", label="NMI (przypisania zdań)")
    ax2.plot(ks, ari, marker="s", label="ARI (przypisania zdań)")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(ks)
    ax2.set_xticklabels([str(k) for k in ks])
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("Liczba konceptów (k)")
    ax2.set_ylabel("Zgodność podziału")
    ax2.set_title("Stabilność przypisań zdań między foldami")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_fold_alignment(
    fold_centroids: dict,
    out_path: Path,
    clusters_mode: str = "default",
) -> tuple[np.ndarray, np.ndarray]:
    """Plot Fold 0 vs Fold 1 aligned similarity matrix and per-concept stability."""
    fold_ids = sorted(fold_centroids.keys())
    matcher = match_folds if clusters_mode == "default" else match_vader_folds

    sim_01, col_01, _, _ = matcher(fold_centroids[fold_ids[0]], fold_centroids[fold_ids[1]])
    aligned_sim = sim_01[:, col_01]

    per_concept_sims = []
    for f in fold_ids[1:]:
        _, _, m_sim, _ = matcher(fold_centroids[fold_ids[0]], fold_centroids[f])
        per_concept_sims.append(m_sim)
    stability_per_concept = np.mean(per_concept_sims, axis=0)

    order = np.argsort(-stability_per_concept)
    aligned_sorted = aligned_sim[np.ix_(order, order)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    im = ax1.imshow(aligned_sorted, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    ax1.set_title("Fold 0 vs Fold 1 (posortowane po stabilności)")
    ax1.set_xlabel("Dopasowany koncept (Fold 1)")
    ax1.set_ylabel("Koncept (Fold 0)")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Cosine sim")

    ax2.plot(np.arange(len(order)), stability_per_concept[order], linewidth=2)
    ax2.axhline(
        float(np.mean(stability_per_concept)),
        color="red",
        linestyle="--",
        label=f"Średnia = {np.mean(stability_per_concept):.3f}",
    )
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("Koncepty (od najbardziej stabilnego)")
    ax2.set_ylabel("Śr. podobieństwo do pozostałych foldów")
    ax2.set_title("Stabilność poszczególnych konceptów")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return stability_per_concept, col_01


def plot_concepts_2d(
    fold_centroids_flat: dict[int, np.ndarray],
    counts_f0: np.ndarray,
    pos_rate_f0: np.ndarray,
    seed: int,
    out_path: Path,
    vader_group_ids_f0: np.ndarray | None = None,
):
    """Project centroids from all folds into 2D (t-SNE) and inspect fold overlap + sentiment."""
    fold_ids = sorted(fold_centroids_flat.keys())
    all_centroids = np.vstack([fold_centroids_flat[f] for f in fold_ids])
    fold_labels = np.concatenate([
        np.full(len(fold_centroids_flat[f]), f, dtype=int) for f in fold_ids
    ])

    perplexity = min(30, max(5, len(all_centroids) // 6))
    coords = TSNE(
        n_components=2,
        metric="cosine",
        init="pca",
        perplexity=perplexity,
        random_state=seed,
    ).fit_transform(all_centroids)

    n_panels = 3 if vader_group_ids_f0 is not None else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(6.2 * n_panels, 5.5))

    for f in fold_ids:
        mask = fold_labels == f
        axes[0].scatter(coords[mask, 0], coords[mask, 1], s=28, alpha=0.75, label=f"Fold {f}")
    axes[0].set_title("Centroidy wszystkich foldów (t-SNE)")
    axes[0].legend(markerscale=1.2)
    axes[0].grid(True, alpha=0.2)

    f0_mask = fold_labels == fold_ids[0]
    sizes = 20 + 250 * (counts_f0 / max(counts_f0.max(), 1))
    sc = axes[1].scatter(
        coords[f0_mask, 0],
        coords[f0_mask, 1],
        c=pos_rate_f0,
        cmap="coolwarm",
        vmin=0.2,
        vmax=0.8,
        s=sizes,
        alpha=0.85,
        edgecolors="k",
        linewidths=0.4,
    )
    axes[1].set_title("Fold 0: sentyment (kolor) i rozmiar klastra")
    axes[1].grid(True, alpha=0.2)
    fig.colorbar(sc, ax=axes[1], fraction=0.046, pad=0.04, label="Udział klasy pozytywnej")

    if vader_group_ids_f0 is not None:
        group_colors = {"neg": "tab:red", "neu": "tab:gray", "pos": "tab:blue"}
        f0_coords = coords[f0_mask]
        for idx, g_name in enumerate(VADER_GROUPS):
            g_mask = vader_group_ids_f0 == idx
            axes[2].scatter(
                f0_coords[g_mask, 0],
                f0_coords[g_mask, 1],
                s=sizes[g_mask],
                alpha=0.85,
                color=group_colors[g_name],
                edgecolors="k",
                linewidths=0.4,
                label=f"VADER: {g_name}",
            )
        axes[2].set_title("Fold 0: podział na grupy VADER")
        axes[2].legend(markerscale=0.8)
        axes[2].grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _top_sentences_for_cluster(
    cluster_id: int,
    cluster_ids: np.ndarray,
    sims: np.ndarray,
    sentences: list[str],
    top_n: int,
) -> list[tuple[float, str]]:
    idx = np.flatnonzero(cluster_ids == cluster_id)
    if len(idx) == 0:
        return []
    top_local = idx[np.argsort(-sims[idx])[:top_n]]
    return [(float(sims[i]), sentences[i]) for i in top_local]


def save_concept_report(
    sentences: list[str],
    cids_f0: np.ndarray,
    sims_f0: np.ndarray,
    cids_f1: np.ndarray,
    sims_f1: np.ndarray,
    counts_f0: np.ndarray,
    pos_rate_f0: np.ndarray,
    stability: np.ndarray,
    col_01: np.ndarray,
    out_path: Path,
    concept_tags: list[str] | None = None,
    vader_group_ids_f0: np.ndarray | None = None,
):
    """Write human-readable report comparing Fold 0 concepts with matched Fold 1 concepts."""
    sections = [
        ("NAJBARDZIEJ STABILNE KONCEPTY", np.argsort(-stability)[:N_SHOW_CONCEPTS]),
        ("NAJMNIEJ STABILNE KONCEPTY", np.argsort(stability)[:N_SHOW_CONCEPTS]),
        ("NAJBARDZIEJ POZYTYWNE KONCEPTY (Fold 0)", np.argsort(-pos_rate_f0)[:N_SHOW_CONCEPTS]),
        ("NAJBARDZIEJ NEGATYWNE KONCEPTY (Fold 0)", np.argsort(pos_rate_f0)[:N_SHOW_CONCEPTS]),
    ]

    if vader_group_ids_f0 is not None:
        for idx, g_name in enumerate(VADER_GROUPS):
            g_indices = np.flatnonzero(vader_group_ids_f0 == idx)
            if len(g_indices) > 0:
                top_in_group = g_indices[np.argsort(-counts_f0[g_indices])[:N_SHOW_CONCEPTS]]
                sections.append(
                    (f"NAJLICZNIEJSZE KONCEPTY W GRUPIE VADER: {g_name.upper()} (Fold 0)", top_in_group)
                )

    lines: list[str] = []
    for title, concept_indices in sections:
        lines.append("=" * 80)
        lines.append(title)
        lines.append("=" * 80)

        for c0_id in concept_indices:
            c0_id = int(c0_id)
            c1_id = int(col_01[c0_id])
            tag0 = f" {concept_tags[c0_id]}" if concept_tags and concept_tags[c0_id] else ""
            tag1 = f" {concept_tags[c1_id]}" if concept_tags and concept_tags[c1_id] else ""

            lines.append(
                f"\n[Fold 0 #{c0_id}{tag0} <-> Fold 1 #{c1_id}{tag1}] "
                f"stability={stability[c0_id]:.3f} | "
                f"n_sents={counts_f0[c0_id]} | "
                f"pos_rate={pos_rate_f0[c0_id]:.3f}"
            )
            lines.append("  Fold 0 (najbliższe zdania):")
            for sim, s in _top_sentences_for_cluster(c0_id, cids_f0, sims_f0, sentences, TOP_SENTENCES):
                lines.append(f"    ({sim:.3f}) {s[:180]}")

            lines.append("  Fold 1 (dopasowany odpowiednik):")
            for sim, s in _top_sentences_for_cluster(c1_id, cids_f1, sims_f1, sentences, max(2, TOP_SENTENCES - 1)):
                lines.append(f"    ({sim:.3f}) {s[:180]}")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main(
    short_name: str,
    seed: int,
    n_splits: int = 5,
    clusters: str = "default",
):
    dev_ds, _ = load_cv_splits(short_name=short_name, seed=seed, n_splits=n_splits)
    raw_texts = list(dev_ds["text"])
    y_all = np.asarray(dev_ds["label"])
    del dev_ds

    embedding_model, _ = load_sentence_model_cfg()
    embeddings, doc_ids, _ = load_sentence_embeddings(short_name=short_name, split_name="dev")

    if clusters == "default":
        saved_ks = list_saved_concepts(short_name=short_name, seed=seed, n_splits=n_splits)
        vader_scores = None
        out_dir = OUT_DIR / short_name / f"cv{n_splits}_seed{seed}"
    else:
        saved_ks = list_saved_vader_concepts(short_name=short_name, seed=seed, n_splits=n_splits)
        vader_scores = load_vader_scores(short_name=short_name, split_name="dev")
        assert len(vader_scores) == len(embeddings), (
            f"Sentence count mismatch: embeddings={len(embeddings)}, vader={len(vader_scores)}"
        )
        out_dir = OUT_DIR / short_name / f"cv{n_splits}_seed{seed}_vader"

    out_dir.mkdir(parents=True, exist_ok=True)

    # Subsample sentences for fast ARI/NMI evaluation across all k
    rng = np.random.default_rng(seed)
    if len(embeddings) > MAX_EVAL_SENTENCES:
        eval_idx = rng.choice(len(embeddings), size=MAX_EVAL_SENTENCES, replace=False)
        eval_embeddings = embeddings[eval_idx]
        eval_vader_scores = vader_scores[eval_idx] if vader_scores is not None else None
    else:
        eval_embeddings = embeddings
        eval_vader_scores = vader_scores

    stats_by_k: dict[int, dict[str, float]] = {}
    for k in tqdm(saved_ks, desc=f"Cross-fold stability ({clusters})", ncols=100):
        if clusters == "default":
            fold_centroids = load_concept_centroids(short_name, seed, n_splits, k)
            fold_thresholds = None
        else:
            fold_centroids, fold_thresholds = load_vader_concept_centroids(
                short_name, seed, n_splits, k
            )

        stats_by_k[k] = evaluate_cross_fold_stability(
            fold_centroids=fold_centroids,
            eval_embeddings=eval_embeddings,
            clusters_mode=clusters,
            fold_thresholds=fold_thresholds,
            eval_vader_scores=eval_vader_scores,
        )

    plot_stability_vs_k(stats_by_k, out_dir / "stability_vs_k.png")

    print(f"\nClusters: {clusters} | Model: {embedding_model} | Dataset: {short_name}")
    print(f"{'k':>6} | {'Hungarian':>9} | {'NN sim':>8} | {'NMI':>7} | {'ARI':>7}")
    print("-" * 49)
    for k in saved_ks:
        s = stats_by_k[k]
        print(
            f"{k:>6} | {s['hungarian_mean']:>9.4f} | {s['nn_mean']:>8.4f} | "
            f"{s['nmi_mean']:>7.4f} | {s['ari_mean']:>7.4f}"
        )

    # Detailed inspection for INSPECT_K (or closest available k)
    target_k = min(saved_ks, key=lambda k: abs(k - INSPECT_K))
    if clusters == "default":
        fold_centroids = load_concept_centroids(short_name, seed, n_splits, target_k)
        fold_ids = sorted(fold_centroids.keys())
        fold_centroids_flat = fold_centroids

        stability, col_01 = plot_fold_alignment(
            fold_centroids, out_dir / f"fold_alignment_k{target_k}.png", clusters_mode="default"
        )
        cids_f0, sims_f0 = assign_sentences(embeddings, fold_centroids[fold_ids[0]])
        cids_f1, sims_f1 = assign_sentences(embeddings, fold_centroids[fold_ids[1]])

        actual_k = len(fold_centroids[fold_ids[0]])
        concept_tags = None
        vader_group_ids_f0 = None
    else:
        fold_centroids, fold_thresholds = load_vader_concept_centroids(
            short_name, seed, n_splits, target_k
        )
        fold_ids = sorted(fold_centroids.keys())
        fold_centroids_flat = {
            f: np.vstack([fold_centroids[f][g] for g in VADER_GROUPS if len(fold_centroids[f][g]) > 0])
            for f in fold_ids
        }

        stability, col_01 = plot_fold_alignment(
            fold_centroids, out_dir / f"fold_alignment_k{target_k}.png", clusters_mode="vader"
        )

        groups_f0 = vader_scores_to_groups(vader_scores, fold_thresholds[fold_ids[0]])
        groups_f1 = vader_scores_to_groups(vader_scores, fold_thresholds[fold_ids[1]])
        cids_f0, sims_f0 = assign_vader_sentences(embeddings, groups_f0, fold_centroids[fold_ids[0]])
        cids_f1, sims_f1 = assign_vader_sentences(embeddings, groups_f1, fold_centroids[fold_ids[1]])

        f0_groups = fold_centroids[fold_ids[0]]
        actual_k = sum(len(f0_groups[g]) for g in VADER_GROUPS)
        concept_tags = [
            f"[{g.upper()}]"
            for g in VADER_GROUPS
            for _ in range(len(f0_groups[g]))
        ]
        vader_group_ids_f0 = np.concatenate([
            np.full(len(f0_groups[g]), idx, dtype=int)
            for idx, g in enumerate(VADER_GROUPS)
        ])

    sent_labels = y_all[doc_ids]
    counts_f0 = np.bincount(cids_f0, minlength=actual_k)
    pos_counts_f0 = np.bincount(cids_f0, weights=sent_labels, minlength=actual_k)
    pos_rate_f0 = pos_counts_f0 / np.maximum(counts_f0, 1)

    plot_concepts_2d(
        fold_centroids_flat=fold_centroids_flat,
        counts_f0=counts_f0,
        pos_rate_f0=pos_rate_f0,
        seed=seed,
        out_path=out_dir / f"concepts_2d_k{target_k}.png",
        vader_group_ids_f0=vader_group_ids_f0,
    )

    sentences, _, _ = split_documents_to_sentences(raw_texts)
    assert len(sentences) == len(embeddings), "Mismatch between sentences and cached embeddings."
    save_concept_report(
        sentences=sentences,
        cids_f0=cids_f0,
        sims_f0=sims_f0,
        cids_f1=cids_f1,
        sims_f1=sims_f1,
        counts_f0=counts_f0,
        pos_rate_f0=pos_rate_f0,
        stability=stability,
        col_01=col_01,
        out_path=out_dir / f"concepts_report_k{target_k}.txt",
        concept_tags=concept_tags,
        vader_group_ids_f0=vader_group_ids_f0,
    )
    print(f"\nSaved plots and report for k={target_k} to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--clusters", type=str, default="default", choices=["default", "vader"])
    args = parser.parse_args()

    main(args.short_name, args.seed, args.n_splits, args.clusters)