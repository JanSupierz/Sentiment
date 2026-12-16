import argparse
from pathlib import Path
import textwrap

import faiss
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
from sklearn.manifold import TSNE

from src.features.concepts import (
    POLARITY_QUESTION_GROUPS,
    VADER_GROUPS,
    load_concept_centroids,
    load_nli_concept_centroids,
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
from src.models.classic import LogisticRegressionClassifier
from src.preprocessing.splits import load_cv_splits
from src.preprocessing.utils import split_documents_to_sentences

TAG_COLORS = {
    "NEG": "#c0392b",
    "NEU": "#7f8c8d",
    "POS": "#2980b9",
    "QUEST": "#8e44ad",
    "ALL": "#34495e",
}


def assign_sentences_with_groups(
    embeddings: np.ndarray,
    clusters_mode: str,
    fold_centroids: np.ndarray | dict[str, np.ndarray],
    router_scores: np.ndarray | None = None,
    thresholds: tuple[float, float] | None = None,
    is_question: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Assign each sentence to its nearest centroid and return global IDs, cosine sims, centroids, and tags."""
    n_sents = len(embeddings)
    embs = np.ascontiguousarray(embeddings, dtype=np.float32)

    if clusters_mode == "default":
        centroids = np.ascontiguousarray(fold_centroids, dtype=np.float32)
        index = faiss.IndexFlatIP(centroids.shape[1])
        index.add(centroids)
        sims, cluster_ids = index.search(embs, 1)
        tags = ["ALL"] * len(centroids)
        return cluster_ids.ravel(), sims.ravel(), centroids, tags

    assert router_scores is not None and thresholds is not None
    if clusters_mode == "nli_quest":
        assert is_question is not None
        groups = route_with_questions(router_scores, is_question, thresholds)
        groups_order = POLARITY_QUESTION_GROUPS
    else:
        groups = vader_scores_to_groups(router_scores, thresholds)
        groups_order = VADER_GROUPS

    cluster_ids = np.full(n_sents, -1, dtype=np.int32)
    sims = np.zeros(n_sents, dtype=np.float32)
    centroid_blocks: list[np.ndarray] = []
    tags: list[str] = []
    col_offset = 0

    for group_idx, group_name in enumerate(groups_order):
        c_block = np.ascontiguousarray(fold_centroids[group_name], dtype=np.float32)
        n_c = len(c_block)
        if n_c == 0:
            continue

        mask = groups == group_idx
        if np.any(mask):
            index = faiss.IndexFlatIP(c_block.shape[1])
            index.add(c_block)
            g_sims, local_ids = index.search(embs[mask], 1)
            cluster_ids[mask] = local_ids.ravel() + col_offset
            sims[mask] = g_sims.ravel()

        centroid_blocks.append(c_block)
        tags.extend([group_name.upper()] * n_c)
        col_offset += n_c

    flat_centroids = np.vstack(centroid_blocks)
    return cluster_ids, sims, flat_centroids, tags


def build_count_matrix_from_ids(
    doc_ids: np.ndarray,
    cluster_ids: np.ndarray,
    n_docs: int,
    n_concepts: int,
) -> csr_matrix:
    valid = cluster_ids >= 0
    ones = np.ones(int(np.sum(valid)), dtype=np.float32)
    X = csr_matrix(
        (ones, (doc_ids[valid], cluster_ids[valid])),
        shape=(n_docs, n_concepts),
        dtype=np.float32,
    )
    X.sum_duplicates()
    return X


def extract_cluster_keywords(
    sentences: list[str],
    cluster_ids: np.ndarray,
    n_concepts: int,
    top_n: int = 4,
) -> list[list[str]]:
    """Extract top c-TF-IDF n-grams describing each concept granule."""
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        min_df=2,
        max_features=30_000,
    )
    X_tfidf = vec.fit_transform(sentences)
    vocab = np.asarray(vec.get_feature_names_out())

    valid = cluster_ids >= 0
    sent_indices = np.nonzero(valid)[0]
    ones = np.ones(len(sent_indices), dtype=np.float32)
    C_mat = csr_matrix(
        (ones, (cluster_ids[valid], sent_indices)),
        shape=(n_concepts, len(sentences)),
        dtype=np.float32,
    )
    cluster_terms = (C_mat @ X_tfidf).tocsr()

    keywords: list[list[str]] = []
    for c in range(n_concepts):
        row = cluster_terms.getrow(c)
        if row.nnz == 0:
            keywords.append(["(empty)"])
            continue
        order = np.argsort(-row.data)[:top_n]
        keywords.append(vocab[row.indices[order]].tolist())
    return keywords


def plot_granule_cards(
    sentences: list[str],
    doc_ids: np.ndarray,
    y_all: np.ndarray,
    cluster_ids: np.ndarray,
    sims: np.ndarray,
    tags: list[str],
    keywords: list[list[str]],
    weights: np.ndarray,
    out_path: Path,
) -> None:
    """Plot a 2x2 grid of granule anatomy cards (coverage, purity, prototypes, boundary)."""
    n_concepts = len(weights)
    counts = np.bincount(cluster_ids[cluster_ids >= 0], minlength=n_concepts)
    valid_c = np.nonzero(counts >= 10)[0]

    neg_c = [c for c in valid_c if tags[c] == "NEG"]
    pos_c = [c for c in valid_c if tags[c] == "POS"]
    quest_c = [c for c in valid_c if tags[c] == "QUEST"]

    selected: list[int] = []
    if quest_c:
        if neg_c:
            selected.append(min(neg_c, key=lambda c: weights[c]))
        if pos_c:
            selected.append(max(pos_c, key=lambda c: weights[c]))
        quest_sorted = sorted(quest_c, key=lambda c: abs(weights[c]), reverse=True)
        selected.extend(quest_sorted[:2])
    else:
        neg_sorted = sorted(neg_c or valid_c.tolist(), key=lambda c: weights[c])
        pos_sorted = sorted(pos_c or valid_c.tolist(), key=lambda c: -weights[c])
        selected.extend(neg_sorted[:2])
        selected.extend(pos_sorted[:2])

    for c in np.argsort(-np.abs(weights)):
        if len(selected) >= 4:
            break
        if int(c) not in selected and counts[c] > 0:
            selected.append(int(c))
    selected = selected[:4]

    fig, axes = plt.subplots(2, 2, figsize=(16, 9.2), dpi=160)
    fig.patch.set_facecolor("white")

    for ax, c in zip(axes.ravel(), selected):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        tag = tags[c]
        header_color = TAG_COLORS.get(tag, "#34495e")
        c_mask = np.nonzero(cluster_ids == c)[0]
        n_cov = len(c_mask)
        pos_rate = float(y_all[doc_ids[c_mask]].mean()) if n_cov > 0 else 0.0
        kw_str = ", ".join(keywords[c][:4])

        # Outer card border
        card = patches.FancyBboxPatch(
            (0.01, 0.02),
            0.98,
            0.96,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            linewidth=1.0,
            edgecolor="#d5d8dc",
            facecolor="#fdfefe",
        )
        ax.add_patch(card)

        # Header banner
        header = patches.FancyBboxPatch(
            (0.01, 0.80),
            0.98,
            0.18,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            linewidth=0,
            facecolor=header_color,
        )
        ax.add_patch(header)

        ax.text(
            0.035,
            0.915,
            f"Koncept #{c} [{tag}] — {kw_str}",
            color="white",
            fontsize=10.5,
            fontweight="bold",
            va="center",
        )
        ax.text(
            0.035,
            0.84,
            f"Pokrycie N = {n_cov} zdań  |  Czystość pos_rate = {pos_rate:.3f}  |  Waga LR w = {weights[c]:+.2f}",
            color="#f2f3f4",
            fontsize=8.8,
            va="center",
        )

        # Purity bar (pos vs neg share)
        ax.add_patch(patches.Rectangle((0.02, 0.765), 0.96 * pos_rate, 0.018, color="#27ae60", lw=0))
        ax.add_patch(
            patches.Rectangle(
                (0.02 + 0.96 * pos_rate, 0.765),
                0.96 * (1.0 - pos_rate),
                0.018,
                color="#e74c3c",
                lw=0,
            )
        )

        # Top 3 prototypes & lowest-similarity boundary sentence
        c_sims = sims[c_mask]
        order_desc = np.argsort(-c_sims)
        proto_idx = c_mask[order_desc[:3]]
        border_idx = c_mask[order_desc[-1]]

        ax.text(
            0.035,
            0.70,
            "Prototypy (najbliżej centroidu):",
            fontsize=9.2,
            fontweight="bold",
            color="#2c3e50",
        )
        y_cursor = 0.61
        for idx in proto_idx:
            txt = textwrap.shorten(sentences[idx], width=94, placeholder="...")
            ax.text(
                0.035,
                y_cursor,
                f"({sims[idx]:.3f}) {txt}",
                fontsize=8.3,
                color="#2c3e50",
                va="top",
            )
            y_cursor -= 0.125

        ax.text(
            0.035,
            0.22,
            "Granica ziarna (najniższe podobieństwo):",
            fontsize=9.0,
            fontweight="bold",
            color="#566573",
        )
        b_txt = textwrap.shorten(sentences[border_idx], width=94, placeholder="...")
        ax.text(
            0.035,
            0.145,
            f"({sims[border_idx]:.3f}) {b_txt}",
            fontsize=8.2,
            style="italic",
            color="#566573",
            va="top",
        )

    plt.tight_layout(pad=1.0)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_semantic_twins(
    embeddings: np.ndarray,
    cluster_ids: np.ndarray,
    centroids: np.ndarray,
    tags: list[str],
    keywords: list[list[str]],
    weights: np.ndarray,
    seed: int,
    out_path: Path,
) -> None:
    """Plot 2D t-SNE of top 3 semantically closest cluster pairs with opposite LR weight signs."""
    n_concepts = len(weights)
    counts = np.bincount(cluster_ids[cluster_ids >= 0], minlength=n_concepts)

    pos_c = [c for c in range(n_concepts) if counts[c] >= 20 and weights[c] > 0.5]
    neg_c = [c for c in range(n_concepts) if counts[c] >= 20 and weights[c] < -0.5]

    pairs: list[tuple[float, int, int]] = []
    for cp in pos_c:
        for cn in neg_c:
            cos_sim = float(centroids[cp] @ centroids[cn])
            pairs.append((cos_sim, cp, cn))
    pairs.sort(key=lambda x: -x[0])

    used: set[int] = set()
    chosen_pairs: list[tuple[int, int]] = []
    for _, cp, cn in pairs:
        if cp in used or cn in used:
            continue
        chosen_pairs.append((cp, cn))
        used.update((cp, cn))
        if len(chosen_pairs) == 3:
            break

    if not chosen_pairs:
        return

    rng = np.random.default_rng(seed)
    ordered_clusters = [c for pair in chosen_pairs for c in pair]
    sampled_embs: list[np.ndarray] = []
    sampled_labels: list[int] = []

    for c in ordered_clusters:
        idx = np.nonzero(cluster_ids == c)[0]
        take = min(140, len(idx))
        chosen_idx = rng.choice(idx, size=take, replace=False)
        sampled_embs.append(embeddings[chosen_idx])
        sampled_labels.extend([c] * take)

    X_sub = np.vstack(sampled_embs)
    labels_arr = np.asarray(sampled_labels)
    perplexity = min(30, max(5, (len(X_sub) - 1) // 3))

    coords = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=seed,
        init="pca",
        learning_rate="auto",
    ).fit_transform(X_sub)

    fig, ax = plt.subplots(figsize=(13, 8.2), dpi=160)
    palette = ["#2980b9", "#e67e22", "#27ae60", "#c0392b", "#8e44ad", "#6d4c41"]

    for idx_in_list, c in enumerate(ordered_clusters):
        color = palette[idx_in_list % len(palette)]
        mask = labels_arr == c
        pts = coords[mask]
        kw_short = ", ".join(keywords[c][:3])
        legend_lbl = f"#{c} [{tags[c]}] (w={weights[c]:+.2f}): {kw_short}"

        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            s=22,
            alpha=0.55,
            color=color,
            label=legend_lbl,
        )

        center_2d = pts.mean(axis=0)
        ax.scatter(
            [center_2d[0]],
            [center_2d[1]],
            marker="*",
            s=260,
            color=color,
            edgecolors="black",
            linewidths=1.1,
            zorder=6,
        )

        # Offset first item in pair upward and second downward to prevent label overlap
        y_offset = 10 if (idx_in_list % 2 == 0) else -22
        ax.annotate(
            f"#{c} [{tags[c]}]\n{kw_short}",
            xy=(center_2d[0], center_2d[1]),
            xytext=(8, y_offset),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="white",
                edgecolor=color,
                alpha=0.92,
                lw=1.2,
            ),
            zorder=7,
        )

    ax.set_title(
        "Semantyczne bliźniaki: bliskie tematycznie ziarna o przeciwnej polaryzacji (t-SNE zdań)",
        fontsize=12,
        pad=10,
    )
    ax.legend(loc="upper right", fontsize=8.3, framealpha=0.92)
    ax.grid(True, linestyle="--", alpha=0.25)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_doc_explanation(
    doc_idx: int,
    sentences: list[str],
    doc_ids: np.ndarray,
    y_all: np.ndarray,
    cluster_ids: np.ndarray,
    sims: np.ndarray,
    tags: list[str],
    keywords: list[list[str]],
    X_doc_tfidf: csr_matrix,
    weights: np.ndarray,
    prob_pos: float,
    out_path: Path,
) -> None:
    """Plot horizontal bar chart of top concept logit contributions for a single review."""
    doc_vec = X_doc_tfidf.toarray().ravel()
    contributions = doc_vec * weights
    active = np.nonzero(doc_vec > 0)[0]

    if len(active) == 0:
        return

    top_c = active[np.argsort(-np.abs(contributions[active]))[:10]]
    # Reverse order so the largest absolute contribution appears at the top
    top_c = top_c[::-1]

    doc_sent_indices = np.nonzero(doc_ids == doc_idx)[0]
    y_labels: list[str] = []
    vals: list[float] = []
    colors: list[str] = []

    for c in top_c:
        matching_sents = doc_sent_indices[cluster_ids[doc_sent_indices] == c]
        if len(matching_sents) > 0:
            best_s_idx = matching_sents[int(np.argmax(sims[matching_sents]))]
            quote = textwrap.shorten(sentences[best_s_idx], width=54, placeholder="...")
        else:
            quote = ""

        kw_short = ", ".join(keywords[c][:3])
        y_labels.append(f"#{c} [{tags[c]}] ({kw_short})\n\"{quote}\"")
        val = float(contributions[c])
        vals.append(val)
        colors.append("#27ae60" if val >= 0 else "#e74c3c")

    true_lbl = int(y_all[doc_idx])
    true_str = f"POZYTYWNA ({true_lbl})" if true_lbl == 1 else f"NEGATYWNA ({true_lbl})"
    pred_str = "POZYTYWNA" if prob_pos >= 0.5 else "NEGATYWNA"

    fig, ax = plt.subplots(figsize=(12.5, 8.5), dpi=160)
    y_pos = np.arange(len(top_c))
    ax.barh(y_pos, vals, color=colors, edgecolor="#2c3e50", linewidth=0.7, height=0.62)
    ax.axvline(0.0, color="black", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=8.6)
    ax.set_xlabel("Wkład ziarna w logit decyzji (w_c · TF-IDF_c)", fontsize=10)
    ax.set_title(
        f"Wyjaśnienie recenzji #{doc_idx} | Prawdziwa: {true_str} | Predykcja: {pred_str} (P(pos) = {prob_pos:.3f})",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main(
    short_name: str,
    seed: int,
    n_splits: int = 5,
    clusters: str = "nli_quest",
    k: int = 256,
    doc_idx: int = 421,
    out_dir: str = "results/xai",
) -> None:
    dev_ds, folds = load_cv_splits(short_name=short_name, seed=seed, n_splits=n_splits)
    y_all = np.asarray(dev_ds["label"])
    raw_texts = list(dev_ds["text"])
    n_docs = len(raw_texts)
    del dev_ds

    sentences, doc_ids_split, _ = split_documents_to_sentences(raw_texts)
    del raw_texts

    embedding_model, _ = load_sentence_model_cfg()
    embeddings, doc_ids, _ = load_sentence_embeddings(short_name=short_name, split_name="dev")
    assert len(sentences) == len(embeddings), "Sentence count mismatch between text and embeddings."
    del doc_ids_split

    if clusters == "default":
        fold_centroids = load_concept_centroids(short_name, seed, n_splits, k)
        cids, sims, flat_centroids, tags = assign_sentences_with_groups(
            embeddings, "default", fold_centroids[0]
        )
    elif clusters == "vader":
        fold_centroids, fold_thresholds = load_vader_concept_centroids(short_name, seed, n_splits, k)
        scores = load_vader_scores(short_name, split_name="dev")
        cids, sims, flat_centroids, tags = assign_sentences_with_groups(
            embeddings, "vader", fold_centroids[0], scores, fold_thresholds[0]
        )
    elif clusters == "nli":
        fold_centroids, fold_thresholds = load_nli_concept_centroids(short_name, seed, n_splits, k)
        scores = load_nli_scores(short_name, split_name="dev")
        cids, sims, flat_centroids, tags = assign_sentences_with_groups(
            embeddings, "nli", fold_centroids[0], scores, fold_thresholds[0]
        )
    else:
        fold_centroids, fold_thresholds = load_nli_quest_concept_centroids(
            short_name, seed, n_splits, k
        )
        scores = load_nli_scores(short_name, split_name="dev")
        is_q = load_question_mask(short_name, split_name="dev")
        cids, sims, flat_centroids, tags = assign_sentences_with_groups(
            embeddings,
            "nli_quest",
            fold_centroids[0],
            scores,
            fold_thresholds[0],
            is_question=is_q,
        )

    n_concepts = len(flat_centroids)
    X_all = build_count_matrix_from_ids(doc_ids, cids, n_docs, n_concepts)

    train_idx, val_idx = folds[0]
    tfidf = TfidfTransformer()
    X_train = tfidf.fit_transform(X_all[train_idx])
    X_doc_tfidf = tfidf.transform(X_all[doc_idx])

    clf = LogisticRegressionClassifier(
        settings={
            "dataset": short_name,
            "seed": seed,
            "n_splits": n_splits,
            "embedding_model": embedding_model,
            "concepts_mode": clusters,
            "n_concepts": k,
            "features": "TF-IDF",
        }
    )
    clf.train(X_train, y_all[train_idx])
    prob_pos = float(clf.predict_proba(X_doc_tfidf)[0])

    inner_model = getattr(clf, "model", getattr(clf, "clf", clf))
    weights = np.asarray(inner_model.coef_).ravel()

    keywords = extract_cluster_keywords(sentences, cids, n_concepts, top_n=4)

    out_path = Path(out_dir) / f"{short_name}_{clusters}_k{k}"
    out_path.mkdir(parents=True, exist_ok=True)

    plot_granule_cards(
        sentences=sentences,
        doc_ids=doc_ids,
        y_all=y_all,
        cluster_ids=cids,
        sims=sims,
        tags=tags,
        keywords=keywords,
        weights=weights,
        out_path=out_path / f"granule_cards_k{k}.png",
    )
    plot_semantic_twins(
        embeddings=embeddings,
        cluster_ids=cids,
        centroids=flat_centroids,
        tags=tags,
        keywords=keywords,
        weights=weights,
        seed=seed,
        out_path=out_path / f"semantic_twins_k{k}.png",
    )
    plot_doc_explanation(
        doc_idx=doc_idx,
        sentences=sentences,
        doc_ids=doc_ids,
        y_all=y_all,
        cluster_ids=cids,
        sims=sims,
        tags=tags,
        keywords=keywords,
        X_doc_tfidf=X_doc_tfidf,
        weights=weights,
        prob_pos=prob_pos,
        out_path=out_path / f"doc_explanation_k{k}_doc{doc_idx}.png",
    )

    split_role = "val" if doc_idx in set(val_idx) else "train"
    print(f"Saved XAI plots to: {out_path} (doc #{doc_idx} is in fold_0 {split_role})")

    if clusters == "nli_quest":
        quest_cols = [c for c, t in enumerate(tags) if t == "QUEST"]
        if quest_cols:
            val_with_q = val_idx[np.asarray(X_all[val_idx][:, quest_cols].sum(axis=1)).ravel() > 0]
            print(f"Sample val doc_idx containing [QUEST] granules: {val_with_q[:10].tolist()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--short_name", type=str, default="imdb", choices=["imdb", "rt", "yelp"])
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument(
        "--clusters",
        type=str,
        default="nli_quest",
        choices=["default", "vader", "nli", "nli_quest"],
    )
    parser.add_argument("--k", type=int, default=256)
    parser.add_argument("--doc_idx", type=int, default=421)
    parser.add_argument("--out_dir", type=str, default="results/xai")
    args = parser.parse_args()

    main(
        short_name=args.short_name,
        seed=args.seed,
        n_splits=args.n_splits,
        clusters=args.clusters,
        k=args.k,
        doc_idx=args.doc_idx,
        out_dir=args.out_dir,
    )