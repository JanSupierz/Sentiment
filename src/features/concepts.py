from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gc
import os
from pathlib import Path
import re

import faiss
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.tree import DecisionTreeClassifier
import yaml

from src.preprocessing.utils import split_documents_to_sentences
from src.utils.paths import PROJECT_ROOT

CONFIG_PATH = Path("configs/bert.yaml")
CACHE_DIR = Path("cache")
DEFAULT_BATCH_SIZE = 256

DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
DEFAULT_NLI_HYPOTHESIS = "The opinion expressed in this sentence is positive."

VADER_GROUPS = ("neg", "neu", "pos")
POLARITY_QUESTION_GROUPS = ("neg", "neu", "pos", "quest")
MIN_VADER_GROUP_FRAC = 0.15
DEFAULT_QUEST_CLUSTER_FRAC = 0.08


def _slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")


@lru_cache(maxsize=1)
def load_sentence_model_cfg() -> tuple[str, int]:
    """Read sentence embedding model config from YAML (single source of truth)."""
    with open(PROJECT_ROOT / CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    bert_cfg = cfg["bert"]["sentence_model"]
    if isinstance(bert_cfg, str):
        return bert_cfg, DEFAULT_BATCH_SIZE

    model_name = bert_cfg.get("model_name") or bert_cfg["name"]
    batch_size = int(bert_cfg.get("batch_size", DEFAULT_BATCH_SIZE))
    return model_name, batch_size


@lru_cache(maxsize=1)
def load_nli_model_cfg() -> tuple[str, int]:
    """Read optional NLI cross-encoder model config from YAML, with default fallback."""
    cfg_file = PROJECT_ROOT / CONFIG_PATH
    if not cfg_file.exists():
        return DEFAULT_NLI_MODEL, DEFAULT_BATCH_SIZE

    with open(cfg_file, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    nli_cfg = cfg.get("bert", {}).get("nli_model")
    if not nli_cfg:
        return DEFAULT_NLI_MODEL, DEFAULT_BATCH_SIZE
    if isinstance(nli_cfg, str):
        return nli_cfg, DEFAULT_BATCH_SIZE

    model_name = nli_cfg.get("model_name") or nli_cfg.get("name") or DEFAULT_NLI_MODEL
    batch_size = int(nli_cfg.get("batch_size", DEFAULT_BATCH_SIZE))
    return model_name, batch_size


# --- Paths ---

def _get_embeddings_path(short_name: str, split_name: str = "dev") -> Path:
    model_name, _ = load_sentence_model_cfg()
    return (
        CACHE_DIR
        / "sentence_embeddings"
        / f"{short_name}_{split_name}_{_slugify(model_name)}.npz"
    )


def _get_vader_path(short_name: str, split_name: str = "dev") -> Path:
    return CACHE_DIR / "sentence_vader" / f"{short_name}_{split_name}.npz"


def _get_nli_path(short_name: str, split_name: str = "dev") -> Path:
    nli_model, _ = load_nli_model_cfg()
    return CACHE_DIR / "sentence_nli" / f"{short_name}_{split_name}_{_slugify(nli_model)}.npz"


def _get_questions_path(short_name: str, split_name: str = "dev") -> Path:
    return CACHE_DIR / "sentence_questions" / f"{short_name}_{split_name}.npz"


def get_concepts_dir(short_name: str, seed: int, n_splits: int) -> Path:
    model_name, _ = load_sentence_model_cfg()
    return (
        CACHE_DIR
        / "concepts"
        / short_name
        / _slugify(model_name)
        / f"cv{n_splits}_seed{seed}"
    )


def get_vader_concepts_dir(short_name: str, seed: int, n_splits: int) -> Path:
    model_name, _ = load_sentence_model_cfg()
    frac_tag = f"min{int(round(MIN_VADER_GROUP_FRAC * 100))}"
    return (
        CACHE_DIR
        / "concepts_vader"
        / short_name
        / _slugify(model_name)
        / f"cv{n_splits}_seed{seed}_adaptive_{frac_tag}"
    )


def get_nli_concepts_dir(short_name: str, seed: int, n_splits: int) -> Path:
    emb_model, _ = load_sentence_model_cfg()
    nli_model, _ = load_nli_model_cfg()
    frac_tag = f"min{int(round(MIN_VADER_GROUP_FRAC * 100))}"
    return (
        CACHE_DIR
        / "concepts_nli"
        / short_name
        / f"{_slugify(emb_model)}__{_slugify(nli_model)}"
        / f"cv{n_splits}_seed{seed}_adaptive_{frac_tag}"
    )


def get_nli_quest_concepts_dir(
    short_name: str,
    seed: int,
    n_splits: int,
    quest_frac: float = DEFAULT_QUEST_CLUSTER_FRAC,
) -> Path:
    emb_model, _ = load_sentence_model_cfg()
    nli_model, _ = load_nli_model_cfg()
    frac_tag = f"min{int(round(MIN_VADER_GROUP_FRAC * 100))}"
    q_tag = f"q{int(round(quest_frac * 100)):02d}"
    return (
        CACHE_DIR
        / "concepts_nli_quest"
        / short_name
        / f"{_slugify(emb_model)}__{_slugify(nli_model)}"
        / f"cv{n_splits}_seed{seed}_adaptive_{frac_tag}_{q_tag}"
    )


# --- Sentence embeddings cache ---

def load_sentence_embeddings(
    short_name: str,
    split_name: str = "dev",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load cached L2-normalized sentence embeddings without loading raw texts."""
    cache_path = _get_embeddings_path(short_name, split_name)
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Sentence embeddings not found: {cache_path}. Run build script first."
        )
    with np.load(cache_path) as data:
        return data["embeddings"], data["doc_ids"], data["doc_offsets"]


def get_or_build_sentence_embeddings(
    short_name: str,
    texts: list[str],
    split_name: str = "dev",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute or load cached L2-normalized sentence embeddings (FP16 on CUDA)."""
    cache_path = _get_embeddings_path(short_name, split_name)
    if cache_path.exists():
        return load_sentence_embeddings(short_name, split_name)

    import torch
    from sentence_transformers import SentenceTransformer

    model_name, batch_size = load_sentence_model_cfg()
    sentences, doc_ids, doc_offsets = split_documents_to_sentences(texts)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(
        model_name,
        device=device,
        model_kwargs={"torch_dtype": torch.float16} if device == "cuda" else None,
    )
    embeddings = model.encode(
        sentences,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32, copy=False)

    del model, sentences
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        embeddings=embeddings,
        doc_ids=doc_ids,
        doc_offsets=doc_offsets,
    )
    return embeddings, doc_ids, doc_offsets


# --- Question mask cache ---

def get_question_mask(sentences: list[str]) -> np.ndarray:
    """True for interrogative sentences ending with '?'."""
    return np.fromiter(
        (s.rstrip().endswith("?") for s in sentences),
        dtype=bool,
        count=len(sentences),
    )


def load_question_mask(short_name: str, split_name: str = "dev") -> np.ndarray:
    """Load cached boolean question mask for all sentences."""
    cache_path = _get_questions_path(short_name, split_name)
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Question mask not found: {cache_path}. Run build_concepts --concepts nli_quest first."
        )
    with np.load(cache_path) as data:
        return data["is_question"]


def get_or_build_question_mask(
    short_name: str,
    texts: list[str],
    split_name: str = "dev",
) -> np.ndarray:
    """Compute or load cached boolean mask indicating sentences ending with '?'."""
    cache_path = _get_questions_path(short_name, split_name)
    if cache_path.exists():
        return load_question_mask(short_name, split_name)

    sentences, _, _ = split_documents_to_sentences(texts)
    is_question = get_question_mask(sentences)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, is_question=is_question)
    return is_question


# --- VADER sentence scores ---

def _score_vader_chunk(sentences: list[str]) -> np.ndarray:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()
    return np.fromiter(
        (analyzer.polarity_scores(s)["compound"] for s in sentences),
        dtype=np.float32,
        count=len(sentences),
    )


def load_vader_scores(short_name: str, split_name: str = "dev") -> np.ndarray:
    """Load cached VADER compound scores for all sentences."""
    cache_path = _get_vader_path(short_name, split_name)
    if not cache_path.exists():
        raise FileNotFoundError(
            f"VADER sentence scores not found: {cache_path}. Run build_concepts first."
        )
    with np.load(cache_path) as data:
        return data["compound"]


def get_or_build_vader_scores(
    short_name: str,
    texts: list[str],
    split_name: str = "dev",
    n_jobs: int | None = None,
) -> np.ndarray:
    """Compute or load cached VADER compound scores for cleaned cased sentences."""
    cache_path = _get_vader_path(short_name, split_name)
    if cache_path.exists():
        return load_vader_scores(short_name, split_name)

    sentences, _, _ = split_documents_to_sentences(texts)
    workers = n_jobs or max(1, (os.cpu_count() or 2) - 1)

    if workers <= 1 or len(sentences) < 5_000:
        compound = _score_vader_chunk(sentences)
    else:
        chunk_size = max(1, (len(sentences) + workers - 1) // workers)
        chunks = [
            sentences[i : i + chunk_size]
            for i in range(0, len(sentences), chunk_size)
        ]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            compound = np.concatenate(list(ex.map(_score_vader_chunk, chunks)))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, compound=compound)
    return compound


# --- NLI sentence scores ---

def load_nli_scores(short_name: str, split_name: str = "dev") -> np.ndarray:
    """Load cached NLI polarity scores P(entailment) - P(contradiction) in [-1, 1]."""
    cache_path = _get_nli_path(short_name, split_name)
    if not cache_path.exists():
        raise FileNotFoundError(
            f"NLI sentence scores not found: {cache_path}. Run build_concepts --concepts nli first."
        )
    with np.load(cache_path) as data:
        return data["scores"]


def get_or_build_nli_scores(
    short_name: str,
    texts: list[str],
    split_name: str = "dev",
    hypothesis: str = DEFAULT_NLI_HYPOTHESIS,
) -> np.ndarray:
    """Compute or load cached NLI polarity scores using a cross-encoder in FP16."""
    cache_path = _get_nli_path(short_name, split_name)
    if cache_path.exists():
        return load_nli_scores(short_name, split_name)

    import torch
    from tqdm.auto import tqdm
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    nli_model, batch_size = load_nli_model_cfg()
    sentences, _, _ = split_documents_to_sentences(texts)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(nli_model)
    model = AutoModelForSequenceClassification.from_pretrained(nli_model).to(device)
    model.eval()

    label2id = {k.lower(): int(v) for k, v in model.config.label2id.items()}
    ent_idx = label2id["entailment"]
    con_idx = label2id["contradiction"]

    order = np.argsort([len(s) for s in sentences])
    sorted_sentences = [sentences[i] for i in order]
    sorted_scores = np.empty(len(sentences), dtype=np.float32)

    with torch.inference_mode():
        for start in tqdm(
            range(0, len(sorted_sentences), batch_size),
            desc=f"NLI scoring ({nli_model})",
            ncols=100,
        ):
            batch_premises = sorted_sentences[start : start + batch_size]
            enc = tokenizer(
                batch_premises,
                [hypothesis] * len(batch_premises),
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)

            if device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(**enc).logits
            else:
                logits = model(**enc).logits

            probs = torch.softmax(logits.float(), dim=-1)
            batch_scores = (probs[:, ent_idx] - probs[:, con_idx]).cpu().numpy()
            sorted_scores[start : start + len(batch_premises)] = batch_scores

    scores = np.empty(len(sentences), dtype=np.float32)
    scores[order] = sorted_scores

    del model, tokenizer, sentences, sorted_sentences, sorted_scores
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, scores=scores)
    return scores


# --- Adaptive polarity thresholds & grouping ---

def fit_vader_thresholds(
    compound_scores: np.ndarray,
    y_sent: np.ndarray,
    min_group_frac: float = MIN_VADER_GROUP_FRAC,
) -> tuple[float, float]:
    """Fit asymmetric (t_neg, t_pos) cutpoints maximizing label entropy reduction (MI)."""
    tree = DecisionTreeClassifier(
        criterion="entropy",
        max_leaf_nodes=3,
        min_samples_leaf=min_group_frac,
        random_state=0,
    )
    tree.fit(compound_scores.reshape(-1, 1), y_sent)

    splits = np.sort(tree.tree_.threshold[tree.tree_.feature == 0])
    if len(splits) != 2:
        q_low, q_high = np.quantile(compound_scores, [1 / 3, 2 / 3])
        return float(q_low), float(q_high)
    return float(splits[0]), float(splits[1])


def fit_per_topic_vader_thresholds(
    topic_ids: np.ndarray,
    compound_scores: np.ndarray,
    y_sent: np.ndarray,
    n_topics: int,
    min_topic_samples: int = 60,
    min_group_frac: float = MIN_VADER_GROUP_FRAC,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit (t_neg, t_pos) separately inside each topic cluster, with global fallback."""
    g_neg, g_pos = fit_vader_thresholds(
        compound_scores, y_sent, min_group_frac=min_group_frac
    )
    t_neg = np.full(n_topics, g_neg, dtype=np.float32)
    t_pos = np.full(n_topics, g_pos, dtype=np.float32)

    for t in range(n_topics):
        mask = topic_ids == t
        if int(np.sum(mask)) < min_topic_samples:
            continue
        y_sub = y_sent[mask]
        if y_sub.min() == y_sub.max():
            continue
        lo, hi = fit_vader_thresholds(
            compound_scores[mask], y_sub, min_group_frac=min_group_frac
        )
        t_neg[t] = lo
        t_pos[t] = hi

    return t_neg, t_pos


def vader_scores_to_groups(
    compound_scores: np.ndarray,
    thresholds: tuple[float, float],
) -> np.ndarray:
    """Map polarity scores to 3 groups (0=neg, 1=neu, 2=pos) using (t_neg, t_pos)."""
    return np.digitize(compound_scores, thresholds, right=True).astype(np.int8)


def route_with_questions(
    router_scores: np.ndarray,
    is_question: np.ndarray,
    thresholds: tuple[float, float],
) -> np.ndarray:
    """Assign 0=neg, 1=neu, 2=pos to statements, and 3=quest to questions."""
    groups = vader_scores_to_groups(router_scores, thresholds).astype(np.int8)
    groups[is_question] = 3
    return groups


# --- Clustering ---

def allocate_clusters_per_group(total_k: int) -> dict[str, int]:
    """Split total_k across (neg, neu, pos), giving any remainder to sentiment groups."""
    base, rem = divmod(total_k, len(VADER_GROUPS))
    return {
        "neg": base + (1 if rem >= 1 else 0),
        "neu": base,
        "pos": base + (1 if rem >= 2 else 0),
    }


def allocate_clusters_4groups(
    total_k: int,
    quest_frac: float = DEFAULT_QUEST_CLUSTER_FRAC,
) -> dict[str, int]:
    """Reserve a small cluster budget for questions and split the rest across neg/neu/pos."""
    k_quest = max(4, int(round(total_k * quest_frac)))
    rem_k = max(3, total_k - k_quest)
    base, rem = divmod(rem_k, len(VADER_GROUPS))
    return {
        "neg": base + (1 if rem >= 1 else 0),
        "neu": base,
        "pos": base + (1 if rem >= 2 else 0),
        "quest": k_quest,
    }


def fit_spherical_kmeans(
    embeddings: np.ndarray,
    n_concepts: int,
    seed: int,
    niter: int,
    max_points_per_centroid: int = 2048,
) -> np.ndarray:
    """Cluster L2-normalized sentence embeddings with spherical K-Means."""
    actual_k = min(n_concepts, len(embeddings))
    use_gpu = hasattr(faiss, "get_num_gpus") and faiss.get_num_gpus() > 0

    kmeans = faiss.Kmeans(
        d=embeddings.shape[1],
        k=actual_k,
        niter=niter,
        verbose=False,
        spherical=True,
        gpu=use_gpu,
        seed=seed,
        max_points_per_centroid=max_points_per_centroid,
    )
    kmeans.train(embeddings)

    centroids = np.asarray(kmeans.centroids, dtype=np.float32)
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids /= np.maximum(norms, 1e-12)
    return centroids


def fit_vader_grouped_kmeans(
    embeddings: np.ndarray,
    vader_groups: np.ndarray,
    total_k: int,
    seed: int,
    niter: int,
    groups_order: tuple[str, ...] = VADER_GROUPS,
    k_per_group: dict[str, int] | None = None,
) -> dict[str, np.ndarray]:
    """Fit separate spherical K-Means inside each group (3-group or 4-group)."""
    if k_per_group is None:
        k_per_group = allocate_clusters_per_group(total_k)
    centroids: dict[str, np.ndarray] = {}

    for group_idx, group_name in enumerate(groups_order):
        group_embs = np.ascontiguousarray(
            embeddings[vader_groups == group_idx], dtype=np.float32
        )
        k_group = k_per_group[group_name]
        if len(group_embs) == 0 or k_group == 0:
            centroids[group_name] = np.empty((0, embeddings.shape[1]), dtype=np.float32)
            continue

        centroids[group_name] = fit_spherical_kmeans(
            embeddings=group_embs,
            n_concepts=k_group,
            seed=seed + group_idx * 1000,
            niter=niter,
        )

    return centroids


# --- Default concepts: loading & building document matrices ---

def list_saved_concepts(short_name: str, seed: int, n_splits: int) -> list[int]:
    """Return sorted list of available N_CLUSTERS saved for this CV run."""
    concepts_dir = get_concepts_dir(short_name, seed, n_splits)
    ks = sorted(int(p.stem[1:]) for p in concepts_dir.glob("k*.npz"))
    if not ks:
        raise FileNotFoundError(
            f"No concept centroids found in {concepts_dir}. Run build_concepts first."
        )
    return ks


def load_concept_centroids(
    short_name: str,
    seed: int,
    n_splits: int,
    n_concepts: int,
) -> dict[int, np.ndarray]:
    """Load per-fold centroids saved by build_concepts."""
    path = get_concepts_dir(short_name, seed, n_splits) / f"k{n_concepts}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Concept centroids not found: {path}")

    fold_centroids: dict[int, np.ndarray] = {}
    with np.load(path) as data:
        for key in data.files:
            _, fold_str = key.split("_", 1)
            fold_centroids[int(fold_str)] = data[key]

    return fold_centroids


def build_concept_count_matrix(
    embeddings: np.ndarray,
    doc_ids: np.ndarray,
    n_docs: int,
    centroids: np.ndarray,
) -> csr_matrix:
    """Assign each sentence to its nearest centroid and build a doc-concept count matrix."""
    centroids = np.ascontiguousarray(centroids, dtype=np.float32)
    embs = np.ascontiguousarray(embeddings, dtype=np.float32)

    index = faiss.IndexFlatIP(centroids.shape[1])
    index.add(centroids)
    _, cluster_ids = index.search(embs, 1)
    cluster_ids = cluster_ids.ravel()

    ones = np.ones(len(doc_ids), dtype=np.float32)
    X = csr_matrix(
        (ones, (doc_ids, cluster_ids)),
        shape=(n_docs, len(centroids)),
        dtype=np.float32,
    )
    X.sum_duplicates()
    return X


def build_topic_vader_count_matrix(
    embeddings: np.ndarray,
    doc_ids: np.ndarray,
    vader_scores: np.ndarray,
    n_docs: int,
    topic_centroids: np.ndarray,
    t_neg: np.ndarray,
    t_pos: np.ndarray,
) -> csr_matrix:
    """Assign each sentence to a topic centroid first, then split into 3 VADER bins."""
    centroids = np.ascontiguousarray(topic_centroids, dtype=np.float32)
    embs = np.ascontiguousarray(embeddings, dtype=np.float32)
    n_topics = len(centroids)

    index = faiss.IndexFlatIP(centroids.shape[1])
    index.add(centroids)
    _, topic_ids = index.search(embs, 1)
    topic_ids = topic_ids.ravel()

    lo = t_neg[topic_ids]
    hi = t_pos[topic_ids]
    vader_groups = np.where(
        vader_scores <= lo, 0, np.where(vader_scores <= hi, 1, 2)
    ).astype(np.int32)

    feature_ids = topic_ids * len(VADER_GROUPS) + vader_groups
    ones = np.ones(len(doc_ids), dtype=np.float32)
    X = csr_matrix(
        (ones, (doc_ids, feature_ids)),
        shape=(n_docs, n_topics * len(VADER_GROUPS)),
        dtype=np.float32,
    )
    X.sum_duplicates()
    return X


# --- Grouped concepts (VADER, NLI, NLI+QUEST): loading & building document matrices ---

def _list_saved_grouped_concepts(concepts_dir: Path, mode_label: str) -> list[int]:
    ks = sorted(int(p.stem[1:]) for p in concepts_dir.glob("k*.npz"))
    if not ks:
        raise FileNotFoundError(
            f"No {mode_label} concept centroids found in {concepts_dir}. "
            f"Run build_concepts --concepts {mode_label} first."
        )
    return ks


def _load_grouped_concept_centroids(
    path: Path,
) -> tuple[dict[int, dict[str, np.ndarray]], dict[int, tuple[float, float]]]:
    if not path.exists():
        raise FileNotFoundError(f"Grouped concept centroids not found: {path}")

    fold_centroids: dict[int, dict[str, np.ndarray]] = {}
    fold_thresholds: dict[int, tuple[float, float]] = {}

    with np.load(path) as data:
        for key in data.files:
            _, fold_str, suffix = key.split("_", 2)
            fold_idx = int(fold_str)
            if suffix == "thresholds":
                t_neg, t_pos = data[key]
                fold_thresholds[fold_idx] = (float(t_neg), float(t_pos))
            else:
                fold_centroids.setdefault(fold_idx, {})[suffix] = data[key]

    return fold_centroids, fold_thresholds


def list_saved_vader_concepts(short_name: str, seed: int, n_splits: int) -> list[int]:
    return _list_saved_grouped_concepts(
        get_vader_concepts_dir(short_name, seed, n_splits), "vader"
    )


def load_vader_concept_centroids(
    short_name: str,
    seed: int,
    n_splits: int,
    n_concepts: int,
) -> tuple[dict[int, dict[str, np.ndarray]], dict[int, tuple[float, float]]]:
    path = get_vader_concepts_dir(short_name, seed, n_splits) / f"k{n_concepts}.npz"
    return _load_grouped_concept_centroids(path)


def list_saved_nli_concepts(short_name: str, seed: int, n_splits: int) -> list[int]:
    return _list_saved_grouped_concepts(
        get_nli_concepts_dir(short_name, seed, n_splits), "nli"
    )


def load_nli_concept_centroids(
    short_name: str,
    seed: int,
    n_splits: int,
    n_concepts: int,
) -> tuple[dict[int, dict[str, np.ndarray]], dict[int, tuple[float, float]]]:
    path = get_nli_concepts_dir(short_name, seed, n_splits) / f"k{n_concepts}.npz"
    return _load_grouped_concept_centroids(path)


def list_saved_nli_quest_concepts(short_name: str, seed: int, n_splits: int) -> list[int]:
    return _list_saved_grouped_concepts(
        get_nli_quest_concepts_dir(short_name, seed, n_splits), "nli_quest"
    )


def load_nli_quest_concept_centroids(
    short_name: str,
    seed: int,
    n_splits: int,
    n_concepts: int,
) -> tuple[dict[int, dict[str, np.ndarray]], dict[int, tuple[float, float]]]:
    path = get_nli_quest_concepts_dir(short_name, seed, n_splits) / f"k{n_concepts}.npz"
    return _load_grouped_concept_centroids(path)


def build_vader_concept_count_matrix(
    embeddings: np.ndarray,
    doc_ids: np.ndarray,
    vader_groups: np.ndarray,
    n_docs: int,
    group_centroids: dict[str, np.ndarray],
    groups_order: tuple[str, ...] = VADER_GROUPS,
) -> csr_matrix:
    """Assign each sentence to its nearest centroid ONLY within its routed group."""
    cluster_ids = np.full(len(doc_ids), -1, dtype=np.int32)
    col_offset = 0

    for group_idx, group_name in enumerate(groups_order):
        centroids = np.ascontiguousarray(group_centroids[group_name], dtype=np.float32)
        n_c = len(centroids)
        if n_c == 0:
            continue

        mask = vader_groups == group_idx
        if np.any(mask):
            group_embs = np.ascontiguousarray(embeddings[mask], dtype=np.float32)
            index = faiss.IndexFlatIP(centroids.shape[1])
            index.add(centroids)
            _, local_ids = index.search(group_embs, 1)
            cluster_ids[mask] = local_ids.ravel() + col_offset

        col_offset += n_c

    valid = cluster_ids >= 0
    ones = np.ones(int(np.sum(valid)), dtype=np.float32)
    X = csr_matrix(
        (ones, (doc_ids[valid], cluster_ids[valid])),
        shape=(n_docs, col_offset),
        dtype=np.float32,
    )
    X.sum_duplicates()
    return X