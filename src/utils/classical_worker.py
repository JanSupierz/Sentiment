import gc

from src.features.vectorizer import apply_vectorizer
from src.utils.preprocessing import tokenize_lower_batch

# Pre-warm NLTK (punkt) & contractions once in forkserver before forking workers,
# then freeze objects so child GC does not dirty shared Copy-on-Write pages.
tokenize_lower_batch(["It's a warm-up sentence."])
gc.collect()
gc.freeze()

_WORKER_VEC = None


def worker_init(vectorizer) -> None:
    """Attach frozen pruned vectorizer in each worker."""
    global _WORKER_VEC
    _WORKER_VEC = vectorizer


def worker_prep_and_vec(raw_chunk: list[str]):
    """Tokenize and vectorize one document chunk with pruned vocabulary."""
    tokens = tokenize_lower_batch(raw_chunk)
    return apply_vectorizer(tokens, _WORKER_VEC)