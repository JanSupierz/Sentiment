from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
import re
import unicodedata
import pickle
import contractions
import spacy
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import NLTKWordTokenizer
from pathlib import Path

TRANSLATE_TABLE = str.maketrans({
    "`": "'", "´": "'", "’": "'", "‘": "'",
    "“": '"', "”": '"', "„": '"',
    "–": "-", "—": "-", "−": "-", "\x96": "-", "\x97": "-",
    "…": "...",
})
HTML_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")


@lru_cache(maxsize=1)
def _get_stemmer() -> PorterStemmer:
    return PorterStemmer()


@lru_cache(maxsize=1)
def _get_lemmatizer() -> WordNetLemmatizer:
    return WordNetLemmatizer()


@lru_cache(maxsize=1)
def _get_sent_tokenizer():
    try:
        from nltk.tokenize import PunktTokenizer
        return PunktTokenizer("english")
    except (ImportError, LookupError):
        from nltk.data import load
        return load("tokenizers/punkt/english.pickle")


@lru_cache(maxsize=1)
def _get_word_tokenizer() -> NLTKWordTokenizer:
    return NLTKWordTokenizer()


@lru_cache(maxsize=1)
def _get_nlp():
    # lemmatizer nie jest potrzebny dla pos_ / tag_ w _filter_doc
    return spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])


def word_tokenize(text: str) -> list[str]:
    """Drop-in equivalent to nltk.word_tokenize with cached Punkt/NLTK tokenizers."""
    sent_tok = _get_sent_tokenizer()
    word_tok = _get_word_tokenizer()
    return [
        token
        for sent in sent_tok.tokenize(text)
        for token in word_tok.tokenize(sent)
    ]


def stem_tokens(tokens: list[str]) -> list[str]:
    """Apply Porter stemming to each token."""
    stemmer = _get_stemmer()
    return [stemmer.stem(t) for t in tokens]


def lemmatize_tokens(tokens: list[str]) -> list[str]:
    """Apply WordNet lemmatization to each token."""
    lemmatizer = _get_lemmatizer()
    return [lemmatizer.lemmatize(t) for t in tokens]


def get_text_clean(text: str) -> str:
    """Unify punctuation, normalize Unicode, strip HTML and extra spaces."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(TRANSLATE_TABLE)
    text = HTML_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def get_text_expanded(text: str) -> str:
    """Clean text and expand English contractions."""
    return contractions.fix(get_text_clean(text))


def get_tokens_cased(text: str) -> list[str]:
    """Tokenize expanded text while preserving original casing."""
    return word_tokenize(get_text_expanded(text))


def get_tokens_lower(text: str) -> list[str]:
    """Tokenize expanded text and convert all tokens to lowercase."""
    return [w.lower() for w in get_tokens_cased(text)]


def _filter_doc(doc) -> list[str]:
    return [
        token.text.lower()
        for token in doc
        if (token.pos_ != "AUX" or token.tag_ == "MD")
        and (token.pos_ != "DET" or token.lower_ == "no")
        and token.tag_ != "POS"
    ]


def get_tokens_filtered(text: str) -> list[str]:
    """Filter out non-modal auxiliaries, determiners (except 'no'), and possessives."""
    nlp = _get_nlp()
    return _filter_doc(nlp(get_text_expanded(text)))


def get_tokens_lemmatized(text: str) -> list[str]:
    """Tokenize, lowercase, and apply WordNet lemmatization."""
    return lemmatize_tokens(get_tokens_lower(text))


def get_tokens_stemmed(text: str) -> list[str]:
    """Tokenize, lowercase, and apply Porter stemming."""
    return stem_tokens(get_tokens_lower(text))

def _expand_chunk(texts: list[str]) -> list[str]:
    return [get_text_expanded(t) for t in texts]


def _tokenize_chunk(texts: list[str]) -> list[list[str]]:
    sent_tok = _get_sent_tokenizer()
    word_tok = _get_word_tokenizer()
    return [
        [token for sent in sent_tok.tokenize(t) for token in word_tok.tokenize(sent)]
        for t in texts
    ]


def _parallel_map_chunks(fn, items: list, n_jobs: int) -> list:
    if n_jobs <= 1 or len(items) < 2000:
        return fn(items)
    chunk_size = max(1, (len(items) + n_jobs - 1) // n_jobs)
    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        results = list(ex.map(fn, chunks))
    return [x for chunk in results for x in chunk]


def stem_batch(docs: list[list[str]]) -> list[list[str]]:
    stemmer = _get_stemmer()
    vocab = {t for doc in docs for t in doc}
    mapping = {t: stemmer.stem(t) for t in vocab}
    return [[mapping[t] for t in doc] for doc in docs]


def lemmatize_batch(docs: list[list[str]]) -> list[list[str]]:
    lemmatizer = _get_lemmatizer()
    vocab = {t for doc in docs for t in doc}
    mapping = {t: lemmatizer.lemmatize(t) for t in vocab}
    return [[mapping[t] for t in doc] for doc in docs]


def build_all_token_representations(
    texts: list[str],
    n_jobs: int | None = None,
    spacy_batch_size: int = 256,
) -> dict[str, list[list[str]]]:
    """Build all 5 token representations once without recomputing shared stages."""
    workers = n_jobs or max(1, (os.cpu_count() or 2) - 1)

    expanded = _parallel_map_chunks(_expand_chunk, texts, workers)
    tokens_cased = _parallel_map_chunks(_tokenize_chunk, expanded, workers)
    tokens_lower = [[w.lower() for w in doc] for doc in tokens_cased]

    nlp = _get_nlp()
    spacy_procs = min(workers, 4) if len(expanded) >= 2000 else 1
    tokens_filtered = [
        _filter_doc(doc)
        for doc in nlp.pipe(expanded, batch_size=spacy_batch_size, n_process=spacy_procs)
    ]

    return {
        "tokens_cased": tokens_cased,
        "tokens_lower": tokens_lower,
        "tokens_filtered": tokens_filtered,
        "tokens_lemmatized": lemmatize_batch(tokens_lower),
        "tokens_stemmed": stem_batch(tokens_lower),
    }

def get_or_build_tokens(
    short_name: str,
    texts: list[str],
    split_name: str = "dev",
    n_jobs: int | None = None,
    cache_dir: str | Path = "cache",
    ) -> dict[str, list[list[str]]]:
    cache_path = Path(cache_dir) / f"{short_name}_{split_name}_tokens.pkl"
    if cache_path.exists():
        with cache_path.open("rb") as f:
            return pickle.load(f)

    reps = build_all_token_representations(texts, n_jobs=n_jobs)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump(reps, f, protocol=pickle.HIGHEST_PROTOCOL)
    return reps