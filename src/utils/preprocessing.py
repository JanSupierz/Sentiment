from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
from pathlib import Path
import pickle
import re
import unicodedata

import contractions
from nltk import pos_tag_sents
from nltk.corpus import wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import NLTKWordTokenizer
import numpy as np

TRANSLATE_TABLE = str.maketrans({
    "`": "'", "´": "'", "’": "'", "‘": "'",
    "“": '"', "”": '"', "„": '"',
    "–": "-", "—": "-", "−": "-", "\x96": "-", "\x97": "-",
    "…": "...",
})
HTML_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")

BE_FORMS = frozenset({
    "am", "is", "are", "was", "were", "be", "being", "been",
})
HAVE_FORMS = frozenset({"have", "has", "had", "having"})
DO_FORMS = frozenset({"do", "does", "did", "doing"})
DET_TAGS = frozenset({"DT", "PDT", "WDT", "PRP$"})
CLAUSE_BOUNDARY_TAGS = frozenset({".", ",", ":", ";", "CC"})

ALL_TOKEN_TYPES = [
    "tokens_cased",
    "tokens_lower",
    "tokens_filtered",
    "tokens_lemmatized",
    "tokens_stemmed",
]


def _ensure_nltk_resources() -> None:
    import nltk

    resources = (
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/wordnet", "wordnet"),
    )
    for path, pkg in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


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
def _get_word_tokenizer() -> FastNLTKWordTokenizer:
    return FastNLTKWordTokenizer()

# --- Text cleaning & sentences ---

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


def get_sentences_clean(text: str, min_chars: int = 3) -> list[str]:
    """Clean text (preserving casing) and split into sentences."""
    cleaned = get_text_clean(text)
    if not cleaned:
        return []
    sent_tok = _get_sent_tokenizer()
    sents = [
        s_clean
        for s in sent_tok.tokenize(cleaned)
        if len(s_clean := s.strip()) >= min_chars
    ]
    return sents or [cleaned]


def split_documents_to_sentences(
    texts: list[str],
    min_chars: int = 3,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Split documents into cleaned cased sentences and return alignment arrays."""
    all_sentences: list[str] = []
    doc_ids: list[int] = []
    doc_offsets = np.empty(len(texts) + 1, dtype=np.int32)
    doc_offsets[0] = 0

    for doc_idx, raw_text in enumerate(texts):
        sents = get_sentences_clean(raw_text, min_chars=min_chars)
        all_sentences.extend(sents)
        doc_ids.extend([doc_idx] * len(sents))
        doc_offsets[doc_idx + 1] = len(all_sentences)

    return all_sentences, np.asarray(doc_ids, dtype=np.int32), doc_offsets


def _penn_to_wordnet_pos(tag: str) -> str | None:
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("N"):
        return wordnet.NOUN
    if tag.startswith("R"):
        return wordnet.ADV
    return None


def _next_content_tag(
    tagged_doc: list[tuple[str, str]],
    start_idx: int,
    max_lookahead: int = 4,
) -> tuple[str | None, bool]:
    """Look ahead past adverbs, negation, and optional subject pronoun for the next POS tag."""
    saw_negation = False
    used_pronoun = False
    end = min(len(tagged_doc), start_idx + 1 + max_lookahead)

    for j in range(start_idx + 1, end):
        tok, tag = tagged_doc[j]
        low = tok.lower()
        if low in {"not", "n't"}:
            saw_negation = True
            continue
        if tag.startswith("RB"):
            continue
        if not used_pronoun and tag in {"PRP", "EX"}:
            used_pronoun = True
            continue
        return tag, saw_negation

    return None, saw_negation


def _is_auxiliary(tagged_doc: list[tuple[str, str]], idx: int) -> bool:
    """Identify non-modal auxiliary uses of be/have/do via Penn Treebank lookahead."""
    token, tag = tagged_doc[idx]
    if not tag.startswith("VB"):
        return False

    lower = token.lower()
    if lower in BE_FORMS:
        return True

    if lower in HAVE_FORMS:
        next_tag, saw_neg = _next_content_tag(tagged_doc, idx)
        return next_tag == "VBN" or (
            saw_neg and (next_tag is None or next_tag in CLAUSE_BOUNDARY_TAGS)
        )

    if lower in DO_FORMS:
        next_tag, saw_neg = _next_content_tag(tagged_doc, idx)
        return next_tag == "VB" or (
            saw_neg and (next_tag is None or next_tag in CLAUSE_BOUNDARY_TAGS)
        )

    return False


def _filter_tagged_doc(tagged_doc: list[tuple[str, str]]) -> list[str]:
    """Filter possessive markers, non-'no' determiners, and non-modal auxiliaries."""
    out: list[str] = []
    for idx, (token, tag) in enumerate(tagged_doc):
        lower = token.lower()
        if tag == "POS":
            continue
        if tag in DET_TAGS and lower != "no":
            continue
        if _is_auxiliary(tagged_doc, idx):
            continue
        out.append(lower)
    return out


def _tokenize_and_tag_chunk(texts: list[str]) -> list[list[tuple[str, str]]]:
    sent_tok = _get_sent_tokenizer()
    word_tok = _get_word_tokenizer()

    all_sents: list[list[str]] = []
    sent_counts: list[int] = []

    for text in texts:
        expanded = get_text_expanded(text)
        sents = [
            tokens
            for sent in sent_tok.tokenize(expanded)
            if (tokens := word_tok.tokenize(sent))
        ]
        all_sents.extend(sents)
        sent_counts.append(len(sents))

    tagged_sents = pos_tag_sents(all_sents) if all_sents else []

    docs: list[list[tuple[str, str]]] = []
    idx = 0
    for count in sent_counts:
        docs.append([
            pair
            for sent in tagged_sents[idx : idx + count]
            for pair in sent
        ])
        idx += count

    return docs


def _parallel_map_chunks(fn, items: list, n_jobs: int) -> list:
    if n_jobs <= 1 or len(items) < 2000:
        return fn(items)
    chunk_size = max(1, (len(items) + n_jobs - 1) // n_jobs)
    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        results = list(ex.map(fn, chunks))
    return [x for chunk in results for x in chunk]


def tokenize_lower_batch(texts: list[str]) -> list[list[str]]:
    """Build exact `tokens_lower` representation without POS tagging or disk cache."""
    sent_tok = _get_sent_tokenizer()
    word_tok = _get_word_tokenizer()
    return [
        [
            tok.lower()
            for sent in sent_tok.tokenize(get_text_expanded(text))
            for tok in word_tok.tokenize(sent)
        ]
        for text in texts
    ]


def stem_batch(docs: list[list[str]]) -> list[list[str]]:
    stemmer = _get_stemmer()
    vocab = {t for doc in docs for t in doc}
    mapping = {t: stemmer.stem(t) for t in vocab}
    return [[mapping[t] for t in doc] for doc in docs]


def lemmatize_tagged_batch(
    tagged_docs: list[list[tuple[str, str]]],
) -> list[list[str]]:
    lemmatizer = _get_lemmatizer()
    vocab_pairs = {
        (w.lower(), wn_pos)
        for doc in tagged_docs
        for w, tag in doc
        if (wn_pos := _penn_to_wordnet_pos(tag)) is not None
    }
    mapping = {
        (w, pos): lemmatizer.lemmatize(w, pos=pos)
        for w, pos in vocab_pairs
    }
    return [
        [
            mapping[(w.lower(), wn_pos)]
            if (wn_pos := _penn_to_wordnet_pos(tag)) is not None
            else w.lower()
            for w, tag in doc
        ]
        for doc in tagged_docs
    ]


def build_all_token_representations(
    texts: list[str],
    n_jobs: int | None = None,
) -> dict[str, list[list[str]]]:
    """Build all 5 token representations once using a single NLTK pipeline."""
    workers = n_jobs or max(1, (os.cpu_count() or 2) - 1)
    _ensure_nltk_resources()

    tagged_docs = _parallel_map_chunks(_tokenize_and_tag_chunk, texts, workers)

    tokens_cased = [[w for w, _ in doc] for doc in tagged_docs]
    tokens_lower = [[w.lower() for w, _ in doc] for doc in tagged_docs]
    tokens_filtered = [_filter_tagged_doc(doc) for doc in tagged_docs]
    tokens_lemmatized = lemmatize_tagged_batch(tagged_docs)
    tokens_stemmed = stem_batch(tokens_lower)

    return {
        "tokens_cased": tokens_cased,
        "tokens_lower": tokens_lower,
        "tokens_filtered": tokens_filtered,
        "tokens_lemmatized": tokens_lemmatized,
        "tokens_stemmed": tokens_stemmed,
    }


def get_or_build_tokens(
    short_name: str,
    texts: list[str],
    split_name: str = "dev",
    token_types: list[str] | None = None,
    n_jobs: int | None = None,
    cache_dir: str | Path = "cache",
) -> dict[str, list[list[str]]]:
    requested = list(token_types) if token_types is not None else ALL_TOKEN_TYPES
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    reps: dict[str, list[list[str]]] = {}
    missing: list[str] = []

    for tok in requested:
        tok_path = cache_root / f"{short_name}_{split_name}_{tok}.pkl"
        if tok_path.exists():
            with tok_path.open("rb") as f:
                data = pickle.load(f)
            if len(data) != len(texts):
                raise ValueError(
                    f"Cache length mismatch for {tok_path}: "
                    f"got {len(data)}, expected {len(texts)}."
                )
            reps[tok] = data
        else:
            missing.append(tok)

    if not missing:
        return reps

    if missing == ["tokens_lower"]:
        workers = n_jobs or max(1, (os.cpu_count() or 2) - 1)
        _ensure_nltk_resources()
        built = {
            "tokens_lower": _parallel_map_chunks(tokenize_lower_batch, texts, workers)
        }
    else:
        built = build_all_token_representations(texts, n_jobs=n_jobs)

    for tok, data in built.items():
        tok_path = cache_root / f"{short_name}_{split_name}_{tok}.pkl"
        with tok_path.open("wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        if tok in missing:
            reps[tok] = data

    return reps


class FastNLTKWordTokenizer:
    """Drop-in, bit-exact accelerated wrapper around NLTKWordTokenizer."""

    _CONTRACTIONS_GUARD = re.compile(
        r"(?i)cannot|d'ye|gimme|gonna|gotta|lemme|more'n|wanna|'tis|'twas"
    )
    _SYM_TRANS = str.maketrans({c: f" {c} " for c in ";@#$%&"})
    _QMARK_TRANS = str.maketrans({"?": " ? ", "!": " ! "})
    _PARENS_TRANS = str.maketrans({c: f" {c} " for c in "][(){}<>"})

    def __init__(self) -> None:
        base = NLTKWordTokenizer()
        self._starting_quotes = base.STARTING_QUOTES
        self._ending_quotes = base.ENDING_QUOTES
        self._contractions2 = base.CONTRACTIONS2
        self._contractions3 = base.CONTRACTIONS3

        # Dynamiczne mapowanie reguł PUNCTUATION (niezależne od wersji NLTK)
        self._punc_steps = []
        for regexp, sub in base.PUNCTUATION:
            pat = regexp.pattern
            if pat == r"\.\.\." and sub == r" ... ":
                self._punc_steps.append(("replace", "...", " ... "))
            elif pat == r"[;@#$%&]" and sub == r" \g<0> ":
                self._punc_steps.append(("translate", self._SYM_TRANS, None))
            elif pat == r"[?!]" and sub == r" \g<0> ":
                self._punc_steps.append(("guard_trans", ("?", "!"), self._QMARK_TRANS))
            elif pat.startswith(r"([:,])"):
                self._punc_steps.append(("guard_any", (",", ":"), (regexp, sub)))
            elif r"(\.)" in pat:
                self._punc_steps.append(("guard_in", ".", (regexp, sub)))
            elif pat == r"([^'])' ":
                self._punc_steps.append(("guard_in", "'", (regexp, sub)))
            else:
                self._punc_steps.append(("sub", regexp, sub))

    def tokenize(self, text: str) -> list[str]:
        is_ascii = text.isascii()

        # 1. STARTING_QUOTES
        if '"' in text or "'" in text or "`" in text or not is_ascii:
            for regexp, substitution in self._starting_quotes:
                text = regexp.sub(substitution, text)

        # 2. PUNCTUATION
        for kind, a, b in self._punc_steps:
            if kind == "replace":
                if a in text:
                    text = text.replace(a, b)
            elif kind == "translate":
                text = text.translate(a)
            elif kind == "guard_trans":
                if a[0] in text or a[1] in text:
                    text = text.translate(b)
            elif kind == "guard_any":
                if a[0] in text or a[1] in text:
                    text = b[0].sub(b[1], text)
            elif kind == "guard_in":
                if a in text:
                    text = b[0].sub(b[1], text)
            else:
                text = a.sub(b, text)

        # 3. PARENS_BRACKETS (w C)
        text = text.translate(self._PARENS_TRANS)

        # 4. DOUBLE_DASHES (w C)
        if "--" in text:
            text = text.replace("--", " -- ")

        # 5. Padding + ENDING_QUOTES
        text = " " + text + " "
        if "'" in text or '"' in text or not is_ascii:
            for regexp, substitution in self._ending_quotes:
                text = regexp.sub(substitution, text)

        # 6. CONTRACTIONS2 + CONTRACTIONS3
        if self._CONTRACTIONS_GUARD.search(text):
            for regexp in self._contractions2:
                text = regexp.sub(r" \1 \2 ", text)
            for regexp in self._contractions3:
                text = regexp.sub(r" \1 \2 ", text)

        return text.split()