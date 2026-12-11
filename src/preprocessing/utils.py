from functools import lru_cache
import re
import unicodedata

import contractions
import spacy
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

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
def _get_nlp():
    return spacy.load("en_core_web_sm", disable=["parser", "ner"])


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