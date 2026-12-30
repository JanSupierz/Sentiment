from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


def build_pruned_vocabulary(
    texts: list[str] | list[list[str]],
    min_df: float | int = 0.0004,
    max_df: float | int = 0.7,
    lowercase: bool = False,
    pretokenized: bool = False,
) -> list[str]:
    n_docs = len(texts)
    min_count = min_df if isinstance(min_df, int) else min_df * n_docs
    max_count = max_df if isinstance(max_df, int) else max_df * n_docs

    if pretokenized:
        get_tokens = (
            (lambda doc: [t.lower() for t in doc])
            if lowercase
            else (lambda doc: doc)
        )
    else:
        tmp = CountVectorizer(lowercase=lowercase)
        preprocess = tmp.build_preprocessor()
        tokenize = tmp.build_tokenizer()
        get_tokens = lambda doc: tokenize(preprocess(doc))

    # Pass 1: unigrams
    df1 = Counter()
    for doc in texts:
        df1.update(set(get_tokens(doc)))
    id2w = sorted(w for w, c in df1.items() if c >= min_count)
    w2id = {w: i for i, w in enumerate(id2w)}
    vocab = [w for w in id2w if df1[w] <= max_count]
    del df1

    # Pass 2: bigrams (only from surviving unigrams)
    V = len(id2w)
    df2 = Counter()
    for doc in texts:
        ids = [w2id.get(t, -1) for t in get_tokens(doc)]
        seen = set()
        for i in range(len(ids) - 1):
            a, b = ids[i], ids[i + 1]
            if a >= 0 and b >= 0:
                seen.add(a * V + b)
        df2.update(seen)

    valid2 = {k for k, c in df2.items() if c >= min_count}
    for k, c in df2.items():
        if min_count <= c <= max_count:
            a, b = divmod(k, V)
            vocab.append(f"{id2w[a]} {id2w[b]}")
    del df2

    # Pass 3: trigrams (both overlapping bigrams must survive)
    df3 = Counter()
    for doc in texts:
        ids = [w2id.get(t, -1) for t in get_tokens(doc)]
        seen = set()
        for i in range(len(ids) - 2):
            a, b, c = ids[i], ids[i + 1], ids[i + 2]
            if a >= 0 and b >= 0 and c >= 0:
                if (a * V + b) in valid2 and (b * V + c) in valid2:
                    seen.add((a, b, c))
        df3.update(seen)

    for (a, b, c), cnt in df3.items():
        if min_count <= cnt <= max_count:
            vocab.append(f"{id2w[a]} {id2w[b]} {id2w[c]}")
    del df3, valid2, w2id, id2w

    vocab.sort()
    return vocab


def _identity(x):
    return x


def build_count_matrix(train_tokens):
    vocab = build_pruned_vocabulary(
        train_tokens,
        lowercase=False,
        pretokenized=True,
    )
    vectorizer = CountVectorizer(
        lowercase=False,
        preprocessor=_identity,
        tokenizer=_identity,
        token_pattern=None,
        ngram_range=(1, 3),
        vocabulary=vocab,
        dtype=np.int32,
    )
    X_train = vectorizer.transform(train_tokens)
    return X_train, vectorizer


def apply_vectorizer(tokens, vectorizer):
    return vectorizer.transform(tokens)