from sklearn.feature_extraction.text import CountVectorizer


def _identity(x):
    return x


def build_count_matrix(train_tokens, min_df=10, max_df=0.7, ngram_range=(1, 3)):
    vectorizer = CountVectorizer(
        lowercase=False,
        preprocessor=_identity,
        tokenizer=_identity,
        token_pattern=None,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
    )
    X_train = vectorizer.fit_transform(train_tokens)
    return X_train, vectorizer


def apply_vectorizer(tokens, vectorizer):
    return vectorizer.transform(tokens)