import argparse
import time
from collections import defaultdict

import contractions
import numpy as np
from sklearn.feature_extraction.text import TfidfTransformer

from src.features.sentiment import SentimentFeatures
from src.features.vectorizer import apply_vectorizer, build_count_matrix
from src.models.classic import LinearSVMClassifier, LogisticRegressionClassifier
from src.preprocessing.splits import load_cv_splits
from src.preprocessing.utils import (
    _filter_doc,
    _get_nlp,
    get_or_build_tokens,
    get_text_clean,
    lemmatize_batch,
    stem_batch,
    word_tokenize,
)


def timed(label: str, fn):
    t0 = time.perf_counter()
    res = fn()
    print(f"{label:32s}: {time.perf_counter() - t0:6.3f} s")
    return res


def main(
    short_name: str,
    seed: int,
    n_splits: int = 5,
    n_jobs: int | None = None,
):
    print(f"=== Benchmark: {short_name} (cv{n_splits}, seed={seed}, n_jobs={n_jobs}) ===")

    dev_ds, folds = timed(
        "load_cv_splits",
        lambda: load_cv_splits(short_name=short_name, seed=seed, n_splits=n_splits),
    )
    texts = list(dev_ds["text"])
    labels = np.asarray(dev_ds["label"])

    print(f"\n--- Preprocessing: build_all_token_representations (cały dev, n={len(texts)}) ---")
    reps = timed(
        "get_or_build_tokens",
        lambda: get_or_build_tokens(short_name, texts, split_name="dev", n_jobs=n_jobs),
    )
    all_tokens = reps["tokens_lower"]

    models = {"Linear SVM": LinearSVMClassifier, "LR": LogisticRegressionClassifier}
    feat_names = ("BoW", "TF-IDF", "BoW (z=2)", "TF-IDF (z=2)")
    timings = defaultdict(float)
    vocab_sizes = []
    oof_probs = {
        (feat_name, model_name): np.empty(len(labels), dtype=float)
        for feat_name in feat_names
        for model_name in models
    }

    print(f"\n--- {n_splits}-fold CV: wektoryzacja, Z-pruning, trening i predykcja ---")
    t_cv = time.perf_counter()
    for train_idx, val_idx in folds:
        tr_tokens = [all_tokens[i] for i in train_idx]
        va_tokens = [all_tokens[i] for i in val_idx]
        y_tr = labels[train_idx]

        # 1. Bazowe vectorizery (pełny słownik)
        t0 = time.perf_counter()
        X_tr_bow, vec = build_count_matrix(tr_tokens)
        timings["BoW fit_transform (train)"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        X_va_bow = apply_vectorizer(va_tokens, vec)
        timings["BoW transform (val)"] += time.perf_counter() - t0

        tfidf = TfidfTransformer()
        t0 = time.perf_counter()
        X_tr_tfidf = tfidf.fit_transform(X_tr_bow)
        timings["TF-IDF fit_transform (train)"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        X_va_tfidf = tfidf.transform(X_va_bow)
        timings["TF-IDF transform (val)"] += time.perf_counter() - t0

        # 2. Wyznaczenie Z-scores, przycięcie słownika do z=2 i dopiero budowa nowych vectorizerów
        sf = SentimentFeatures()
        t0 = time.perf_counter()
        sf.fit(X_tr_bow, y_tr)
        timings["SentimentFeatures fit"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        z_res = sf.filter_by_zscore(2)
        timings["filter_by_zscore (z=2)"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        keep_mask = z_res[0] if isinstance(z_res, tuple) else z_res
        kept_vocab = set(vec.get_feature_names_out()[keep_mask])
        tr_tokens_z = [[t for t in doc if t in kept_vocab] for doc in tr_tokens]
        va_tokens_z = [[t for t in doc if t in kept_vocab] for doc in va_tokens]
        timings["Prune tokens (z=2)"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        X_tr_bow_z, vec_z = build_count_matrix(tr_tokens_z)
        timings["BoW (z=2) fit_transform"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        X_va_bow_z = apply_vectorizer(va_tokens_z, vec_z)
        timings["BoW (z=2) transform (val)"] += time.perf_counter() - t0

        tfidf_z = TfidfTransformer()
        t0 = time.perf_counter()
        X_tr_tfidf_z = tfidf_z.fit_transform(X_tr_bow_z)
        timings["TF-IDF (z=2) fit_transform"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        X_va_tfidf_z = tfidf_z.transform(X_va_bow_z)
        timings["TF-IDF (z=2) transform (val)"] += time.perf_counter() - t0

        vocab_sizes.append((X_tr_bow.shape[1], X_tr_bow_z.shape[1]))

        # 3. Trening i predykcja dla obu wariantów
        features = [
            ("BoW", X_tr_bow, X_va_bow),
            ("TF-IDF", X_tr_tfidf, X_va_tfidf),
            ("BoW (z=2)", X_tr_bow_z, X_va_bow_z),
            ("TF-IDF (z=2)", X_tr_tfidf_z, X_va_tfidf_z),
        ]
        for feat_name, X_tr, X_va in features:
            for model_name, ModelCls in models.items():
                clf = ModelCls(settings={"seed": seed})

                t0 = time.perf_counter()
                clf.train(X_tr, y_tr)
                timings[f"{model_name} + {feat_name} [train]"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                oof_probs[(feat_name, model_name)][val_idx] = clf.predict_proba(X_va)
                timings[f"{model_name} + {feat_name} [pred]"] += time.perf_counter() - t0

    total_cv = time.perf_counter() - t_cv
    mean_full, mean_z = np.mean(vocab_sizes, axis=0)

    print(f"Śr. rozmiar słownika: pełny = {mean_full:.0f} -> z=2 = {mean_z:.0f} ({mean_z / mean_full * 100:.1f}%)\n")
    print(f"{'Krok':34s}  {'Suma (s)':>9s}  {'Śr./fold':>9s}")
    for label, total_s in timings.items():
        print(f"{label:34s}: {total_s:7.3f} s  ({total_s / n_splits:6.3f} s)")
    print(f"{'SUMA CV':34s}: {total_cv:7.3f} s  ({total_cv / n_splits:6.3f} s)")

    print("\n--- OOF Accuracy (cv5) ---")
    for (feat_name, model_name), probs in oof_probs.items():
        acc = ((probs >= 0.5) == labels).mean() * 100
        print(f"{model_name:12s} + {feat_name:12s} -> acc: {acc:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--short_name", type=str, default="imdb", choices=["imdb", "rt", "yelp"])
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--n_splits", type=int, default=5)
    args = parser.parse_args()

    main(args.short_name, args.seed, args.n_splits)