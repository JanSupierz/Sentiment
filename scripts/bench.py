import argparse
import time
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfTransformer

from src.features.sentiment import SentimentFeatures
from src.features.vectorizer import apply_vectorizer, build_count_matrix
from src.models.classic import LinearSVMClassifier, LogisticRegressionClassifier
from src.preprocessing.splits import load_cv_splits
from src.preprocessing.utils import get_or_build_tokens


def timed(label: str, fn):
    t0 = time.perf_counter()
    res = fn()
    print(f"{label:36s}: {time.perf_counter() - t0:6.3f} s")
    return res


def mcnemar_pvalue(y_true: np.ndarray, probs_a: np.ndarray, probs_b: np.ndarray) -> float:
    preds_a = (probs_a > 0.5).astype(int)
    preds_b = (probs_b > 0.5).astype(int)
    correct_a = preds_a == y_true
    correct_b = preds_b == y_true

    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n = b + c
    if n == 0:
        return 1.0
    return float(binomtest(min(b, c), n=n, p=0.5, alternative="two-sided").pvalue)


def main(
    short_name: str,
    seed: int,
    n_splits: int = 5,
    z_threshold: float = 2.0,
    n_jobs: int | None = None,
):
    z_tag = f"z={z_threshold:g}"
    prunings = ("full", "min_df", z_tag)
    reprs = ("BoW", "TF-IDF")
    models = {"Linear SVM": LinearSVMClassifier, "LR": LogisticRegressionClassifier}

    print(f"=== Benchmark: {short_name} (cv{n_splits}, seed={seed}, {z_tag}, n_jobs={n_jobs}) ===")

    dev_ds, folds = timed(
        "load_cv_splits",
        lambda: load_cv_splits(short_name=short_name, seed=seed, n_splits=n_splits),
    )
    texts = list(dev_ds["text"])
    labels = np.asarray(dev_ds["label"], dtype=int)

    print(f"\n--- Preprocessing: get_or_build_tokens (cały dev, n={len(texts)}) ---")
    reps = timed(
        "get_or_build_tokens",
        lambda: get_or_build_tokens(short_name, texts, split_name="dev", n_jobs=n_jobs),
    )
    all_tokens = reps["tokens_lower"]

    timings = defaultdict(float)
    vocab_sizes = []
    oof_probs = {
        (repr_name, pruning, model_name): np.empty(len(labels), dtype=float)
        for repr_name in reprs
        for pruning in prunings
        for model_name in models
    }

    print(f"\n--- {n_splits}-fold CV: full vs min_df vs {z_tag} ---")
    t_cv = time.perf_counter()
    for train_idx, val_idx in folds:
        tr_tokens = [all_tokens[i] for i in train_idx]
        va_tokens = [all_tokens[i] for i in val_idx]
        y_tr = labels[train_idx]

        # 1. FULL (bez przycinania: min_df=1, max_df=1.0)
        t0 = time.perf_counter()
        X_tr_bow_full, vec_full = build_count_matrix(tr_tokens, min_df=1, max_df=1.0)
        timings["BoW (full) fit_transform"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        X_va_bow_full = apply_vectorizer(va_tokens, vec_full)
        timings["BoW (full) transform (val)"] += time.perf_counter() - t0

        tfidf_full = TfidfTransformer()
        t0 = time.perf_counter()
        X_tr_tfidf_full = tfidf_full.fit_transform(X_tr_bow_full)
        timings["TF-IDF (full) fit_transform"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        X_va_tfidf_full = tfidf_full.transform(X_va_bow_full)
        timings["TF-IDF (full) transform (val)"] += time.perf_counter() - t0

        # 3. Z-SCORE (bez min_df: Z-scores liczone na pełnym słowniku, potem budowa vectorizerów)
        sf = SentimentFeatures()
        t0 = time.perf_counter()
        sf.fit(X_tr_bow_full, y_tr)
        timings["SentimentFeatures fit"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        z_res = sf.filter_by_zscore(z_threshold)
        keep_mask = z_res[0] if isinstance(z_res, tuple) else z_res
        kept_vocab = set(vec_full.get_feature_names_out()[keep_mask])
        timings[f"filter_by_zscore ({z_tag})"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        tr_tokens_z = [[t for t in doc if t in kept_vocab] for doc in tr_tokens]
        timings[f"Prune tokens ({z_tag}) [train]"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        va_tokens_z = [[t for t in doc if t in kept_vocab] for doc in va_tokens]
        timings[f"Prune tokens ({z_tag}) [val]"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        X_tr_bow_z, vec_z = build_count_matrix(tr_tokens_z, min_df=1, max_df=1.0)
        timings[f"BoW ({z_tag}) fit_transform"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        X_va_bow_z = apply_vectorizer(va_tokens_z, vec_z)
        timings[f"BoW ({z_tag}) transform (val)"] += time.perf_counter() - t0

        tfidf_z = TfidfTransformer()
        t0 = time.perf_counter()
        X_tr_tfidf_z = tfidf_z.fit_transform(X_tr_bow_z)
        timings[f"TF-IDF ({z_tag}) fit_transform"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        X_va_tfidf_z = tfidf_z.transform(X_va_bow_z)
        timings[f"TF-IDF ({z_tag}) transform (val)"] += time.perf_counter() - t0

        vocab_sizes.append((X_tr_bow_full.shape[1], X_tr_bow_df.shape[1], X_tr_bow_z.shape[1]))

        # 4. Trening i predykcja wszystkich kombinacji
        feature_sets = [
            ("BoW", "full", X_tr_bow_full, X_va_bow_full),
            ("TF-IDF", "full", X_tr_tfidf_full, X_va_tfidf_full),
            ("BoW", "min_df", X_tr_bow_df, X_va_bow_df),
            ("TF-IDF", "min_df", X_tr_tfidf_df, X_va_tfidf_df),
            ("BoW", z_tag, X_tr_bow_z, X_va_bow_z),
            ("TF-IDF", z_tag, X_tr_tfidf_z, X_va_tfidf_z),
        ]
        for repr_name, pruning, X_tr, X_va in feature_sets:
            for model_name, ModelCls in models.items():
                clf = ModelCls(settings={"seed": seed})

                t0 = time.perf_counter()
                clf.train(X_tr, y_tr)
                timings[f"{model_name} + {repr_name} ({pruning}) [train]"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                oof_probs[(repr_name, pruning, model_name)][val_idx] = clf.predict_proba(X_va)
                timings[f"{model_name} + {repr_name} ({pruning}) [pred]"] += time.perf_counter() - t0

    total_cv = time.perf_counter() - t_cv
    mean_full, mean_df, mean_z = np.mean(vocab_sizes, axis=0)

    print(
        f"Śr. rozmiar słownika: "
        f"full = {mean_full:.0f} (100.0%) | "
        f"min_df = {mean_df:.0f} ({mean_df / mean_full * 100:.1f}%) | "
        f"{z_tag} = {mean_z:.0f} ({mean_z / mean_full * 100:.1f}%)\n"
    )

    print(f"{'Krok':44s}  {'Suma (s)':>9s}  {'Śr./fold':>9s}")
    for label, total_s in timings.items():
        print(f"{label:44s}: {total_s:7.3f} s  ({total_s / n_splits:6.3f} s)")
    print(f"{'SUMA CV':44s}: {total_cv:7.3f} s  ({total_cv / n_splits:6.3f} s)")

    print(f"\n--- OOF Accuracy (cv{n_splits}) ---")
    for model_name in models:
        for repr_name in reprs:
            scores = []
            for pruning in prunings:
                probs = oof_probs[(repr_name, pruning, model_name)]
                acc = ((probs > 0.5) == labels).mean() * 100
                scores.append(f"{pruning}: {acc:.2f}%")
            print(f"{model_name:10s} + {repr_name:6s} -> " + " | ".join(scores))

    print(f"\n--- McNemar ({z_tag} vs min_df oraz {z_tag} vs full) ---")
    for model_name in models:
        for repr_name in reprs:
            p_z = oof_probs[(repr_name, z_tag, model_name)]
            acc_z = ((p_z > 0.5) == labels).mean() * 100
            for ref in ("min_df", "full"):
                p_ref = oof_probs[(repr_name, ref, model_name)]
                acc_ref = ((p_ref > 0.5) == labels).mean() * 100
                delta = acc_z - acc_ref
                pval = mcnemar_pvalue(labels, p_z, p_ref)
                p_txt = "< 0.001" if pval < 0.001 else f"{pval:.4f}"
                sig = "*" if pval < 0.05 else ""
                print(
                    f"{model_name:10s} + {repr_name:6s} | {z_tag} vs {ref:6s}: "
                    f"{delta:+.2f} p.p. (p = {p_txt}) {sig}"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--short_name", type=str, default="imdb", choices=["imdb", "rt", "yelp"])
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--z_threshold", type=float, default=2.0)
    args = parser.parse_args()

    main(args.short_name, args.seed, args.n_splits, args.z_threshold)