import argparse
import ctypes
import gc
import json

from datasets import Dataset
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from tqdm.auto import tqdm

from src.features.vectorizer import build_pruned_vocabulary
from src.models.classic import LinearSVMClassifier, LogisticRegressionClassifier
from src.utils.paths import RESULTS_DIR
from src.utils.preprocessing import get_text_clean
from src.utils.splits import load_cv_splits
from src.utils.statistics import compute_aurc

MODEL_REGISTRY = {
    "linear_svm": LinearSVMClassifier,
    "lr": LogisticRegressionClassifier,
}

C_VALUES = [2**k for k in range(-9, 10)]
BASELINE_C = 1.0
PATIENCE = 2
IMPROVE_TOL = 0.01
WORSEN_TOL = 0.02


def _release_memory() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def _load_existing_aurcs(
    exp_name: str, short_name: str, seed: int
) -> dict[tuple[str, str, float], float]:
    """Load AURC of already saved runs so interrupted sweeps can resume."""
    exp_dir = RESULTS_DIR / exp_name
    settings_dir = exp_dir / "settings"
    preds_dir = exp_dir / "raw_predictions"
    if not settings_dir.exists():
        return {}

    existing: dict[tuple[str, str, float], float] = {}
    for settings_path in sorted(
        settings_dir.glob("*.json"), key=lambda p: p.stat().st_mtime
    ):
        with open(settings_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        if cfg.get("dataset") != short_name or cfg.get("seed") != seed:
            continue
        if "C" not in cfg or "features" not in cfg:
            continue

        pred_path = preds_dir / f"{settings_path.stem}.csv"
        if not pred_path.exists():
            continue

        model_name = settings_path.stem.rsplit("_", 1)[0]
        df = pd.read_csv(pred_path)
        aurc = compute_aurc(
            df["true_label"].to_numpy(), df["probability"].to_numpy()
        )
        existing[(cfg["features"], model_name, float(cfg["C"]))] = float(aurc)

    return existing


def _run_phase(
    feat: str,
    fold_matrices: list[tuple],
    y_all: np.ndarray,
    eval_slice: np.ndarray | slice,
    base_settings: dict,
    exp_name: str,
    existing_aurcs: dict[tuple[str, str, float], float],
    pbar: tqdm,
) -> None:
    y_eval = y_all[eval_slice]
    n_folds = len(fold_matrices)

    for model_name, ModelClass in MODEL_REGISTRY.items():
        ref_aurc: float | None = None
        best_aurc: float | None = None
        stale = 0

        for c_idx, c_val in enumerate(C_VALUES):
            key = (feat, model_name, float(c_val))
            if key in existing_aurcs:
                aurc = existing_aurcs[key]
                pbar.set_postfix_str(
                    f"{feat}/{model_name} C={c_val:g} (cached)"
                )
                pbar.update(n_folds)
            else:
                pbar.set_postfix_str(f"{feat}/{model_name} C={c_val:g}")
                probs = np.empty(len(y_all), dtype=float)
                settings = {**base_settings, "features": feat, "C": c_val}

                for X_train, X_val, train_idx, val_idx in fold_matrices:
                    clf = ModelClass(settings=settings)
                    clf.train(X_train, y_all[train_idx])
                    probs[val_idx] = clf.predict_proba(X_val)
                    pbar.update(1)

                p_eval = probs[eval_slice]
                clf.save_evaluation(y_eval, p_eval, name=exp_name)
                del clf
                aurc = compute_aurc(y_eval, p_eval)

            if ref_aurc is None:
                ref_aurc = aurc
                best_aurc = aurc
                continue

            if aurc < best_aurc:
                best_aurc = aurc

            if aurc <= ref_aurc * (1.0 - IMPROVE_TOL):
                ref_aurc = aurc
                stale = 0
            elif c_val >= BASELINE_C:
                stale += 1

            worsened = aurc >= best_aurc * (1.0 + WORSEN_TOL)
            stagnated = stale >= PATIENCE

            if worsened or stagnated:
                skipped = (len(C_VALUES) - (c_idx + 1)) * n_folds
                if skipped > 0:
                    pbar.total -= skipped
                    pbar.refresh()
                break
            

def main(
    dataset: Dataset,
    folds: list[tuple[np.ndarray, np.ndarray]],
    eval_slice: np.ndarray | slice,
    short_name: str,
    seed: int,
    exp_name: str,
) -> None:
    existing_aurcs = _load_existing_aurcs(exp_name, short_name, seed)
    y_all = np.asarray(dataset["label"], dtype=np.int32)

    rep_name = "text_clean"
    is_lower = False
    texts = [
        get_text_clean(t)
        for batch in dataset.select_columns(["text"]).iter(batch_size=10_000)
        for t in batch["text"]
    ]

    base_settings = {
        "dataset": short_name,
        "seed": seed,
        "text_representation": rep_name,
        "lowercase": is_lower,
    }

    fold_matrices = []
    for train_idx, val_idx in folds:
        train_texts = [texts[i] for i in train_idx]
        val_texts = [texts[i] for i in val_idx]

        vocab = build_pruned_vocabulary(
            train_texts,
            lowercase=is_lower,
        )
        vectorizer = CountVectorizer(
            ngram_range=(1, 3),
            lowercase=is_lower,
            vocabulary=vocab,
            dtype=np.int32,
        )
        X_train = vectorizer.transform(train_texts)
        X_val = vectorizer.transform(val_texts)
        fold_matrices.append((X_train, X_val, train_idx, val_idx))
        del train_texts, val_texts, vocab, vectorizer

    del texts
    _release_memory()

    total_iters = len(folds) * 2 * len(MODEL_REGISTRY) * len(C_VALUES)

    with tqdm(total=total_iters, desc=exp_name, ncols=120) as pbar:
        # --- BoW Phase ---
        _run_phase(
            feat="BoW",
            fold_matrices=fold_matrices,
            y_all=y_all,
            eval_slice=eval_slice,
            base_settings=base_settings,
            exp_name=exp_name,
            existing_aurcs=existing_aurcs,
            pbar=pbar,
        )

        # --- TF-IDF Phase ---
        for i in range(len(fold_matrices)):
            X_train, X_val, train_idx, val_idx = fold_matrices[i]
            fold_matrices[i] = None
            tfidf = TfidfTransformer()
            X_train_tfidf = tfidf.fit_transform(X_train)
            del X_train
            X_val_tfidf = tfidf.transform(X_val)
            del X_val, tfidf
            fold_matrices[i] = (X_train_tfidf, X_val_tfidf, train_idx, val_idx)
        _release_memory()

        _run_phase(
            feat="TF-IDF",
            fold_matrices=fold_matrices,
            y_all=y_all,
            eval_slice=eval_slice,
            base_settings=base_settings,
            exp_name=exp_name,
            existing_aurcs=existing_aurcs,
            pbar=pbar,
        )

    del fold_matrices
    _release_memory()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"]
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_splits", type=int, default=5)
    args = parser.parse_args()

    n_splits = args.n_splits
    dataset, folds = load_cv_splits(
        short_name=args.short_name, seed=args.seed, n_splits=n_splits
    )
    eval_slice = folds[0][1] if n_splits == 1 else slice(None)
    exp_name = f"cv{n_splits}"

    main(
        dataset=dataset,
        folds=folds,
        eval_slice=eval_slice,
        short_name=args.short_name,
        seed=args.seed,
        exp_name=f"{args.short_name}/{exp_name}/regularization",
    )