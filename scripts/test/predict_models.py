import argparse
import gc
from pathlib import Path

import joblib
import numpy as np
import torch
from tqdm.auto import tqdm

from src.features.vectorizer import apply_vectorizer
from src.models.base_model import BaseModel
from src.models.deep import BERTClassifier
from src.utils.artifacts import (
    find_matching_bert_runs,
    get_feature_name,
    get_z_pruning,
    is_frozen_custom_run,
    iter_model_files,
    load_settings,
    matches_run,
    model_key_from_stem,
)
from src.utils.cascade import (
    apply_cascade,
    get_cascade_threshold,
    load_cascade_config,
)
from src.utils.constants import (
    BERT_EXP,
    CASCADE_EXP,
    CASED_EXP,
    CUSTOM_EXP,
    FROZEN_TOKEN_TYPE,
    FROZEN_Z,
)
from src.utils.paths import RESULTS_DIR
from src.utils.preprocessing import (
    get_or_build_tokens,
    get_text_clean,
    get_text_expanded,
)
from src.utils.splits import load_test_fold

TEXT_REPRESENTATIONS = {
    "text_clean": get_text_clean,
    "text_expanded": get_text_expanded,
}


def predict_cased_models(
    dataset,
    test_idx: np.ndarray,
    y_test: np.ndarray,
    short_name: str,
    seed: int,
    models_root: Path,
) -> None:
    model_dir = models_root / CASED_EXP
    model_files = iter_model_files(model_dir)

    raw_texts = dataset["text"]
    text_cache: dict[str, list[str]] = {}
    exp_name = f"{short_name}/test/{CASED_EXP}"

    for model_path in tqdm(
        model_files, desc="Predict cased_vs_uncased", ncols=95
    ):
        settings = load_settings(model_path.with_suffix(".json"))
        if not matches_run(settings, short_name, seed):
            continue

        rep = settings.get("text_representation")
        if rep not in TEXT_REPRESENTATIONS:
            continue

        if rep not in text_cache:
            text_fn = TEXT_REPRESENTATIONS[rep]
            text_cache[rep] = [text_fn(raw_texts[i]) for i in test_idx]

        clf = BaseModel.load(model_path)
        pipe = joblib.load(model_dir / f"{model_path.stem}_pipeline.joblib")

        X_test = pipe["vectorizer"].transform(text_cache[rep])
        if pipe["tfidf"] is not None:
            X_test = pipe["tfidf"].transform(X_test)

        clf.evaluate(X_test, y_test, name=exp_name)
        del clf, pipe, X_test


def predict_custom_models(
    dataset,
    test_idx: np.ndarray,
    y_test: np.ndarray,
    short_name: str,
    seed: int,
    models_root: Path,
) -> dict[tuple[str, str], tuple[np.ndarray, dict]]:
    model_dir = models_root / CUSTOM_EXP
    model_files = iter_model_files(model_dir)

    raw_texts = list(dataset["text"])
    token_reps = get_or_build_tokens(
        short_name=short_name,
        texts=raw_texts,
        split_name="test",
        token_types=[FROZEN_TOKEN_TYPE],
    )
    del raw_texts

    exp_name = f"{short_name}/test/{CUSTOM_EXP}"
    token_cache: dict[str, list[list[str]]] = {}
    frozen_runs: dict[tuple[str, str], tuple[np.ndarray, dict]] = {}

    for model_path in tqdm(model_files, desc="Predict custom", ncols=95):
        settings = load_settings(model_path.with_suffix(".json"))
        if not matches_run(settings, short_name, seed):
            continue

        tok_type = settings["token_type"]
        if tok_type not in token_cache:
            token_cache[tok_type] = [token_reps[tok_type][i] for i in test_idx]

        clf = BaseModel.load(model_path)
        pipe = joblib.load(model_dir / f"{model_path.stem}_pipeline.joblib")

        X_test = apply_vectorizer(token_cache[tok_type], pipe["vectorizer"])
        X_test = X_test[:, pipe["z_keep_indices"]]
        if pipe["tfidf"] is not None:
            X_test = pipe["tfidf"].transform(X_test)

        probs = clf.predict_proba(X_test)
        clf.save_evaluation(y_test, probs, name=exp_name)

        model_name = model_key_from_stem(model_path.stem)
        feat = get_feature_name(settings)
        z_val = get_z_pruning(settings)
        if is_frozen_custom_run(model_name, feat, tok_type, z_val):
            frozen_runs[(model_name, feat)] = (probs, settings)

        del clf, pipe, X_test

    return frozen_runs


def predict_bert_models(
    dataset,
    test_idx: np.ndarray,
    y_test: np.ndarray,
    short_name: str,
    seed: int,
    models_root: Path,
    batch_size: int = 16,
) -> np.ndarray | None:
    matched_runs = find_matching_bert_runs(models_root, short_name, seed)
    X_test = [get_text_clean(dataset["text"][i]) for i in test_idx]
    exp_name = f"{short_name}/test/{BERT_EXP}"
    last_probs: np.ndarray | None = None

    for run_dir, settings in matched_runs:
        model = BERTClassifier(
            model_name=str(run_dir),
            max_len=int(settings.get("max_len", 512)),
            name="bert",
            settings=settings,
        )
        probs = model.predict_proba(X_test, batch_size=batch_size)
        model.save_evaluation(y_test, probs, name=exp_name)
        last_probs = probs

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return last_probs


def save_cascade_test_predictions(
    short_name: str,
    seed: int,
    y_test: np.ndarray,
    classical_runs: dict[tuple[str, str], tuple[np.ndarray, dict]],
    bert_probs: np.ndarray,
    modes: list[str],
) -> None:
    cascade_cfg = load_cascade_config(short_name)
    exp_name = f"{short_name}/test/{CASCADE_EXP}"

    for mode in modes:
        for (model_key, feat_key), (base_probs, base_settings) in sorted(
            classical_runs.items()
        ):
            c_thr = get_cascade_threshold(
                cascade_cfg, model_key, feat_key, mode, short_name=short_name
            )
            casc_probs, delegated_ratio = apply_cascade(
                base_probs, bert_probs, c_thr
            )

            clf = BaseModel(
                name="cascade",
                settings={
                    "dataset": short_name,
                    "seed": seed,
                    "base_model": model_key,
                    "features": feat_key,
                    "token_type": base_settings.get("token_type"),
                    "Z-pruning": get_z_pruning(base_settings),
                    "C": base_settings.get("C"),
                    "mode": mode,
                    "certainty_threshold": round(c_thr, 6),
                    "delegated_ratio": round(delegated_ratio, 4),
                },
            )
            clf.save_evaluation(y_test, casc_probs, name=exp_name)

    print(f"Saved cascade TEST evaluations to: {RESULTS_DIR / exp_name}")


def main(
    short_name: str,
    seed: int,
    groups: list[str],
    bert_batch_size: int = 16,
    cascade_modes: list[str] | None = None,
) -> None:
    dataset, folds = load_test_fold(short_name=short_name)
    test_idx = folds[0][1]
    y_test = np.asarray(dataset["label"], dtype=np.int32)[test_idx]

    models_root = RESULTS_DIR / short_name / "test" / "models"
    classical_runs: dict[tuple[str, str], tuple[np.ndarray, dict]] = {}
    bert_probs: np.ndarray | None = None

    if "cased" in groups:
        predict_cased_models(
            dataset, test_idx, y_test, short_name, seed, models_root
        )
    if "custom" in groups:
        classical_runs = predict_custom_models(
            dataset, test_idx, y_test, short_name, seed, models_root
        )
    if "bert" in groups:
        bert_probs = predict_bert_models(
            dataset,
            test_idx,
            y_test,
            short_name,
            seed,
            models_root,
            batch_size=bert_batch_size,
        )

    if "cascade" in groups:
        if not classical_runs:
            classical_runs = predict_custom_models(
                dataset, test_idx, y_test, short_name, seed, models_root
            )
        if not classical_runs:
            raise RuntimeError(
                f"No frozen custom (Z={FROZEN_Z:g}) predictions produced "
                f"for {short_name}, seed={seed}."
            )
        if bert_probs is None:
            bert_probs = predict_bert_models(
                dataset,
                test_idx,
                y_test,
                short_name,
                seed,
                models_root,
                batch_size=bert_batch_size,
            )
        if bert_probs is None:
            raise RuntimeError(
                f"No BERT predictions produced for {short_name}, seed={seed}."
            )
        save_cascade_test_predictions(
            short_name=short_name,
            seed=seed,
            y_test=y_test,
            classical_runs=classical_runs,
            bert_probs=bert_probs,
            modes=cascade_modes or ["one_se", "max_acc"],
        )

    print(f"Saved test predictions to: {RESULTS_DIR / short_name / 'test'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"]
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--groups",
        nargs="+",
        default=["cased", "custom", "bert", "cascade"],
        choices=["cased", "custom", "bert", "cascade"],
    )
    parser.add_argument("--bert_batch_size", type=int, default=16)
    parser.add_argument(
        "--cascade_modes",
        nargs="+",
        default=["one_se", "max_acc"],
        choices=["one_se", "max_acc"],
    )
    args = parser.parse_args()

    main(
        short_name=args.short_name,
        seed=args.seed,
        groups=args.groups,
        bert_batch_size=args.bert_batch_size,
        cascade_modes=args.cascade_modes,
    )