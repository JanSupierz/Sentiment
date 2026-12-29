import argparse
import gc
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from tqdm.auto import tqdm
import yaml

from src.features.vectorizer import apply_vectorizer
from src.models.base_model import BaseModel
from src.models.deep import BERTClassifier
from src.utils.splits import load_test_fold
from src.utils.preprocessing import (
    get_or_build_tokens,
    get_text_clean,
    get_text_expanded,
)
from src.utils.paths import PROJECT_ROOT, RESULTS_DIR

TEXT_REPRESENTATIONS = {
    "text_clean": get_text_clean,
    "text_expanded": get_text_expanded,
}

ALLOWED_FAMILIES = {
    ("linear_svm", "cTF-IDF"),
    ("linear_svm", "cBoW"),
    ("lr", "cTF-IDF"),
    ("lr", "cBoW"),
}

MODE_TO_YAML_KEY = {
    "max_acc": "threshold_max",
    "one_se": "threshold_one_se",
}

FROZEN_TOKEN_TYPE = "tokens_lower"
FROZEN_Z = 1.0


def _matches_run(settings: dict, short_name: str, seed: int) -> bool:
    return (
        settings.get("dataset") == short_name
        and int(settings.get("seed", -1)) == seed
    )


def load_cascade_config_yaml(short_name: str) -> dict:
    """Load frozen certainty thresholds from configs/{short_name}/cascade.yaml."""
    config_path = PROJECT_ROOT / "configs" / short_name / "cascade.yaml"
    if not config_path.exists():
        raise FileNotFoundError(
            f"Missing cascade config: {config_path}. Run cascade optimization first."
        )
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_cascade(
    base_probs: np.ndarray,
    bert_probs: np.ndarray,
    certainty_threshold: float,
) -> tuple[np.ndarray, float]:
    """Combine classical and BERT probabilities using a fixed certainty cutoff."""
    certainty = np.maximum(base_probs, 1.0 - base_probs)
    if certainty_threshold >= 1.0:
        certain_mask = np.zeros_like(certainty, dtype=bool)
    else:
        certain_mask = certainty >= certainty_threshold
    casc_probs = np.where(certain_mask, base_probs, bert_probs)
    return casc_probs, float((~certain_mask).mean())


def predict_cased_models(
    dataset,
    test_idx: np.ndarray,
    y_test: np.ndarray,
    short_name: str,
    seed: int,
    models_root: Path,
) -> None:
    model_dir = models_root / "cased_vs_uncased"
    if not model_dir.exists():
        raise FileNotFoundError(f"Missing model directory: {model_dir}")

    model_files = [
        p
        for p in sorted(model_dir.glob("*.joblib"))
        if not p.name.endswith("_pipeline.joblib")
    ]

    raw_texts = dataset["text"]
    text_cache: dict[str, list[str]] = {}
    exp_name = f"{short_name}/test/cased_vs_uncased"

    for model_path in tqdm(
        model_files, desc="Predict cased_vs_uncased", ncols=95
    ):
        with open(model_path.with_suffix(".json"), "r", encoding="utf-8") as f:
            settings = json.load(f)
        if not _matches_run(settings, short_name, seed):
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
    model_dir = models_root / "custom"
    if not model_dir.exists():
        raise FileNotFoundError(f"Missing model directory: {model_dir}")

    model_files = [
        p
        for p in sorted(model_dir.glob("*.joblib"))
        if not p.name.endswith("_pipeline.joblib")
    ]

    raw_texts = list(dataset["text"])
    token_reps = get_or_build_tokens(
        short_name=short_name, texts=raw_texts, split_name="test", token_types=[FROZEN_TOKEN_TYPE],
    )
    del raw_texts

    exp_name = f"{short_name}/test/custom"
    token_cache: dict[str, list[list[str]]] = {}
    frozen_runs: dict[tuple[str, str], tuple[np.ndarray, dict]] = {}

    for model_path in tqdm(model_files, desc="Predict custom", ncols=95):
        with open(model_path.with_suffix(".json"), "r", encoding="utf-8") as f:
            settings = json.load(f)
        if not _matches_run(settings, short_name, seed):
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

        model_name = model_path.stem.rsplit("_", 1)[0]
        feat = settings.get("features", settings.get("variant"))
        z_raw = settings.get("Z-pruning", settings.get("Z-prunning"))
        if (
            tok_type == FROZEN_TOKEN_TYPE
            and z_raw is not None
            and float(z_raw) == FROZEN_Z
            and (model_name, feat) in ALLOWED_FAMILIES
        ):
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
    bert_root = models_root / "bert"
    if not bert_root.exists():
        raise FileNotFoundError(f"Missing BERT directory: {bert_root}")

    X_test = [get_text_clean(dataset["text"][i]) for i in test_idx]
    exp_name = f"{short_name}/test/bert"
    last_probs: np.ndarray | None = None

    for run_dir in sorted(p for p in bert_root.iterdir() if p.is_dir()):
        settings_path = run_dir / "settings.json"
        if not settings_path.exists():
            continue
        with open(settings_path, "r", encoding="utf-8") as f:
            settings = json.load(f)
        if not _matches_run(settings, short_name, seed):
            continue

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
    cascade_cfg = load_cascade_config_yaml(short_name)
    exp_name = f"{short_name}/test/cascade"

    for mode in modes:
        yaml_key = MODE_TO_YAML_KEY[mode]
        for (model_key, feat_key), (base_probs, base_settings) in sorted(
            classical_runs.items()
        ):
            feat_cfg = (cascade_cfg.get(model_key) or {}).get(feat_key)
            if not feat_cfg or yaml_key not in feat_cfg:
                raise KeyError(
                    f"Missing '{yaml_key}' for ({model_key}, {feat_key}) "
                    f"in configs/{short_name}/cascade.yaml."
                )

            c_thr = float(feat_cfg[yaml_key])
            casc_probs, delegated_ratio = apply_cascade(
                base_probs, bert_probs, c_thr
            )

            z_val = base_settings.get(
                "Z-pruning", base_settings.get("Z-prunning")
            )
            clf = BaseModel(
                name="cascade",
                settings={
                    "dataset": short_name,
                    "seed": seed,
                    "base_model": model_key,
                    "features": feat_key,
                    "token_type": base_settings.get("token_type"),
                    "Z-pruning": z_val,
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