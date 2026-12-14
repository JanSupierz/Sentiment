import argparse
import gc
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.feature_extraction.text import TfidfTransformer

from src.features.vectorizer import build_count_matrix
from src.models.classic import LinearSVMClassifier, LogisticRegressionClassifier
from src.models.deep import BERTClassifier
from src.preprocessing.splits import load_cv_splits
from src.preprocessing.utils import get_or_build_tokens, get_text_clean
from src.utils.paths import PROJECT_ROOT, RESULTS_DIR


def save_bert(model: BERTClassifier, save_dir: Path) -> None:
    model.save(str(save_dir))
    meta = {
        "name": model.name,
        "max_len": model.max_len,
        "head_len": model.head_len,
        "settings": model.settings,
    }
    with open(save_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)


def load_bert(load_dir: str | Path) -> BERTClassifier:
    load_dir = Path(load_dir)
    with open(load_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return BERTClassifier(
        model_name=str(load_dir),
        max_len=meta["max_len"],
        head_len=meta["head_len"],
        name=meta["name"],
        settings=meta["settings"],
    )


def train_bert(texts: list[str], y: np.ndarray, bert_cfg: dict, name: str, settings: dict) -> BERTClassifier:
    model = BERTClassifier(
        model_name=bert_cfg["model_name"],
        max_len=bert_cfg["max_len"],
        name=name,
        settings=settings,
    )
    model.train(
        texts,
        y,
        epochs=bert_cfg["epochs"],
        batch_size=bert_cfg["batch_size"],
        lr=float(bert_cfg["learning_rate"]),
        patience=bert_cfg["patience"],
        warmup_ratio=float(bert_cfg["warmup_ratio"]),
        gradient_accumulation_steps=bert_cfg["gradient_accumulation_steps"],
    )
    return model


def free_gpu(model) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_classic_features(short_name: str, texts: list[str], settings: dict):
    """Buduje macierz cech na całym dev zgodnie z settings zwycięskiego modelu."""
    reps = get_or_build_tokens(short_name, texts, split_name="dev")

    # Dopasuj klucz reprezentacji tokenów i nazwy cech do swojego settings/*.json
    token_key = settings.get("tokens_key", "tokens_lower")
    tokens = reps[token_key]

    X_bow, vec = build_count_matrix(tokens)
    artifacts = {"token_key": token_key, "vectorizer": vec, "tfidf": None}

    feat_type = str(settings.get("features", "tfidf")).lower()
    if "tfidf" in feat_type or "tf-idf" in feat_type:
        tfidf = TfidfTransformer()
        X = tfidf.fit_transform(X_bow)
        artifacts["tfidf"] = tfidf
        return X, artifacts

    return X_bow, artifacts


def main(
    short_name: str,
    seed: int,
    n_splits: int,
    experiments: list[str],
    threshold_mode: str = "one_se",
    config_path: str = "configs/config.yaml",
) -> None:
    with open(PROJECT_ROOT / config_path, "r") as f:
        cfg = yaml.safe_load(f)

    cv_dir = RESULTS_DIR / f"cv{n_splits}"
    exp_tag = "_".join(experiments)
    with open(cv_dir / "cascade" / short_name / exp_tag / "best_params.yaml", "r") as f:
        best_params = yaml.safe_load(f)

    # 1. Wczytanie routingu (OOF z CV -> dokładne ~16% delegowanych próbek bez wycieku)
    base_model_id = best_params["base_model"]
    base_settings = best_params["settings"]
    exp_name, stem = base_model_id.split("/", 1)
    base_oof_probs = pd.read_csv(cv_dir / exp_name / "raw_predictions" / f"{stem}.csv")["probability"].to_numpy(dtype=float)

    cutoff = float(best_params["cascade"][threshold_mode]["certainty_threshold"])
    delegated_mask = ~((base_oof_probs >= cutoff) | (base_oof_probs <= (1.0 - cutoff)))

    dev_ds, _ = load_cv_splits(short_name=short_name, seed=seed, n_splits=n_splits)
    raw_texts = list(dev_ds["text"])
    clean_texts = [get_text_clean(t) for t in raw_texts]
    y_dev = np.asarray(dev_ds["label"], dtype=np.int32)

    save_dir = PROJECT_ROOT / "models" / "final" / short_name / exp_tag / threshold_mode
    save_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # MODEL 1: Najlepszy model klasyczny (SVM / LR) na całym dev
    # ------------------------------------------------------------------
    print(f"\n>>> [1/3] Training base model ({base_model_id}) on FULL dev (n={len(y_dev)}) <<<")
    X_dev, feat_artifacts = build_classic_features(short_name, raw_texts, base_settings)

    ModelCls = LinearSVMClassifier if "svm" in base_model_id.lower() else LogisticRegressionClassifier
    base_model = ModelCls(settings=base_settings)
    base_model.train(X_dev, y_dev)

    base_model.save(save_dir / "base_model")
    joblib.dump(feat_artifacts, save_dir / "vectorizer.joblib")
    print(f"Saved base model & vectorizer -> {save_dir}")

    # ------------------------------------------------------------------
    # MODEL 2: BERT Specjalista tylko na delegowanych (~16%) z dev
    # ------------------------------------------------------------------
    hard_idx = np.where(delegated_mask)[0]
    spec_cfg = cfg["bert"].get("specialist", cfg["bert"]["basic"])
    spec_settings = {
        "dataset": short_name,
        "seed": seed,
        "base_model": base_model_id,
        "threshold_mode": threshold_mode,
        "certainty_threshold": cutoff,
        "delegated_count": int(len(hard_idx)),
        "delegated_ratio": round(float(delegated_mask.mean()), 4),
        **spec_cfg,
    }

    print(
        f"\n>>> [2/3] Training Specialist BERT on delegated dev "
        f"(n={len(hard_idx)}/{len(y_dev)}, {delegated_mask.mean():.2%}) <<<"
    )
    bert_spec = train_bert(
        [clean_texts[i] for i in hard_idx],
        y_dev[hard_idx],
        spec_cfg,
        name="bert_specialist",
        settings=spec_settings,
    )
    save_bert(bert_spec, save_dir / "bert_specialist")
    print(f"Saved Specialist BERT -> {save_dir / 'bert_specialist'}")
    free_gpu(bert_spec)

    # ------------------------------------------------------------------
    # MODEL 3: Pełny BERT na całym dev
    # ------------------------------------------------------------------
    basic_cfg = cfg["bert"]["basic"]
    full_settings = {
        "dataset": short_name,
        "seed": seed,
        **basic_cfg,
    }

    print(f"\n>>> [3/3] Training Full BERT on FULL dev (n={len(y_dev)}) <<<")
    bert_full = train_bert(
        clean_texts,
        y_dev,
        basic_cfg,
        name="bert_full",
        settings=full_settings,
    )
    save_bert(bert_full, save_dir / "bert_full")
    print(f"Saved Full BERT -> {save_dir / 'bert_full'}")
    free_gpu(bert_full)

    # Zapis wspólnej konfiguracji kaskady pod późniejsze testy na zbiorze test
    cascade_meta = {
        "dataset": short_name,
        "seed": seed,
        "n_splits": n_splits,
        "base_model": base_model_id,
        "threshold_mode": threshold_mode,
        "certainty_threshold": cutoff,
        "delegated_ratio_dev_oof": round(float(delegated_mask.mean()), 4),
        "base_settings": base_settings,
    }
    with open(save_dir / "cascade_meta.json", "w", encoding="utf-8") as f:
        json.dump(cascade_meta, f, indent=2, default=str)

    print(f"\nDONE. All 3 models saved to: {save_dir}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--experiments", nargs="+", required=True)
    parser.add_argument("--threshold_mode", type=str, default="one_se", choices=["one_se", "max_acc"])
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    main(args.short_name, args.seed, args.n_splits, args.experiments, args.threshold_mode, args.config)