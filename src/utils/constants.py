from __future__ import annotations

SKLEARN_FAMILIES: list[tuple[str, str, str]] = [
    ("lr", "BoW", "LR / BoW"),
    ("lr", "TF-IDF", "LR / TF-IDF"),
    ("linear_svm", "BoW", "SVM / BoW"),
    ("linear_svm", "TF-IDF", "SVM / TF-IDF"),
]

CUSTOM_FAMILIES: list[tuple[str, str, str]] = [
    ("lr", "cBoW", "LR / cBoW"),
    ("lr", "cTF-IDF", "LR / cTF-IDF"),
    ("linear_svm", "cBoW", "SVM / cBoW"),
    ("linear_svm", "cTF-IDF", "SVM / cTF-IDF"),
]

ALLOWED_CUSTOM_KEYS: set[tuple[str, str]] = {
    (m, f) for m, f, _ in CUSTOM_FAMILIES
}
CUSTOM_FAMILY_LABELS: dict[tuple[str, str], str] = {
    (m, f): label for m, f, label in CUSTOM_FAMILIES
}

FEATURE_TO_BASELINE: dict[str, str] = {
    "cBoW": "BoW",
    "cTF-IDF": "TF-IDF",
}

MODE_TO_YAML_KEY: dict[str, str] = {
    "max_acc": "threshold_max",
    "one_se": "threshold_one_se",
}

MODE_LABELS: dict[str, tuple[str, str]] = {
    "one_se": ("1-SE", "1se"),
    "max_acc": ("Max-Acc", "max_acc"),
}

FROZEN_TOKEN_TYPE = "tokens_lower"
FROZEN_Z = 1.0

CASED_EXP = "cased_vs_uncased"
CUSTOM_EXP = "custom"
BERT_EXP = "bert"
CASCADE_EXP = "cascade"