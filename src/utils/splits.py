import numpy as np
from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk
from sklearn.model_selection import StratifiedKFold

def load_splits(short_name: str, seed: int) -> DatasetDict:
    ds = load_from_disk(f"datasets/{short_name}")

    if "validation" in ds:
        return DatasetDict({
            "train": ds["train"],
            "val": ds["validation"],
            "test": ds["test"],
        })

    split = ds["train"].train_test_split(
        test_size=0.2,
        stratify_by_column="label",
        seed=seed,
    )

    return DatasetDict({
        "train": split["train"],
        "val": split["test"],
        "test": ds["test"],
    })

def load_cv_splits(
    short_name: str,
    seed: int,
    n_splits: int = 5,
) -> tuple[Dataset, list[tuple[np.ndarray, np.ndarray]]]:
    ds = load_from_disk(f"datasets/{short_name}")

    if "validation" in ds:
        dev_ds = concatenate_datasets([ds["train"], ds["validation"]])
    else:
        dev_ds = ds["train"]

    y = np.asarray(dev_ds["label"])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(np.zeros(len(y)), y))
    return dev_ds, folds

def load_test_fold(
    short_name: str,
) -> tuple[Dataset, list[tuple[np.ndarray, np.ndarray]]]:
    ds = load_from_disk(f"datasets/{short_name}")

    if "validation" in ds:
        dev_ds = concatenate_datasets([ds["train"], ds["validation"]])
    else:
        dev_ds = ds["train"]

    test_ds = ds["test"]
    all_ds = concatenate_datasets([dev_ds, test_ds])

    n_train = len(dev_ds)
    n_total = len(all_ds)

    train_idx = np.arange(0, n_train)
    test_idx = np.arange(n_train, n_total)

    return all_ds, [(train_idx, test_idx)]