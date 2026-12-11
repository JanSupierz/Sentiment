from datasets import DatasetDict, load_from_disk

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