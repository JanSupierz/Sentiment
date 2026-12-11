import os
import argparse
from datasets import DatasetDict, load_dataset

def download_dataset(set_name: str, short_name: str):

    PATH = f"datasets/{short_name}"

    if os.path.exists(PATH):
        print(f"{short_name} already in cache...")
        return

    ds = load_dataset(set_name)
    wanted = [s for s in ["train", "validation", "test"] if s in ds]
    DatasetDict({s: ds[s] for s in wanted}).save_to_disk(PATH)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--short_name", type=str, choices=["imdb", "rt", "yelp"], required=True)
    args = parser.parse_args()

    DATASET_MAP = {
        "imdb": "stanfordnlp/imdb",
        "rt": "cornell-movie-review-data/rotten_tomatoes",
        "yelp": "fancyzhx/yelp_polarity",
    }

    ds_name = DATASET_MAP[args.short_name]

    download_dataset(ds_name, args.short_name)