import argparse
import time

import contractions

from src.utils.preprocessing import (
    _ensure_nltk_resources,
    _get_sent_tokenizer,
    _get_word_tokenizer,
    get_text_clean,
)
from src.utils.splits import load_test_fold


def main(short_name: str, n_docs: int) -> None:
    _ensure_nltk_resources()
    dataset, folds = load_test_fold(short_name=short_name)
    test_idx = folds[0][1][:n_docs]
    raw_texts = [dataset["text"][i] for i in test_idx]

    sent_tok = _get_sent_tokenizer()
    word_tok = _get_word_tokenizer()

    # Warm-up (ładowanie zasobów poza pomiarem)
    _ = word_tok.tokenize(sent_tok.tokenize(contractions.fix(get_text_clean("It's a test.")))[0])

    # 1. get_text_clean
    t0 = time.perf_counter()
    cleaned = [get_text_clean(t) for t in raw_texts]
    t1 = time.perf_counter()

    # 2. contractions.fix
    expanded = [contractions.fix(t) for t in cleaned]
    t2 = time.perf_counter()

    # 3. PunktTokenizer (podział na zdania)
    sents = [sent_tok.tokenize(t) for t in expanded]
    t3 = time.perf_counter()

    # 4. NLTKWordTokenizer + lower()
    tokens = [
        [tok.lower() for s in doc for tok in word_tok.tokenize(s)]
        for doc in sents
    ]
    t4 = time.perf_counter()

    steps = [
        ("get_text_clean", t1 - t0),
        ("contractions.fix", t2 - t1),
        ("PunktTokenizer", t3 - t2),
        ("NLTKWordTokenizer", t4 - t3),
    ]
    total = t4 - t0

    print(f"=== Preprocessing profile ({short_name.upper()}, n={len(raw_texts)}, 1 worker) ===")
    for name, dt in steps:
        pct = (dt / total) * 100.0
        ms_doc = (dt / len(raw_texts)) * 1000.0
        print(f"{name:<20} {dt:6.3f} s  ({pct:5.1f}%)  | {ms_doc:.3f} ms/doc")
    print("-" * 55)
    print(f"{'TOTAL':<20} {total:6.3f} s  (100.0%)  | {(total / len(raw_texts)) * 1000.0:.3f} ms/doc")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--short_name", default="imdb", choices=["imdb", "rt", "yelp"])
    parser.add_argument("--n_docs", type=int, default=5000)
    args = parser.parse_args()
    main(args.short_name, args.n_docs)