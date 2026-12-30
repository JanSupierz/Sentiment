import argparse
import re
import time

import contractions
from nltk.tokenize import NLTKWordTokenizer

from src.utils.preprocessing import (
    _ensure_nltk_resources,
    _get_sent_tokenizer,
    get_text_clean,
)
from src.utils.splits import load_test_fold


class FastNLTKWordTokenizer:
    """Drop-in, bit-exact accelerated wrapper around NLTKWordTokenizer."""

    _CONTRACTIONS_GUARD = re.compile(
        r"(?i)cannot|d'ye|gimme|gonna|gotta|lemme|more'n|wanna|'tis|'twas"
    )
    _SYM_TRANS = str.maketrans({c: f" {c} " for c in ";@#$%&"})
    _QMARK_TRANS = str.maketrans({"?": " ? ", "!": " ! "})
    _PARENS_TRANS = str.maketrans({c: f" {c} " for c in "][(){}<>"})

    def __init__(self) -> None:
        base = NLTKWordTokenizer()
        self._starting_quotes = base.STARTING_QUOTES
        self._ending_quotes = base.ENDING_QUOTES
        self._contractions2 = base.CONTRACTIONS2
        self._contractions3 = base.CONTRACTIONS3

        # Dynamiczne mapowanie reguł PUNCTUATION (niezależne od wersji NLTK)
        self._punc_steps = []
        for regexp, sub in base.PUNCTUATION:
            pat = regexp.pattern
            if pat == r"\.\.\." and sub == r" ... ":
                self._punc_steps.append(("replace", "...", " ... "))
            elif pat == r"[;@#$%&]" and sub == r" \g<0> ":
                self._punc_steps.append(("translate", self._SYM_TRANS, None))
            elif pat == r"[?!]" and sub == r" \g<0> ":
                self._punc_steps.append(("guard_trans", ("?", "!"), self._QMARK_TRANS))
            elif pat.startswith(r"([:,])"):
                self._punc_steps.append(("guard_any", (",", ":"), (regexp, sub)))
            elif r"(\.)" in pat:
                self._punc_steps.append(("guard_in", ".", (regexp, sub)))
            elif pat == r"([^'])' ":
                self._punc_steps.append(("guard_in", "'", (regexp, sub)))
            else:
                self._punc_steps.append(("sub", regexp, sub))

    def tokenize(self, text: str) -> list[str]:
        is_ascii = text.isascii()

        # 1. STARTING_QUOTES
        if '"' in text or "'" in text or "`" in text or not is_ascii:
            for regexp, substitution in self._starting_quotes:
                text = regexp.sub(substitution, text)

        # 2. PUNCTUATION
        for kind, a, b in self._punc_steps:
            if kind == "replace":
                if a in text:
                    text = text.replace(a, b)
            elif kind == "translate":
                text = text.translate(a)
            elif kind == "guard_trans":
                if a[0] in text or a[1] in text:
                    text = text.translate(b)
            elif kind == "guard_any":
                if a[0] in text or a[1] in text:
                    text = b[0].sub(b[1], text)
            elif kind == "guard_in":
                if a in text:
                    text = b[0].sub(b[1], text)
            else:
                text = a.sub(b, text)

        # 3. PARENS_BRACKETS (w C)
        text = text.translate(self._PARENS_TRANS)

        # 4. DOUBLE_DASHES (w C)
        if "--" in text:
            text = text.replace("--", " -- ")

        # 5. Padding + ENDING_QUOTES
        text = " " + text + " "
        if "'" in text or '"' in text or not is_ascii:
            for regexp, substitution in self._ending_quotes:
                text = regexp.sub(substitution, text)

        # 6. CONTRACTIONS2 + CONTRACTIONS3
        if self._CONTRACTIONS_GUARD.search(text):
            for regexp in self._contractions2:
                text = regexp.sub(r" \1 \2 ", text)
            for regexp in self._contractions3:
                text = regexp.sub(r" \1 \2 ", text)

        return text.split()


def main(short_name: str, n_docs: int) -> None:
    _ensure_nltk_resources()
    dataset, folds = load_test_fold(short_name=short_name)
    test_idx = folds[0][1][:n_docs]
    raw_texts = [dataset["text"][i] for i in test_idx]

    sent_tok = _get_sent_tokenizer()
    orig_tok = NLTKWordTokenizer()
    fast_tok = FastNLTKWordTokenizer()

    # Przygotuj zdania raz (poza pomiarem)
    all_sents = [
        sent
        for t in raw_texts
        for sent in sent_tok.tokenize(contractions.fix(get_text_clean(t)))
    ]

    # Warm-up
    _ = orig_tok.tokenize("It's a warm-up sentence.")
    _ = fast_tok.tokenize("It's a warm-up sentence.")

    t0 = time.perf_counter()
    orig_out = [orig_tok.tokenize(s) for s in all_sents]
    t1 = time.perf_counter()
    fast_out = [fast_tok.tokenize(s) for s in all_sents]
    t2 = time.perf_counter()

    mismatches = 0
    for i, (a, b) in enumerate(zip(orig_out, fast_out)):
        if a != b:
            mismatches += 1
            if mismatches <= 5:
                print(
                    f"[MISMATCH #{i}] sent={all_sents[i]!r}\n"
                    f"  orig={a}\n  fast={b}"
                )

    dt_orig = t1 - t0
    dt_fast = t2 - t1
    print(f"Sentences tested: {len(all_sents):,} (from {len(raw_texts):,} docs)")
    print(f"Mismatches:       {mismatches}")
    print(f"NLTKWordTokenizer:     {dt_orig:.3f} s")
    print(
        f"FastNLTKWordTokenizer: {dt_fast:.3f} s  ({dt_orig / dt_fast:.2f}x speedup)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--short_name", default="imdb", choices=["imdb", "rt", "yelp"]
    )
    parser.add_argument("--n_docs", type=int, default=25000)
    args = parser.parse_args()
    main(args.short_name, args.n_docs)