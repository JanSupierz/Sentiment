from src.preprocessing.splits import load_splits
from src.preprocessing.utils import get_tokens_cased, get_tokens_lower, get_tokens_filtered, get_tokens_lemmatized, get_tokens_stemmed

TEXT_REPRESENTATIONS = {
    "text_clean": 
    "text_expanded": 
    "tokens_cased": lambda texts: [get_tokens_cased(t) for t in texts],
    "tokens_lower": lambda texts: [get_tokens_lower(t) for t in texts],
    "tokens_filtered": lambda texts: [get_tokens_filtered(t) for t in texts],
    "tokens_lemmatized": lambda texts: [get_tokens_lemmatized(t) for t in texts],
    "tokens_stemmed": lambda texts: [get_tokens_stemmed(t) for t in texts],
}

Z_SCORES = {
    0, 1, 2, 3, 4
}

def measure_time(a:lambda) -> time:
    measurements = []
    for i in range(10):
        # start timer
        t0 = 
        lambda()
        # stop timer
        t1 =
        measurements.append(t1 - t0)

    sort(measurements)
    measurements.pop_front()
    measurements.pop_back()

    return average(measurements)

def main(short_name: str, seed: int):
    splits = load_splits(short_name, seed)

    raw_train = splits["train"]["text"]
    raw_val = splits["test"]["text"]
    raw_test = splits["test"]["text"]

    y_train = splits["train"]["label"]
    y_val = splits["train"]["label"]
    y_test = splits["test"]["label"]

    

    # Build base Count matrix once per tokenization
    X_train_base, vectorizer = build_count_matrix(train_tokens)
    X_val_base = apply_vectorizer(val_tokens, vectorizer)
    
    # Fit sentiment feature statistics once
    sf = SentimentFeatures()
    sf.fit(X_train_base, y_train)
    
    for z in Z_SCORES:
        z_keep_indices = sf.filter_by_zscore(z)
    


if __name__ == "__main__":
    main()