import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from typing import List


class SentimentFeatures:
    """
    Compute log_prob_ratio and Z-scores for each feature
    """

    def __init__(self, alpha: float = 0.01):
        self.alpha = alpha
        self.zscores_per_class = {}   # dict {0: df, 1: df}
        self.concept_list = None      # list of feature IDs (columns)
        self._feature_to_idx = None

    def fit(self, X: csr_matrix, y: List[int]):
        n_docs, n_features = X.shape
        self.concept_list = list(range(n_features))   # column indices are IDs
        self._feature_to_idx = {f: i for i, f in enumerate(self.concept_list)}

        y_arr = np.array(y)
        for cls in [0, 1]:
            mask = (y_arr == cls)
            counts_cls = X[mask].sum(axis=0).A1
            counts_not = X[~mask].sum(axis=0).A1

            p_cls = (counts_cls + self.alpha) / (counts_cls.sum() + self.alpha * n_features)
            p_not = (counts_not + self.alpha) / (counts_not.sum() + self.alpha * n_features)

            log_prob_ratio = np.log(p_cls / p_not)
            z_scores = log_prob_ratio / np.sqrt(1/(counts_cls + self.alpha) + 1/(counts_not + self.alpha))

            self.zscores_per_class[cls] = pd.DataFrame({
                "concept": self.concept_list,
                "zscore": z_scores
            })

        return self

    def filter_by_zscore(self, threshold: float) -> list[int]:
        """
        Return sorted list of concept IDs with Z-score >= threshold for class 0 or class 1.
        """
        if threshold <= 0:
            return list(self.concept_list)

        z0 = self.zscores_per_class[0]["zscore"].to_numpy()
        z1 = self.zscores_per_class[1]["zscore"].to_numpy()
        mask = (z0 >= threshold) | (z1 >= threshold)
        return [self.concept_list[i] for i in np.flatnonzero(mask)]