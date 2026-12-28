from typing import List

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


class SentimentFeatures:
    """
    Compute Dirichlet-smoothed log-odds ratios and Z-scores (Monroe et al., 2008).
    Positive Z-scores indicate class 1; negative Z-scores indicate class 0.
    """

    def __init__(self):
        self.zscores = None          # DataFrame: columns ["feature", "zscore"]
        self.feature_list = None     # list of feature IDs (columns)

    def fit(self, X: csr_matrix, y: List[int]):
        _, n_features = X.shape
        self.feature_list = list(range(n_features))

        y_arr = np.asarray(y)
        mask_1 = y_arr == 1

        counts_1 = np.asarray(X[mask_1].sum(axis=0)).ravel().astype(float)
        counts_0 = np.asarray(X[~mask_1].sum(axis=0)).ravel().astype(float)

        alpha = counts_1 + counts_0
        alpha_0 = alpha.sum()
        n_1 = counts_1.sum()
        n_0 = counts_0.sum()

        z_scores = np.zeros(n_features, dtype=float)
        valid = alpha > 0

        num_1 = counts_1[valid] + alpha[valid]
        num_0 = counts_0[valid] + alpha[valid]
        den_1 = (n_1 + alpha_0) - num_1
        den_0 = (n_0 + alpha_0) - num_0

        log_odds_ratio = np.log(num_1 / den_1) - np.log(num_0 / den_0)
        z_scores[valid] = log_odds_ratio / np.sqrt(1.0 / num_1 + 1.0 / num_0)

        self.zscores = pd.DataFrame({
            "feature": self.feature_list,
            "zscore": z_scores,
        })
        return self

    def filter_by_zscore(self, threshold: float) -> list[int]:
        """
        Return sorted list of feature IDs with |Z-score| >= threshold.
        """
        if threshold <= 0:
            return list(self.feature_list)

        z1 = self.zscores["zscore"].to_numpy()
        mask = np.abs(z1) >= threshold
        return [self.feature_list[i] for i in np.flatnonzero(mask)]