from joblib import parallel_config
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC

from src.models.base_model import BaseModel


def _effective_n_jobs(
    X,
    default_n_jobs: int = 5,
    nnz_threshold: int = 20_000_000,
    bytes_per_entry: int = 32,
    safety_gb: float = 2.0,
) -> int:
    """Limit concurrent CV folds based on matrix size and available RAM."""
    n_entries = X.nnz if hasattr(X, "nnz") else X.size
    if n_entries < nnz_threshold:
        return default_n_jobs

    avail_gb = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail_gb = int(line.split()[1]) / (1024 * 1024)
                    break
    except OSError:
        return 1

    if avail_gb is None:
        return 1

    per_thread_gb = (n_entries * bytes_per_entry) / (1024**3)
    safe_jobs = int((avail_gb - safety_gb) // per_thread_gb)
    return max(1, min(default_n_jobs, safe_jobs))

class LinearSVMClassifier(BaseModel):

    def __init__(self, settings: dict | None = None):
        super().__init__("linear_svm", settings=settings)
        self.n_jobs = 5
        self.base_model = LinearSVC(
            C=settings["C"], max_iter=10000, random_state=settings["seed"]
        )
        self.model = CalibratedClassifierCV(self.base_model, n_jobs=self.n_jobs)

    def train(self, X, y):
        jobs = _effective_n_jobs(X, self.n_jobs)
        self.model.n_jobs = jobs
        with parallel_config(backend="threading", n_jobs=jobs):
            self.model.fit(X, y)

    def predict_proba(self, X):
        # Returning probability for the positive class (index 1)
        return self.model.predict_proba(X)[:, 1]


class RbfSVMClassifier(BaseModel):

    def __init__(
        self, gamma="scale", max_iter=10000, settings: dict | None = None
    ):
        super().__init__("rbf_svm", settings=settings)
        self.n_jobs = 5
        self.svm = SVC(
            C=settings["C"],
            kernel="rbf",
            gamma=gamma,
            probability=False,
            random_state=settings["seed"],
            verbose=True,
            max_iter=max_iter,
        )
        self.model = CalibratedClassifierCV(self.svm, n_jobs=self.n_jobs)

    def train(self, X, y):
        jobs = _effective_n_jobs(X, self.n_jobs)
        self.model.n_jobs = jobs
        with parallel_config(backend="threading", n_jobs=jobs):
            self.model.fit(X, y)

    def predict_proba(self, X):
        # Returning probability for the positive class (index 1)
        return self.model.predict_proba(X)[:, 1]


class LogisticRegressionClassifier(BaseModel):

    def __init__(self, settings: dict | None = None):
        super().__init__("lr", settings=settings)
        self.n_jobs = 5
        self.lr = LogisticRegression(
            C=settings["C"],
            max_iter=1000,
            solver="lbfgs",
            random_state=settings["seed"],
        )
        self.model = CalibratedClassifierCV(self.lr, n_jobs=self.n_jobs)

    def train(self, X, y):
        jobs = _effective_n_jobs(X, self.n_jobs)
        self.model.n_jobs = jobs
        with parallel_config(backend="threading", n_jobs=jobs):
            self.model.fit(X, y)

    def predict_proba(self, X):
        # Returning probability for the positive class (index 1)
        return self.model.predict_proba(X)[:, 1]