from joblib import parallel_config
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from src.models.base_model import BaseModel
from sklearn.svm import SVC


class LinearSVMClassifier(BaseModel):

    def __init__(self, settings: dict | None = None):
        super().__init__("linear_svm", settings=settings)
        self.n_jobs = 5
        self.base_model = LinearSVC(C=settings["C"], max_iter=10000, random_state=settings["seed"])
        self.model = CalibratedClassifierCV(self.base_model, n_jobs=self.n_jobs)

    def train(self, X, y):
        with parallel_config(backend="threading", n_jobs=self.n_jobs):
            self.model.fit(X, y)

    def predict_proba(self, X):
        # Returning probability for the positive class (index 1)
        return self.model.predict_proba(X)[:, 1]


class RbfSVMClassifier(BaseModel):

    def __init__(self, gamma='scale', max_iter=10000, settings: dict | None = None):
        super().__init__("rbf_svm", settings=settings)
        self.n_jobs = 5
        self.svm = SVC(C=settings["C"], kernel='rbf', gamma=gamma, probability=False, random_state=settings["seed"], verbose=True, max_iter=max_iter)
        self.model = CalibratedClassifierCV(self.svm, n_jobs=self.n_jobs)

    def train(self, X, y):
        with parallel_config(backend="threading", n_jobs=self.n_jobs):
            self.model.fit(X, y)

    def predict_proba(self, X):
        # Returning probability for the positive class (index 1)
        return self.model.predict_proba(X)[:, 1]


class LogisticRegressionClassifier(BaseModel):

    def __init__(self, settings: dict | None = None):
        super().__init__("lr", settings = settings)
        self.n_jobs = 5
        self.lr = LogisticRegression(C=settings["C"], max_iter=1000, solver='lbfgs', random_state=settings["seed"])
        self.model = CalibratedClassifierCV(self.lr, n_jobs=self.n_jobs)

    def train(self, X, y):
        with parallel_config(backend="threading", n_jobs=self.n_jobs):
            self.model.fit(X, y)

    def predict_proba(self, X):
        # Returning probability for the positive class (index 1)
        return self.model.predict_proba(X)[:, 1]