from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from src.models.base_model import BaseModel
from sklearn.svm import SVC


class LinearSVMClassifier(BaseModel):

    def __init__(self, C=1.0, settings: dict | None = None):
        super().__init__("linear_svm", settings=settings)
        self.base_model = LinearSVC(C=C, max_iter=10000, random_state=settings["seed"])
        self.model = CalibratedClassifierCV(self.base_model)

    def train(self, X, y):
        self.model.fit(X, y)

    def predict_proba(self, X):
        # Returning probability for the positive class (index 1)
        return self.model.predict_proba(X)[:, 1]


class RbfSVMClassifier(BaseModel):

    def __init__(self, C=1.0, gamma='scale', max_iter=10000, settings: dict | None = None):
        super().__init__("rbf_svm", settings=settings)
        self.svm = SVC(C=C, kernel='rbf', gamma=gamma, probability=False, random_state=settings["seed"], verbose=True, max_iter=max_iter)
        self.model = CalibratedClassifierCV(self.svm)

    def train(self, X, y):
        self.model.fit(X, y)

    def predict_proba(self, X):
        # Returning probability for the positive class (index 1)
        return self.model.predict_proba(X)[:, 1]


class LogisticRegressionClassifier(BaseModel):

    def __init__(self, C=1.0, settings: dict | None = None):
        super().__init__("lr", settings = settings)
        self.model = LogisticRegression(C=C, max_iter=1000, solver='lbfgs', random_state=settings["seed"])

    def train(self, X, y):
        self.model.fit(X, y)

    def predict_proba(self, X):
        # Returning probability for the positive class (index 1)
        return self.model.predict_proba(X)[:, 1]