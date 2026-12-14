import hashlib
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import classification_report
from src.utils.paths import RESULTS_DIR


class BaseModel:
    def __init__(self, name: str, settings: dict | None = None):
        self.name = name
        self.settings = settings or {}

    @property
    def run_id(self) -> str:
        """Creates a unique ID (e.g., 'linear_svm_8f3a1c2e') from settings so runs don't overwrite each other."""
        if not self.settings:
            return self.name
        serialized = json.dumps(self.settings, sort_keys=True, default=str)
        short_hash = hashlib.sha256(serialized.encode()).hexdigest()[:8]
        return f"{self.name}_{short_hash}"

    def save(self, path: str | Path):
        """Saves the model (.joblib) and its settings (.json) side by side."""
        path_str = str(path)
        if not path_str.endswith(".joblib"):
            path_str += ".joblib"

        model_path = Path(path_str)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, model_path)

        # Save settings right next to the .joblib file
        settings_path = model_path.with_suffix(".json")
        with open(settings_path, "w", encoding="utf-8") as f:
            json.dump(self.settings, f, indent=2, default=str)

    @classmethod
    def load(cls, path: str | Path):
        """Standardized load for Scikit-Learn based models."""
        path_str = str(path)
        if not path_str.endswith(".joblib"):
            path_str += ".joblib"
        return joblib.load(path_str)

    def train(self, X, y):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError

    def predict_label(self, X):
        probs = self.predict_proba(X)
        return (probs > 0.5).astype(int)

    def get_evaluation_data(self, y_true, probs) -> pd.DataFrame:
        return pd.DataFrame({
            "true_label": y_true,
            "probability": probs,
        })

    def save_evaluation(self, y_true, probs, name: str = "val"):
        preds = (probs > 0.5).astype(int)

        # --- PATHS ---
        data_dir = RESULTS_DIR / name / "raw_predictions"
        report_dir = RESULTS_DIR / name / "classification_reports"
        settings_dir = RESULTS_DIR / name / "settings"

        for d in [data_dir, report_dir, settings_dir]:
            d.mkdir(parents=True, exist_ok=True)

        file_id = self.run_id

        # Save Raw Evaluation Data (future plots)
        eval_df = self.get_evaluation_data(y_true, probs)
        eval_df.to_csv(data_dir / f"{file_id}.csv", index=False)

        # Save Standard Metrics
        report_dict = classification_report(y_true, preds, output_dict=True, digits=4)
        report_df = pd.DataFrame(report_dict).transpose()
        report_df.to_csv(report_dir / f"{file_id}.csv")

        # Save Settings next to the evaluation outputs
        with open(settings_dir / f"{file_id}.json", "w", encoding="utf-8") as f:
            json.dump(self.settings, f, indent=2, default=str)
            

    def evaluate(self, X_test, y_test, name: str = "val"):
        probs = self.predict_proba(X_test)
        self.save_evaluation(y_test, probs, name=name)