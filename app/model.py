import os
import joblib
import pandas as pd
from app.features import FEATURE_COLUMNS


class ChurnPredictor:
    """Loads the trained pipeline (imputer → scaler → PCA → RF) and predicts."""

    def __init__(self, model_dir=None):
        if model_dir is None:
            model_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.model_dir = model_dir
        self.pipeline = None
        self.loaded = False

    def load_assets(self):
        """Load the serialized pipeline.  The notebook saves a single
        ``Pipeline`` object that already contains the imputer, scaler, PCA
        and RandomForest steps, so one ``joblib.load`` is sufficient."""
        pipeline_path = os.path.join(self.model_dir, "model.pkl")
        if not os.path.exists(pipeline_path):
            raise FileNotFoundError(f"model.pkl not found at {pipeline_path}")
        self.pipeline = joblib.load(pipeline_path)
        self.loaded = True

    def predict(self, input_dict: dict) -> float:
        """Accept a single feature dict, return churn probability [0-1]."""
        if not self.loaded:
            raise RuntimeError("Model not loaded – call load_assets() first.")

        df = pd.DataFrame([input_dict])
        df = df.reindex(columns=FEATURE_COLUMNS, fill_value=0)

        proba = self.pipeline.predict_proba(df)[:, 1]
        return float(proba[0])
