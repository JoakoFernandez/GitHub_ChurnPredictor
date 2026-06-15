import os
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from app.features import FEATURE_COLUMNS


class SVDRecommender:
    """SVD-based recommender that finds similar GitHub users.

    Fits TruncatedSVD on the user-feature matrix to produce latent
    embeddings, then recommends the nearest neighbours by cosine
    similarity.
    """

    def __init__(self, model_dir=None):
        if model_dir is None:
            model_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.model_dir = model_dir
        self.svd = None
        self.scaler = None
        self.user_ids = None
        self.user_embeddings = None
        self.feature_columns = None
        self.loaded = False

    def _asset_path(self, name):
        return os.path.join(self.model_dir, name)

    def load_assets(self):
        svd_path = self._asset_path("svd_model.pkl")
        scaler_path = self._asset_path("svd_scaler.pkl")
        meta_path = self._asset_path("svd_metadata.pkl")
        if not all(os.path.exists(p) for p in [svd_path, scaler_path, meta_path]):
            raise FileNotFoundError(
                "SVD assets not found. Run the notebook to generate them."
            )
        self.svd = joblib.load(svd_path)
        self.scaler = joblib.load(scaler_path)
        meta = joblib.load(meta_path)
        self.user_ids = meta["user_ids"]
        self.user_embeddings = meta["embeddings"]
        self.feature_columns = meta["feature_columns"]
        self.loaded = True

    def recommend(self, input_dict: dict, top_n: int = 5):
        if not self.loaded:
            raise RuntimeError("SVD assets not loaded – call load_assets() first.")

        # Build input vector
        df = pd.DataFrame([input_dict])
        df = df.reindex(columns=self.feature_columns, fill_value=0)
        vec_scaled = self.scaler.transform(df.values.astype(np.float64))
        vec_latent = self.svd.transform(vec_scaled)[0]

        # Cosine similarity against all known user embeddings
        sims = self.user_embeddings.dot(vec_latent) / (
            np.linalg.norm(self.user_embeddings, axis=1) * np.linalg.norm(vec_latent) + 1e-10
        )
        top_indices = np.argsort(sims)[::-1][:top_n]

        results = []
        for idx in top_indices:
            results.append({
                "user": self.user_ids[idx],
                "similarity": round(float(sims[idx]), 4),
            })
        return results
