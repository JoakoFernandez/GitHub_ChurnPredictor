import os
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Optional
from app.model import ChurnPredictor
from app.recommender import SVDRecommender
from app.features import FEATURE_COLUMNS

app = FastAPI(
    title="GitHub Churn Predictor",
    description="Predict whether a GitHub user has churned based on their activity.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Model loading ──────────────────────────────────────────────────────
predictor = ChurnPredictor()
try:
    predictor.load_assets()
    MODEL_LOADED = True
except Exception as e:
    MODEL_LOADED = False
    print(f"WARNING: Model could not be loaded – {e}")

# ── SVD Recommender loading ───────────────────────────────────────────
recommender = SVDRecommender()
try:
    recommender.load_assets()
    SVD_LOADED = True
except Exception as e:
    SVD_LOADED = False
    print(f"WARNING: SVD recommender could not be loaded – {e}")


# ── Pydantic schema with auto-calculation ────────────────────────────
class UserFeatures(BaseModel):
    """Eight raw inputs; six derived fields are auto-calculated."""
    # Raw inputs (required from user)
    days_since_last_push: float = Field(..., ge=0, description="Days since last push event")
    days_since_account_created: float = Field(..., ge=0, description="Account age in days")
    push_event_count: int = Field(..., ge=0, description="Total PushEvents in public timeline")
    repo_count: int = Field(..., ge=0, description="Number of public repos")
    total_stars: int = Field(..., ge=0, description="Sum of stargazers_count across repos")
    total_forks: int = Field(..., ge=0, description="Sum of forks_count across repos")
    total_repo_size_kb: int = Field(..., ge=0, description="Sum of repo sizes in KB")
    has_followers: int = Field(..., ge=0, le=1, description="1 if followers > 0")

    # Derived fields (auto-calculated, user may override)
    public_repos: Optional[int] = Field(default=None, ge=0)
    pushes_per_day_of_account_life: Optional[float] = Field(default=None, ge=0)
    repos_per_year_of_account_life: Optional[float] = Field(default=None, ge=0)
    avg_stars_per_repo: Optional[float] = Field(default=None, ge=0)
    star_to_fork_ratio: Optional[float] = Field(default=None, ge=0)
    has_recent_activity: Optional[int] = Field(default=None, ge=0, le=1)

    # Network / centrality fields (auto-calculated or default to 0)
    degree_centrality: Optional[float] = Field(default=None, ge=0, le=1)
    betweenness_centrality: Optional[float] = Field(default=None, ge=0, le=1)

    @field_validator("has_followers")
    @classmethod
    def binary_check(cls, v):
        if v not in (0, 1):
            raise ValueError("must be 0 or 1")
        return v

    @model_validator(mode="after")
    def compute_derived_fields(self):
        safe_days = max(self.days_since_account_created, 1)
        safe_repos = max(self.repo_count, 1)
        safe_forks = max(self.total_forks, 1)
        self.public_repos = self.repo_count
        self.pushes_per_day_of_account_life = round(self.push_event_count / safe_days, 6)
        self.repos_per_year_of_account_life = round(self.repo_count / (safe_days / 365.25), 6)
        self.avg_stars_per_repo = round(self.total_stars / safe_repos, 4)
        self.star_to_fork_ratio = round(self.total_stars / safe_forks, 4)
        self.has_recent_activity = 1 if self.days_since_last_push <= 90 else 0
        # Centrality defaults to 0 for single-user inference (graph not available)
        if self.degree_centrality is None:
            self.degree_centrality = 0.0
        if self.betweenness_centrality is None:
            self.betweenness_centrality = 0.0
        return self


# ── Endpoints ──────────────────────────────────────────────────────────
@app.get("/health")
async def health_check():
    return {
        "status": "OK" if MODEL_LOADED else "DEGRADED",
        "model_loaded": MODEL_LOADED,
        "recommender_loaded": SVD_LOADED,
    }


@app.post("/predict")
async def predict(data: UserFeatures):
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        features = data.model_dump()
        prob = predictor.predict(features)
        return {
            "churn_probability": round(prob, 4),
            "prediction": "Yes" if prob > 0.5 else "No",
            "features_used": {k: v for k, v in features.items() if v is not None},
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/recommend")
async def recommend(data: UserFeatures, top_n: int = 5):
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        features = data.model_dump()
        prob = predictor.predict(features)
        if prob < 0.5:
            return {
                "churn_probability": round(prob, 4),
                "at_risk": False,
                "recommendations": [],
            }
        if not SVD_LOADED:
            raise HTTPException(status_code=503, detail="Recommender not loaded")
        results = recommender.recommend(features, top_n=top_n)
        return {
            "churn_probability": round(prob, 4),
            "at_risk": True,
            "recommendations": results,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ── HTML User Interface ────────────────────────────────────────────────
FORM_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>GitHub Churn Predictor</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: 'Segoe UI', sans-serif; background: #0d1117; color: #c9d1d9; padding: 2rem; }
    h1 { text-align: center; margin-bottom: 0.3rem; color: #58a6ff; }
    .subtitle { text-align: center; margin-bottom: 2rem; color: #8b949e; }
    .info { max-width: 700px; margin: 0 auto 1.5rem; padding: 0.75rem 1rem; background: #161b22; border-left: 3px solid #58a6ff; border-radius: 6px; font-size: 0.85rem; color: #8b949e; }
    form { max-width: 700px; margin: 0 auto; display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
    label { font-size: 0.85rem; color: #8b949e; display: block; margin-bottom: 0.25rem; }
    input { width: 100%; padding: 0.5rem; background: #161b22; border: 1px solid #30363d; color: #c9d1d9;
            border-radius: 6px; font-size: 0.95rem; }
    input:focus { border-color: #58a6ff; outline: none; }
    .btn { grid-column: 1 / -1; padding: 0.75rem; background: #238636; color: #fff; border: none;
           border-radius: 6px; font-size: 1rem; cursor: pointer; margin-top: 0.5rem; }
    .btn:hover { background: #2ea043; }
    #result { max-width: 700px; margin: 2rem auto 0; padding: 1.5rem; background: #161b22;
              border-radius: 8px; text-align: center; display: none; }
    #derived { max-width: 700px; margin: 1rem auto 0; padding: 1rem; background: #0d1117; border: 1px solid #30363d;
               border-radius: 6px; font-size: 0.8rem; color: #8b949e; display: none; }
    #derived table { width: 100%; border-collapse: collapse; margin-top: 0.5rem; }
    #derived td { padding: 0.25rem 0.5rem; border-bottom: 1px solid #21262d; }
    #derived td:last-child { text-align: right; color: #c9d1d9; font-family: monospace; }
    .yes { color: #f85149; font-weight: bold; }
    .no  { color: #3fb950; font-weight: bold; }
    .badge { display: inline-block; font-size: 0.7rem; background: #1f6feb; color: #fff; border-radius: 3px; padding: 0.1rem 0.4rem; margin-left: 0.3rem; vertical-align: middle; }
  </style>
</head>
<body>
  <h1>GitHub Churn Predictor</h1>
  <p class="subtitle">Enter raw GitHub activity data &mdash; 6 derived features auto-calculate</p>
  <div class="info">
    <strong>Auto-calculated fields</strong> (no input needed):
    <code>public_repos</code>, <code>pushes_per_day_of_account_life</code>, <code>repos_per_year_of_account_life</code>,
    <code>avg_stars_per_repo</code>, <code>star_to_fork_ratio</code>, <code>has_recent_activity</code>
  </div>
  <form id="form">
    <div><label>Days Since Last Push</label><input name="days_since_last_push" type="number" min="0" value="30" required></div>
    <div><label>Account Age (days)</label><input name="days_since_account_created" type="number" min="0" value="800" required></div>
    <div><label>Push Event Count</label><input name="push_event_count" type="number" min="0" value="50" required></div>
    <div><label>Repo Count</label><input name="repo_count" type="number" min="0" value="10" required></div>
    <div><label>Total Stars</label><input name="total_stars" type="number" min="0" value="200" required></div>
    <div><label>Total Forks</label><input name="total_forks" type="number" min="0" value="50" required></div>
    <div><label>Total Repo Size (KB)</label><input name="total_repo_size_kb" type="number" min="0" value="5000" required></div>
    <div><label>Has Followers (0/1)</label><input name="has_followers" type="number" min="0" max="1" step="1" value="1"></div>
    <button class="btn" type="submit">Predict</button>
  </form>
  <div id="result"></div>
  <div id="derived"></div>
  <script>
    document.getElementById('form').addEventListener('submit', async (e) => {
      e.preventDefault();
      const fd = new FormData(e.target);
      const data = {};
      fd.forEach((v, k) => data[k] = Number(v));
      const res = await fetch('/predict', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(data)
      });
      const json = await res.json();
      const resultDiv = document.getElementById('result');
      const derivedDiv = document.getElementById('derived');
      if (res.ok) {
        const cls = json.prediction === 'Yes' ? 'yes' : 'no';
        resultDiv.innerHTML = `<p>Churn Probability: <strong>${(json.churn_probability * 100).toFixed(1)}%</strong></p>
                               <p>Prediction: <span class="${cls}">${json.prediction === 'Yes' ? 'CHURNED' : 'ACTIVE'}</span></p>`;
        resultDiv.style.display = 'block';
        if (json.features_used) {
          const rows = Object.entries(json.features_used)
            .filter(([k]) => ['public_repos','pushes_per_day_of_account_life','repos_per_year_of_account_life','avg_stars_per_repo','star_to_fork_ratio','has_recent_activity'].includes(k))
            .map(([k, v]) => `<tr><td>${k}</td><td>${typeof v === 'number' ? v.toFixed(4) : v}</td></tr>`).join('');
          if (rows) {
            derivedDiv.innerHTML = `<strong>Auto-calculated features:</strong><table>${rows}</table>`;
            derivedDiv.style.display = 'block';
          }
        }
      } else if (json.detail && Array.isArray(json.detail)) {
        resultDiv.innerHTML = `<p style="color:#f85149">Validation error: ${json.detail.map(e => e.msg).join('; ')}</p>`;
        resultDiv.style.display = 'block';
      } else {
        resultDiv.innerHTML = `<p style="color:#f85149">Error: ${json.detail || 'Unknown error'}</p>`;
        resultDiv.style.display = 'block';
      }
    });
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def ui():
    return FORM_HTML
