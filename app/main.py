import os
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Optional
from app.model import ChurnPredictor
from app.recommender import EngagementRecommender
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

# ── Engagement Recommender ──────────────────────────────────────────
recommender = EngagementRecommender()
RECOMMENDER_LOADED = True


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
    def validate_and_compute(self):
        if self.days_since_last_push > self.days_since_account_created:
            raise ValueError(
                f"days_since_last_push ({self.days_since_last_push}) cannot exceed "
                f"days_since_account_created ({self.days_since_account_created})"
            )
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
        "recommender_loaded": RECOMMENDER_LOADED,
    }


def _run_predict(features: dict) -> dict:
    """Shared prediction logic used by /predict and /recommend."""
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Model not loaded")
    prob = predictor.predict(features)
    cleaned = {k: v for k, v in features.items() if v is not None}
    return {
        "churn_probability": round(prob, 4),
        "prediction": "Yes" if prob > 0.5 else "No",
        "features_used": cleaned,
    }


@app.post("/predict")
async def predict(data: UserFeatures):
    try:
        return _run_predict(data.model_dump())
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/predict")
async def predict_get(
    days_since_last_push: float,
    days_since_account_created: float,
    push_event_count: int,
    repo_count: int,
    total_stars: int,
    total_forks: int,
    total_repo_size_kb: int,
    has_followers: int,
    has_recent_activity: Optional[int] = None,
):
    try:
        data = UserFeatures(
            days_since_last_push=days_since_last_push,
            days_since_account_created=days_since_account_created,
            push_event_count=push_event_count,
            repo_count=repo_count,
            total_stars=total_stars,
            total_forks=total_forks,
            total_repo_size_kb=total_repo_size_kb,
            has_followers=has_followers,
            has_recent_activity=has_recent_activity,
        )
        return _run_predict(data.model_dump())
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/recommend")
async def recommend_post(data: UserFeatures):
    try:
        features = data.model_dump()
        prob = predictor.predict(features)
        recs = recommender.recommend(features, churn_prob=prob)
        return {
            "churn_probability": round(prob, 4),
            "prediction": "Yes" if prob > 0.5 else "No",
            "at_risk": prob >= 0.5,
            "features_used": {k: v for k, v in features.items() if v is not None},
            "recommendations": recs,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/recommend")
async def recommend_get(
    days_since_last_push: float = 0,
    days_since_account_created: float = 0,
    push_event_count: int = 0,
    repo_count: int = 0,
    total_stars: int = 0,
    total_forks: int = 0,
    total_repo_size_kb: int = 0,
    has_followers: int = 0,
):
    try:
        data = UserFeatures(
            days_since_last_push=days_since_last_push,
            days_since_account_created=days_since_account_created,
            push_event_count=push_event_count,
            repo_count=repo_count,
            total_stars=total_stars,
            total_forks=total_forks,
            total_repo_size_kb=total_repo_size_kb,
            has_followers=has_followers,
        )
        features = data.model_dump()
        prob = predictor.predict(features)
        recs = recommender.recommend(features, churn_prob=prob)
        return {
            "churn_probability": round(prob, 4),
            "prediction": "Yes" if prob > 0.5 else "No",
            "at_risk": prob >= 0.5,
            "features_used": {k: v for k, v in features.items() if v is not None},
            "recommendations": recs,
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
    <button class="btn" type="submit" id="predictBtn">Predict</button>
    <button class="btn" type="button" id="recommendBtn" style="background:#1f6feb">Recommend</button>
  </form>
  <div id="result"></div>
  <div id="derived"></div>
  <div id="recs"></div>
  <script>
    async function callApi(endpoint, data) {
      const res = await fetch('/' + endpoint, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(data)
      });
      return await res.json();
    }

    function renderResult(json, endpoint) {
      const resultDiv = document.getElementById('result');
      const derivedDiv = document.getElementById('derived');
      const recsDiv = document.getElementById('recs');
      recsDiv.style.display = 'none';
      if (json.churn_probability !== undefined) {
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
        if (json.recommendations && json.recommendations.length > 0) {
          const items = json.recommendations.map(r =>
            `<div style="background:#0d1117;border:1px solid #30363d;border-radius:6px;padding:0.75rem;margin-bottom:0.5rem">
              <span style="display:inline-block;font-size:0.7rem;padding:0.15rem 0.4rem;border-radius:3px;
                background:${r.priority === 'critical' ? '#f85149' : r.priority === 'high' ? '#d29922' : r.priority === 'medium' ? '#58a6ff' : r.priority === 'low' ? '#8b949e' : '#30363d'};
                color:#fff;margin-right:0.5rem">${r.priority}</span>
              <strong style="color:#58a6ff">${r.category}</strong>
              <p style="margin:0.3rem 0 0;font-size:0.85rem;color:#c9d1d9">${r.suggestion}</p>
            </div>`
          ).join('');
          recsDiv.innerHTML = `<h3 style="color:#58a6ff;margin:1.5rem 0 0.5rem">Engagement Recommendations</h3>${items}`;
          recsDiv.style.display = 'block';
        }
      } else {
        const msg = json.detail ? (Array.isArray(json.detail) ? json.detail.map(e => e.msg).join('; ') : json.detail) : 'Unknown error';
        resultDiv.innerHTML = `<p style="color:#f85149">Error: ${msg}</p>`;
        resultDiv.style.display = 'block';
      }
    }

    function getFormData() {
      const fd = new FormData(document.getElementById('form'));
      const data = {};
      fd.forEach((v, k) => data[k] = Number(v));
      return data;
    }

    document.getElementById('predictBtn').addEventListener('click', async (e) => {
      e.preventDefault();
      const json = await callApi('predict', getFormData());
      renderResult(json, 'predict');
    });

    document.getElementById('recommendBtn').addEventListener('click', async (e) => {
      e.preventDefault();
      const json = await callApi('recommend', getFormData());
      renderResult(json, 'recommend');
    });
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def ui():
    return FORM_HTML
