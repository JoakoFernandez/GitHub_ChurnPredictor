import os
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
from app.model import ChurnPredictor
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


# ── Pydantic schema ───────────────────────────────────────────────────
class UserFeatures(BaseModel):
    days_since_last_push: float = Field(..., description="Days since last push event")
    days_since_account_created: float = Field(..., description="Account age in days")
    push_event_count: int = Field(..., description="Total PushEvents in public timeline")
    repo_count: int = Field(..., description="Number of public repos")
    public_repos: int = Field(..., description="Same as repo_count (public repos)")
    pushes_per_day_of_account_life: float = Field(..., description="push_event_count / account_age_days")
    repos_per_year_of_account_life: float = Field(..., description="repo_count / (account_age_days/365.25)")
    total_stars: int = Field(..., description="Sum of stargazers_count across repos")
    total_forks: int = Field(..., description="Sum of forks_count across repos")
    total_repo_size_kb: int = Field(..., description="Sum of repo sizes in KB")
    avg_stars_per_repo: float = Field(..., description="total_stars / repo_count")
    star_to_fork_ratio: float = Field(..., description="total_stars / total_forks")
    has_recent_activity: int = Field(..., description="1 if days_since_last_push <= 90")
    has_followers: int = Field(..., description="1 if followers > 0")


# ── Endpoints ──────────────────────────────────────────────────────────
@app.get("/health")
async def health_check():
    return {"status": "OK" if MODEL_LOADED else "DEGRADED", "model_loaded": MODEL_LOADED}


@app.post("/predict")
async def predict(data: UserFeatures):
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        prob = predictor.predict(data.dict())
        return {
            "churn_probability": round(prob, 4),
            "prediction": "Yes" if prob > 0.5 else "No",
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
    .yes { color: #f85149; font-weight: bold; }
    .no  { color: #3fb950; font-weight: bold; }
  </style>
</head>
<body>
  <h1>GitHub Churn Predictor</h1>
  <p class="subtitle">Enter user features to predict if they have churned.</p>
  <form id="form">
    <div><label>Days Since Last Push</label><input name="days_since_last_push" type="number" value="30" required></div>
    <div><label>Account Age (days)</label><input name="days_since_account_created" type="number" value="800" required></div>
    <div><label>Push Event Count</label><input name="push_event_count" type="number" value="50" required></div>
    <div><label>Repo Count</label><input name="repo_count" type="number" value="10" required></div>
    <div><label>Public Repos</label><input name="public_repos" type="number" value="10" required></div>
    <div><label>Pushes / Day of Account Life</label><input name="pushes_per_day_of_account_life" type="number" step="0.001" value="0.06"></div>
    <div><label>Repos / Year of Account Life</label><input name="repos_per_year_of_account_life" type="number" step="0.01" value="4.5"></div>
    <div><label>Total Stars</label><input name="total_stars" type="number" value="200" required></div>
    <div><label>Total Forks</label><input name="total_forks" type="number" value="50" required></div>
    <div><label>Total Repo Size (KB)</label><input name="total_repo_size_kb" type="number" value="5000" required></div>
    <div><label>Avg Stars / Repo</label><input name="avg_stars_per_repo" type="number" step="0.1" value="20"></div>
    <div><label>Star-to-Fork Ratio</label><input name="star_to_fork_ratio" type="number" step="0.1" value="4.0"></div>
    <div><label>Has Recent Activity (0/1)</label><input name="has_recent_activity" type="number" min="0" max="1" value="1"></div>
    <div><label>Has Followers (0/1)</label><input name="has_followers" type="number" min="0" max="1" value="1"></div>
    <button class="btn" type="submit">Predict</button>
  </form>
  <div id="result"></div>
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
      const div = document.getElementById('result');
      if (res.ok) {
        const cls = json.prediction === 'Yes' ? 'yes' : 'no';
        div.innerHTML = `<p>Churn Probability: <strong>${(json.churn_probability * 100).toFixed(1)}%</strong></p>
                         <p>Prediction: <span class="${cls}">${json.prediction === 'Yes' ? 'CHURNED' : 'ACTIVE'}</span></p>`;
      } else {
        div.innerHTML = `<p style="color:#f85149">Error: ${json.detail}</p>`;
      }
      div.style.display = 'block';
    });
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def ui():
    return FORM_HTML
