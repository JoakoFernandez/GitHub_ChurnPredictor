# GitHub Churn Predictor

Predict whether a GitHub user has **churned** (stopped contributing) based on their public activity, repository metrics, and engagement signals.

---

## Architecture

```
churn-predictor/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI app + HTML user interface
│   ├── model.py         # Pipeline loader & prediction logic
│   ├── features.py      # Feature engineering (14 features)
│   └── scraper.py       # GitHub REST API fetcher (no auth key)
├── notebooks/
│   └── eda_and_selection.ipynb   # EDA, feature selection, training
├── data/
│   └── raw/             # Raw CSV data (gitignored; .gitkeep present)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── model.pkl            # Serialised sklearn Pipeline
└── README.md
```

## Quick Start

### Option A — Docker (recommended)

```bash
# 1. Make sure model.pkl exists (run the notebook first if not)
# 2. Build and run
docker-compose up --build
# 3. Open browser
#    UI:      http://localhost:8000/
#    Swagger: http://localhost:8000/docs
#    Health:  http://localhost:8000/health
```

### Option B — Local

```bash
pip install -r requirements.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

> `model.pkl` is committed to the repo, so the model is ready to use out of the box.
> If you want to retrain, run the notebook (`notebooks/eda_and_selection.ipynb`).

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | HTML user interface (form) |
| GET | `/health` | `{"status": "OK", "model_loaded": true}` |
| POST | `/predict` | Accepts **8 raw fields** (6 derived auto-calculate), returns churn probability |
| GET | `/docs` | Swagger / OpenAPI documentation |

### POST /predict — Example Request

Only 8 raw inputs are required; the remaining 6 features are auto-calculated:

```json
{
  "days_since_last_push": 120,
  "days_since_account_created": 1500,
  "push_event_count": 30,
  "repo_count": 8,
  "total_stars": 350,
  "total_forks": 80,
  "total_repo_size_kb": 12000,
  "has_followers": 1
}
```

### Response

```json
{
  "churn_probability": 0.57,
  "prediction": "Yes",
  "features_used": {
    "days_since_last_push": 120.0,
    "days_since_account_created": 1500.0,
    "push_event_count": 30,
    "repo_count": 8,
    "total_stars": 350,
    "total_forks": 80,
    "total_repo_size_kb": 12000,
    "has_followers": 1,
    "public_repos": 8,
    "pushes_per_day_of_account_life": 0.02,
    "repos_per_year_of_account_life": 1.948,
    "avg_stars_per_repo": 43.75,
    "star_to_fork_ratio": 4.375,
    "has_recent_activity": 0
  }
}
```

## Features (14 total)

**Bold** = auto-calculated from raw inputs; *italic* = raw input required from user.

| # | Feature | Domain | Type | Input Required | Business Rationale |
|---|---------|--------|------|----------------|--------------------|
| 1 | *days_since_last_push* | Recency | Time-based | **User** | Primary churn signal |
| 2 | *days_since_account_created* | Recency | Time-based | **User** | Account lifecycle stage |
| 3 | *push_event_count* | Frequency | Aggregation | **User** | Volume of work |
| 4 | *repo_count* | Frequency | Aggregation | **User** | Breadth of involvement |
| 5 | **public_repos** | Frequency | Aggregation | Auto (=repo_count) | Public repo count |
| 6 | **pushes_per_day_of_account_life** | Frequency | Ratio | Auto (=push_event_count / account_age) | Normalised push rate |
| 7 | **repos_per_year_of_account_life** | Frequency | Ratio | Auto (=repo_count / (account_age/365.25)) | Repo creation rate |
| 8 | *total_stars* | Magnitude | Aggregation | **User** | Popularity signal |
| 9 | *total_forks* | Magnitude | Aggregation | **User** | Community adoption |
| 10 | *total_repo_size_kb* | Magnitude | Aggregation | **User** | Investment proxy |
| 11 | **avg_stars_per_repo** | Magnitude | Ratio | Auto (=total_stars / repo_count) | Quality metric |
| 12 | **star_to_fork_ratio** | Magnitude | Ratio | Auto (=total_stars / total_forks) | Viral popularity |
| 13 | **has_recent_activity** | — | Binary | Auto (=1 if days_since_last_push ≤ 90) | Activity flag |
| 14 | *has_followers* | — | Binary | **User** | Social proof |

## Churn Label

- **Churned (1)**: Last push event > 90 days ago.
- **Active (0)**: Last push event ≤ 90 days ago.

The 90-day threshold is chosen because:
1. Industry convention for open-source contributor inactivity.
2. Aligns with GitHub's contribution graph cadence (13 weeks).
3. Represents the re-engagement window before recovery rates drop.

## Feature Selection

Four methods are applied and compared:

1. **Filter** — Correlation removal (>0.9), variance threshold, ANOVA F-test.
2. **RFE** — Recursive Feature Elimination with RF, top 5.
3. **Decision Tree** — Single tree, max_depth=5, bar chart of importances.
4. **Random Forest** — 100 trees, averaged feature importance (trusted over DT).

Disagreements between methods are analysed in the notebook — they reveal interaction effects that univariate filters miss.

## Tech Stack

- **Data**: GitHub REST API (no key required)
- **ML**: scikit-learn (Random Forest + PCA)
- **API**: FastAPI + Uvicorn
- **Container**: Docker + docker-compose

## Notes

- `data/raw/` is gitignored for large CSV files; `.gitkeep` preserves the directory.
- `model.pkl` must be generated by running the notebook before building the Docker image.
- Rate limits: the scraper paces requests and honours GitHub's 60 req/hr unauthenticated limit.
- **Input validation**: Negative values are rejected. Binary fields accept only 0 or 1. Cross-field consistency is enforced (e.g., `has_recent_activity=1` requires `days_since_last_push ≤ 90`). Six derived fields auto-calculate from the 8 raw inputs.
- For eda_and_selection.ipynb file if error encountered in section 1 part 2, run twice to first create required .json