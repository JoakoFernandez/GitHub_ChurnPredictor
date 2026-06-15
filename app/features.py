import pandas as pd
import numpy as np
from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# Feature engineering pipeline.
#
# Domains : Recency, Frequency, Magnitude, Network
# Types   : Time-based, Aggregation, Ratio, Binary/Categorical, Graph
# Target  : 16 features (>= 8 required, <= 16 cap)
# ---------------------------------------------------------------------------

# Canonical column order used everywhere (training, inference, API input)
FEATURE_COLUMNS = [
    # --- Recency (time-based) ---
    "days_since_last_push",
    "days_since_account_created",
    # --- Frequency (aggregation) ---
    "push_event_count",
    "repo_count",
    "public_repos",
    # --- Frequency (ratio) ---
    "pushes_per_day_of_account_life",
    "repos_per_year_of_account_life",
    # --- Magnitude (aggregation) ---
    "total_stars",
    "total_forks",
    "total_repo_size_kb",
    # --- Magnitude (ratio) ---
    "avg_stars_per_repo",
    "star_to_fork_ratio",
    # --- Binary / categorical ---
    "has_recent_activity",
    "has_followers",
    # --- Network / graph features (centrality) ---
    "degree_centrality",
    "betweenness_centrality",
]


def _to_utc_naive(s):
    """Parse an ISO-8601 timestamp string to a naive UTC datetime."""
    dt = pd.to_datetime(s, utc=True, errors="coerce")
    if dt is not pd.NaT:
        dt = dt.tz_localize(None)
    return dt


def engineer_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Transform raw scraper output into an ML-ready feature DataFrame.

    Parameters
    ----------
    raw_df : DataFrame returned by ``scraper.scrape_users``.

    Returns
    -------
    DataFrame with exactly the columns in FEATURE_COLUMNS.
    """
    if raw_df.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS)

    now = datetime.utcnow()
    df = raw_df.copy()

    # ── Parse timestamps ──────────────────────────────────────────────
    df["created_at_dt"] = df["created_at"].apply(_to_utc_naive)
    df["last_push_dt"] = df["last_push_date"].apply(_to_utc_naive)

    # ── Recency – time-based ──────────────────────────────────────────
    df["days_since_last_push"] = df["last_push_dt"].apply(
        lambda x: (now - x).days if x is not pd.NaT else 9999
    )
    df["days_since_account_created"] = df["created_at_dt"].apply(
        lambda x: (now - x).days if x is not pd.NaT else 0
    )

    # ── Frequency – aggregation ───────────────────────────────────────
    df["push_event_count"] = df["push_event_count"].fillna(0).astype(int)
    df["repo_count"] = df["repo_count"].fillna(0).astype(int)
    df["public_repos"] = df["public_repos"].fillna(df["repo_count"]).astype(int)

    # ── Frequency – ratio ─────────────────────────────────────────────
    account_days = df["days_since_account_created"].replace(0, 1)
    df["pushes_per_day_of_account_life"] = df["push_event_count"] / account_days
    df["repos_per_year_of_account_life"] = df["repo_count"] / (account_days / 365.25)

    # ── Magnitude – aggregation ───────────────────────────────────────
    df["total_stars"] = df["total_stars"].fillna(0).astype(int)
    df["total_forks"] = df["total_forks"].fillna(0).astype(int)
    df["total_repo_size_kb"] = df["total_repo_size_kb"].fillna(0).astype(int)

    # ── Magnitude – ratio ─────────────────────────────────────────────
    repo_count_safe = df["repo_count"].replace(0, 1)
    df["avg_stars_per_repo"] = df["total_stars"] / repo_count_safe
    df["star_to_fork_ratio"] = df["total_stars"] / df["total_forks"].replace(0, 1)

    # ── Binary / categorical ──────────────────────────────────────────
    df["has_recent_activity"] = (df["days_since_last_push"] <= 90).astype(int)
    df["has_followers"] = (df["followers"].fillna(0) > 0).astype(int)

    # ── Network / graph features ──────────────────────────────────────
    # Centrality values are pre-computed in the notebook from the user
    # network graph.  If absent (e.g. single-user inference) default to 0.
    df["degree_centrality"] = df.get("degree_centrality", pd.Series(0.0, index=df.index))
    df["betweenness_centrality"] = df.get("betweenness_centrality", pd.Series(0.0, index=df.index))

    # ── Drop helper columns ───────────────────────────────────────────
    out = df[FEATURE_COLUMNS].copy()

    # Final NaN safety (shouldn't be any, but defensive)
    out = out.fillna(0)

    return out
