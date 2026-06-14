import requests
import time
import pandas as pd
import os
import json
from datetime import datetime, timezone

GITHUB_API = "https://api.github.com"

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CACHE_FILE = os.path.join(_PROJECT_ROOT, "data", "raw", "_scrape_cache.json")


def _rate_limited_get(url, params=None):
    """GET with rate-limit awareness. Sleeps only when necessary."""
    headers = {"Accept": "application/vnd.github.v3+json"}
    while True:
        try:
            resp = requests.get(url, headers=headers, params=params, timeout=15)
        except requests.exceptions.RequestException as e:
            print(f"  Network error: {e}. Retrying in 10s ...")
            time.sleep(10)
            continue

        remaining = int(resp.headers.get("X-RateLimit-Remaining", 999))
        reset_ts = int(resp.headers.get("X-RateLimit-Reset", time.time() + 3600))

        # 429 / 403 when rate limited
        if resp.status_code in (429, 403) and remaining == 0:
            wait = max(reset_ts - int(time.time()) + 1, 5)
            print(f"  Rate limited! Sleeping {wait}s ...")
            time.sleep(wait)
            continue

        # Proactive coast if budget is tight
        if remaining < 5:
            wait = max(reset_ts - int(time.time()) + 1, 5)
            print(f"  Low budget ({remaining} left). Coasting {wait}s ...")
            time.sleep(wait)
            continue

        # Transient server errors
        if resp.status_code >= 500:
            print(f"  Server error {resp.status_code}. Retrying in 10s ...")
            time.sleep(10)
            continue

        resp.raise_for_status()
        return resp.json(), remaining, reset_ts


def get_user_details(username):
    data, _, _ = _rate_limited_get(f"{GITHUB_API}/users/{username}")
    return data


def get_repos(username, per_page=100):
    """Fetch repos (single page of 100)."""
    url = f"{GITHUB_API}/users/{username}/repos"
    data, _, _ = _rate_limited_get(url, params={"per_page": per_page, "page": 1})
    return data if data else []


def _load_cache():
    if os.path.exists(_CACHE_FILE):
        with open(_CACHE_FILE, "r") as f:
            return json.load(f)
    return {}


def _save_cache(cache):
    os.makedirs(os.path.dirname(_CACHE_FILE), exist_ok=True)
    with open(_CACHE_FILE, "w") as f:
        json.dump(cache, f)


def scrape_users(usernames, save_dir=None):
    """
    Scrape GitHub users using only 2 API calls per user
    (user details + repos).  Last push date comes from the
    repo-level ``pushed_at`` field, eliminating the need for
    a separate Events API call.

    15 users x 2 calls = 30 calls, well within the 60 req/hr limit.
    """
    cache = _load_cache()
    results = []

    for i, username in enumerate(usernames):
        # Resume: skip already-scraped users
        if username in cache:
            print(f"[{i+1}/{len(usernames)}] {username} - from cache")
            results.append(cache[username])
            continue

        print(f"[{i+1}/{len(usernames)}] Fetching {username} ...")

        user = get_user_details(username)
        if not user:
            print(f"  Skipping {username} - no user data")
            continue

        repos = get_repos(username)

        total_stars = sum(r.get("stargazers_count", 0) for r in repos)
        total_forks = sum(r.get("forks_count", 0) for r in repos)
        repo_count = len(repos)

        # Use pushed_at from repos as the last-push signal (avoids events API)
        push_times = []
        for r in repos:
            pa = r.get("pushed_at")
            if pa:
                try:
                    push_times.append(datetime.fromisoformat(pa.replace("Z", "+00:00")))
                except Exception:
                    pass

        last_push = max(push_times) if push_times else None
        if last_push is None and repos:
            repo_updated = max(r.get("updated_at", "") for r in repos)
            try:
                last_push = datetime.fromisoformat(repo_updated.replace("Z", "+00:00"))
            except Exception:
                last_push = None

        repo_stars = [r.get("stargazers_count", 0) for r in repos]
        repo_forks = [r.get("forks_count", 0) for r in repos]
        repo_sizes = [r.get("size", 0) for r in repos]

        record = {
            "username": username,
            "created_at": user.get("created_at"),
            "updated_at": user.get("updated_at"),
            "public_repos": user.get("public_repos", repo_count),
            "followers": user.get("followers", 0),
            "following": user.get("following", 0),
            "repo_count": repo_count,
            "total_stars": total_stars,
            "total_forks": total_forks,
            "max_stars_single_repo": max(repo_stars) if repo_stars else 0,
            "max_forks_single_repo": max(repo_forks) if repo_forks else 0,
            "total_repo_size_kb": sum(repo_sizes),
            "push_event_count": len(push_times),
            "last_push_date": last_push.isoformat() if last_push else None,
        }
        results.append(record)
        cache[username] = record
        _save_cache(cache)

        # Small polite delay between users
        if i < len(usernames) - 1 and username not in cache:
            time.sleep(5)

    df = pd.DataFrame(results)

    if save_dir and not df.empty:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, "raw_users.csv")
        df.to_csv(path, index=False)
        print(f"Saved raw data -> {path}  ({len(df)} rows)")

    return df
