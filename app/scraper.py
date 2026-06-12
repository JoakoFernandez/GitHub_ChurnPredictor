import requests
import time
import pandas as pd
import os
from datetime import datetime, timezone

GITHUB_API = "https://api.github.com"


def _get_json(url, params=None):
    """GET request with rate-limit awareness. Returns (json, headers) or (None, headers)."""
    headers = {"Accept": "application/vnd.github.v3+json"}
    try:
        resp = requests.get(url, headers=headers, params=params, timeout=15)
        remaining = int(resp.headers.get("X-RateLimit-Remaining", 999))
        if remaining < 5:
            reset = int(resp.headers.get("X-RateLimit-Reset", time.time() + 60))
            wait = max(reset - int(time.time()), 1)
            print(f"  Rate limit low ({remaining} left). Sleeping {wait}s …")
            time.sleep(wait + 1)
        resp.raise_for_status()
        return resp.json(), resp.headers
    except requests.exceptions.RequestException as e:
        print(f"  Request error: {e}")
        return None, {}


def get_user_details(username):
    url = f"{GITHUB_API}/users/{username}"
    data, _ = _get_json(url)
    return data


def get_repos(username, per_page=100):
    """Fetch ALL public repos for a user (paginated)."""
    url = f"{GITHUB_API}/users/{username}/repos"
    repos = []
    page = 1
    while True:
        data, _ = _get_json(url, params={"per_page": per_page, "page": page})
        if not data or len(data) == 0:
            break
        repos.extend(data)
        if len(data) < per_page:
            break
        page += 1
        time.sleep(1)
    return repos


def get_recent_push_events(username, per_page=100):
    """Fetch PushEvent timestamps from the user's public events feed.
    This gives us *actual* commit-push dates rather than repo updated_at."""
    url = f"{GITHUB_API}/users/{username}/events"
    push_dates = []
    page = 1
    while page <= 3:  # max 3 pages = 300 events – enough for recency
        data, _ = _get_json(url, params={"per_page": per_page, "page": page})
        if not data or len(data) == 0:
            break
        for ev in data:
            if ev.get("type") == "PushEvent":
                push_dates.append(ev["created_at"])
        page += 1
        time.sleep(0.5)
    return push_dates


def scrape_users(usernames, save_dir=None):
    """
    Scrape a list of GitHub usernames. Returns a raw DataFrame.
    Optionally saves to CSV in save_dir.
    """
    results = []

    for i, username in enumerate(usernames):
        if i > 0:
            time.sleep(2)  # polite pacing

        print(f"[{i+1}/{len(usernames)}] Fetching {username} …")
        user = get_user_details(username)
        if not user:
            continue

        repos = get_repos(username)
        push_dates_raw = get_recent_push_events(username)

        total_stars = sum(r.get("stargazers_count", 0) for r in repos)
        total_forks = sum(r.get("forks_count", 0) for r in repos)
        repo_count = len(repos)

        # Parse push dates
        push_dates = []
        for d in push_dates_raw:
            try:
                push_dates.append(datetime.fromisoformat(d.replace("Z", "+00:00")))
            except Exception:
                pass

        # Determine the most-recent push across all repos (fallback: profile updated_at)
        last_push = max(push_dates) if push_dates else None
        if last_push is None:
            # fallback to the most-recently-updated repo
            if repos:
                repo_updated = max(r.get("updated_at", "") for r in repos)
                try:
                    last_push = datetime.fromisoformat(repo_updated.replace("Z", "+00:00"))
                except Exception:
                    last_push = None

        # Per-repo details for richer features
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
            "push_event_count": len(push_dates),
            "last_push_date": last_push.isoformat() if last_push else None,
        }
        results.append(record)

    df = pd.DataFrame(results)

    if save_dir and not df.empty:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, "raw_users.csv")
        df.to_csv(path, index=False)
        print(f"Saved raw data → {path}  ({len(df)} rows)")

    return df
