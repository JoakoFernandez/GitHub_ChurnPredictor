import numpy as np
from app.features import FEATURE_COLUMNS


class EngagementRecommender:
    """Generates personalised engagement recommendations based on a user's
    feature vector and churn probability.

    Each recommendation has:
    - category   : area of concern (e.g. "recency", "frequency", "visibility")
    - suggestion : human-readable action the user can take
    - priority   : low / medium / high (based on how far from healthy the feature is)
    - metric     : the feature name that triggered this recommendation
    """

    def __init__(self):
        self.rules = [
            # (feature, healthy_threshold, direction, category, suggestion_template)
            {
                "feature": "days_since_last_push",
                "threshold": 90,
                "direction": "high",
                "category": "Recency",
                "priority": "high",
                "suggestion": (
                    "You haven't pushed code in {value} days. "
                    "Start with a small PR or issue comment to re-engage. "
                    "Regular contributions keep your profile active and visible."
                ),
            },
            {
                "feature": "pushes_per_day_of_account_life",
                "threshold": 0.005,
                "direction": "low",
                "category": "Frequency",
                "priority": "medium",
                "suggestion": (
                    "Your push frequency ({value}) is below the active-user baseline. "
                    "Try setting a weekly coding goal — even one commit per week "
                    "builds momentum."
                ),
            },
            {
                "feature": "star_to_fork_ratio",
                "threshold": 3.0,
                "direction": "low",
                "category": "Quality",
                "priority": "medium",
                "suggestion": (
                    "Your star-to-fork ratio is {value}. "
                    "High-quality READMEs, documentation, and examples attract "
                    "more stars. Consider adding a CONTRIBUTING.md."
                ),
            },
            {
                "feature": "has_recent_activity",
                "threshold": 1,
                "direction": "low",
                "category": "Recency",
                "priority": "high",
                "suggestion": (
                    "No recent activity detected. "
                    "Browse your notification feed or explore 'good first issue' "
                    "labels on projects you follow."
                ),
            },
            {
                "feature": "has_followers",
                "threshold": 1,
                "direction": "low",
                "category": "Visibility",
                "priority": "low",
                "suggestion": (
                    "You have no followers. Engage with other developers by "
                    "commenting on issues, reviewing PRs, and sharing your "
                    "projects on social platforms."
                ),
            },
            {
                "feature": "avg_stars_per_repo",
                "threshold": 10,
                "direction": "low",
                "category": "Quality",
                "priority": "low",
                "suggestion": (
                    "Your average stars per repo is {value}. "
                    "Focus on a single project, improve its documentation, "
                    "and promote it in relevant communities."
                ),
            },
            {
                "feature": "degree_centrality",
                "threshold": 0.3,
                "direction": "low",
                "category": "Network",
                "priority": "medium",
                "suggestion": (
                    "Your network centrality is low. Follow more developers "
                    "in your tech stack, star their repos, and join discussions "
                    "to build your GitHub presence."
                ),
            },
        ]

    def recommend(self, features: dict, churn_prob: float) -> list:
        """Generate engagement recommendations.

        Parameters
        ----------
        features : dict of feature_name -> value (all 16 features expected)
        churn_prob : float in [0, 1]

        Returns
        -------
        list of dicts, each with keys: category, suggestion, priority, metric
        """
        recs = []

        # Overall risk-level message
        if churn_prob >= 0.7:
            recs.append({
                "category": "Overall",
                "suggestion": (
                    "Your churn risk is critical ({:.0%}). "
                    "We recommend direct outreach to a community manager "
                    "or team lead to discuss blockers and motivation."
                ).format(churn_prob),
                "priority": "critical",
                "metric": "churn_probability",
            })
        elif churn_prob >= 0.5:
            recs.append({
                "category": "Overall",
                "suggestion": (
                    "Your churn risk is elevated ({:.0%}). "
                    "The suggestions below are tailored to your activity "
                    "patterns — addressing them can reduce your risk."
                ).format(churn_prob),
                "priority": "high",
                "metric": "churn_probability",
            })
        else:
            recs.append({
                "category": "Overall",
                "suggestion": (
                    "Your churn risk is low ({:.0%}). "
                    "Keep up the good work! Here are some tips to stay engaged."
                ).format(churn_prob),
                "priority": "info",
                "metric": "churn_probability",
            })

        # Feature-specific rules
        for rule in self.rules:
            feat = rule["feature"]
            val = features.get(feat, 0)
            if val is None:
                val = 0
            try:
                val_f = float(val)
            except (TypeError, ValueError):
                val_f = 0.0

            triggered = False
            if rule["direction"] == "high" and val_f > rule["threshold"]:
                triggered = True
            elif rule["direction"] == "low" and val_f < rule["threshold"]:
                triggered = True

            if triggered:
                suggestion = rule["suggestion"].format(value=round(val_f, 4))
                recs.append({
                    "category": rule["category"],
                    "suggestion": suggestion,
                    "priority": rule["priority"],
                    "metric": feat,
                })

        # Sort: critical > high > medium > low > info
        priority_order = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
        recs.sort(key=lambda r: priority_order.get(r["priority"], 5))

        return recs
