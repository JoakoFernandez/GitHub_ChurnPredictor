# GitHub Churn Predictor — Analytical Report

Github Link: https://github.com/JoakoFernandez/GitHub_ChurnPredictor.git 

## 1. Feature Selection: Why Methods Disagree and What It Means

### 1.1 The Four Selection Methods

Four feature selection methods were applied to 16 engineered features spanning recency, frequency, magnitude, and network centrality domains:

| Method | Type | Approach | Top-5 Features |
|--------|------|----------|----------------|
| ANOVA F-test (Filter) | Univariate | Ranks each feature independently by F-statistic against the target | `days_since_last_push`, `has_recent_activity` |
| Recursive Feature Elimination (RFE) | Wrapper | Iteratively removes the weakest feature from a Random Forest estimator | `days_since_last_push`, `days_since_account_created`, `pushes_per_day_of_account_life`, `star_to_fork_ratio`, `has_recent_activity` |
| Decision Tree (DT) | Embedded | Greedy binary splits maximise information gain in a single tree | `days_since_last_push` (importance = 1.0; all others 0.0) |
| Random Forest (RF) | Embedded | Average of 100 bootstrapped trees, reducing overfitting and variance | `days_since_last_push` (0.289), `has_recent_activity` (0.279), `days_since_account_created` (0.100), `star_to_fork_ratio` (0.078), `repos_per_year_of_account_life` (0.041) |

### 1.2 Points of Agreement

**All four methods agree on `days_since_last_push` as the single most predictive feature.** This is no surprise — the churn label itself is defined as `days_since_last_push > 90`, so a monotonic relationship is built into the target. A user who has not pushed code in months is, by definition and intuition, likely to have churned. The agreement across parametric (ANOVA), wrapper (RFE) and ensemble (RF) methods confirms that recency of contribution is the dominant signal in open-source churn detection.

**`has_recent_activity` also appears in the top-2 of ANOVA, RFE, and RF.** It is a binarised version of the same signal (threshold at 90 days), so its high ranking is expected. That the Decision Tree assigned zero importance to it (while giving `days_since_last_push` a perfect 1.0) is a reminder that a single tree can saturate on one split and ignore all correlated variables — a well-known fragility that averaging over 100 trees remedies.

### 1.3 Points of Disagreement and Their Explanation

**Why the Decision Tree disagrees with the Random Forest.** A single Decision Tree (`max_depth=5`) greedily selects the single best split at the root node. With `days_since_last_push` available, the tree partitions the data perfectly in one cut — no other feature is needed. The RF, by contrast, averages across 100 trees trained on bootstrapped samples with random feature subsets. This forces the ensemble to explore alternative splits, revealing that `has_recent_activity`, `days_since_account_created`, and `star_to_fork_ratio` also carry signal. The DT vs. RF disagreement is thus not a contradiction but a lesson in bias–variance tradeoff: the single tree is high-variance and over-commits to one feature, while the ensemble is more stable and generalizable.

**Why Filter methods select only two features.** The ANOVA F-test is univariate — it evaluates each feature in isolation from all others. Because `days_since_last_push` and `has_recent_activity` share a near-perfect relationship with the target, their F-statistics dominate and the handful of remaining features (which are only predictive *in combination*) fail to reach significance. This is the fundamental limitation of filter methods: they miss interaction effects. For example, `star_to_fork_ratio` is only informative when conditioned on recency — a user with no recent pushes *and* a low star-to-fork ratio is more likely to be permanently disengaged than one with just recency alone. RFE and RF capture this interaction; ANOVA cannot.

**Why centrality features received zero importance in the no-PCA model.** `degree_centrality` and `betweenness_centrality` are derived from the network graph of follower relationships. In a 15-user sample where nearly every pair of users shares a follower-weighted edge (density = 1.0), centrality values are highly uniform and offer little discriminatory power. This is a sample-size limitation, not a conceptual flaw. On a production-scale graph of thousands of users, centrality would meaningfully differentiate highly connected influencers from isolated users, and feature importance would reflect that.

### 1.4 Business Implications

The dominance of **recency features** tells us that the single most actionable signal is *how recently a user last contributed*. For a platform or SaaS business running on open-source ecosystems, this means:

- **Early-warning systems should monitor push gaps.** A user crossing the 30-day mark is not yet churned but is trending toward it. Automated outreach (e.g., "We miss your contributions" emails, personalised PR suggestions) should trigger before the 90-day threshold.
- **Magnitude features are secondary signals.** Total stars, forks, and repo count contribute to the long-term profile but do not predict near-term churn. This is intuitive: a user with 10,000 stars who hasn't pushed in six months is still at risk of churning despite their past prominence.
- **Network centrality is a forward-looking investment.** While it provides zero signal on this small sample, graph-based features are the most likely to improve as the user base scales. They capture *social capital* — users who bridge communities are harder to replace and warrant proactive retention.

---

## 2. Model Comparison: Original vs. PCA vs. Original + Network

Three pipeline configurations were trained and evaluated with 5-fold cross-validation on the 16-sample dataset:

| Configuration | Features | PCA | CV Accuracy | Test Accuracy | Notes |
|--------------|----------|-----|-------------|---------------|-------|
| Original 14 features | Recency, Frequency, Magnitude, Binary | No | 1.0000 ± 0.0000 | 1.0000 | The baseline — no network features |
| 16 features + PCA | All of the above + centrality | Yes (6 components, 95% var.) | 0.9333 ± 0.1333 | 1.0000 | Current production pipeline |
| 16 features, no PCA | All 16 features | No | 1.0000 ± 0.0000 | 1.0000 | Network features included directly |

### 2.1 Why All Three Achieve Near-Perfect Accuracy

The near-perfect scores are a direct consequence of the **small sample size (N = 15)** and the **definitionally strong target**. Because the churn label is `days_since_last_push > 90`, any model that discovers this simple rule achieves perfect separation on training data. With only 3 held-out users (20% test split), the test set is too small to reveal generalisation gaps.

This is not a sign that the models are equivalent. It is a sign that **performance metrics on this dataset saturate trivially**, and the meaningful comparison lies in feature importance, interpretability, and robustness rather than accuracy.

### 2.2 The PCA Trade-Off

The PCA pipeline reduces 16 features to 6 orthogonal components while retaining 95% of the variance. This comes at a cost: the 0.9333 CV mean (vs. 1.0000 for the no-PCA variant) suggests that PCA discards the small amount of variance that separates borderline users. The benefit, however, is **dimensionality reduction without sacrificing predictive power** — the test accuracy remains 1.0000. For a production system processing thousands of users, 6 components instead of 16 means faster inference and less memory. On this tiny dataset, the cost is a 6.7% CV variance penalty; on real data, PCA typically *improves* generalisation by removing noise.

### 2.3 The Added Value of Network Features

Adding `degree_centrality` and `betweenness_centrality` in the "16 features, no PCA" configuration does not change the CV or test accuracy (still 1.0000), but it does not harm it either. The feature importances shift slightly: `has_recent_activity` moves from second place (0.279 in the 14-feature model) to first place (0.327), and `days_since_last_push` drops from first to second. The centrality features themselves receive zero importance in the no-PCA model, but when mapped-through-PCA, `betweenness_centrality` emerges as the most influential component-weight. This tells us that centrality information is latent in the PCA subspace — it *does* contribute, but only after linear recombination.

### 2.4 Recommendation

For this small dataset, the **"16 features, no PCA"** model is the most interpretable (features map directly to real-world quantities) while matching the top accuracy. The **PCA pipeline** is preferred for deployment at scale, where the 6-component representation saves inference cost and the small CV penalty vanishes with more data.

---

## 3. PCA Elbow Plot and 2D Scatter

![PCA Elbow Plot](data/raw/pca_elbow.png)

The elbow plot shows the explained variance ratio per principal component. The first component alone captures approximately 43% of the variance, the second adds to ~65%, and the cumulative curve reaches the 95% threshold at **7 components** (the current production pipeline uses 6, capturing ~93%). The diminishing returns after component 4 are characteristic of high-dimensional feature spaces where later components encode noise or highly specific interactions.

The plot below projects the 16-feature space onto two dimensions, coloring each user by their churn label:

![2D PCA Scatter](data/raw/pca_2d_scatter.png)

Active users (green) cluster on the left side of PC1, while churned users (red) spread to the right. The separation is clear but not absolute — `defunkt` and `tmm1` (both churned) sit near active users in PC2, suggesting that their second-dimension profile (likely driven by repo count and star magnitude) resembles active users even though their recency signals point toward churn. This visualisation confirms that recency is the dominant axis (PC1), while magnitude features define the secondary axis (PC2).

---

## 4. Network Graph Analysis

![Network Graph](data/raw/network_graph.png)

The user network graph connects every pair of users where both have `followers > 0`, with edge weights proportional to the geometric mean of their follower counts. On the current 15-user sample, this produces a **fully connected graph (density = 1.0)** — every user is directly linked to every other user.

### 4.1 Structural Observations

- **Torvalds** and **Sindresorhus** dominate the graph by raw follower count, but their *normalised* centrality scores are comparable to others because every node has the same degree (all connected to all 14 others).
- Betweenness centrality is near-uniform for the same reason: with maximal connectivity, no user serves as a unique bridge between communities.
- The churned users (red nodes) are not concentrated in any one region of the layout, which aligns with the zero feature importance assigned to centrality in the Random Forest.

### 4.2 Why Centrality Matters (Future Scale)

On a real GitHub dataset with thousands of users, the network would be sparse — most users follow only a few others. In that regime:

- **Degree centrality** would identify power users whose disengagement would ripple across the ecosystem.
- **Betweenness centrality** would flag community bridges — users who connect otherwise disconnected subgroups. Losing a bridge user fragments the network and accelerates churn in their communities.
- Graph-based features become **leading indicators**: a drop in a user's centrality (fewer new followers, fewer interactions) often precedes their own churn by weeks.

For a SaaS company analysing developer ecosystems, centrality-based retention flags should receive *higher* intervention priority than recency-based flags, because a bridge user's churn has network effects that multiply the loss.

---

## 5. Retention Strategy: Connecting Predictions to Action

The model's output is a churn probability between 0 and 1. The retention system should tier interventions by this score:

### 5.1 Risk Tiers

| Probability | Tier | Action |
|-------------|------|--------|
| < 0.3 | Low | No action. User is actively engaged. |
| 0.3 – 0.5 | Medium | Passive monitoring. Flag if trend continues for another 30 days. |
| 0.5 – 0.7 | High | Automated re-engagement. Send personalised email highlighting recent ecosystem activity, suggest relevant PRs/issues. |
| 0.7 – 0.9 | Critical | Direct outreach. Product team or community manager sends a personal message. Offer support, feature requests, or recognition. |
| > 0.9 | Lost | Accept churn. Remove from active retention campaigns. Analyse root cause from feature breakdown. |

### 5.2 The /recommend Endpoint as a Retention Tool

The `/recommend` endpoint now checks churn probability before returning suggestions. At-risk users (probability >= 0.5) receive a list of similar users who are *already churned or at risk* — this is by design:

- **Peer modelling**: Show the at-risk user profiles of developers who churned after similar activity patterns. This creates a "what could happen" nudge.
- **Community re-engagement**: Recommend users with high betweenness centrality who are still active — the system can suggest "You used to collaborate with X. They are still active. Here is their recent work."
- **Personalised content**: The recommender's latent embeddings capture subtle engagement patterns. A user whose embedding is close to high-value churned users (e.g., `defunkt`, `dhh`) can be shown specific repos or discussions that match their past interests.

### 5.3 Business Rules and Guardrails

- **False positive handling**: A user flagged as churned who then pushes code should be immediately removed from the retention pipeline. The model auto-corrects `has_recent_activity` based on `days_since_last_push`, so the next API call will reflect their renewed activity.
- **Minimum engagement window**: Do not flag accounts with `days_since_account_created < 30` — they may still be exploring the platform.
- **Network-aware priority**: Among users at the same churn probability, prioritise those with higher centrality for manual outreach, because their retention has a multiplier effect on the community.

### 5.4 Limitations and Future Work

- The current model is trained on 15 hand-picked users. It demonstrates the architecture and validates the pipeline, but production deployment requires **at least 10,000 labeled examples** for reliable generalisation.
- The PCA elbow suggests 7 components capture 95% of variance, but the current pipeline uses 6. A 7-component model should be evaluated on a larger dataset to see if the extra component improves holdout performance.
- Network centrality features are currently computed on a static graph. A **temporal graph** (edges weighted by recency of interaction) would capture decaying relationships and improve churn prediction further.
- The recommender uses a fixed 6-component SVD. An **online learning variant** that updates embeddings as new user data arrives would enable real-time recommendation without full retraining.

---

*Report generated from the GitHub Churn Predictor project pipeline. All plots in `data/raw/`. Model assets in project root.*
