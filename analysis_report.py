"""
Generate all plots and metrics for the written report.
Produces: PCA elbow, 2D scatter, network graph, model comparison.
"""
import os, warnings, json
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_CSV = os.path.join(ROOT, "data", "raw", "raw_users.csv")
FIGS = os.path.join(ROOT, "data", "raw")
os.makedirs(FIGS, exist_ok=True)

# ── 1. Load & engineer features ──────────────────────────────────────
from app.features import engineer_features, FEATURE_COLUMNS
from app.scraper import scrape_users

raw_df = scrape_users([], save_dir=None)
if raw_df.empty:
    raw_df = pd.read_csv(RAW_CSV)

df = engineer_features(raw_df)

# ── 2. Build churn label (90-day threshold) ──────────────────────────
CHURN_THRESHOLD = 90
df["churn"] = (df["days_since_last_push"] > CHURN_THRESHOLD).astype(int)

# ── 3. Build network graph from raw data ─────────────────────────────
G = nx.Graph()
for _, row in raw_df.iterrows():
    G.add_node(row["username"], followers=row.get("followers", 0),
               following=row.get("following", 0))
users_list = list(raw_df["username"])
n_users = len(users_list)
for i in range(n_users):
    f1 = raw_df.iloc[i].get("followers", 0) or 0
    if f1 <= 0:
        continue
    for j in range(i + 1, n_users):
        f2 = raw_df.iloc[j].get("followers", 0) or 0
        if f2 > 0:
            w = float((f1 * f2) ** 0.5)
            G.add_edge(users_list[i], users_list[j], weight=w)

deg_cent = nx.degree_centrality(G)
bet_cent = nx.betweenness_centrality(G, weight="weight", normalized=True)
raw_df["degree_centrality"] = raw_df["username"].map(deg_cent).fillna(0.0)
raw_df["betweenness_centrality"] = raw_df["username"].map(bet_cent).fillna(0.0)

# Re-engineer with centrality values
df_w_centrality = engineer_features(raw_df)
df_w_centrality["churn"] = (df_w_centrality["days_since_last_push"] > CHURN_THRESHOLD).astype(int)

# ── 4. Split into model comparison sets ──────────────────────────────
# Original features: exclude centrality columns
orig_cols = [c for c in FEATURE_COLUMNS if c not in ("degree_centrality", "betweenness_centrality")]
X_orig = df[orig_cols].values
y = df["churn"].values

# All 16 features no PCA
X_all = df_w_centrality[FEATURE_COLUMNS].values
y_all = df_w_centrality["churn"].values

# ── 5. PCA Elbow Plot ───────────────────────────────────────────────
scaler_full = StandardScaler()
X_scaled = scaler_full.fit_transform(X_all)
max_comp = min(X_scaled.shape[0], X_scaled.shape[1], 14)
pca_full = PCA(n_components=max_comp)
pca_full.fit(X_scaled)
ev_ratio = pca_full.explained_variance_ratio_
cumulative = ev_ratio.cumsum()
n_95 = int((cumulative >= 0.95).argmax()) + 1

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(range(1, max_comp + 1), ev_ratio, alpha=0.7, color="#58a6ff",
              label="Individual variance")
line = ax.plot(range(1, max_comp + 1), cumulative, "o-", color="#f0883e",
               linewidth=2, label="Cumulative variance")
ax.axhline(y=0.95, color="#f85149", linestyle="--", linewidth=1.2,
           label=f"95% threshold (n={n_95})")
for i, v in enumerate(cumulative):
    ax.annotate(f"{v:.2%}", (i+1, v), textcoords="offset points",
                xytext=(0, 8), fontsize=7, ha="center", color="#c9d1d9")
ax.set_xlabel("Principal Component", fontsize=12)
ax.set_ylabel("Explained Variance Ratio", fontsize=12)
ax.set_title("PCA Elbow Plot — GitHub Churn Data", fontsize=14, fontweight="bold")
ax.legend(fontsize=10)
ax.set_facecolor("#0d1117")
fig.patch.set_facecolor("#0d1117")
ax.tick_params(colors="#c9d1d9")
ax.xaxis.label.set_color("#c9d1d9")
ax.yaxis.label.set_color("#c9d1d9")
ax.title.set_color("#c9d1d9")
for spine in ax.spines.values():
    spine.set_color("#30363d")
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "pca_elbow.png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"PCA elbow saved. {n_95} components reach 95% variance.")

# ── 6. 2D PCA Scatter ────────────────────────────────────────────────
pca_2d = PCA(n_components=2, random_state=42)
X_pca_2d = pca_2d.fit_transform(X_scaled)
v1, v2 = pca_2d.explained_variance_ratio_

fig, ax = plt.subplots(figsize=(8, 6))
colors = ["#3fb950" if lbl == 0 else "#f85149" for lbl in y_all]
ax.scatter(X_pca_2d[:, 0], X_pca_2d[:, 1], c=colors, s=100, edgecolors="white",
           linewidth=0.5, alpha=0.9)
for i, username in enumerate(raw_df["username"]):
    ax.annotate(username, (X_pca_2d[i, 0], X_pca_2d[i, 1]),
                textcoords="offset points", xytext=(5, 5), fontsize=7, color="#c9d1d9")
ax.set_xlabel(f"PC1 ({v1:.1%} variance)", fontsize=11)
ax.set_ylabel(f"PC2 ({v2:.1%} variance)", fontsize=11)
ax.set_title("2D PCA Projection — Users Colored by Churn Label", fontsize=13, fontweight="bold")
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor="#3fb950", label="Active (0)"),
                   Patch(facecolor="#f85149", label="Churned (1)")]
ax.legend(handles=legend_elements, fontsize=10)
ax.set_facecolor("#0d1117")
fig.patch.set_facecolor("#0d1117")
ax.tick_params(colors="#c9d1d9")
ax.xaxis.label.set_color("#c9d1d9")
ax.yaxis.label.set_color("#c9d1d9")
ax.title.set_color("#c9d1d9")
for spine in ax.spines.values():
    spine.set_color("#30363d")
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "pca_2d_scatter.png"), dpi=150, bbox_inches="tight")
plt.close()
print("2D PCA scatter saved.")

# ── 7. Network Graph Visualization ────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 8))
node_colors = ["#3fb950" if y_all[i] == 0 else "#f85149" for i, _ in enumerate(G.nodes())]
node_sizes = [200 + (deg_cent.get(n, 0) * 3000) for n in G.nodes()]
pos = nx.spring_layout(G, k=1.5, seed=42, weight="weight")
nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors, node_size=node_sizes,
                       edgecolors="white", linewidths=0.5, alpha=0.9)
edges = G.edges(data=True)
weights = [d["weight"] ** 0.2 for _, _, d in edges]
nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.3, width=weights, edge_color="#58a6ff")
nx.draw_networkx_labels(G, pos, ax=ax, font_size=8, font_color="#c9d1d9")
legend_elements = [Patch(facecolor="#3fb950", label="Active"),
                   Patch(facecolor="#f85149", label="Churned")]
ax.legend(handles=legend_elements, fontsize=10, loc="upper right")
ax.set_title("GitHub User Network Graph — Edges Weighted by Follower Similarity", fontsize=13, fontweight="bold")
ax.set_facecolor("#0d1117")
fig.patch.set_facecolor("#0d1117")
ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "network_graph.png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"Network graph saved ({G.number_of_nodes()} nodes, {G.number_of_edges()} edges).")

# Network stats
deg_vals = np.array(list(dict(G.degree()).values()))
print(f"  Avg degree: {deg_vals.mean():.2f}, Density: {nx.density(G):.4f}")

# ── 8. Model Comparison ──────────────────────────────────────────────
models = {}

# Model A: Original 14 features, no PCA, RF
pipe_a = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
])
X_a = pd.get_dummies(pd.DataFrame(X_orig, columns=orig_cols), drop_first=False)

# Model B: All 16 features + PCA → RF (current pipeline)
pipe_b = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=0.95, random_state=42)),
    ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
])

# Model C: All 16 features, no PCA, RF
pipe_c = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
])

X_bc = pd.get_dummies(pd.DataFrame(X_all, columns=FEATURE_COLUMNS), drop_first=False)

results = {}
for name, pipe, X, y_data in [
    ("Original 14 features", pipe_a, X_a, y),
    ("16 features + PCA", pipe_b, X_bc, y_all),
    ("16 features, no PCA", pipe_c, X_bc, y_all),
]:
    cv_scores = cross_val_score(pipe, X, y_data, cv=min(5, len(y_data) // 2), scoring="accuracy")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_data, test_size=0.2, random_state=42, stratify=y_data
    )
    pipe.fit(X_train, y_train)
    train_acc = pipe.score(X_train, y_train)
    test_acc = pipe.score(X_test, y_test)
    n_feats = X.shape[1]
    results[name] = {
        "n_features": n_feats,
        "cv_mean": float(cv_scores.mean()),
        "cv_std": float(cv_scores.std()),
        "train_acc": float(train_acc),
        "test_acc": float(test_acc),
    }
    # Feature importances
    rf = pipe.named_steps["clf"]
    importances = rf.feature_importances_
    # If PCA, we can't map back to original features
    if "pca" in pipe.named_steps:
        n_comp = pipe.named_steps["pca"].n_components_
        if isinstance(n_comp, float):
            n_comp = pipe.named_steps["pca"].components_.shape[0]
        results[name]["n_components_pca"] = int(n_comp)
    else:
        feat_imp = sorted(zip(X.columns, importances), key=lambda x: -x[1])
        results[name]["top_features"] = [{"feature": f, "importance": round(v, 4)} for f, v in feat_imp[:5]]
    print(f"{name:40s}  CV={cv_scores.mean():.4f}±{cv_scores.std():.4f}  Test={test_acc:.4f}")

# ── 9. Save results as JSON for the report ──────────────────────────
with open(os.path.join(ROOT, "model_comparison.json"), "w") as f:
    json.dump(results, f, indent=2)

# Feature importances from the full model (no PCA)
final_pipe = pipe_c
rf_final = final_pipe.named_steps["clf"]
final_importances = sorted(zip(FEATURE_COLUMNS, rf_final.feature_importances_), key=lambda x: -x[1])

print("\n=== Final Model Feature Importances (16 features, no PCA) ===")
for feat, imp in final_importances:
    print(f"  {feat:40s}  {imp:.4f}")

# Also compute the current model's importance (with PCA) - get PCA + RF
pipe_current = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=0.95, random_state=42)),
    ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
])
pipe_current.fit(X_bc, y_all)
rf_cur = pipe_current.named_steps["clf"]
pca_cur = pipe_current.named_steps["pca"]
# Map PCA components' importance back to original features
pca_comp_imp = np.abs(pca_cur.components_).T @ rf_cur.feature_importances_
pca_feat_imp = sorted(zip(FEATURE_COLUMNS, pca_comp_imp), key=lambda x: -x[1])
print("\n=== Current Pipeline Feature Importance (mapped through PCA) ===")
for feat, imp in pca_feat_imp:
    print(f"  {feat:40s}  {imp:.4f}")

print("\nAll analysis complete.")
