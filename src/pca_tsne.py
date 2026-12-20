"""Step 3e - dimensionality reduction: PCA (variance + 2-D view) and t-SNE (visual check of separability)."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from config import *
sns.set_theme(style="whitegrid")
sel = json.load(open(MODEL_DIR / "selected_features.json"))["selected"]
tr = pd.read_parquet(PROC_DIR / "train_fe.parquet")
w = pd.concat([g.sample(min(len(g), 40_000), random_state=SEED) for _, g in tr.groupby("family")])

pca = PCA().fit(w[sel]); cum = pca.explained_variance_ratio_.cumsum()
for t in (.90, .95, .99): print(f"components for {int(t*100)}% variance: {int(np.searchsorted(cum, t)+1)} of {len(sel)}")
print("PC1/PC2 variance:", pca.explained_variance_ratio_[:2].round(3))
pal = dict(zip(sorted(w.family.unique()), sns.color_palette("tab10", w.family.nunique())))
pal["Benign"] = "#2a9d8f"

fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
ax[0].plot(range(1, len(cum)+1), cum, marker="o", ms=3, color="#264653")
for t in (.90, .95, .99): ax[0].axhline(t, ls=":", c="grey"); ax[0].text(len(cum)*.55, t-.02, f"{int(t*100)}% at {int(np.searchsorted(cum,t)+1)} components", fontsize=8)
ax[0].set_xlabel("principal components"); ax[0].set_ylabel("cumulative explained variance"); ax[0].set_title("PCA: how many dimensions carry the signal?")
s2 = w.groupby("family", group_keys=False).apply(lambda g: g.sample(min(len(g), 3000), random_state=SEED), include_groups=False) if False else pd.concat([g.sample(min(len(g), 3000), random_state=SEED) for _, g in w.groupby("family")])
P = pca.transform(s2[sel])[:, :2]
for f in pal: 
    m = (s2.family == f).values; ax[1].scatter(P[m,0], P[m,1], s=4, alpha=.5, color=pal[f], label=f)
ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2"); ax[1].set_title("First two components by traffic family"); ax[1].legend(markerscale=4, fontsize=8)
plt.tight_layout(); plt.savefig(FIG_DIR / "05_pca.png", dpi=160); plt.close()

ts = pd.concat([g.sample(min(len(g), 700), random_state=SEED) for _, g in w.groupby("family")])
Z = PCA(n_components=20, random_state=SEED).fit_transform(ts[sel])
E = TSNE(n_components=2, perplexity=40, init="pca", learning_rate="auto", random_state=SEED).fit_transform(Z)
fig, ax = plt.subplots(figsize=(8.5, 6.5))
for f in pal:
    m = (ts.family == f).values; ax.scatter(E[m,0], E[m,1], s=6, alpha=.65, color=pal[f], label=f)
ax.set_title(f"t-SNE of {len(ts):,} flows (stratified by family)"); ax.legend(markerscale=3, fontsize=8); ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.savefig(FIG_DIR / "06_tsne.png", dpi=160); plt.close()

# artefact check on the single most informative feature
raw = pd.read_parquet(PROC_DIR / "train.parquet")
print("\nIAT quantiles by class:\n", raw.groupby("y")["IAT"].quantile([.01,.25,.5,.75,.99]).unstack().round(0).to_string())
print("\nIAT median by family:\n", raw.groupby("family")["IAT"].median().round(0).to_string())
