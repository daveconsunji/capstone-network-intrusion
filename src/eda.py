"""Step 3c - applied EDA. Figures go to reports/figures; numbers are printed for the report."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from config import *
FIG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=1.0)
BEN, ATK = "#2a9d8f", "#d1495b"

raw = pd.read_parquet(PROC_DIR / "train.parquet")                      # unscaled, cleaned
fe  = pd.read_parquet(PROC_DIR / "train_fe.parquet")                   # engineered + scaled
from features import engineer
eng = engineer(raw)

# 1. class balance ---------------------------------------------------------------------------
fam = raw["family"].value_counts()
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].bar(["Benign", "Attack"], [ (raw.y==0).sum(), (raw.y==1).sum()], color=[BEN, ATK])
ax[0].set_title("Binary target: benign is ~2% of flows"); ax[0].set_ylabel("flows (20% training sample)")
ax[0].set_ylim(0, (raw.y==1).sum()*1.22); ax[0].ticklabel_format(style="plain", axis="y")
for i,v in enumerate([(raw.y==0).sum(), (raw.y==1).sum()]): ax[0].text(i, v, f"{v:,}\n({100*v/len(raw):.1f}%)", ha="center", va="bottom")
ax[1].barh(fam.index[::-1], fam.values[::-1], color=[BEN if f=="Benign" else ATK for f in fam.index[::-1]])
ax[1].set_xscale("log"); ax[1].set_title("Attack families (log scale)"); ax[1].set_xlabel("flows")
plt.tight_layout(); plt.savefig(FIG_DIR / "01_class_balance.png", dpi=160); plt.close()
print("family counts:\n", fam.to_string())

# 2. benign vs attack on key features --------------------------------------------------------
key = ["Rate", "flow_duration", "bytes_per_pkt", "syn_ack_ratio", "IAT", "Header_Length"]
s = eng.sample(150_000, random_state=SEED)
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for a, c in zip(axes.ravel(), key):
    v = np.log1p(s[c].clip(lower=0))
    for y, col, nm in [(0, BEN, "Benign"), (1, ATK, "Attack")]:
        sns.kdeplot(v[s.y == y], ax=a, color=col, fill=True, alpha=.35, label=nm, warn_singular=False)
    a.set_title(f"log1p({c})"); a.set_xlabel(""); a.legend()
plt.suptitle("Benign vs attack flows: distributions of key features", y=1.01, fontsize=13)
plt.tight_layout(); plt.savefig(FIG_DIR / "02_key_feature_distributions.png", dpi=160, bbox_inches="tight"); plt.close()

# 3. correlation ------------------------------------------------------------------------------
cols = [c for c in fe.columns if c not in ("label","family","y")]
sc = fe[cols].sample(200_000, random_state=SEED)
corr = sc.corr()
fig, ax = plt.subplots(figsize=(13, 11))
sns.heatmap(corr, cmap="vlag", center=0, vmin=-1, vmax=1, ax=ax, cbar_kws={"shrink": .6}, xticklabels=True, yticklabels=True)
ax.tick_params(labelsize=6); ax.set_title("Feature correlation (scaled training sample)")
plt.tight_layout(); plt.savefig(FIG_DIR / "03_correlation_heatmap.png", dpi=160); plt.close()
up = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
hi = up[up.abs() > .95].sort_values(key=abs, ascending=False)
print(f"\npairs with |r|>0.95: {len(hi)}"); print(hi.head(25).round(3).to_string())
hi.round(4).to_csv(PROC_DIR / "high_corr_pairs.csv")

# 4. family profile heatmap ---------------------------------------------------------------------
prof = fe.groupby("family")[cols].mean()
var_order = prof.var().sort_values(ascending=False).index[:20]
fig, ax = plt.subplots(figsize=(13, 5.5))
sns.heatmap(prof[var_order], cmap="vlag", center=0, annot=True, fmt=".1f", annot_kws={"size": 6}, ax=ax, cbar_kws={"shrink": .7})
ax.set_title("Mean standardised value by traffic family (20 most discriminating features)")
plt.xticks(rotation=60, ha="right"); plt.tight_layout(); plt.savefig(FIG_DIR / "04_family_profile.png", dpi=160); plt.close()

# 5. outlier summary + zero-inflation -------------------------------------------------------------
num = raw.drop(columns=["label","family","y"])
q1, q3 = num.quantile(.25), num.quantile(.75); iqr = q3-q1
out_rate = (((num > q3+1.5*iqr) | (num < q1-1.5*iqr)).mean()*100).sort_values(ascending=False)
by_cls = pd.DataFrame({"outlier_pct_benign": ((num[raw.y==0] > (q3+1.5*iqr)) | (num[raw.y==0] < (q1-1.5*iqr))).mean()*100,
                       "outlier_pct_attack": ((num[raw.y==1] > (q3+1.5*iqr)) | (num[raw.y==1] < (q1-1.5*iqr))).mean()*100}).round(1)
print("\noutlier % by class (top 8 by attack share):"); print(by_cls.sort_values("outlier_pct_attack", ascending=False).head(8).to_string())
