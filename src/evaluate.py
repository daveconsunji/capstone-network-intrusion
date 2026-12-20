"""Step 4f - compare models: headline metrics, per-family recall, leakage check, ROC curves, workload KPIs."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score
from modeling import *
sns.set_theme(style="whitegrid")
meta_v = pd.read_parquet(PROC_DIR / "validation_fe.parquet", columns=["y", "family", "label"])
meta_t = pd.read_parquet(PROC_DIR / "test_fe.parquet", columns=["y", "family", "label", "seen_in_train"])
yv, yt = meta_v.y.values, meta_t.y.values
NAMES = {"logreg": "Logistic Regression", "tree": "Decision Tree", "rf": "Random Forest", "xgb": "XGBoost", "isoforest": "Isolation Forest", "mlp": "Neural net (MLP)"}

def op(sv, st, fpr, mask=None):
    thr = np.quantile(sv[yv == 0], 1 - fpr)
    achieved = (sv[yv == 0] > thr).mean()
    if achieved < fpr / 2: return None, thr                        # discrete scores: this operating point is unreachable
    flag = st > thr; m = np.ones(len(yt), bool) if mask is None else mask
    return {"recall": flag[(yt == 1) & m].mean(), "fa": flag[(yt == 0) & m].mean()}, thr

rows = []
for variant, suf in [("with IAT", ""), ("without IAT", "_noiat")]:
    for k, nm in NAMES.items():
        sv, st = load_scores(k + suf)
        r = {"variant": variant, "model": nm, "roc_auc": roc_auc_score(yt, st), "pr_auc_attack": average_precision_score(yt, st)}
        for f in (.01, .001):
            o, _ = op(sv, st, f)
            r[f"recall@{f:.1%}FA"] = np.nan if o is None else o["recall"]; r[f"test_FA@{f:.1%}"] = np.nan if o is None else o["fa"]
        rows.append(r)
res = pd.DataFrame(rows); res.round(4).to_csv(PROC_DIR / "model_comparison.csv", index=False)
pd.set_option("display.width", 220); print(res.round(4).to_string(index=False))

# per-family recall at the 1% false-alarm operating point ---------------------------------------
fams = [f for f in sorted(meta_t.family.unique()) if f != "Benign"]
fr = {}
for k, nm in NAMES.items():
    sv, st = load_scores(k); thr = np.quantile(sv[yv == 0], .99); flag = st > thr
    fr[nm] = {f: flag[(meta_t.family == f).values].mean() for f in fams}
fr = pd.DataFrame(fr).T; fr["worst family"] = fr[fams].min(axis=1); fr.round(4).to_csv(PROC_DIR / "family_recall.csv")
print("\nPer-family recall at 1% false alarms (with IAT):\n", fr.round(3).to_string())
fig, ax = plt.subplots(figsize=(9, 4.2)); sns.heatmap(fr[fams], annot=True, fmt=".3f", cmap="RdYlGn", vmin=.5, vmax=1, ax=ax, cbar_kws={"label": "attack recall"})
ax.set_title("Attack capture by family (threshold set for 1% false alarms)"); plt.tight_layout(); plt.savefig(FIG_DIR / "09_family_recall.png", dpi=160); plt.close()

# per attack type for the best two models on the weakest families ---------------------------------
sv, st = load_scores("xgb"); thr = np.quantile(sv[yv == 0], .99); flag = st > thr
t = pd.DataFrame({"label": meta_t.label, "family": meta_t.family, "flag": flag})[meta_t.y.values == 1]
pt = t.groupby(["family", "label"]).flag.agg(["mean", "size"]).rename(columns={"mean": "recall", "size": "n"}).sort_values("recall")
pt.round(4).to_csv(PROC_DIR / "xgb_attack_type_recall.csv"); print("\nXGBoost weakest attack types (1% FA):\n", pt.head(10).round(3).to_string())

# leakage check: remove test rows whose features also occur in the training sample ----------------
print("\nLeakage check (recall at 1% FA, all test rows vs rows NOT seen in training):")
unseen = ~meta_t.seen_in_train.values
for k in ["xgb", "rf", "isoforest"]:
    sv, st = load_scores(k); a, _ = op(sv, st, .01); b, _ = op(sv, st, .01, unseen); print(f"  {NAMES[k]:18s} all={a['recall']:.4f}  unseen-only={b['recall']:.4f}  (n_test_seen={int((~unseen).sum())})")

# ROC curves -----------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for k, nm in NAMES.items():
    for a, zoom in zip(ax, [False, True]):
        sv, st = load_scores(k); fpr, tpr, _ = roc_curve(yt, st); a.plot(fpr, tpr, label=nm)
ax[0].set_title("ROC curves (test)"); ax[1].set_xlim(0, .05); ax[1].set_ylim(.9, 1.001); ax[1].set_title("Zoom: low false-alarm region")
for a in ax: a.set_xlabel("false alarm rate (benign flagged)"); a.set_ylabel("attack recall")
ax[1].legend(fontsize=8, loc="lower right"); plt.tight_layout(); plt.savefig(FIG_DIR / "10_roc.png", dpi=160); plt.close()

# headline comparison bars ----------------------------------------------------------------------------
w = res[res.variant == "with IAT"].set_index("model"); n = res[res.variant == "without IAT"].set_index("model")
fig, ax = plt.subplots(figsize=(10, 4.5)); x = np.arange(len(NAMES)); bw = .2
ax.bar(x - 1.5*bw, w["recall@1.0%FA"], bw, label="1% FA, with IAT", color="#264653"); ax.bar(x - .5*bw, n["recall@1.0%FA"], bw, label="1% FA, without IAT", color="#8ab6b0")
ax.bar(x + .5*bw, w["recall@0.1%FA"].fillna(0), bw, label="0.1% FA, with IAT", color="#e76f51"); ax.bar(x + 1.5*bw, n["recall@0.1%FA"].fillna(0), bw, label="0.1% FA, without IAT", color="#f4b6a6")
ax.set_xticks(x); ax.set_xticklabels(list(NAMES.values()), rotation=15); ax.set_ylim(.6, 1.005); ax.set_ylabel("attack recall (test)")
ax.set_title("Attack capture at fixed false-alarm rates (0 bar = operating point unreachable)"); ax.legend(fontsize=8, ncol=2, loc="lower left")
plt.tight_layout(); plt.savefig(FIG_DIR / "11_model_comparison.png", dpi=160); plt.close()
