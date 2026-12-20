"""Step 3f - explainability: SHAP on an exploratory XGBoost model (binary: benign vs attack)."""
import json, numpy as np, pandas as pd, xgboost as xgb, shap, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, recall_score
from config import *
sel = json.load(open(MODEL_DIR / "selected_features.json"))["selected"]
tr = pd.read_parquet(PROC_DIR / "train_fe.parquet"); va = pd.read_parquet(PROC_DIR / "validation_fe.parquet")
w = pd.concat([g.sample(min(len(g), 25_000), random_state=SEED) for _, g in tr.groupby("family")])
wt = w["y"].map({0: (w.y==1).sum()/(w.y==0).sum(), 1: 1.0})

def fit(cols):
    m = xgb.XGBClassifier(n_estimators=150, max_depth=6, learning_rate=.15, subsample=.8, colsample_bytree=.8,
                          tree_method="hist", n_jobs=1, random_state=SEED)
    return m.fit(w[cols], w["y"], sample_weight=wt)

vs = va.sample(250_000, random_state=SEED)
res = {}
for name, cols in [("selected 33 features", sel), ("selected minus IAT", [c for c in sel if c != "IAT"])]:
    m = fit(cols); p = m.predict_proba(vs[cols])[:, 1]; pred = (p > .5).astype(int)
    res[name] = (roc_auc_score(vs.y, p), recall_score(vs.y, pred), recall_score(vs.y, pred, pos_label=0))
    print(f"{name:24s} AUC={res[name][0]:.4f}  attack recall={res[name][1]:.4f}  benign recall={res[name][2]:.4f}")
    if name.startswith("selected 33"): model = m
model.save_model(str(MODEL_DIR / "xgb_selected_explore.json"))

bs = pd.concat([g.sample(min(len(g), 300), random_state=SEED) for _, g in va.groupby("family")])
sv = shap.TreeExplainer(model).shap_values(bs[sel])
imp = pd.Series(np.abs(sv).mean(0), index=sel).sort_values(ascending=False)
print("\nmean |SHAP| top 12:\n", imp.head(12).round(3).to_string())
imp.round(4).to_csv(PROC_DIR / "shap_importance.csv")
plt.figure(); shap.summary_plot(sv, bs[sel], show=False, max_display=15, plot_size=(9, 6.5))
plt.title("SHAP: what drives the attack score"); plt.tight_layout(); plt.savefig(FIG_DIR / "07_shap_beeswarm.png", dpi=160, bbox_inches="tight"); plt.close()
plt.figure(); shap.summary_plot(sv, bs[sel], plot_type="bar", show=False, max_display=15, plot_size=(8, 5.5))
plt.title("Mean |SHAP| (binary model)"); plt.tight_layout(); plt.savefig(FIG_DIR / "08_shap_bar.png", dpi=160, bbox_inches="tight"); plt.close()
