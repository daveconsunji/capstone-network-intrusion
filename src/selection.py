"""Step 3d - feature selection: filter (variance + mutual information + correlation pruning) and embedded (XGBoost gain)."""
import json, numpy as np, pandas as pd, xgboost as xgb
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from config import *

tr = pd.read_parquet(PROC_DIR / "train_fe.parquet")
va = pd.read_parquet(PROC_DIR / "validation_fe.parquet")
feats = json.load(open(MODEL_DIR / "feature_pipeline.json"))["features"]

# stratified-by-family working sample (cap per family so rare attacks are represented)
w = pd.concat([g.sample(min(len(g), 25_000), random_state=SEED) for _, g in tr.groupby("family")])
print("working sample:", w.shape, "\n", w.family.value_counts().to_dict())

# FILTER 1: variance (features are standardised, so a near-zero variance means near-constant)
var = tr[feats].var()
low_var = var[var < 1e-3].index.tolist()
print("\nnear-zero variance:", low_var)

# FILTER 2: mutual information with the binary target (on the working sample)
mi = pd.Series(mutual_info_classif(w[feats], w["y"], random_state=SEED, n_neighbors=3), index=feats).sort_values(ascending=False)
fam_codes = w["family"].astype("category").cat.codes
mi_fam = pd.Series(mutual_info_classif(w[feats], fam_codes, random_state=SEED, n_neighbors=3), index=feats)
mi_best = pd.concat([mi, mi_fam], axis=1).max(axis=1)      # a feature is useful if it helps either task
print("\nTop 15 MI:\n", mi.head(15).round(3).to_string()); print("Bottom 8 MI:\n", mi.tail(8).round(4).to_string())

# FILTER 3: correlation pruning (|r|>0.95) - keep the member with higher MI
corr = w[feats].corr().abs()
drop_corr, kept_order = set(), []
for f in mi_best.sort_values(ascending=False).index:      # most informative first
    if any(corr.loc[f, k] > .95 for k in kept_order): drop_corr.add(f)
    else: kept_order.append(f)
print("\ndropped by correlation pruning:", sorted(drop_corr))

# EMBEDDED: XGBoost gain importance (balanced weights because benign is only ~2%)
wt = w["y"].map({0: (w.y==1).sum()/(w.y==0).sum(), 1: 1.0})
m = xgb.XGBClassifier(n_estimators=150, max_depth=6, learning_rate=.15, subsample=.8, colsample_bytree=.8,
                      tree_method="hist", n_jobs=1, random_state=SEED, eval_metric="logloss", importance_type="gain")
m.fit(w[feats], w["y"], sample_weight=wt)
imp = pd.Series(m.feature_importances_, index=feats).sort_values(ascending=False)
print("\nXGBoost gain share (top 15):\n", imp.head(15).round(4).to_string())
vs = va.sample(200_000, random_state=SEED)
print("\nsanity check (exploratory model, 200k validation rows): AUC =", round(roc_auc_score(vs["y"], m.predict_proba(vs[feats])[:,1]), 4))
m.save_model(str(MODEL_DIR / "xgb_explore.json"))

# DECISION: keep a feature if it survives correlation pruning AND (MI >= 0.02 OR XGBoost share >= 0.5%)
keep = [f for f in feats if f not in drop_corr and f not in low_var and (mi_best[f] >= .02 or imp[f] >= .005)]
rm = [f for f in feats if f not in keep]
print(f"\nSELECTED {len(keep)} of {len(feats)} features\nremoved: {rm}")
tbl = pd.DataFrame({"mutual_info_binary": mi, "mutual_info_family": mi_fam, "xgb_gain_share": imp}).loc[feats]
tbl["near_zero_var"] = tbl.index.isin(low_var); tbl["dropped_corr"] = tbl.index.isin(drop_corr); tbl["selected"] = tbl.index.isin(keep)
tbl.sort_values("mutual_info_binary", ascending=False).round(4).to_csv(PROC_DIR / "feature_selection_table.csv")
json.dump({"selected": keep, "removed": rm}, open(MODEL_DIR / "selected_features.json", "w"), indent=2)
