"""Step 4 robustness - does the family cap in the training sample matter?
Trains the Random Forest on (a) the family-capped sample used throughout and (b) ALL rows of the cleaned 20% sample,
with and without IAT, and compares capture by family. Takes about 8 to 10 minutes on one CPU."""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from modeling import *

tr_full = load_split("train"); tr_cap = model_train_sample(); va = load_split("validation"); te = load_split("test")
yv, yt, fam = va.y.values, te.y.values, te.family.values
FAMS = ["BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]

def run(train, cols):
    m = RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=1, max_features=.5, max_samples=.5,
                               class_weight="balanced_subsample", n_jobs=-1, random_state=SEED).fit(train[cols].values, train.y.values)
    return m.predict_proba(va[cols].values)[:, 1], m.predict_proba(te[cols].values)[:, 1]

def report(name, sv, st, fa=.01):
    fl = st > np.quantile(sv[yv == 0], 1 - fa); c = pd.Series({f: fl[fam == f].mean() for f in FAMS})
    return {"model": name, "overall": fl[yt == 1].mean(), "macro": c.mean(), "worst": c.min(), "test_FA": fl[yt == 0].mean(), **c.to_dict()}

rows = []
for label, train in [("capped (268k rows)", tr_cap), ("uncapped (1.09M rows)", tr_full)]:
    for suffix, cols in [("with IAT", SEL), ("without IAT", SEL_NO_IAT)]:
        rows.append(report(f"{label}, {suffix}", *run(train, cols)))
out = pd.DataFrame(rows).set_index("model"); print((out * 100).round(1).to_string())
out.round(4).to_csv(PROC_DIR / "cap_vs_uncapped.csv")
