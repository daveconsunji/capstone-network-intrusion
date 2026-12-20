"""Step 5c - overfitting gap and 'novel attack family' test (leave-one-family-out)."""
import time, numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from modeling import *
rf = joblib.load(MODEL_DIR / "rf.joblib"); tr = model_train_sample(); va = load_split("validation"); te = load_split("test")
sv, st = load_scores("rf"); thr = np.quantile(sv[va.y.values == 0], .99)
ptr = rf.predict_proba(tr[SEL].values)[:, 1]
fams = [f for f in sorted(te.family.unique()) if f != "Benign"]
def report(name, s, d):
    flag = s > thr; fr = pd.Series({f: flag[(d.family == f).values].mean() for f in fams})
    return {"set": name, "roc_auc": roc_auc_score(d.y, s), "attack_recall": flag[d.y.values == 1].mean(), "false_alarm": flag[d.y.values == 0].mean(), "macro_recall": fr.mean(), "worst_family": fr.min()}
O = pd.DataFrame([report("train sample (in-sample)", ptr, tr), report("validation", sv, va), report("test", st, te)]); O.round(4).to_csv(PROC_DIR / "overfit_gap.csv", index=False)
print("Overfitting check (same 1%-FA threshold from validation):\n", O.round(4).to_string(index=False))

print("\nLeave-one-family-out (family never seen in training; threshold from validation of that model):")
rows = []
for held in ["Recon", "Spoofing", "Web", "BruteForce"]:
    t = time.time(); sub = tr[tr.family != held]
    m = RandomForestClassifier(n_estimators=60, max_depth=20, max_features=.5, max_samples=.5, class_weight="balanced_subsample", n_jobs=1, random_state=SEED).fit(sub[SEL].values, sub.y.values)
    v_s = m.predict_proba(va[SEL].values)[:, 1]; t_s = m.predict_proba(te[SEL].values)[:, 1]; th = np.quantile(v_s[va.y.values == 0], .99)
    seen = ((t_s > th) & (te.family == held).values).sum() / (te.family == held).sum()
    base = ((st > thr) & (te.family == held).values).sum() / (te.family == held).sum()
    iso = load_scores("isoforest"); ith = np.quantile(iso[0][va.y.values == 0], .99); isr = ((iso[1] > ith) & (te.family == held).values).sum() / (te.family == held).sum()
    rows.append({"held_out_family": held, "recall_when_unseen": seen, "recall_when_trained_on": base, "isolation_forest": isr}); print(rows[-1], f"{time.time()-t:.0f}s", flush=True)
pd.DataFrame(rows).round(4).to_csv(PROC_DIR / "leave_family_out.csv", index=False)
