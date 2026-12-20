"""Step 5d - do unseen families stay detectable WITHOUT the IAT artifact?"""
import time, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from modeling import *
tr = model_train_sample(); va = load_split("validation"); te = load_split("test"); F = SEL_NO_IAT; rows = []
for held in ["Recon", "Spoofing", "Web", "BruteForce"]:
    t = time.time(); sub = tr[tr.family != held]
    m = RandomForestClassifier(n_estimators=60, max_depth=20, max_features=.5, max_samples=.5, class_weight="balanced_subsample", n_jobs=1, random_state=SEED).fit(sub[F].values, sub.y.values)
    v_s = m.predict_proba(va[F].values)[:, 1]; t_s = m.predict_proba(te[F].values)[:, 1]; th = np.quantile(v_s[va.y.values == 0], .99)
    rows.append({"held_out_family": held, "recall_when_unseen_noIAT": ((t_s > th) & (te.family == held).values).sum() / (te.family == held).sum()}); print(rows[-1], f"{time.time()-t:.0f}s", flush=True)
pd.DataFrame(rows).round(4).to_csv(PROC_DIR / "leave_family_out_noiat.csv", index=False)
