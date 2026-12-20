"""Step 5e - mitigation (pre-processing): family-aware sample weights so rare, stealthy families count more."""
import time, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from modeling import *
tr = model_train_sample(); va = load_split("validation"); te = load_split("test")
fams = [f for f in sorted(te.family.unique()) if f != "Benign"]
cnt = tr.family.value_counts(); w = tr.family.map(lambda f: 1 / np.sqrt(cnt[f])).values; w = w / w.mean()      # inverse-sqrt frequency per family (benign is a 'family' too)
base = pd.read_csv(PROC_DIR / "family_macro_recall.csv").set_index("model").loc["Random Forest"]
rows = []
for variant, F in [("with IAT", SEL), ("without IAT", SEL_NO_IAT)]:
    t = time.time()
    m = RandomForestClassifier(n_estimators=100, max_depth=20, max_features=.5, max_samples=.5, n_jobs=1, random_state=SEED).fit(tr[F].values, tr.y.values, sample_weight=w)
    v_s = m.predict_proba(va[F].values)[:, 1]; t_s = m.predict_proba(te[F].values)[:, 1]; th = np.quantile(v_s[va.y.values == 0], .99); fl = t_s > th
    fr = pd.Series({f: fl[(te.family == f).values].mean() for f in fams})
    rows.append({"variant": variant, "macro_recall_baseline": base[f"macro ({variant})"], "macro_recall_reweighted": fr.mean(), "worst_family_baseline": base[f"worst ({variant})"],
                 "worst_family_reweighted": fr.min(), "overall_recall_reweighted": fl[te.y.values == 1].mean(), "false_alarm_test": fl[te.y.values == 0].mean(), **{f"fam_{k}": v for k, v in fr.items()}})
    print(variant, {k: round(float(v), 3) if not isinstance(v, str) else v for k, v in rows[-1].items()}, f"{time.time()-t:.0f}s", flush=True)
pd.DataFrame(rows).round(4).to_csv(PROC_DIR / "mitigation_reweight.csv", index=False)
