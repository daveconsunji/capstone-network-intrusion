"""Step 4b - Random Forest with a small randomised search (validation-scored)."""
import time, itertools, random, numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from modeling import *

tr = model_train_sample(); va = load_split("validation"); te = load_split("test")
Xtr, ytr = tr[SEL].values, tr.y.values
vs = va.sample(200_000, random_state=SEED)                       # validation subsample used only for tuning
sub = tr.sample(100_000, random_state=SEED)
grid = list(itertools.product([12, 20, None], [1, 10], ["sqrt", 0.5]))
random.Random(SEED).shuffle(grid); trials = grid[:4]
best = None
for d, leaf, mf in trials:
    t = time.time()
    m = RandomForestClassifier(n_estimators=40, max_depth=d, min_samples_leaf=leaf, max_features=mf, max_samples=.5,
                               class_weight="balanced_subsample", n_jobs=1, random_state=SEED).fit(sub[SEL].values, sub.y.values)
    s = m.predict_proba(vs[SEL].values)[:, 1]; thr = threshold_at_fpr(vs.y.values, s, .01)
    rec = op_metrics(vs.y.values, s, thr)["attack_recall"]
    print(f"depth={d} leaf={leaf} max_features={mf}: recall@1%FA={rec:.4f} ({time.time()-t:.0f}s)", flush=True)
    if best is None or rec > best[0]: best = (rec, d, leaf, mf)
_, d, leaf, mf = best; print("best:", best, flush=True)
t = time.time()
rf = RandomForestClassifier(n_estimators=100, max_depth=d, min_samples_leaf=leaf, max_features=mf, max_samples=.5,
                            class_weight="balanced_subsample", n_jobs=1, random_state=SEED).fit(Xtr, ytr)
sv, st = rf.predict_proba(va[SEL].values)[:, 1], rf.predict_proba(te[SEL].values)[:, 1]
save_scores("rf", sv, st); joblib.dump(rf, MODEL_DIR / "rf.joblib", compress=3)
print(summarise("rf", va.y.values, sv, te.y.values, st), f"final fit+score {time.time()-t:.0f}s")
