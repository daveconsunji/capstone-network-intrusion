"""Step 4c - XGBoost with a small randomised search (validation-scored)."""
import time, itertools, random, numpy as np, pandas as pd, xgboost as xgb
from modeling import *

tr = model_train_sample(); va = load_split("validation"); te = load_split("test")
Xtr, ytr = tr[SEL].values, tr.y.values; w = class_weights(ytr)
vs = va.sample(200_000, random_state=SEED); sub = tr.sample(100_000, random_state=SEED)
grid = list(itertools.product([4, 6, 8], [.05, .15], [.7, 1.0])); random.Random(SEED).shuffle(grid)
best = None
for d, lr, cs in grid[:5]:
    t = time.time()
    m = xgb.XGBClassifier(n_estimators=150, max_depth=d, learning_rate=lr, colsample_bytree=cs, subsample=.8,
                          tree_method="hist", n_jobs=1, random_state=SEED).fit(sub[SEL].values, sub.y.values, sample_weight=class_weights(sub.y.values))
    s = m.predict_proba(vs[SEL].values)[:, 1]; rec = op_metrics(vs.y.values, s, threshold_at_fpr(vs.y.values, s, .01))["attack_recall"]
    print(f"depth={d} lr={lr} colsample={cs}: recall@1%FA={rec:.4f} ({time.time()-t:.0f}s)", flush=True)
    if best is None or rec > best[0]: best = (rec, d, lr, cs)
_, d, lr, cs = best; print("best:", best, flush=True)
t = time.time()
m = xgb.XGBClassifier(n_estimators=300, max_depth=d, learning_rate=lr, colsample_bytree=cs, subsample=.8,
                      tree_method="hist", n_jobs=1, random_state=SEED).fit(Xtr, ytr, sample_weight=w)
sv, st = m.predict_proba(va[SEL].values)[:, 1], m.predict_proba(te[SEL].values)[:, 1]
save_scores("xgb", sv, st); m.save_model(str(MODEL_DIR / "xgb.json"))
print(summarise("xgb", va.y.values, sv, te.y.values, st), f"final {time.time()-t:.0f}s")
json.dump({"max_depth": d, "learning_rate": lr, "colsample_bytree": cs, "n_estimators": 300}, open(MODEL_DIR / "xgb_params.json", "w"))
