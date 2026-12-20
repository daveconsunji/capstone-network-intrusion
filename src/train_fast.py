"""Step 4a - Logistic Regression, Decision Tree, Isolation Forest."""
import sys, time, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import IsolationForest
from modeling import *

tr = model_train_sample(); va = load_split("validation"); te = load_split("test")
print("train sample", tr.shape, tr.y.value_counts().to_dict(), flush=True)
Xtr, ytr = tr[SEL].values, tr.y.values; w = class_weights(ytr)
Xv, Xt = va[SEL].values, te[SEL].values; yv, yt = va.y.values, te.y.values
rows = []
def run(name, model, score_fn, fit):
    t = time.time(); fit(); sv, st = score_fn(Xv), score_fn(Xt); save_scores(name, sv, st)
    r = summarise(name, yv, sv, yt, st); r["seconds"] = round(time.time() - t); rows.append(r); print(r, flush=True)

lr = LogisticRegression(max_iter=300, C=1.0, random_state=SEED)
run("logreg", lr, lambda X: lr.decision_function(X), lambda: lr.fit(Xtr, ytr, sample_weight=w))
dt = DecisionTreeClassifier(max_depth=12, min_samples_leaf=20, random_state=SEED)
run("tree", dt, lambda X: dt.predict_proba(X)[:, 1], lambda: dt.fit(Xtr, ytr, sample_weight=w))
iso = IsolationForest(n_estimators=200, max_samples=512, random_state=SEED, n_jobs=1)      # trained on benign flows only
run("isoforest", iso, lambda X: -iso.score_samples(X), lambda: iso.fit(Xtr[ytr == 0]))
pd.DataFrame(rows).to_csv(PROC_DIR / "results_fast.csv", index=False)
import joblib; joblib.dump({"logreg": lr, "tree": dt, "isoforest": iso}, MODEL_DIR / "fast_models.joblib")
