"""Step 4e - robustness: retrain every model WITHOUT the IAT feature (same hyperparameters)."""
import json, time, numpy as np, pandas as pd, xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from modeling import *

F = SEL_NO_IAT
tr = model_train_sample(); va = load_split("validation"); te = load_split("test")
Xtr, ytr = tr[F].values, tr.y.values; w = class_weights(ytr); Xv, Xt = va[F].values, te[F].values; yv, yt = va.y.values, te.y.values
xp = json.load(open(MODEL_DIR / "xgb_params.json"))
specs = {
 "logreg": (LogisticRegression(max_iter=300, random_state=SEED), "df", True),
 "tree": (DecisionTreeClassifier(max_depth=12, min_samples_leaf=20, random_state=SEED), "pp", True),
 "isoforest": (IsolationForest(n_estimators=200, max_samples=512, random_state=SEED, n_jobs=1), "iso", False),
 "rf": (RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=1, max_features=.5, max_samples=.5, class_weight="balanced_subsample", n_jobs=1, random_state=SEED), "pp", False),
 "xgb": (xgb.XGBClassifier(**xp, subsample=.8, tree_method="hist", n_jobs=1, random_state=SEED), "pp", True),
 "mlp": (MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, validation_fraction=.1, n_iter_no_change=4, max_iter=40, batch_size=512, random_state=SEED), "pp", True),
}
rows = []
for name, (m, kind, use_w) in specs.items():
    t = time.time()
    if kind == "iso": m.fit(Xtr[ytr == 0])
    elif use_w: m.fit(Xtr, ytr, sample_weight=w)
    else: m.fit(Xtr, ytr)
    f = {"df": lambda X, m=m: m.decision_function(X), "pp": lambda X, m=m: m.predict_proba(X)[:, 1], "iso": lambda X, m=m: -m.score_samples(X)}[kind]
    sv, st = f(Xv), f(Xt); save_scores(f"{name}_noiat", sv, st)
    r = summarise(name + "_noiat", yv, sv, yt, st); rows.append(r); print(name, {k: round(v, 4) for k, v in r.items() if k != "model"}, f"{time.time()-t:.0f}s", flush=True)
pd.DataFrame(rows).to_csv(PROC_DIR / "results_noiat.csv", index=False)
