"""Step 4d - small neural network (MLP) on the scaled features."""
import time, numpy as np, joblib
from sklearn.neural_network import MLPClassifier
from modeling import *

tr = model_train_sample(); va = load_split("validation"); te = load_split("test")
Xtr, ytr = tr[SEL].values, tr.y.values
mlp = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", early_stopping=True, validation_fraction=.1,
                    n_iter_no_change=4, max_iter=40, batch_size=512, random_state=SEED)
t = time.time()
try:
    mlp.fit(Xtr, ytr, sample_weight=class_weights(ytr)); how = "class-weighted"
except TypeError:                                   # older sklearn: no sample_weight -> oversample benign instead
    rng = np.random.default_rng(SEED); ben = np.where(ytr == 0)[0]; extra = rng.choice(ben, size=(ytr == 1).sum() - len(ben))
    idx = np.concatenate([np.arange(len(ytr)), extra]); mlp.fit(Xtr[idx], ytr[idx]); how = "benign oversampled"
sv, st = mlp.predict_proba(va[SEL].values)[:, 1], mlp.predict_proba(te[SEL].values)[:, 1]
save_scores("mlp", sv, st); joblib.dump(mlp, MODEL_DIR / "mlp.joblib")
print(how, "epochs:", mlp.n_iter_, f"({time.time()-t:.0f}s)"); print(summarise("mlp", va.y.values, sv, te.y.values, st))
