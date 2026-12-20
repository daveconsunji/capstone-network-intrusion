"""Shared helpers for Step 4: data loading, operating points, score storage."""
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from config import *

SCORES = MODEL_DIR / "scores"
SEL = json.load(open(MODEL_DIR / "selected_features.json"))["selected"]
SEL_NO_IAT = [c for c in SEL if c != "IAT"]
FAMILY_CAP = 80_000            # cap per family in the training sample (floods are easy and dominate the file)

def load_split(split):
    return pd.read_parquet(PROC_DIR / f"{split}_fe.parquet")

def model_train_sample():
    tr = load_split("train")
    parts = [g.sample(min(len(g), FAMILY_CAP), random_state=SEED) for _, g in tr.groupby("family")]
    return pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)

def class_weights(y):
    return np.where(y == 0, (y == 1).sum() / (y == 0).sum(), 1.0)       # benign up-weighted to balance

def threshold_at_fpr(y, s, fpr):
    """Score threshold that flags `fpr` of the BENIGN flows (flag if score > threshold)."""
    return np.quantile(s[y == 0], 1 - fpr)

def op_metrics(y, s, thr):
    flag = s > thr
    return {"attack_recall": float(flag[y == 1].mean()), "false_alarm_rate": float(flag[y == 0].mean())}

def save_scores(name, val, test):
    SCORES.mkdir(exist_ok=True, parents=True)
    np.save(SCORES / f"{name}_val.npy", val.astype("float32")); np.save(SCORES / f"{name}_test.npy", test.astype("float32"))

def load_scores(name):
    return np.load(SCORES / f"{name}_val.npy"), np.load(SCORES / f"{name}_test.npy")

def summarise(name, yv, sv, yt, st):
    """Threshold chosen on VALIDATION at 1% and 0.1% false-alarm rate, then applied once to TEST."""
    out = {"model": name, "roc_auc": roc_auc_score(yt, st), "pr_auc_attack": average_precision_score(yt, st)}
    for f in (0.01, 0.001):
        thr = threshold_at_fpr(yv, sv, f); m = op_metrics(yt, st, thr)
        out[f"recall@FA{f:.1%}"] = m["attack_recall"]; out[f"test_FA@{f:.1%}"] = m["false_alarm_rate"]
    return out
