"""Step 4g - model selection (on VALIDATION) and prevalence-adjusted business KPIs."""
import numpy as np, pandas as pd
from modeling import *
mv = pd.read_parquet(PROC_DIR / "validation_fe.parquet", columns=["y", "family"]); mt = pd.read_parquet(PROC_DIR / "test_fe.parquet", columns=["y", "family"])
yv, yt = mv.y.values, mt.y.values
NAMES = {"logreg": "Logistic Regression", "tree": "Decision Tree", "rf": "Random Forest", "xgb": "XGBoost", "isoforest": "Isolation Forest", "mlp": "Neural net (MLP)"}
fams = [f for f in sorted(mt.family.unique()) if f != "Benign"]

def fam_recall(sv, s, meta, y, fpr):
    thr = np.quantile(sv[yv == 0], 1 - fpr)
    if (sv[yv == 0] > thr).mean() < fpr / 2: return None
    flag = s > thr; return pd.Series({f: flag[(meta.family == f).values].mean() for f in fams}), (flag[y == 0]).mean()

print("Selection on VALIDATION (1% FA): macro recall over 7 attack families / worst family")
sel = {}
for k, nm in NAMES.items():
    sv, _ = load_scores(k); r, _ = fam_recall(sv, sv, mv, yv, .01); sel[k] = (r.mean(), r.min()); print(f"  {nm:20s} macro={r.mean():.3f} worst={r.min():.3f}")
best = max(sel, key=lambda k: sel[k][0]); print("-> selected:", NAMES[best])

print("\nTEST macro recall / worst family at 1% FA, with and without IAT:")
tab = []
for k, nm in NAMES.items():
    row = {"model": nm}
    for suf, lab in [("", "with IAT"), ("_noiat", "without IAT")]:
        sv, st = load_scores(k + suf); r, _ = fam_recall(sv, st, mt, yt, .01); row[f"macro ({lab})"] = r.mean(); row[f"worst ({lab})"] = r.min()
    tab.append(row)
tab = pd.DataFrame(tab).round(3); tab.to_csv(PROC_DIR / "family_macro_recall.csv", index=False); print(tab.to_string(index=False))

# prevalence-adjusted workload for the selected model ----------------------------------------------------
V, MIN_PER_ALERT = 1_000_000, 5           # ILLUSTRATIVE inputs: flows per day and analyst minutes per alert
sv, st = load_scores(best); out = []
for fpr in (.01, .001):
    r, fa = fam_recall(sv, st, mt, yt, fpr); tpr = r.mean()      # macro recall = capture of the "average" attack family
    for p in (.001, .01):
        atk = V * p; ben = V - atk; tp = atk * tpr; fp = ben * fa
        out.append({"model": NAMES[best], "operating_FA": f"{fpr:.1%}", "attack_prevalence": f"{p:.1%}", "attack_capture(macro)": round(tpr, 3),
                    "alerts_per_day": round(tp + fp), "false_alarms_per_day": round(fp), "real_alerts_per_day": round(tp),
                    "precision": round(tp / (tp + fp), 3), "missed_attacks_per_day": round(atk - tp), "analyst_hours_per_day": round((tp + fp) * MIN_PER_ALERT / 60, 1)})
k = pd.DataFrame(out); k.to_csv(PROC_DIR / "kpi_workload.csv", index=False)
print(f"\nWorkload KPIs (ILLUSTRATIVE: {V:,} flows/day, {MIN_PER_ALERT} min per alert):"); print(k.to_string(index=False))
