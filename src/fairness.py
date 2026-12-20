"""Step 5b - bias / fairness audit. No demographic fields exist, so 'sensitive groups' are traffic groups whose
error burden matters operationally: transport protocol, application protocol and TTL band (device/OS proxy)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from modeling import *
sns.set_theme(style="whitegrid")
cols = ["TCP", "UDP", "ICMP", "HTTP", "HTTPS", "DNS", "Duration"]
rv = pd.read_parquet(PROC_DIR / "validation.parquet", columns=cols + ["y", "family"]); rt = pd.read_parquet(PROC_DIR / "test.parquet", columns=cols + ["y", "family"])
sv, st = load_scores("rf"); thr = np.quantile(sv[rv.y.values == 0], .99)

def groups(d):
    tr = np.select([d.TCP > .5, d.UDP > .5, d.ICMP > .5], ["TCP", "UDP", "ICMP"], "Other")
    app = np.select([d.HTTPS > .5, d.HTTP > .5, d.DNS > .5], ["HTTPS", "HTTP", "DNS"], "None/other")
    ttl = np.select([d.Duration <= 64, d.Duration <= 128], ["TTL<=64", "TTL 65-128"], "TTL>128")
    return {"transport protocol": tr, "application protocol": app, "TTL band": ttl}

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; c = (p + z*z/(2*n)) / (1 + z*z/n); h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n); return c - h, c + h

flag = st > thr; y = rt.y.values; rows = []
for gname, g in groups(rt).items():
    for lv in np.unique(g):
        m = g == lv; nb, na = int(((y == 0) & m).sum()), int(((y == 1) & m).sum())
        fa = flag[(y == 0) & m]; tp = flag[(y == 1) & m]
        r = {"attribute": gname, "group": lv, "n_benign": nb, "n_attack": na, "false_alarm_rate": fa.mean() if nb else np.nan, "attack_recall": tp.mean() if na else np.nan,
             "flag_rate": flag[m].mean()}
        r["FA_lo"], r["FA_hi"] = wilson(int(fa.sum()), nb); r["TPR_lo"], r["TPR_hi"] = wilson(int(tp.sum()), na); rows.append(r)
F = pd.DataFrame(rows); F.round(4).to_csv(PROC_DIR / "fairness_groups.csv", index=False)
pd.set_option("display.width", 200); print(F.round(4).to_string(index=False))

print("\nGap metrics (groups with >=200 benign AND >=200 attack flows):")
summ = []
for gname, d in F.groupby("attribute"):
    d = d[(d.n_benign >= 200) & (d.n_attack >= 200)]
    if len(d) < 2: continue
    summ.append({"attribute": gname, "groups_used": len(d), "equalized_odds_gap_FA": d.false_alarm_rate.max() - d.false_alarm_rate.min(),
                 "equalized_odds_gap_TPR": d.attack_recall.max() - d.attack_recall.min(),
                 "disparate_impact_FA_ratio(max/min)": d.false_alarm_rate.max() / max(d.false_alarm_rate.min(), 1e-9),
                 "demographic_parity_gap(flag rate)": d.flag_rate.max() - d.flag_rate.min()})
S = pd.DataFrame(summ); S.round(4).to_csv(PROC_DIR / "fairness_summary.csv", index=False); print(S.round(4).to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(14, 5)); P = F[(F.n_benign >= 50) & (F.n_attack >= 50)].copy(); P["label"] = P.attribute.str.split().str[0] + ": " + P.group
for a, (m, lo, hi, ttl) in zip(ax, [("false_alarm_rate", "FA_lo", "FA_hi", "False-alarm rate on benign flows (lower is better)"), ("attack_recall", "TPR_lo", "TPR_hi", "Attack capture (higher is better)")]):
    a.barh(P.label, P[m], xerr=[P[m] - P[lo], P[hi] - P[m]], color="#2a9d8f" if m == "attack_recall" else "#d1495b", capsize=3); a.set_title(ttl, fontsize=11)
ax[0].axvline(.01, ls="--", c="grey"); plt.tight_layout(); plt.savefig(FIG_DIR / "17_fairness_groups.png", dpi=160); plt.close()

# MITIGATION (post-processing): per-transport-protocol thresholds equalising the false-alarm rate at 1% per group
gv, gt = groups(rv)["transport protocol"], groups(rt)["transport protocol"]; flag2 = np.zeros(len(st), bool); used = {}
for lv in np.unique(gt):
    nbv = int(((rv.y.values == 0) & (gv == lv)).sum())
    th = np.quantile(sv[(rv.y.values == 0) & (gv == lv)], .99) if nbv >= 200 else thr; used[lv] = (nbv, th)
    flag2[gt == lv] = st[gt == lv] > th
print("\nPer-group thresholds (validation benign counts):", {k: (v[0], round(float(v[1]), 3)) for k, v in used.items()})
rows = []
for nm, fl in [("single global threshold", flag), ("per-protocol thresholds", flag2)]:
    for lv in np.unique(gt):
        m = gt == lv; rows.append({"setting": nm, "group": lv, "false_alarm_rate": fl[(y == 0) & m].mean() if ((y == 0) & m).sum() else np.nan, "attack_recall": fl[(y == 1) & m].mean() if ((y == 1) & m).sum() else np.nan})
    rows.append({"setting": nm, "group": "ALL", "false_alarm_rate": fl[y == 0].mean(), "attack_recall": fl[y == 1].mean()})
M = pd.DataFrame(rows); M.round(4).to_csv(PROC_DIR / "fairness_mitigation_thresholds.csv", index=False); print(M.round(4).to_string(index=False))
