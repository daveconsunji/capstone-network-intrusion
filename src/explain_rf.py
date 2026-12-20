"""Step 5a - explain the selected model (Random Forest): global + per-family SHAP, local cases, PDP/ICE."""
import numpy as np, pandas as pd, joblib, shap, matplotlib, time
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.inspection import PartialDependenceDisplay
from modeling import *
sns.set_theme(style="whitegrid")
rf = joblib.load(MODEL_DIR / "rf.joblib"); va = load_split("validation")
sv_all, _ = load_scores("rf"); thr = np.quantile(sv_all[va.y.values == 0], .99)         # 1% false-alarm threshold (validation)
va = va.assign(score=sv_all)
S = pd.concat([g.sample(min(len(g), 110), random_state=SEED) for _, g in va.groupby("family")]).reset_index(drop=True)
t = time.time(); ex = shap.TreeExplainer(rf)
sh = ex.shap_values(S[SEL].values, check_additivity=False); sh = sh[..., 1] if sh.ndim == 3 else sh   # class 1 = attack
print(f"SHAP on {len(S)} flows: {time.time()-t:.0f}s")
imp = pd.Series(np.abs(sh).mean(0), index=SEL).sort_values(ascending=False); imp.round(4).to_csv(PROC_DIR / "rf_shap_importance.csv")
print("top 12 mean|SHAP|:\n", imp.head(12).round(3).to_string())

# global beeswarm
plt.figure(); shap.summary_plot(sh, S[SEL], show=False, max_display=15, plot_size=(9, 6.5)); plt.title("Random Forest: what drives the attack score (SHAP)")
plt.tight_layout(); plt.savefig(FIG_DIR / "12_rf_shap_beeswarm.png", dpi=160, bbox_inches="tight"); plt.close()

# per-family drivers: mean |SHAP| by family for the top features
fam_imp = pd.DataFrame(np.abs(sh), columns=SEL).groupby(S.family.values).mean()[imp.index[:12]]
fam_imp.round(3).to_csv(PROC_DIR / "rf_shap_by_family.csv")
fig, ax = plt.subplots(figsize=(12, 4.8)); sns.heatmap(fam_imp, annot=True, fmt=".2f", cmap="Blues", ax=ax, annot_kws={"size": 7})
ax.set_title("Which features drive the decision, by traffic family (mean |SHAP|)"); plt.xticks(rotation=45, ha="right"); plt.tight_layout()
plt.savefig(FIG_DIR / "13_shap_by_family.png", dpi=160); plt.close()
print("\nmean|SHAP| by family (top 6 features):\n", fam_imp.iloc[:, :6].round(2).to_string())

# local explanations: one missed attack (false negative) and one false alarm (false positive)
def local(idx, title, fn):
    e = shap.Explanation(values=sh[idx], base_values=ex.expected_value[1] if np.ndim(ex.expected_value) else ex.expected_value, data=S.loc[idx, SEL].values, feature_names=SEL)
    plt.figure(); shap.plots.waterfall(e, max_display=10, show=False); plt.title(title, fontsize=10); plt.tight_layout(); plt.savefig(FIG_DIR / fn, dpi=160, bbox_inches="tight"); plt.close()
fn_idx = S[(S.y == 1) & (S.score <= thr) & (S.family.isin(["Web", "BruteForce"]))].index
fp_idx = S[(S.y == 0) & (S.score > thr)].index
print(f"\nin sample: {len(fn_idx)} missed Web/BruteForce attacks, {len(fp_idx)} false alarms")
if len(fn_idx): local(fn_idx[0], f"Missed attack: {S.loc[fn_idx[0],'label']} (score {S.loc[fn_idx[0],'score']:.2f} <= threshold {thr:.2f})", "14_local_missed_attack.png")
if len(fp_idx): local(fp_idx[0], f"False alarm: benign flow flagged (score {S.loc[fp_idx[0],'score']:.2f} > threshold {thr:.2f})", "15_local_false_alarm.png")

# PDP + ICE on the top features (inputs are standardised; log1p applied where noted in feature_pipeline.json)
P = pd.concat([g.sample(min(len(g), 400), random_state=SEED) for _, g in va.groupby("family")])
top4 = list(imp.index[:4]); t = time.time()
fig, ax = plt.subplots(1, 4, figsize=(17, 4)); 
PartialDependenceDisplay.from_estimator(rf, P[SEL].astype("float64"), top4, kind="both", subsample=50, grid_resolution=20, random_state=SEED, n_jobs=1, ax=ax,
                                        ice_lines_kw={"color": "#b0bec5", "alpha": .3}, pd_line_kw={"color": "#d1495b", "lw": 2.5})
fig.suptitle("Partial dependence (red) and individual ICE curves (grey): probability of 'attack' vs feature value (standardised)", y=1.03)
plt.tight_layout(); plt.savefig(FIG_DIR / "16_pdp_ice.png", dpi=160, bbox_inches="tight"); plt.close(); print(f"PDP/ICE {time.time()-t:.0f}s; features {top4}")
