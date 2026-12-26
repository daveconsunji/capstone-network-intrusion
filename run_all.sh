#!/usr/bin/env bash
# Reproduces every result in reports/. Needs the raw data (see data/README.md). Roughly 25 to 40 minutes on one CPU.
set -e
cd "$(dirname "$0")/src"
python data_prep.py        # Step 3: cleaning, 20% stratified training sample
python features.py         # Step 3: feature engineering, log transform, scaling
python eda.py              # Step 3: EDA figures
python selection.py        # Step 3: feature selection
python pca_tsne.py         # Step 3: PCA, t-SNE, IAT check
python explain.py          # Step 3: exploratory SHAP
python train_fast.py       # Step 4: logistic regression, decision tree, isolation forest
python train_rf.py         # Step 4: random forest
python train_xgb.py        # Step 4: XGBoost
python train_mlp.py        # Step 4: neural network
python train_ablation.py   # Step 4: all models without IAT
python evaluate.py         # Step 4: comparison tables and figures
python kpi.py              # Step 4: selection and workload KPIs
python explain_rf.py       # Step 5: SHAP, PDP/ICE on the Random Forest
python fairness.py         # Step 5: fairness audit and threshold mitigation
python robustness_a.py     # Step 5: overfitting gap, held-out families
python robustness_b.py     # Step 5: held-out families without IAT
python mitigate_reweight.py  # Step 5: family-aware reweighting
python compare_cap.py       # Step 4: does the family cap in the training sample matter? (slow)
