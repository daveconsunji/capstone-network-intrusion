# Step 3 - EDA, Feature Engineering and Feature Selection
**Project:** Network intrusion detection on CICIoT2023 (binary: benign vs attack; multi-class used for the audit)
**Reproduce:** `python src/data_prep.py && python src/features.py && python src/eda.py && python src/selection.py && python src/pca_tsne.py && python src/explain.py`

## 1. Cleaning
| Action | Result | Justification |
|---|---|---|
| Missing values | None in any split | Nothing to impute |
| Exact duplicate rows | 5,403 removed from the training sample, 6,297 from validation, 6,384 from test | Duplicates inflate scores and bias training |
| Constant columns dropped | `cwr_flag_number`, `Telnet`, `SMTP`, `IRC` | A column with one value carries no information |
| Duplicate column dropped | `Srate` (identical to `Rate` in every row) | Redundant |
| Train sample | Stratified 20% of the 5.49M training rows (1,092,990 rows after de-duplication) | Fits in 3 GB RAM; every class is kept in proportion |
| Validation/test | Provided splits kept intact (the paper defines no train/validation/test split) | Same held-out data for every model; thresholds never tuned on test |
| Dataset size | The three provided files hold 7,839,673 rows, about 16.8% of the 46.7M rows in the full dataset (paper, Table 3), with the same class mix and feature means within about 2% of the paper's Table 5 | Findings should carry over; absolute counts differ from the paper |
| Train-test overlap | 0.98% of validation and 0.99% of test rows share a feature vector with the training sample (about 4.9% against the full training file) | No label conflicts found; flagged in a `seen_in_train` column so results can be reported with and without them |
| Outliers | **Kept** | In flood traffic extreme values are the signal, not errors; tree models are insensitive to them, and `log1p` tames them for linear models and PCA |

## 2. Feature engineering (41 -> 51 features)
Ten domain-derived features: `bytes_per_pkt`, `len_range`, `len_cv`, `flag_total`, `syn_ack_ratio`, `rst_fin_count`, `proto_other`, and three TTL bands (`ttl_le64`, `ttl_65_128`, `ttl_gt128`, binning of the column named `Duration`, which is really the packet TTL).
- **Skew handling:** `log1p` applied to 18 features with skewness above 5 (fitted on training data only).
- **Scaling:** StandardScaler fitted on training data only, saved to `models/scaler.joblib`.
- **Encoding:** label to binary target `y`; attack family column (8 groups) for the audit. All raw features are numeric, so no one-hot encoding is needed.

## 3. Applied EDA - what the data shows
1. **Class balance is inverted.** Benign is 2.4% of flows (figure 01). Plain accuracy is meaningless; we report recall, precision, PR-AUC and per-family recall.
2. **Benign traffic looks different from floods on packet size.** Flood flows have tiny uniform packets; benign flows have larger packets (figure 02, 04). Because the sample is 97.6% attack, 70 to 99.9% of benign values on the packet-size features sit beyond the IQR fence.
3. **Heavy redundancy:** 28 feature pairs have |r| above 0.95 (figure 03), e.g. `Number`/`Weight`, `Std`/`Radius`, `Tot sum`/`AVG`.
4. **t-SNE (figure 06):** DDoS, DoS and Mirai form clean, separate islands. Benign, BruteForce, Web, Spoofing and Recon overlap heavily. **The easy attacks are volumetric floods; the hard ones are the low-and-slow families that resemble normal traffic.** This is the main business risk for Step 5.

## 4. Feature selection
- **Filter:** no near-zero-variance columns after scaling; mutual information with the binary target and with the family label; greedy correlation pruning at |r| > 0.95 in descending-relevance order.
- **Embedded:** XGBoost gain importance.
- **Rule:** keep a feature if it survives pruning and (best MI >= 0.02 or XGBoost share >= 0.5%).
- **Result: 33 of 51 features kept.** Removed: `Drate`, `ece_flag_number`, `syn_count`, `urg_count`, `rst_count`, `DNS`, `SSH`, `DHCP`, `ARP`, `IPv`, `LLC`, `Tot sum`, `Std`, `Number`, `Magnitue`, `Radius`, `Covariance`, `Weight`. Full table: `data/processed/feature_selection_table.csv`.
- Note: `rst_count` carried the highest XGBoost gain, but it correlates 0.986 with the engineered `rst_fin_count`, which has the same MI and is kept, so the information is retained.

## 5. Dimensionality reduction
PCA on the 33 selected features: 10 components explain 90% of variance, 14 explain 95%, 22 explain 99% (figure 05). PC1 and PC2 hold 35% and 18%. Modest compression, so we will model on the selected features and use PCA for visualisation and as a robustness comparison in Step 4.

## 6. Explainability (SHAP, figures 07-08)
Top drivers by mean |SHAP|: `IAT` (3.20), `rst_fin_count` (1.79), `flow_duration` (0.64), `Variance`, `Rate`, `Header_Length`. High `rst_fin_count` pushes towards benign; high `Rate` and a high SYN/ACK ratio push towards attack.

## 7. Warning for Steps 4-5: `IAT` is a likely capture artifact
`IAT` is the strongest feature by every measure, but its values look like an artifact of how the data was captured, not of behaviour (the dataset paper's own Table 5 shows the same clustering: median about 83.1M, middle half between 83.07M and 83.34M): benign median 0, most attack families around 83 million, and Spoofing, BruteForce and Web around 166 million (a doubling). Real inter-arrival times would not cluster like that.
Exploratory check (XGBoost, 250k validation rows, threshold 0.5):
| Model | ROC-AUC | Attack recall | Benign recall |
|---|---|---|---|
| 33 selected features | 0.9997 | 0.9974 | 0.9834 |
| Without `IAT` | 0.9989 | 0.9942 | 0.9719 |

The model stays strong without `IAT`, so the signal is not only the artifact, but benign recall drops. **Plan:** report both versions in Step 4 and discuss shortcut learning in Step 5. These are exploratory numbers from a 120k-row sample, not final results.

**Correction after Step 4:** the check above used overall recall, which is dominated by DDoS floods (about 73% of attacks) and made the model look robust without `IAT`. Per-family results in Step 4 show the dependency is much larger for the stealthy families (see `step4_model_report.md`, section 4).
