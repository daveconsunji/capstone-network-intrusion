# Step 4 - Model Implementation and Comparison
**Task:** binary detection (benign vs attack) on CICIoT2023, six models, evaluated on the untouched official test split (1,170,467 flows).
**Reproduce:** `python src/train_fast.py && python src/train_rf.py && python src/train_xgb.py && python src/train_mlp.py && python src/train_ablation.py && python src/evaluate.py && python src/kpi.py`

## 1. Setup
- **Features:** the 33 selected in Step 3 (scaled). A second variant removes `IAT`.
- **Training data:** 268,070 flows: each attack family capped at 80,000 flows and all 25,794 benign flows kept, with benign up-weighted by class weights. This is a deliberate rebalancing, because DDoS alone is about 800,000 flows and otherwise dominates what the model learns. Section 7 shows that training on all rows instead scores lower on the stealthy families. Models are scored on the full validation and test sets.
- **Operating points:** the alert threshold is set on the **validation** set so that 1% (or 0.1%) of benign flows are flagged, then applied once to the test set. Accuracy is not used: 97.6% of the data is attacks.
- **Tuning:** small randomised search (RF 4 configs, XGBoost 5), scored on validation recall at 1% false alarms. The differences between configurations were tiny (recall 0.9927 to 0.9965), so tuning is not the story here.
- **Isolation Forest:** trained on benign flows only (novelty detection), scored by how unlike benign traffic a flow is.

## 2. Headline results (test set, threshold from validation)
| Model | ROC-AUC | Attack recall at 1% false alarms | Attack recall at 0.1% false alarms |
|---|---|---|---|
| Logistic Regression | 0.9952 | 97.9% | 97.4% |
| Decision Tree | 0.9978 | 99.6% | not reachable (discrete scores) |
| Random Forest | 0.9996 | 99.7% | 99.5% |
| XGBoost | 0.9997 | 99.7% | 99.5% |
| Isolation Forest | 0.9936 | 95.4% | 74.0% |
| Neural net (MLP) | 0.9983 | 99.1% | 98.8% |

On this view every supervised model looks excellent. **That view is misleading**, because DDoS makes up about three quarters of attacks and is easy.

## 3. The result that matters: capture by attack family (1% false alarms)
| Model | BruteForce | DDoS | DoS | Mirai | Recon | Spoofing | Web | Macro avg |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 3% | 99% | 99% | 99% | 34% | 20% | 6% | 51.6% |
| Decision Tree | 59% | 100% | 100% | 100% | 79% | 79% | 72% | 84.2% |
| **Random Forest** | **68%** | 100% | 100% | 100% | **82%** | **83%** | **79%** | **87.5%** |
| XGBoost | 64% | 100% | 100% | 100% | 83% | 83% | 73% | 86.2% |
| Isolation Forest | 2% | 97% | 95% | 99% | 24% | 15% | 4% | 48.1% |
| Neural net (MLP) | 17% | 100% | 100% | 100% | 57% | 56% | 32% | 66.0% |

- **Selected model: Random Forest.** Chosen on *validation* macro recall (87.3%, best worst-family recall 66.3%), not on test.
- XGBoost's weakest attack types: Recon-PingSweep 49%, SqlInjection 55%, DictionaryBruteForce 64%, Recon-OSScan 70%.
- **Isolation Forest** catches the floods (95 to 99%) but almost nothing else, so unsupervised detection alone does not solve the "novel attack" problem on this data.
- The neural network is clearly worse than the tree ensembles on the hard families, which is expected on tabular data.

## 4. Robustness: removing `IAT`
| Model | Macro recall with IAT | Macro recall without IAT | Worst family with / without |
|---|---|---|---|
| Random Forest | 87.5% | 70.3% | 68% / 31% |
| XGBoost | 86.2% | 73.1% | 64% / 39% |
| Decision Tree | 84.2% | 65.0% | 59% / 22% |
| Neural net (MLP) | 66.0% | 68.0% | 17% / 29% |

Overall recall barely moves (RF 99.7% to 99.0%), which hides the real effect. **For the stealthy families, a large share of the detection comes from `IAT`, a probable capture artifact** (Step 3). Honest reading: realistic performance on Recon, Spoofing, Web and BruteForce is closer to the "without IAT" column. Both versions go in the final report.
Other checks: removing the roughly 1% of test rows that overlap with training does not change recall at all (99.66% both ways), so train-test leakage is not a concern at this level.

## 5. Business KPIs (prevalence-adjusted, Random Forest)
Attacks are 97.6% of this dataset but would be a tiny share of real traffic, so I recomputed workload from the measured capture and false-alarm rates. **The flow volume (1,000,000 per day) and the 5 minutes per alert are illustrative inputs, not measurements; please replace them with the organisation's own figures.** Capture is the macro average across families.
| False-alarm setting | Attack prevalence | Alerts/day | False alarms/day | Precision | Missed attacks/day | Triage hours/day |
|---|---|---|---|---|---|---|
| 1% | 0.1% | 11,564 | 10,689 | 7.6% | 125 | 964 |
| 1% | 1% | 19,343 | 10,593 | 45.2% | 1,249 | 1,612 |
| 0.1% | 0.1% | 2,036 | 1,232 | 39.5% | 196 | 170 |
| 0.1% | 1% | 9,259 | 1,221 | 86.8% | 1,962 | 772 |

**Implication:** even a 0.1% false-alarm rate on per-flow alerts is far beyond what an analyst team can triage. In deployment, flows would need to be grouped into incidents (for example per device per time window) or only high-confidence alerts escalated. This is a key recommendation for the business deck.

## 6. Limitations
- One capture environment (IoT lab testbed); no timestamps, so time-to-detect cannot be measured.
- Training sample is family-capped by design (see section 7); the full 5.49M-row training file was not tried, as that run is too long for the environment used.
- The 0.1% operating point rests on about 27,000 validation benign flows (roughly 27 flows), so it is coarse.
- Tuning was light by design; configurations differed by under 0.4 points.

## 7. Training-sample design check: capped versus uncapped
The family cap was tested against training on all 1,092,990 rows of the cleaned 20% sample (same Random Forest settings; `src/compare_cap.py`).
| Training sample | Overall recall | Average capture across families | Weakest family (brute force) |
|---|---|---|---|
| Capped (268k rows), with IAT | 99.7% | 87.5% | 68.1% |
| Uncapped (1.09M rows), with IAT | 99.6% | 84.5% | 60.9% |
| Capped, without IAT | 99.0% | 70.3% | 30.9% |
| Uncapped, without IAT | 98.9% | 65.6% | 17.0% |

More data did not help: with no cap, floods dominate training and capture of the stealthy families falls (web 79% to 72%, spoofing 83% to 78%). The cap therefore acts as imbalance handling, in the same spirit as the family-weighting mitigation in Step 5. The conclusions are the same either way (floods near 100%, stealthy families weaker, large dependence on `IAT`), and the uncapped figures show the capped results are the more favourable of the two designs. The full 5.49M-row file was not tested.
