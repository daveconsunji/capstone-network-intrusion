# Network Intrusion Detection on CICIoT2023
Machine-learning capstone: an always-on scoring layer that ranks IoT network flows by attack likelihood so analysts review the riskiest ones first.

## Problem
Network attacks are growing faster and more sophisticated, and analysts cannot inspect every connection around the clock. We build and audit a classifier (benign vs attack) on a 7.8M-flow sample (about 17%) of the CICIoT2023 dataset (46.7M flows in full, 33 attack types), designed as an additional layer of defence, not a replacement for analysts or existing controls.

## Headline results (test set, 1.17M flows; alert threshold set on validation for 1% false alarms)
| Model | ROC-AUC | Overall attack recall | Macro recall over 7 attack families | Macro recall without `IAT` |
|---|---|---|---|---|
| Logistic Regression | 0.995 | 97.9% | 51.6% | 51.4% |
| Decision Tree | 0.998 | 99.6% | 84.2% | 65.0% |
| **Random Forest (selected)** | 0.9996 | 99.7% | **87.5%** | 70.3% |
| XGBoost | 0.9997 | 99.7% | 86.2% | 73.1% |
| Isolation Forest | 0.994 | 95.4% | 48.1% | 49.1% |
| Neural net (MLP) | 0.998 | 99.1% | 66.0% | 68.0% |

**Key findings**
- Overall recall hides weak spots: floods (DDoS, DoS, Mirai) are caught at about 100%, but brute force (68%), web (79%), recon (82%) and spoofing (83%) are weaker.
- `IAT` is a probable capture artifact and a shortcut: without it, Random Forest macro recall falls from 87.5% to 70.3%, and apparent detection of unseen attack families largely disappears.
- At realistic volumes the analyst queue, not accuracy, is the constraint (see `reports/step4_model_report.md`).
- Fairness audit (traffic groups, since no demographic fields exist): UDP benign flows bear 5.8x the false-alarm rate of TCP; per-protocol thresholds fix this at almost no cost.

## Repository layout
```
src/            reproducible pipeline scripts (run order in run_all.sh)
notebooks/      end-to-end notebook (Colab-ready)
data/           data README, data dictionary, small result tables in processed/ (raw data not included)
models/         saved scaler, feature lists, Random Forest, XGBoost, MLP and fast models
reports/        step reports (steps 3 to 5), figures, final report pointers, presentations/
```
Deliverables by assignment step: Step 2 data dictionary `data/ciciot2023_data_dictionary.csv`; Step 3 `reports/step3_eda_feature_engineering_report.md`; Step 4 `reports/step4_model_report.md`; Step 5 `reports/step5_ethics_bias_report.md`; Step 6 decks in `reports/presentations/`.

## Reproduce
```bash
pip install -r requirements.txt
# put the CICIoT2023 CSVs under data/raw/CICIOT23/ (see data/README.md) or set CICIOT_RAW
./run_all.sh
```
Seeds are fixed (42). Training uses a deliberately rebalanced sample (each attack family capped at 80,000 flows); training on all rows scored lower on the stealthy families (see `reports/step4_model_report.md`, section 7). All evaluation uses the full validation and test splits.

## Limitations
One IoT lab testbed; no timestamps (so no time-to-detect KPI); no benign ICMP traffic; no AI-driven attacks in the data; single random seed; light hyperparameter tuning. Workload figures in the reports use illustrative inputs (1M flows per day, 5 minutes per alert) that should be replaced with real values.

## Data and references
Neto, E.C.P. et al. (2023). CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment. *Sensors*, 23(13), 5941. Full reference list is in the final report.
