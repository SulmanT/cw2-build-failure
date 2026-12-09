# Model Card: CI/CD Build Failure Predictor

## Purpose
Predicts if a GitHub Actions build is likely to fail before it runs,
so teams can check risky changes first. It is a helper, not a decision maker.

## Data
- Source: Faruna and Sanusi (2026), GitHub Actions dataset, Mendeley Data, CC BY 4.0
- Cleaned in CW1: 174,849 builds, 33 repositories, 5.7% failures
- Developer names and emails were replaced with anonymous IDs (GDPR)
- Columns only known after a build (duration, updated_at, run_attempt) were removed (no leakage)

## Training
- Time-based split: train Jan 2025 - Jan 2026, test Feb 2026
- Iteration 1: Logistic Regression (baseline)
- Iteration 2: XGBoost with scale_pos_weight for the imbalance
- Retrained on data up to Mar 2026 after drift was found

## Results (tracked in MLflow)
| Model | Test data | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Logistic Regression | Feb 2026 | 0.468 | 0.228 | 0.172 |
| XGBoost | Feb 2026 | 0.355 | 0.251 | 0.233 |
| XGBoost (old) | Apr 2026 | 0.276 | 0.165 | 0.114 |
| XGBoost (retrained) | Apr 2026 | 0.574 | 0.198 | 0.240 |

## Monitoring and retraining
- Evidently checks data drift between training data and new data
- Retrain if more than 30% of features drift or PR-AUC falls below 0.18
- A new model only replaces the old one if it scores better

## Limitations
- Precision is low: many builds flagged as risky still pass
- Only 33 open-source repositories, so it may not work for every team
- Some values were filled in during cleaning (marked by metadata_missing)
- Frequency features were calculated on the whole dataset

## Responsible use
Use it to prioritise reviews, never to block a developer automatically.
