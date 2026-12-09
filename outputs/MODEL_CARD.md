# Model Card — Random Forest Fraud Screening

## Model details

**Type:** RandomForestClassifier using scikit-learn, trained with `class_weight="balanced_subsample"`. It outputs a fraud risk score for ranking and screening transactions. The operating decision threshold is chosen on validation data to minimize illustrative screening costs.

## Intended use

Assist fraud analysts with identifying suspicious card transactions. **Not intended for automatic account closures, credit eligibility decisions, or deployment without validation and oversight.**

## Data

**Source:** Real ULB Machine Learning Group / Worldline credit-card fraud dataset (European cardholders, September 2013). Approximately 0.17% of examples are fraudulent. After de-duplication, 283,726 rows remain, of which 473 are frauds. Chronological partition: 170,235 training, 56,745 validation, 56,746 test rows.

**Features:** 28 anonymized PCA components, log transaction amount, and cyclical time-of-day features.

## Metrics

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.981 | 0.744 | 45.8% | 81.1% | 0.585 |
| **Random Forest** | 0.966 | 0.805 | **86.2%** | **75.7%** | **0.806** |
| Gradient Boosting | 0.984 | 0.768 | 86.2% | 67.6% | 0.758 |

At the validation-selected minimum-cost threshold, Random Forest correctly identifies 56 fraud cases, produces 9 false positives, and misses 18 fraud cases on the test set.

## Ethical considerations

- The data is historical and anonymized; fairness for demographic or geographic subgroups cannot be evaluated.
- False positives may inconvenience legitimate customers; false negatives may lead to financial harm.
- Human review and retraining on newer data are necessary for a production setting.
- Results should not be interpreted as proof of performance on current financial transactions.

## Reproducibility

Run `python scripts/download_data.py` then `python -m evalboard` after installing requirements. This regenerates the interactive dashboard and model evaluation files.
