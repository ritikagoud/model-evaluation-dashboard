# Model Card: Random Forest for Credit Card Fraud Detection

## Model details
- Classifier: Random Forest, scikit-learn.
- Class-imbalance strategy: class_weight='balanced_subsample' (per-tree reweighting).
- Inputs: 28 anonymized features, amount transformation, time-of-day sine and cosine.
- Preferred model and operating threshold selected using validation cost, not test labels.

## Intended use
- Support human analysts in identifying potentially fraudulent card payments.
- Not validated for automatic account closure, credit decisions or live deployment.

## Data
- ULB/Worldline anonymized credit-card fraud dataset; 283,726 deduplicated records, 473 frauds (0.17%).
- Chronological train, validation and held-out test data.

## Metrics
| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.981 | 0.744 | 45.8% | 81.1% | 0.585 |
| Random Forest | 0.966 | 0.805 | 86.2% | 75.7% | 0.806 |
| Gradient Boosting | 0.984 | 0.768 | 86.2% | 67.6% | 0.758 |

## Analysis
### Why accuracy is misleading

Only 0.17% of records are fraudulent. A classifier predicting only legitimate transactions can achieve high accuracy while detecting no fraud.

### Model selection and operational trade-offs

Random Forest was selected using the lowest expected fraud-screening cost on validation data, not the test set.

Logistic Regression: ROC-AUC 0.981, PR-AUC 0.744. At the validation-selected cost threshold 0.9900, test precision 45.8%, recall 81.1%, F1 0.585; 71 false alerts and 14 missed frauds.

Random Forest: ROC-AUC 0.966, PR-AUC 0.805. At the validation-selected cost threshold 0.3400, test precision 86.2%, recall 75.7%, F1 0.806; 9 false alerts and 18 missed frauds.

Gradient Boosting: ROC-AUC 0.984, PR-AUC 0.768. At the validation-selected cost threshold 0.9500, test precision 86.2%, recall 67.6%, F1 0.758; 8 false alerts and 24 missed frauds.

### Responsible interpretation

- ROC-AUC alone is not sufficient with rare fraud; review PR-AUC, precision, recall and alert volume.
- False negatives miss fraud; false positives delay legitimate transactions and burden analysts.
- Costs are illustrative. Review model drift and revalidate on recent data before production use.
- Features are anonymized and historical; demographic fairness cannot be established from this dataset.

## Ethical considerations
- Data is historical and anonymized; subgroup fairness cannot be audited.
- Review drift, false alarms and missed fraud with human oversight.
- Costs and operating thresholds are illustrative rather than validated business rules.
