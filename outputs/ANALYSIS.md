# Analysis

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
