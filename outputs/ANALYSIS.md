# Evaluation findings — credit-card fraud detection

The source ZIP contains model evaluations on the real anonymized ULB/Worldline credit-card transactions. After removal of exact duplicates, 283,726 transactions remained, including 473 fraud cases (0.167%). A chronological 60/20/20 split was used, with thresholds selected on validation data before evaluating the later test set.

## Why these metrics matter

With only 74 fraud cases among 56,746 test transactions (about 0.13%), a classifier predicting all transactions are legitimate would have high accuracy but zero fraud recall. Precision, recall, F1, PR-AUC and operational alert costs are more useful than raw accuracy alone.

## Model comparison

Results below use each model's validation-selected **minimum-cost** threshold; they are held-out test results.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9812 | 0.7442 | 45.8% | 81.1% | 0.585 | 60 | 71 | 14 |
| Random Forest | 0.9658 | 0.8046 | 86.2% | 75.7% | 0.806 | 56 | 9 | 18 |
| Gradient Boosting | 0.9835 | 0.7676 | 86.2% | 67.6% | 0.758 | 50 | 8 | 24 |

## Preferred model: Random Forest

Under the experiment's illustrative costs (review $5 per alert, $10 extra per false alarm, missed fraud valued at the missed transaction amount), **Random Forest** is the validation-selected recommendation. It has a favorable precision/recall trade-off and higher F1 and PR-AUC than the alternatives. Logistic Regression catches slightly more fraud, but generates more false alarms. Gradient Boosting produces few false alarms but misses more fraud in this operating configuration.

These cost assumptions are illustrative rather than verified business economics. Class weights improve learning on rare fraud, but the operating threshold still requires validation-based selection.

## Limitations

- Data covers only two days of historical European transactions from September 2013.
- Features V1–V28 are anonymized; protected-group fairness cannot be assessed from this dataset.
- Small positive test count makes estimates uncertain.
- Real applications require ongoing drift monitoring, human oversight, and validated operational costs.
