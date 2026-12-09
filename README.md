# Evaluation Dashboard for Model Cards: Credit-Card Fraud (real, imbalanced data)

Trains three classifiers on the real **ULB/Worldline credit-card fraud dataset** (284,807 transactions, **0.17% fraud**),
and turns their outputs into an **interactive, single-file dashboard** plus an auto-filled **model card**.
Open `outputs/dashboard.html` in any browser (fully offline); `outputs/dashboard_preview.png` is a static snapshot.

## Run
```bash
pip install -r requirements.txt
python scripts/download_data.py            # fetches data/creditcard.csv (150 MB, SHA-256 verified)
python -m evalboard                        # ~1 min: train 3 models -> evaluate -> dashboard + model card
python -m evalboard --skip-training        # rebuild everything from saved scores in seconds
python -m unittest discover -s tests -v    # 17 tests (add `npm install --prefix tests/js` for the browser-logic tests)
```
Outputs in `outputs/`: `dashboard.html`, `dashboard_preview.png`, `MODEL_CARD.md`, `ANALYSIS.md`, `metrics.json`.

## Requirements → where they are met
| Requirement | Implementation |
|---|---|
| Imbalanced dataset + justification | ULB credit-card fraud (0.17% positives); rationale is shown at the top of the dashboard (`dashboard.py`) |
| ≥2 classifiers, imbalance handled | Logistic Regression, Random Forest, Gradient Boosting, each with class weighting (`models.py`); chronological split, thresholds tuned on validation |
| Precision, recall, F1, ROC-AUC | `evaluate.py`; also PR-AUC, MCC, FPR, alert volume, dollar cost, with 95% bootstrap CIs |
| Confusion-matrix heatmap, ROC curves, comparison table | `static/app.js` (Plotly), all updating live |
| Written analysis | `analysis.py` generates it from the numbers (so it can't go stale); shown in the dashboard and `ANALYSIS.md` |
| Model card | `modelcard.py` fills a Mitchell-et-al-style card for the recommended model |

## What makes it a decision tool, not just charts
* **Per-model threshold sliders** and operating-point policies (default 0.5 / max-F1 / min-cost / recall target), all chosen on *validation* data.
* **Editable cost model** (review cost per alert, extra cost per false alarm, share of missed amount lost): the table, confusion matrices, curves and cost chart recompute instantly.
* **Paired bootstrap** comparison: tells you whether a gap between models is real or noise (the test set has only 74 frauds).
* **ROC *and* PR curves**, because at this prevalence ROC-AUC flatters every model.

## Methodology notes
* Exact duplicate rows are removed (they would leak between train and test). `Time` becomes time-of-day (sin/cos); `Amount` becomes log(1+Amount).
* **Chronological 60/20/20 split**: train on earlier transactions, tune thresholds on the next block, report on the latest, as in deployment.
* Class weights instead of SMOTE: no synthetic rows, no leakage risk, same effect on the loss; the cost is that probabilities are no longer calibrated at 0.5, which is why thresholds are tuned.
* Tests cover metric math against brute force, policy selection, bootstrap pairing, the end-to-end pipeline, **JS-vs-Python parity**, and a headless (jsdom) run of the dashboard page with simulated interaction.

## Limitations
Few frauds in the test split (wide intervals); fraud prevalence drifts across periods; PCA-anonymised features cannot be audited; cost figures are illustrative. The interactive charts were verified through logic/DOM tests and the matplotlib snapshot, not a real-browser screenshot.