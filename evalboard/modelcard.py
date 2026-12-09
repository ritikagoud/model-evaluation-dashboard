"""Generate a model card for the classifier selected on validation cost."""
from __future__ import annotations
from .analysis import to_markdown
from .models import MODEL_SPECS


def build_model_card(ev, analysis_blocks):
    key = ev.recommended
    spec = MODEL_SPECS[key]
    ds = ev.payload["dataset"]
    lines = [
        f"# Model Card: {spec.name} for Credit Card Fraud Detection",
        "",
        "## Model details",
        f"- Classifier: {spec.name}, scikit-learn.",
        f"- Class-imbalance strategy: {spec.imbalance_strategy}.",
        "- Inputs: 28 anonymized features, amount transformation, time-of-day sine and cosine.",
        "- Preferred model and operating threshold selected using validation cost, not test labels.",
        "",
        "## Intended use",
        "- Support human analysts in identifying potentially fraudulent card payments.",
        "- Not validated for automatic account closure, credit decisions or live deployment.",
        "",
        "## Data",
        f"- ULB/Worldline anonymized credit-card fraud dataset; {ds['rows']:,} deduplicated records, {ds['frauds']} frauds ({ds['fraud_rate']:.2%}).",
        "- Chronological train, validation and held-out test data.",
        "",
        "## Metrics",
        "| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in ev.keys:
        s = ev.results[k]["summary"]
        operating = s["operating"]["min_cost"]
        lines.append(f"| {MODEL_SPECS[k].name} | {s['roc_auc']:.3f} | {s['pr_auc']:.3f} | {operating['precision']:.1%} | {operating['recall']:.1%} | {operating['f1']:.3f} |")
    lines += ["", "## Analysis", to_markdown(analysis_blocks), "## Ethical considerations",
              "- Data is historical and anonymized; subgroup fairness cannot be audited.",
              "- Review drift, false alarms and missed fraud with human oversight.",
              "- Costs and operating thresholds are illustrative rather than validated business rules."]
    return "\n".join(lines)+"\n"
