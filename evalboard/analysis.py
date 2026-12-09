"""Generate an evidence-based summary of comparative model evaluation."""
from __future__ import annotations
import html
from .models import MODEL_SPECS


def build_analysis(ev):
    rec = ev.recommended
    ds = ev.payload["dataset"]
    rows = [
        ("h3", "Why accuracy is misleading"),
        ("p", f"Only {ds['fraud_rate']:.2%} of records are fraudulent. A classifier predicting only legitimate transactions can achieve high accuracy while detecting no fraud."),
        ("h3", "Model selection and operational trade-offs"),
        ("p", f"{MODEL_SPECS[rec].name} was selected using the lowest expected fraud-screening cost on validation data, not the test set."),
    ]
    for key in ev.keys:
        m = ev.results[key]["summary"]
        chosen = m["operating"]["min_cost"]
        rows.append(("p", f"{MODEL_SPECS[key].name}: ROC-AUC {m['roc_auc']:.3f}, PR-AUC {m['pr_auc']:.3f}. At the validation-selected cost threshold {chosen['threshold']:.4f}, test precision {chosen['precision']:.1%}, recall {chosen['recall']:.1%}, F1 {chosen['f1']:.3f}; {chosen['fp']} false alerts and {chosen['fn']} missed frauds."))
    rows.extend([
        ("h3", "Responsible interpretation"),
        ("ul", ["ROC-AUC alone is not sufficient with rare fraud; review PR-AUC, precision, recall and alert volume.",
                "False negatives miss fraud; false positives delay legitimate transactions and burden analysts.",
                "Costs are illustrative. Review model drift and revalidate on recent data before production use.",
                "Features are anonymized and historical; demographic fairness cannot be established from this dataset."]),
    ])
    return rows


def to_markdown(blocks):
    out=[]
    for kind, value in blocks:
        if kind=="h3": out.append("### "+str(value))
        elif kind=="p": out.append(str(value))
        else: out.append("\n".join("- "+str(v) for v in value))
    return "\n\n".join(out)+"\n"


def to_html(blocks):
    out=[]
    for kind, value in blocks:
        if kind=="h3": out.append("<h3>"+html.escape(str(value))+"</h3>")
        elif kind=="p": out.append("<p>"+html.escape(str(value))+"</p>")
        else: out.append("<ul>"+"".join("<li>"+html.escape(str(v))+"</li>" for v in value)+"</ul>")
    return "\n".join(out)
