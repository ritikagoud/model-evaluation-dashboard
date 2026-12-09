"""Generate a readable static snapshot of the comparison for project documentation."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .models import MODEL_SPECS


def save_preview(ev, path: Path, policy: str = "min_cost"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for k in ev.keys:
        m = next(x for x in ev.payload["models"] if x["key"] == k)
        axes[0].plot(m["roc"]["fpr"], m["roc"]["tpr"], label=MODEL_SPECS[k].name, color=m["color"])
        axes[1].plot(m["pr"]["recall"], m["pr"]["precision"], label=MODEL_SPECS[k].name, color=m["color"])
    axes[0].set(xlabel="False-positive rate", ylabel="Recall", title="ROC curves")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
