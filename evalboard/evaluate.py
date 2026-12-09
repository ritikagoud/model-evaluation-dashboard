"""Model evaluation on imbalanced data: threshold tables, curves, cost model, paired bootstrap CIs."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

POLICIES = ("default", "max_f1", "min_cost", "recall_target")
POLICY_LABELS = {"default": "Default threshold 0.5", "max_f1": "Max F1 on validation",
                 "min_cost": "Min expected cost on validation", "recall_target": "Recall ≥ target on validation"}


@dataclass(frozen=True)
class CostModel:
    review_cost: float = 5.0
    friction_cost: float = 10.0
    loss_rate: float = 1.0


@dataclass(frozen=True)
class Counts:
    tp: np.ndarray
    fp: np.ndarray
    tn: np.ndarray
    fn: np.ndarray
    fn_amount: np.ndarray

    @property
    def n_pos(self) -> int:
        return int(self.tp[0] + self.fn[0])

    @property
    def n_neg(self) -> int:
        return int(self.fp[0] + self.tn[0])


def threshold_grid(val_scores: np.ndarray, size: int = 400) -> np.ndarray:
    quantiles = np.quantile(val_scores, np.linspace(0, 1, size))
    return np.unique(np.concatenate([[0.0, 0.5, np.nextafter(1.0, 2.0)], np.linspace(0, 1, 101), quantiles]))


def counts_at(y: np.ndarray, scores: np.ndarray, amount: np.ndarray, thresholds: np.ndarray) -> Counts:
    positive = y == 1
    pos_order = np.argsort(scores[positive])
    pos_sorted = scores[positive][pos_order]
    pos_amount_cum = np.concatenate([[0.0], np.cumsum(amount[positive][pos_order])])
    neg_sorted = np.sort(scores[~positive])
    fn = np.searchsorted(pos_sorted, thresholds, side="left")
    tn = np.searchsorted(neg_sorted, thresholds, side="left")
    return Counts(tp=len(pos_sorted) - fn, fp=len(neg_sorted) - tn, tn=tn, fn=fn, fn_amount=pos_amount_cum[fn])


def safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def metrics_at(c: Counts, i: int) -> dict[str, float]:
    tp, fp, tn, fn = (int(a[i]) for a in (c.tp, c.fp, c.tn, c.fn))
    precision, recall = safe_div(tp, tp + fp), safe_div(tp, tp + fn)
    denom = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": precision, "recall": recall,
            "f1": safe_div(2 * precision * recall, precision + recall), "fpr": safe_div(fp, fp + tn),
            "mcc": safe_div(tp * tn - fp * fn, denom), "alerts": tp + fp,
            "missed_fraud_amount": float(c.fn_amount[i])}


def expected_cost(c: Counts, costs: CostModel) -> np.ndarray:
    return (c.tp + c.fp) * costs.review_cost + c.fp * costs.friction_cost + c.fn_amount * costs.loss_rate


def select_index(policy: str, thresholds: np.ndarray, val: Counts, costs: CostModel,
                 recall_target: float = 0.8) -> int:
    if policy == "default":
        return int(np.flatnonzero(thresholds == 0.5)[0])
    if policy == "recall_target":
        recall = val.tp / max(val.n_pos, 1)
        matching = np.flatnonzero(recall >= recall_target)
        return int(matching[-1] if len(matching) else 0)
    if policy == "max_f1":
        score = 2 * val.tp / np.maximum(2 * val.tp + val.fp + val.fn, 1)
    elif policy == "min_cost":
        score = -expected_cost(val, costs)
    else:
        raise ValueError(f"unknown policy {policy}")
    best = np.flatnonzero(score >= score.max() - 1e-12)
    return int(best[-1])


def _thin(mask_source: np.ndarray, keep: int = 600) -> np.ndarray:
    n = len(mask_source)
    step = np.zeros(n, dtype=bool)
    changed = np.diff(mask_source) != 0
    step[1:] |= changed
    step[:-1] |= changed
    step[[0, -1]] = True
    step[np.linspace(0, n - 1, min(keep, n)).astype(int)] = True
    return np.flatnonzero(step)


def roc_data(y: np.ndarray, scores: np.ndarray) -> dict[str, list[float]]:
    fpr, tpr, _ = roc_curve(y, scores)
    return {"fpr": np.round(fpr, 5).tolist(), "tpr": np.round(tpr, 5).tolist()}


def pr_data(y: np.ndarray, scores: np.ndarray) -> dict[str, list[float]]:
    precision, recall, _ = precision_recall_curve(y, scores)
    keep = _thin(recall)
    return {"precision": np.round(precision[keep], 5).tolist(), "recall": np.round(recall[keep], 5).tolist()}


def score_histogram(y: np.ndarray, scores: np.ndarray, bins: int = 30) -> dict[str, list]:
    edges = np.linspace(0, 1, bins + 1)
    return {"edges": edges.round(4).tolist(), "fraud": np.histogram(scores[y == 1], edges)[0].tolist(),
            "legit": np.histogram(scores[y == 0], edges)[0].tolist()}


def bootstrap_metrics(y: np.ndarray, scores: dict[str, np.ndarray], n_boot: int = 200,
                      seed: int = 0) -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    out = {k: {"roc_auc": np.empty(n_boot), "ap": np.empty(n_boot)} for k in scores}
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        for key, s in scores.items():
            out[key]["roc_auc"][b] = roc_auc_score(y[idx], s[idx])
            out[key]["ap"][b] = average_precision_score(y[idx], s[idx])
    return out


def interval(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    lo, hi = np.percentile(values, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def paired_difference(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    diff = a - b
    lo, hi = interval(diff)
    return {"mean": float(diff.mean()), "lo": lo, "hi": hi, "p_a_better": float((diff > 0).mean())}


def evaluate_model(y_val: np.ndarray, s_val: np.ndarray, amount_val: np.ndarray,
                   y_test: np.ndarray, s_test: np.ndarray, amount_test: np.ndarray,
                   grid: np.ndarray, costs: CostModel, recall_target: float,
                   boot: Optional[dict[str, np.ndarray]]) -> dict:
    val, test = counts_at(y_val, s_val, amount_val, grid), counts_at(y_test, s_test, amount_test, grid)
    operating = {}
    for policy in POLICIES:
        i = select_index(policy, grid, val, costs, recall_target)
        m = metrics_at(test, i)
        m.update(threshold=float(grid[i]), index=i, cost=float(expected_cost(test, costs)[i]))
        operating[policy] = m
    result = {
        "roc_auc": float(roc_auc_score(y_test, s_test)), "pr_auc": float(average_precision_score(y_test, s_test)),
        "operating": operating, "grid_index": {"default": operating["default"]["index"]}}
    if boot is not None:
        result["roc_auc_ci"], result["pr_auc_ci"] = interval(boot["roc_auc"]), interval(boot["ap"])
    return {"summary": result, "val": val, "test": test}
