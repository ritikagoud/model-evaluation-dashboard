"""Assemble full model comparisons, threshold curves and dashboard payload from saved scores."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .evaluate import (CostModel, POLICY_LABELS, bootstrap_metrics, evaluate_model, expected_cost, paired_difference,
                       pr_data, roc_data, score_histogram, select_index, threshold_grid)
from .models import MODEL_SPECS

DATASET_NAME = "Credit Card Fraud Detection (ULB / Worldline, Sept 2013)"
COST_SCENARIOS = {
    "Low friction (review $1, false alarm +$2)": CostModel(1.0, 2.0, 1.0),
    "Base case (review $5, false alarm +$10)": CostModel(5.0, 10.0, 1.0),
    "High friction (review $5, false alarm +$50)": CostModel(5.0, 50.0, 1.0),
    "Costly review (review $25, false alarm +$10)": CostModel(25.0, 10.0, 1.0),
}


@dataclass
class Evaluation:
    payload: dict
    results: dict
    paired: dict
    costs: CostModel
    recall_target: float
    recommended: str
    scenario_choice: dict
    split_info: dict

    @property
    def keys(self) -> list[str]:
        return list(self.results)


def _round_list(a, digits=2):
    return np.round(np.asarray(a, dtype=float), digits).tolist()


def _counts_json(c) -> dict:
    return {"tp": c.tp.tolist(), "fp": c.fp.tolist(), "fn": c.fn.tolist(), "fn_amount": _round_list(c.fn_amount),
            "n_pos": c.n_pos, "n_neg": c.n_neg}


def evaluate_all(out_dir: Path, keys: list[str], costs: CostModel, recall_target: float = 0.8,
                 n_boot: int = 200, seed: int = 0) -> Evaluation:
    split = np.load(out_dir / "split.npz")
    y_val, y_test = split["y_val"], split["y_test"]
    amount_val, amount_test = split["amount_val"], split["amount_test"]
    scores = {k: np.load(out_dir / f"scores_{k}.npz") for k in keys}
    boot = bootstrap_metrics(y_test, {k: scores[k]["test"] for k in keys}, n_boot, seed)

    results, models_payload = {}, []
    for k in keys:
        spec, s = MODEL_SPECS[k], scores[k]
        grid = threshold_grid(s["val"])
        res = evaluate_model(y_val, s["val"], amount_val, y_test, s["test"], amount_test, grid, costs,
                             recall_target, boot[k])
        results[k] = {**res, "grid": grid, "fit_seconds": float(s["fit_seconds"])}
        summary = res["summary"]
        models_payload.append({
            "key": k, "name": spec.name, "color": spec.color, "strategy": spec.imbalance_strategy,
            "fitSeconds": float(s["fit_seconds"]), "rocAuc": summary["roc_auc"], "prAuc": summary["pr_auc"],
            "rocCi": summary["roc_auc_ci"], "prCi": summary["pr_auc_ci"], "thr": grid.tolist(),
            "val": _counts_json(res["val"]), "test": _counts_json(res["test"]),
            "roc": roc_data(y_test, s["test"]), "pr": pr_data(y_test, s["test"]),
            "hist": score_histogram(y_test, s["test"])})

    reference = max(keys, key=lambda k: results[k]["summary"]["pr_auc"])
    paired_rows = [{"key": k, "name": MODEL_SPECS[k].name,
                    "roc": paired_difference(boot[reference]["roc_auc"], boot[k]["roc_auc"]),
                    "pr": paired_difference(boot[reference]["ap"], boot[k]["ap"])} for k in keys if k != reference]
    paired = {"reference": reference, "rows": paired_rows}

    n_train, n_val, n_test = int(split["train_rows"]), len(y_val), len(y_test)
    frauds = {"train": int(split["train_frauds"]), "val": int(y_val.sum()), "test": int(y_test.sum())}
    rows = {"train": n_train, "val": n_val, "test": n_test}
    split_info = {name: {"rows": rows[name], "frauds": frauds[name], "fraud_rate": frauds[name] / rows[name]}
                  for name in rows}
    total_rows, total_frauds = sum(rows.values()), sum(frauds.values())
    dataset = {"name": DATASET_NAME, "rows": total_rows, "frauds": total_frauds,
               "fraud_rate": total_frauds / total_rows, "split": split_info,
               "mean_fraud_amount": float(split["mean_fraud_amount"])}

    scenario_choice = {}
    for label, scenario in COST_SCENARIOS.items():
        val_cost, test_cost = {}, {}
        for k in keys:
            r = results[k]
            i = select_index("min_cost", r["grid"], r["val"], scenario)
            val_cost[k] = float(expected_cost(r["val"], scenario)[i])
            test_cost[k] = float(expected_cost(r["test"], scenario)[i])
        scenario_choice[label] = {"model": min(val_cost, key=val_cost.get), "test_cost": test_cost}

    base = {k: float(expected_cost(results[k]["val"], costs)[results[k]["summary"]["operating"]["min_cost"]["index"]])
            for k in keys}
    payload = {"dataset": dataset, "costs": {"review": costs.review_cost, "friction": costs.friction_cost,
                                              "lossRate": costs.loss_rate},
               "recallTarget": recall_target, "policyLabels": POLICY_LABELS, "models": models_payload,
               "paired": paired}
    return Evaluation(payload, results, paired, costs, recall_target, min(base, key=base.get),
                      scenario_choice, split_info)
