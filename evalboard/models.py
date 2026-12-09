"""Classifier factory. Class imbalance is handled with cost-sensitive learning (class weights) in every model."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    color: str
    imbalance_strategy: str
    build: Callable[[int], BaseEstimator]


def _logistic(seed: int) -> BaseEstimator:
    return make_pipeline(StandardScaler(),
                         LogisticRegression(class_weight="balanced", C=0.1, max_iter=2000, random_state=seed))


def _forest(seed: int) -> BaseEstimator:
    return RandomForestClassifier(n_estimators=120, max_depth=12, min_samples_leaf=3, max_samples=0.3,
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=seed)


def _boosting(seed: int) -> BaseEstimator:
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                          l2_regularization=1.0, class_weight="balanced", random_state=seed)


MODEL_SPECS: dict[str, ModelSpec] = {s.key: s for s in (
    ModelSpec("lr", "Logistic Regression", "#2a6fdb", "class_weight='balanced' (reweights the loss)", _logistic),
    ModelSpec("rf", "Random Forest", "#2a9d57", "class_weight='balanced_subsample' (per-tree reweighting)", _forest),
    ModelSpec("hgb", "Gradient Boosting", "#d9622b", "class_weight='balanced' (reweights the loss)", _boosting),
)}
