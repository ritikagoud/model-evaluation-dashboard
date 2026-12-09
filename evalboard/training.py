"""Train each model on the chronological train split and persist validation/test scores (not the models)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .data import FEATURES, TARGET, add_features, load_transactions, temporal_split
from .models import MODEL_SPECS


def prepare_split(data_path: Path):
    return temporal_split(add_features(load_transactions(data_path)))


def train_and_score(data_path: Path, out_dir: Path, keys: list[str], seed: int = 42, log=print) -> None:
    """Fit models and save scores_<key>.npz; also writes split.npz with labels/amounts for evaluation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    split = prepare_split(data_path)
    np.savez_compressed(
        out_dir / "split.npz",
        y_val=split.val[TARGET].to_numpy(), y_test=split.test[TARGET].to_numpy(),
        amount_val=split.val["Amount"].to_numpy(), amount_test=split.test["Amount"].to_numpy(),
        train_rows=len(split.train), train_frauds=int(split.train[TARGET].sum()),
        mean_fraud_amount=float(split.train.loc[split.train[TARGET] == 1, "Amount"].mean()))
    x_train, y_train = split.train[FEATURES], split.train[TARGET]
    for key in keys:
        spec = MODEL_SPECS[key]
        log(f"training {spec.name} on {len(x_train):,} rows ...")
        started = time.perf_counter()
        model = spec.build(seed).fit(x_train, y_train)
        fit_seconds = time.perf_counter() - started
        np.savez_compressed(out_dir / f"scores_{key}.npz", fit_seconds=fit_seconds,
                            val=model.predict_proba(split.val[FEATURES])[:, 1],
                            test=model.predict_proba(split.test[FEATURES])[:, 1])
        log(f"  done in {fit_seconds:.0f}s")
