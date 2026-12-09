"""Credit-card fraud data: loading, cleaning, feature engineering and a leakage-free temporal split."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "Class"
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
FEATURES = PCA_FEATURES + ["log_amount", "tod_sin", "tod_cos"]
SECONDS_PER_DAY = 86_400


@dataclass(frozen=True)
class Split:
    """Chronological train / validation / test sets (earlier data trains, later data evaluates)."""
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def describe(self) -> dict[str, dict[str, float]]:
        return {name: {"rows": len(part), "frauds": int(part[TARGET].sum()),
                       "fraud_rate": float(part[TARGET].mean())}
                for name, part in (("train", self.train), ("val", self.val), ("test", self.test))}


def load_transactions(path: Path) -> pd.DataFrame:
    """Read the ULB credit-card dataset and drop exact duplicate rows.

    Duplicates are removed because the same transaction landing in both train and test would inflate
    the evaluation; the data is then ordered by time so the split can be chronological."""
    frame = pd.read_csv(path)
    missing = {"Time", "Amount", TARGET, *PCA_FEATURES} - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is not the ULB credit-card dataset; missing columns: {sorted(missing)}")
    return frame.drop_duplicates().sort_values("Time", kind="stable").reset_index(drop=True)


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """log(1+Amount) tames the heavy right tail; time-of-day on a circle replaces the raw elapsed-seconds
    counter (which would simply encode 'how late in the 2-day window' and cannot generalise)."""
    out = frame.copy()
    out["log_amount"] = np.log1p(out["Amount"])
    angle = 2 * np.pi * (out["Time"] % SECONDS_PER_DAY) / SECONDS_PER_DAY
    out["tod_sin"], out["tod_cos"] = np.sin(angle), np.cos(angle)
    return out


def temporal_split(frame: pd.DataFrame, val_fraction: float = 0.2, test_fraction: float = 0.2) -> Split:
    """Oldest rows -> train, next -> validation (threshold selection), newest -> test (final report).

    A chronological split mimics deployment (the model scores future transactions) and keeps the
    test set untouched by any tuning."""
    if not 0 < val_fraction + test_fraction < 1:
        raise ValueError("val_fraction + test_fraction must be in (0, 1)")
    ordered = frame.sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * (1 - val_fraction - test_fraction))
    val_end = int(n * (1 - test_fraction))
    return Split(ordered.iloc[:train_end], ordered.iloc[train_end:val_end], ordered.iloc[val_end:])
