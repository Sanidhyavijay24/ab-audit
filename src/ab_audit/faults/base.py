"""Shared pieces for fault injectors.

Every injector takes a clean (or A/A) experiment, the pool it was drawn from, a
``numpy.random.Generator`` and its severity parameters, and returns a new experiment. The
input is never modified. The returned experiment carries ground-truth labels in
``meta.labels`` so the evaluation can score the audit without knowing how it was built.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from ab_audit.data.pool import TREATMENT, DataPool
from ab_audit.generator import ARRIVAL, Experiment

Injector = Callable[..., Experiment]


@dataclass(frozen=True)
class FaultSpec:
    name: str
    inject: Injector
    intended_check: str
    base_kind: Literal["clean", "aa", "covariate_null"]
    params: tuple[str, ...]


def relabel(exp: Experiment, data: pd.DataFrame, labels: Mapping[str, Any]) -> Experiment:
    """A copy of ``exp`` with new data, sorted by arrival, and ground-truth labels added."""
    data = data.sort_values(ARRIVAL, kind="stable").reset_index(drop=True)
    meta = dataclasses.replace(exp.meta, labels={**exp.meta.labels, **labels})
    return dataclasses.replace(exp, data=data, meta=meta)


def require_positive_effect(exp: Experiment, fault: str) -> float:
    """Thinning needs a positive base effect; fail loudly otherwise."""
    if exp.meta.kind != "clean":
        raise ValueError(f"{fault} is injected into clean experiments, not {exp.meta.kind!r}")
    effect = exp.meta.true_effect
    if not effect > 0:
        raise ValueError(f"{fault} needs a positive base effect, got {effect}")
    return effect


def require_binary_outcome(exp: Experiment, fault: str) -> None:
    y = exp.data[exp.meta.outcome].to_numpy()
    if not set(np.unique(y).tolist()) <= {0, 1}:
        raise ValueError(f"{fault} thins positive outcomes and needs a binary outcome")


def thin_positives(
    data: pd.DataFrame,
    outcome: str,
    keep_prob: np.ndarray,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, int]:
    """Set treated positive outcomes to 0 with probability ``1 - keep_prob`` (per row)."""
    y = data[outcome].to_numpy().copy()
    treated = data[TREATMENT].to_numpy() == 1
    candidates = treated & (y > 0)
    removed = candidates & (rng.random(len(y)) >= keep_prob)
    y[removed] = 0
    out = data.copy()
    out[outcome] = pd.Series(y, index=data.index).astype(data[outcome].dtype)
    return out, int(removed.sum())


def drop_rows(exp: Experiment, rows: np.ndarray, labels: Mapping[str, Any]) -> Experiment:
    """A copy of ``exp`` without the given row positions."""
    keep = np.ones(len(exp.data), dtype=bool)
    keep[rows] = False
    return relabel(exp, exp.data.loc[keep], labels)


def pool_rows(pool: DataPool, ids: np.ndarray) -> pd.DataFrame:
    """Rows of the pool in the generator's column layout (without arrival and day)."""
    columns = [*pool.outcomes, *pool.covariates, *pool.categorical]
    data = pool.frame.iloc[ids][columns].reset_index(drop=True)
    data.insert(0, "unit_id", ids)
    return data
