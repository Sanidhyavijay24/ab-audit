"""Resample clean and A/A experiments from a randomized data pool.

Every experiment is fully determined by (dataset, outcome, n, allocation, seed). Seeds are
children of one ``numpy.random.SeedSequence``, one child per replication.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from ab_audit.data.pool import TREATMENT, DataPool
from ab_audit.design import Design

UNIT_ID = "unit_id"
ARRIVAL = "arrival"
DAY = "day"

Kind = Literal["clean", "aa"]
Assignment = Literal["fixed", "bernoulli"]


@dataclass(frozen=True)
class ExperimentMeta:
    """Everything needed to rebuild an experiment, plus its ground truth."""

    dataset: str
    outcome: str
    n: int
    allocation: float
    kind: Kind
    seed_entropy: int
    seed_spawn_key: tuple[int, ...]
    true_effect: float
    days: int
    assignment: Assignment = "fixed"
    labels: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Experiment:
    """One resampled experiment.

    ``data`` holds one row per unit, sorted by simulated arrival, with the columns
    ``unit_id`` (row in the source pool), ``treatment``, every pool outcome, the pre-treatment
    covariates and categories, ``arrival`` (0-based position) and ``day`` (0-based index).
    """

    data: pd.DataFrame
    meta: ExperimentMeta
    covariates: tuple[str, ...]
    categorical: tuple[str, ...]
    pre_period: tuple[str, ...] = ()

    def design(self) -> Design:
        """The design the checks see: planned allocation and column roles, no ground truth."""
        return Design(
            outcome=self.meta.outcome,
            planned_allocation=self.meta.allocation,
            covariates=self.covariates,
            categorical=self.categorical,
            adjust_for=self.pre_period,
            treatment=TREATMENT,
            arrival=ARRIVAL,
            day=DAY,
        )


def replication_seeds(root: int, count: int) -> list[np.random.SeedSequence]:
    """One independent child seed per replication, all spawned from ``root``."""
    return np.random.SeedSequence(root).spawn(count)


def arm_sizes(n: int, allocation: float) -> tuple[int, int]:
    """Treated and control sizes for ``2 * n`` units at the planned treated share."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0.0 < allocation < 1.0:
        raise ValueError("allocation must be strictly between 0 and 1")
    total = 2 * n
    n_treated = round(total * allocation)
    if n_treated in (0, total):
        raise ValueError(f"allocation {allocation} leaves an empty arm at n={n}")
    return n_treated, total - n_treated


def day_index(positions: np.ndarray, total: int, days: int) -> np.ndarray:
    """``floor(position / total * days)``, computed in integers to avoid rounding drift."""
    return ((positions.astype(np.int64) * days) // total).astype(np.int16)


def generate(
    pool: DataPool,
    outcome: str,
    n: int,
    seed: np.random.SeedSequence,
    *,
    allocation: float = 0.5,
    kind: Kind = "clean",
    days: int = 14,
    assignment: Assignment = "fixed",
) -> Experiment:
    """Draw one experiment from ``pool``.

    ``clean``: treated units are drawn without replacement from the treated pool and control
    units from the control pool; the true effect is the pool's reference effect.
    ``aa``: both arms are disjoint draws from the control pool; the true effect is zero.
    Arrival order is a uniform random permutation, so there is no real time structure.

    ``assignment="fixed"`` gives arms of exactly the planned sizes. ``"bernoulli"`` assigns
    each of the ``2 * n`` units to treatment independently with probability ``allocation``,
    so arm sizes vary as they would in a real experiment. The SRM check needs Bernoulli
    assignment to have a meaningful false alarm rate; with fixed sizes it can never fire.
    """
    if outcome not in pool.outcomes:
        raise KeyError(f"{pool.name}: unknown outcome {outcome!r}")
    if days < 1:
        raise ValueError("days must be at least 1")
    n_t, n_c = arm_sizes(n, allocation)
    rng = np.random.default_rng(seed)
    if assignment == "bernoulli":
        n_t = int(rng.binomial(2 * n, allocation))
        n_c = 2 * n - n_t
        if n_t in (0, 2 * n):
            raise ValueError(f"Bernoulli assignment left an empty arm at n={n}")
    elif assignment != "fixed":
        raise ValueError(f"unknown assignment {assignment!r}")
    treated_pool, control_pool = pool.treated_idx, pool.control_idx

    if kind == "clean":
        _require(len(treated_pool), n_t, pool.name, "treated")
        _require(len(control_pool), n_c, pool.name, "control")
        t_ids = rng.choice(treated_pool, size=n_t, replace=False)
        c_ids = rng.choice(control_pool, size=n_c, replace=False)
        true_effect = pool.reference_effect(outcome)
    elif kind == "aa":
        _require(len(control_pool), n_t + n_c, pool.name, "control")
        drawn = rng.choice(control_pool, size=n_t + n_c, replace=False)
        t_ids, c_ids = drawn[:n_t], drawn[n_t:]
        true_effect = 0.0
    else:
        raise ValueError(f"unknown kind {kind!r}")

    ids = np.concatenate([t_ids, c_ids])
    columns = [*pool.outcomes, *pool.covariates, *pool.categorical]
    data = pool.frame.iloc[ids][columns].reset_index(drop=True)
    data.insert(0, UNIT_ID, ids)
    data.insert(1, TREATMENT, np.r_[np.ones(n_t, np.int8), np.zeros(n_c, np.int8)])

    total = n_t + n_c
    positions = rng.permutation(total)
    data[ARRIVAL] = positions
    data[DAY] = day_index(positions, total, days)
    data = data.sort_values(ARRIVAL, kind="stable").reset_index(drop=True)

    meta = ExperimentMeta(
        dataset=pool.name,
        outcome=outcome,
        n=n,
        allocation=allocation,
        kind=kind,
        seed_entropy=int(seed.entropy),  # type: ignore[arg-type]
        seed_spawn_key=tuple(int(k) for k in seed.spawn_key),
        true_effect=true_effect,
        days=days,
        assignment=assignment,
    )
    return Experiment(data, meta, pool.covariates, pool.categorical, pool.pre_period)


def _require(available: int, needed: int, name: str, arm: str) -> None:
    if needed > available:
        raise ValueError(f"{name}: need {needed} units from the {arm} pool, only {available}")
