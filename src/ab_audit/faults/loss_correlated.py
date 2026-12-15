"""Assignment loss, outcome-correlated: a logging bug that loses treated units with a positive
outcome more often than others (intended detector: SRM; also biases the effect estimate).

Treated units with a positive outcome are dropped at ``rate_ratio`` times the rate of the
others, with the two rates chosen so that the total dropped is ``share`` of the treated arm.
"""

from __future__ import annotations

import numpy as np

from ab_audit.data.pool import TREATMENT, DataPool
from ab_audit.faults.base import drop_rows
from ab_audit.generator import Experiment

NAME = "assignment_loss_correlated"


def drop_rates(n_pos: int, n_neg: int, share: float, rate_ratio: float) -> tuple[float, float]:
    """Drop rates (positive, other) with r_pos = rate_ratio * r_neg, capped at 1, so that the
    expected total dropped is ``share * (n_pos + n_neg)``."""
    total = share * (n_pos + n_neg)
    r_neg = total / (n_neg + rate_ratio * n_pos)
    r_pos = rate_ratio * r_neg
    if r_pos > 1.0:  # not enough positives: drop them all, make up the rest from the others
        r_pos = 1.0
        r_neg = (total - n_pos) / n_neg
    return r_pos, r_neg


def inject(
    exp: Experiment,
    pool: DataPool,
    rng: np.random.Generator,
    *,
    share: float,
    rate_ratio: float = 5.0,
) -> Experiment:
    del pool
    if not 0.0 < share < 1.0:
        raise ValueError("share must be strictly between 0 and 1")
    if rate_ratio < 1.0:
        raise ValueError("rate_ratio must be at least 1")
    t = exp.data[TREATMENT].to_numpy() == 1
    positive = exp.data[exp.meta.outcome].to_numpy() > 0
    pos = np.flatnonzero(t & positive)
    neg = np.flatnonzero(t & ~positive)
    r_pos, r_neg = drop_rates(len(pos), len(neg), share, rate_ratio)
    k_pos, k_neg = round(r_pos * len(pos)), round(r_neg * len(neg))
    rows = np.concatenate(
        [rng.choice(pos, size=k_pos, replace=False), rng.choice(neg, size=k_neg, replace=False)]
    )
    return drop_rows(
        exp,
        rows,
        {
            "fault": NAME,
            "intended_check": "srm",
            "share": share,
            "rate_ratio": rate_ratio,
            "dropped": int(k_pos + k_neg),
            "dropped_positive": int(k_pos),
        },
    )
