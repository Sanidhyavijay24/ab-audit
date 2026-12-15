"""Novelty decay: the dataset effect is the day-0 effect, and treated positive outcomes are
thinned on later days so the effect shrinks linearly over simulated time (intended detector:
drift).

The effect on day d is effect * g(d) with g(d) = 1 - a * d. The slope a is set so that the
average effect over the second half of the days is ``last_share`` times the average over the
first half (with 14 days: second week vs first week). At last_share = 0 the line crosses zero
during the second week, so the final days carry a small negative effect. Thinning keeps a
treated positive outcome on day d with probability (p_t - effect * (1 - g(d))) / p_t, where p_t
is the treated pool's rate.
"""

from __future__ import annotations

import numpy as np

from ab_audit.data.pool import DataPool
from ab_audit.faults.base import (
    relabel,
    require_binary_outcome,
    require_positive_effect,
    thin_positives,
)
from ab_audit.generator import DAY, Experiment

NAME = "novelty_decay"


def decay_slope(days: int, last_share: float) -> float:
    """Slope a of g(d) = 1 - a d giving mean(g, second half) = last_share * mean(g, first)."""
    h = days // 2
    m1 = float(np.mean(np.arange(0, h)))
    m2 = float(np.mean(np.arange(h, days)))
    return (1.0 - last_share) / (m2 - last_share * m1)


def inject(
    exp: Experiment,
    pool: DataPool,
    rng: np.random.Generator,
    *,
    last_share: float,
) -> Experiment:
    effect = require_positive_effect(exp, NAME)
    require_binary_outcome(exp, NAME)
    if not 0.0 <= last_share < 1.0:
        raise ValueError("last_share must be in [0, 1)")
    outcome = exp.meta.outcome
    p_t, _ = pool.arm_means(outcome)
    a = decay_slope(exp.meta.days, last_share)
    g = 1.0 - a * exp.data[DAY].to_numpy(dtype=np.float64)
    target = p_t - effect * (1.0 - g)
    if float(np.min(target)) < 0:
        raise ValueError("decay would need a negative treated rate; lower the severity")
    data, removed = thin_positives(exp.data, outcome, target / p_t, rng)
    return relabel(
        exp,
        data,
        {
            "fault": NAME,
            "intended_check": "drift",
            "last_share": last_share,
            "slope_per_day": a,
            "thinned": removed,
        },
    )
