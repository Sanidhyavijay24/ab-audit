"""Assignment loss, random: drop a random share of the treated arm (intended detector: SRM)."""

from __future__ import annotations

import numpy as np

from ab_audit.data.pool import TREATMENT, DataPool
from ab_audit.faults.base import drop_rows
from ab_audit.generator import Experiment

NAME = "assignment_loss_random"


def inject(
    exp: Experiment, pool: DataPool, rng: np.random.Generator, *, share: float
) -> Experiment:
    """Drop exactly ``round(share * n_treated)`` treated units, chosen uniformly."""
    del pool
    if not 0.0 < share < 1.0:
        raise ValueError("share must be strictly between 0 and 1")
    treated = np.flatnonzero(exp.data[TREATMENT].to_numpy() == 1)
    k = round(share * len(treated))
    rows = rng.choice(treated, size=k, replace=False)
    return drop_rows(
        exp,
        rows,
        {"fault": NAME, "intended_check": "srm", "share": share, "dropped": int(k)},
    )
