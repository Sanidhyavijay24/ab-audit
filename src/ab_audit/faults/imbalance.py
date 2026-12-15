"""Covariate imbalance: replace the treated arm with units drawn from the same source pool,
with weights tilted on one covariate so the arms differ by a target standardized mean
difference (intended detector: covariate balance).

Weights are exponential tilts w = exp(lambda * z), z the standardized covariate. Lambda is
solved so that the weighted treated mean, against the experiment's own control arm, gives the
target SMD. The new treated arm keeps the old arm's arrival positions and days, so only the
covariate mix (and through it, the outcome) changes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize

from ab_audit.data.pool import TREATMENT, DataPool
from ab_audit.faults.base import pool_rows, relabel
from ab_audit.generator import ARRIVAL, DAY, UNIT_ID, Experiment

NAME = "covariate_imbalance"
MIN_CANDIDATES = 200_000
CANDIDATES_PER_UNIT = 50


def _weighted_smd(lam: float, z: np.ndarray, x: np.ndarray, mean_c: float, var_c: float) -> float:
    w = np.exp(lam * (z - (z.max() if lam > 0 else z.min())))
    w /= w.sum()
    # np.sum rather than a BLAS dot product: the result must not depend on thread count.
    m = float(np.sum(w * x))
    v = float(np.sum(w * (x - m) ** 2))
    return float((m - mean_c) / np.sqrt((v + var_c) / 2))


def inject(
    exp: Experiment,
    pool: DataPool,
    rng: np.random.Generator,
    *,
    smd: float,
    covariate: str,
) -> Experiment:
    if covariate not in exp.covariates:
        raise KeyError(f"{covariate!r} is not a numeric covariate of {exp.meta.dataset}")
    data = exp.data
    t = data[TREATMENT].to_numpy() == 1
    n_t = int(t.sum())
    xc = data.loc[~t, covariate].to_numpy(dtype=np.float64)
    mean_c, var_c = float(xc.mean()), float(xc.var(ddof=1))

    source = pool.control_idx if exp.meta.kind == "aa" else pool.treated_idx
    available = np.setdiff1d(source, data[UNIT_ID].to_numpy(), assume_unique=False)
    m = min(len(available), max(MIN_CANDIDATES, CANDIDATES_PER_UNIT * n_t))
    if m < 5 * n_t:
        raise ValueError(f"source pool too small to tilt {n_t} units ({len(available)} left)")
    cand = rng.choice(available, size=m, replace=False)
    x = pool.frame[covariate].to_numpy(dtype=np.float64)[cand]
    sd = x.std()
    if sd == 0:
        raise ValueError(f"{covariate!r} is constant in the pool")
    z = (x - x.mean()) / sd

    def gap(lam: float) -> float:
        return _weighted_smd(lam, z, x, mean_c, var_c) - smd

    lo, hi = (0.0, 0.5) if gap(0.0) < 0 else (-0.5, 0.0)
    while gap(lo) * gap(hi) > 0:  # widen until the root is bracketed
        lo, hi = (lo, hi * 2) if hi > 0 else (lo * 2, hi)
        if max(abs(lo), abs(hi)) > 64:
            raise ValueError(f"cannot reach SMD {smd} on {covariate!r}")
    lam = float(optimize.brentq(gap, lo, hi, xtol=1e-8))
    w = np.exp(lam * (z - (z.max() if lam > 0 else z.min())))
    picked = rng.choice(cand, size=n_t, replace=False, p=w / w.sum())

    new_t = pool_rows(pool, picked)
    old_t = data.loc[t]
    order = rng.permutation(n_t)
    new_t.insert(1, TREATMENT, np.ones(n_t, dtype=np.int8))
    new_t[ARRIVAL] = old_t[ARRIVAL].to_numpy()[order]
    new_t[DAY] = old_t[DAY].to_numpy()[order]
    for col in data.columns:  # keep the original dtypes (categories, int8)
        new_t[col] = new_t[col].astype(data[col].dtype)
    return relabel(
        exp,
        pd.concat([new_t[data.columns], data.loc[~t]], ignore_index=True),
        {
            "fault": NAME,
            "intended_check": "balance",
            "smd": smd,
            "covariate": covariate,
            "tilt": lam,
        },
    )
