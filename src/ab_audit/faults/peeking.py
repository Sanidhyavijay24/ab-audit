"""Peeking (a procedure fault): on an A/A experiment, an analyst checks a fixed-horizon test at
K equally spaced looks and stops at the first look with p < alpha. The stopped data is what
gets declared and audited (intended detector: peeking sensitivity).

If no look is significant, the experiment runs to the end and the full data is declared.
"""

from __future__ import annotations

import numpy as np

from ab_audit.data.pool import TREATMENT, DataPool
from ab_audit.faults.base import relabel
from ab_audit.generator import ARRIVAL, Experiment
from ab_audit.sequential import sequential_tests

NAME = "peeking"


def inject(
    exp: Experiment,
    pool: DataPool,
    rng: np.random.Generator,
    *,
    looks: int,
    alpha: float = 0.05,
) -> Experiment:
    del pool, rng  # deterministic given the data
    if exp.meta.kind != "aa":
        raise ValueError("the peeking fault is applied to A/A experiments")
    data = exp.data.sort_values(ARRIVAL, kind="stable").reset_index(drop=True)
    seq = sequential_tests(
        data[exp.meta.outcome].to_numpy(dtype=np.float64),
        data[TREATMENT].to_numpy(),
        int(looks),
        tau=1.0,  # unused: only the fixed-horizon p-values drive the analyst
    )
    hits = np.flatnonzero(seq.naive_p < alpha)
    stopped = bool(len(hits))
    stop_look = int(hits[0]) + 1 if stopped else len(seq.n)
    n_stop = int(seq.n[stop_look - 1])
    return relabel(
        exp,
        data.iloc[:n_stop],
        {
            "fault": NAME,
            "intended_check": "peeking",
            "looks": int(looks),
            "stopped_early": stopped,
            "stop_look": stop_look,
            "declared_p": float(seq.naive_p[stop_look - 1]),
        },
    )
