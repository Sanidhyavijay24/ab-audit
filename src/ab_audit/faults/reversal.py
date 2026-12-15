"""Segment reversal: in one pre-defined segment, thin treated positive outcomes until the
segment's effect is ``-depth`` times the overall effect (intended detector: segment scan).

The segment is taken from the same definitions the segment scan uses, choosing the one whose
share of units is closest to ``share`` (the actual share is recorded in the labels). Segment
rates are estimated within the experiment, so at small sample sizes the reached depth is
approximate.
"""

from __future__ import annotations

import numpy as np

from ab_audit.checks.segments import define_segments
from ab_audit.data.pool import TREATMENT, DataPool
from ab_audit.faults.base import (
    relabel,
    require_binary_outcome,
    require_positive_effect,
    thin_positives,
)
from ab_audit.generator import Experiment

NAME = "segment_reversal"


def inject(
    exp: Experiment,
    pool: DataPool,
    rng: np.random.Generator,
    *,
    share: float,
    depth: float,
    bins: int = 4,
) -> Experiment:
    del pool
    effect = require_positive_effect(exp, NAME)
    require_binary_outcome(exp, NAME)
    if depth <= 0:
        raise ValueError("depth must be positive")
    data = exp.data
    segments = define_segments(data, exp.design(), bins)
    if not segments:
        raise ValueError("no pre-defined segments to reverse")
    shares = np.array([s.mask.mean() for s in segments])
    seg = segments[int(np.argmin(np.abs(shares - share)))]

    y = data[exp.meta.outcome].to_numpy(dtype=np.float64)
    t = data[TREATMENT].to_numpy() == 1
    p_t = float(y[seg.mask & t].mean())
    p_c = float(y[seg.mask & ~t].mean())
    target = p_c - depth * effect
    keep = 0.0 if p_t <= 0 else min(1.0, max(0.0, target / p_t))
    keep_prob = np.where(seg.mask, keep, 1.0)
    thinned, removed = thin_positives(data, exp.meta.outcome, keep_prob, rng)
    return relabel(
        exp,
        thinned,
        {
            "fault": NAME,
            "intended_check": "segments",
            "share": share,
            "depth": depth,
            "segment": seg.name,
            "segment_share": float(seg.mask.mean()),
            "depth_reachable": bool(target >= 0),
            "thinned": removed,
        },
    )
