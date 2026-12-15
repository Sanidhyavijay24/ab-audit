"""Fault injectors. Each one plants a known fault at a known severity and labels it."""

from __future__ import annotations

from ab_audit.faults import (
    imbalance,
    loss_correlated,
    loss_random,
    novelty,
    peeking,
    reversal,
)
from ab_audit.faults.base import FaultSpec

FAULTS: dict[str, FaultSpec] = {
    spec.name: spec
    for spec in (
        FaultSpec(loss_random.NAME, loss_random.inject, "srm", "clean", ("share",)),
        FaultSpec(loss_correlated.NAME, loss_correlated.inject, "srm", "clean", ("share",)),
        FaultSpec(imbalance.NAME, imbalance.inject, "balance", "covariate_null", ("smd",)),
        FaultSpec(peeking.NAME, peeking.inject, "peeking", "aa", ("looks",)),
        FaultSpec(novelty.NAME, novelty.inject, "drift", "clean", ("last_share",)),
        FaultSpec(reversal.NAME, reversal.inject, "segments", "clean", ("share", "depth")),
    )
}

__all__ = ["FAULTS", "FaultSpec"]
