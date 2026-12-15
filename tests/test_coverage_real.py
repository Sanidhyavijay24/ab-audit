"""Phase 1 acceptance: clean-run CI coverage on the real pools.

Run with ``pytest -m "slow and data" -s`` to see the coverage numbers.
"""

from __future__ import annotations

import pytest

from ab_audit.data import TREATMENT, DataPool
from ab_audit.generator import generate, replication_seeds
from ab_audit.stats import difference_in_means, wilson_interval

pytestmark = [pytest.mark.slow, pytest.mark.data]

REPS = 500


def coverage(pool: DataPool, outcome: str, n: int, root: int) -> tuple[int, float]:
    truth = pool.reference_effect(outcome)
    hits = 0
    for seed in replication_seeds(root, REPS):
        exp = generate(pool, outcome, n, seed)
        hits += difference_in_means(exp.data[outcome], exp.data[TREATMENT]).covers(truth)
    return hits, hits / REPS


@pytest.mark.parametrize("n", [2000, 10000])
def test_criteo_visit_coverage(criteo_pool: DataPool, tests_seed: int, n: int) -> None:
    hits, rate = coverage(criteo_pool, "visit", n, tests_seed + n)
    lo, hi = wilson_interval(hits, REPS)
    print(f"\ncriteo visit n={n}: coverage {rate:.3f} (95% Wilson {lo:.3f}-{hi:.3f})")
    assert 0.93 <= rate <= 0.97


@pytest.mark.parametrize("n", [500, 1000, 2000])
def test_hillstrom_visit_coverage(hillstrom_pool: DataPool, tests_seed: int, n: int) -> None:
    # Sampling without replacement from about 21,000 units per arm makes the interval a bit
    # conservative (variance shrinks by about 1 - n/N), so only a loose band is asserted.
    hits, rate = coverage(hillstrom_pool, "visit", n, tests_seed + n)
    lo, hi = wilson_interval(hits, REPS)
    print(f"\nhillstrom visit n={n}: coverage {rate:.3f} (95% Wilson {lo:.3f}-{hi:.3f})")
    assert 0.93 <= rate <= 0.985
