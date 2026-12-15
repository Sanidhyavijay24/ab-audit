from __future__ import annotations

import numpy as np
import pytest
from statsmodels.stats.proportion import proportion_confint

from ab_audit.stats import difference_in_means, wilson_interval


@pytest.mark.parametrize(("k", "n"), [(0, 50), (3, 50), (25, 50), (480, 500), (500, 500)])
def test_wilson_matches_statsmodels(k: int, n: int) -> None:
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    assert wilson_interval(k, n) == pytest.approx((lo, hi), abs=1e-12)


def test_difference_in_means_by_hand() -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0, 2.0, 2.0, 4.0, 4.0])
    t = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    est = difference_in_means(y, t)
    assert est.effect == pytest.approx(2.5 - 3.0)
    expected_se = np.sqrt(np.var([1, 2, 3, 4], ddof=1) / 4 + np.var([2, 2, 4, 4], ddof=1) / 4)
    assert est.se == pytest.approx(expected_se)
    assert est.ci_high - est.ci_low == pytest.approx(2 * 1.959963984540054 * expected_se)


def test_difference_in_means_coverage_on_gaussian_data() -> None:
    rng = np.random.default_rng(np.random.SeedSequence(3003))
    hits = 0
    reps = 2000
    for _ in range(reps):
        y1 = rng.normal(0.3, 1.0, 400)
        y0 = rng.normal(0.0, 2.0, 600)
        y = np.r_[y1, y0]
        t = np.r_[np.ones(400), np.zeros(600)]
        hits += difference_in_means(y, t).covers(0.3)
    lo, hi = wilson_interval(hits, reps)
    assert lo <= 0.95 <= hi
