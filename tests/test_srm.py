from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ab_audit.checks import Severity, check_srm
from ab_audit.checks.srm import srm_test
from ab_audit.config import load_config
from ab_audit.data import TREATMENT, DataPool
from ab_audit.design import Design
from ab_audit.generator import generate, replication_seeds
from ab_audit.stats import wilson_interval

CFG = load_config().checks["srm"]


def test_srm_test_by_hand() -> None:
    stat, p = srm_test(5100, 4900, 0.5)
    assert stat == pytest.approx(4.0)
    assert p == pytest.approx(stats.chi2.sf(4.0, 1))


def test_srm_test_uses_planned_allocation() -> None:
    stat, p = srm_test(3000, 7000, 0.3)
    assert stat == pytest.approx(0.0)
    assert p == pytest.approx(1.0)
    _, p_wrong = srm_test(3000, 7000, 0.5)
    assert p_wrong < 1e-10


def test_counts_drawn_at_planned_allocation_give_nominal_rate() -> None:
    # Calibration of the test itself on 20,000 binomial draws at two alphas.
    rng = np.random.default_rng(np.random.SeedSequence(3003))
    reps, total, alloc = 20_000, 4000, 0.4
    n_t = rng.binomial(total, alloc, size=reps)
    p = np.array([srm_test(int(k), total - int(k), alloc)[1] for k in n_t])
    for alpha in (0.05, 0.01):
        lo, hi = wilson_interval(int((p < alpha).sum()), reps, level=0.999)
        assert lo <= alpha <= hi


@pytest.mark.slow
def test_srm_false_alarm_rate_under_random_assignment(synthetic_pool: DataPool) -> None:
    # Phase 2 acceptance: 2,000 experiments with Bernoulli assignment.
    reps = 2000
    flags, p_values = 0, []
    for seed in replication_seeds(3003, reps):
        exp = generate(synthetic_pool, "visit", 1000, seed, assignment="bernoulli")
        result = check_srm(exp.data, exp.design(), CFG)
        flags += result.flag
        assert result.p_value is not None
        p_values.append(result.p_value)
    # At alpha = 0.001 about 2 flags are expected; more than binom.ppf(0.999) would be wrong.
    assert flags <= stats.binom.ppf(0.999, reps, CFG["alpha"])
    # The p-values themselves should look uniform: check the 5% rate too.
    lo, hi = wilson_interval(int((np.array(p_values) < 0.05).sum()), reps, level=0.999)
    assert lo <= 0.05 <= hi


def test_known_mismatch_is_flagged(synthetic_pool: DataPool) -> None:
    exp = generate(synthetic_pool, "visit", 10_000, replication_seeds(11, 1)[0])
    data = exp.data
    treated = data.index[data[TREATMENT] == 1]
    drop = np.random.default_rng(0).choice(treated, size=int(0.05 * len(treated)), replace=False)
    result = check_srm(data.drop(index=pd.Index(drop)), exp.design(), CFG)
    assert result.flag
    assert result.severity is Severity.FAIL
    assert "planned 50.00%" in result.message


def test_exact_split_is_not_flagged(synthetic_pool: DataPool) -> None:
    exp = generate(synthetic_pool, "visit", 5000, replication_seeds(12, 1)[0], allocation=0.3)
    result = check_srm(exp.data, exp.design(), CFG)
    assert not result.flag
    assert result.severity is Severity.PASS
    assert result.plot_data["observed"] == [3000, 7000]


def test_wrong_design_allocation_is_flagged(synthetic_pool: DataPool) -> None:
    exp = generate(synthetic_pool, "visit", 5000, replication_seeds(12, 1)[0], allocation=0.3)
    design = Design(outcome="visit", planned_allocation=0.5)
    assert check_srm(exp.data, design, CFG).flag


@pytest.mark.slow
@pytest.mark.data
def test_srm_false_alarm_rate_on_criteo(criteo_pool: DataPool) -> None:
    reps = 2000
    flags = sum(
        check_srm(e.data, e.design(), CFG).flag
        for e in (
            generate(criteo_pool, "visit", 2000, s, assignment="bernoulli")
            for s in replication_seeds(3003, reps)
        )
    )
    print(f"\ncriteo SRM false alarms: {flags}/{reps}")
    assert flags <= stats.binom.ppf(0.999, reps, CFG["alpha"])
