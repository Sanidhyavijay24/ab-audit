from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from ab_audit.checks import Severity, check_drift
from ab_audit.checks.drift import bucket_of, interaction_test
from ab_audit.config import load_config
from ab_audit.data import DataPool
from ab_audit.design import Design
from ab_audit.generator import generate, replication_seeds
from ab_audit.stats import wilson_interval

CFG = load_config().checks["drift"]
DESIGN = Design(outcome="y", planned_allocation=0.5, day="day")


def stream(n: int, effect_by_day: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    day = rng.integers(0, len(effect_by_day), size=n)
    t = rng.random(n) < 0.5
    y = rng.normal(size=n) + t * effect_by_day[day]
    return pd.DataFrame({"treatment": t.astype(np.int8), "y": y, "day": day})


def test_interaction_matches_statsmodels_hc1() -> None:
    data = stream(3000, np.linspace(0.3, 0.0, 14), np.random.default_rng(1))
    coef, se, p = interaction_test(data["y"], data["treatment"], data["day"])
    dc = data["day"] - data["day"].mean()
    x = sm.add_constant(np.column_stack([data["treatment"], dc, data["treatment"] * dc]))
    res = sm.OLS(data["y"].to_numpy(), x).fit(cov_type="HC1")
    assert coef == pytest.approx(res.params[3], rel=1e-9)
    assert se == pytest.approx(res.bse[3], rel=1e-9)
    assert p == pytest.approx(res.pvalues[3], rel=1e-6)


def test_bucket_of() -> None:
    assert bucket_of(np.arange(14), 2).tolist() == [0] * 7 + [1] * 7
    assert bucket_of(np.arange(3, 9), 3).tolist() == [0, 0, 1, 1, 2, 2]


def test_decaying_effect_is_flagged() -> None:
    data = stream(40_000, np.linspace(0.3, 0.0, 14), np.random.default_rng(2))
    result = check_drift(data, DESIGN, CFG)
    assert result.flag
    assert result.details["direction"] == "shrinks"
    assert "novelty" in result.message


def test_constant_effect_is_not_flagged() -> None:
    data = stream(40_000, np.full(14, 0.2), np.random.default_rng(3))
    result = check_drift(data, DESIGN, CFG)
    assert not result.flag
    assert len(result.plot_data["day"]) == 14


def test_no_day_is_skipped() -> None:
    data = stream(100, np.zeros(14), np.random.default_rng(4))
    result = check_drift(data, Design(outcome="y", planned_allocation=0.5), CFG)
    assert result.severity is Severity.SKIPPED


@pytest.mark.slow
def test_drift_false_alarm_rate_on_clean_runs(synthetic_pool: DataPool) -> None:
    reps = 1000
    flags = interactions = 0
    for seed in replication_seeds(3003, reps):
        e = generate(synthetic_pool, "visit", 2000, seed, assignment="bernoulli")
        r = check_drift(e.data, e.design(), CFG)
        flags += r.flag
        interactions += r.p_value is not None and r.p_value < 0.05
    lo, hi = wilson_interval(interactions, reps, level=0.999)
    assert lo <= 0.05 <= hi
    assert wilson_interval(flags, reps)[0] <= CFG["interaction_alpha"]


@pytest.mark.slow
@pytest.mark.data
@pytest.mark.parametrize(("dataset", "n"), [("hillstrom", 2000), ("criteo", 10_000)])
def test_drift_false_alarm_rate_on_real_clean_runs(
    request: pytest.FixtureRequest, dataset: str, n: int
) -> None:
    pool: DataPool = request.getfixturevalue(f"{dataset}_pool")
    reps = 1000
    results = [
        check_drift(e.data, e.design(), CFG)
        for e in (
            generate(pool, "visit", n, s, assignment="bernoulli")
            for s in replication_seeds(3003, reps)
        )
    ]
    flags = sum(r.flag for r in results)
    rej = sum(r.p_value is not None and r.p_value < CFG["interaction_alpha"] for r in results)
    print(f"\n{dataset} clean n={n}: drift flags {flags}/{reps}, interaction rejections {rej}")
    assert wilson_interval(flags, reps)[0] <= CFG["interaction_alpha"]
    assert wilson_interval(rej, reps)[0] <= CFG["interaction_alpha"]


def test_single_day_is_skipped_not_crashed() -> None:
    data = stream(2000, np.zeros(14), np.random.default_rng(5)).assign(day=0)
    result = check_drift(data, DESIGN, CFG)
    assert result.severity is Severity.SKIPPED
    assert "1 exposure day" in result.message
