from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ab_audit.checks import Severity, check_cuped
from ab_audit.checks.cuped import pooled_theta, regression_adjust
from ab_audit.config import load_config
from ab_audit.data import DataPool
from ab_audit.design import Design
from ab_audit.generator import generate, replication_seeds
from ab_audit.stats import wilson_interval

CFG = load_config().checks["cuped"]


def gaussian(
    n: int, rho: float, tau: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """y = rho * x + sqrt(1 - rho^2) * e + tau * t, with x and e standard normal."""
    t = np.r_[np.ones(n), np.zeros(n)]
    x = rng.normal(size=2 * n)
    y = rho * x + np.sqrt(1 - rho**2) * rng.normal(size=2 * n) + tau * t
    return y, t, x


def test_theta_is_the_pooled_slope() -> None:
    y, _t, x = gaussian(5000, 0.6, 0.2, np.random.default_rng(1))
    theta = pooled_theta(y, x[:, None])
    assert theta[0] == pytest.approx(np.cov(x, y)[0, 1] / np.var(x, ddof=1), rel=1e-9)


def test_no_correlation_means_no_reduction() -> None:
    y, t, x = gaussian(5000, 0.0, 0.2, np.random.default_rng(2))
    adj = regression_adjust(y, t, x)
    assert adj.variance_ratio == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize("rho", [0.3, 0.6, 0.9])
def test_reported_variance_ratio_matches_one_minus_rho_squared(rho: float) -> None:
    rng = np.random.default_rng(np.random.SeedSequence(3003))
    shares = [
        1 / regression_adjust(*gaussian(2000, rho, 0.1, rng)).variance_ratio for _ in range(200)
    ]
    assert np.mean(shares) == pytest.approx(1 - rho**2, abs=0.01)


def test_two_covariates_reduce_by_their_joint_r_squared() -> None:
    rng = np.random.default_rng(3)
    n = 20_000
    t = np.r_[np.ones(n), np.zeros(n)]
    x = rng.normal(size=(2 * n, 2))
    y = 0.5 * x[:, 0] + 0.5 * x[:, 1] + np.sqrt(0.5) * rng.normal(size=2 * n) + 0.1 * t
    adj = regression_adjust(y, t, x, ("a", "b"))
    assert 1 / adj.variance_ratio == pytest.approx(0.5, abs=0.02)
    assert adj.columns == ("a", "b")


@pytest.mark.slow
@pytest.mark.parametrize("rho", [0.5, 0.8])
def test_adjusted_estimate_is_unbiased_with_nominal_coverage(rho: float) -> None:
    # Phase 3 acceptance: over 2,000 replications the adjusted estimate centres on tau, its
    # empirical variance is (1 - rho^2) of the raw one, and its 95% interval covers tau.
    rng = np.random.default_rng(np.random.SeedSequence(3003))
    tau, reps = 0.1, 2000
    raw, adjusted, hits = [], [], 0
    for _ in range(reps):
        adj = regression_adjust(*gaussian(1000, rho, tau, rng))
        raw.append(adj.raw.effect)
        adjusted.append(adj.adjusted.effect)
        hits += adj.adjusted.covers(tau)
    adjusted_arr = np.array(adjusted)
    mc_se = adjusted_arr.std(ddof=1) / np.sqrt(reps)
    assert abs(adjusted_arr.mean() - tau) < 3 * mc_se
    assert adjusted_arr.var(ddof=1) / np.var(raw, ddof=1) == pytest.approx(1 - rho**2, abs=0.03)
    lo, hi = wilson_interval(hits, reps, level=0.999)
    assert lo <= 0.95 <= hi


def _frame(y: np.ndarray, t: np.ndarray, x: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"treatment": t.astype(np.int8), "y": y, "x": x})


DESIGN = Design(outcome="y", planned_allocation=0.5, covariates=("x",))


def test_clean_adjustment_is_informational() -> None:
    result = check_cuped(_frame(*gaussian(2000, 0.7, 0.1, np.random.default_rng(4))), DESIGN, CFG)
    assert not result.flag
    assert result.severity is Severity.INFO
    assert result.details["method"] == "CUPED"
    assert result.statistic == pytest.approx(1 / (1 - 0.49), rel=0.1)
    assert "falls by" in result.message


def test_post_treatment_covariate_warns() -> None:
    rng = np.random.default_rng(5)
    y, t, _ = gaussian(2000, 0.0, 0.3, rng)
    x = y + rng.normal(size=len(y))  # measured after treatment: carries the effect
    result = check_cuped(_frame(y, t, x), DESIGN, CFG)
    assert not result.flag
    assert result.severity is Severity.WARN
    assert "differs by arm" in result.message
    assert "raw standard errors" in result.message


def test_rare_binary_outcome_warns() -> None:
    rng = np.random.default_rng(6)
    n = 2000
    t = np.r_[np.ones(n), np.zeros(n)]
    x = rng.normal(size=2 * n)
    y = (rng.random(2 * n) < 0.01).astype(float)
    result = check_cuped(_frame(y, t, x), DESIGN, CFG)
    assert result.severity is Severity.WARN
    assert "events in the smaller arm" in result.message


def test_no_covariate_is_skipped() -> None:
    data = _frame(*gaussian(100, 0.5, 0.0, np.random.default_rng(7)))
    result = check_cuped(data, Design(outcome="y", planned_allocation=0.5), CFG)
    assert result.severity is Severity.SKIPPED


def test_several_covariates_are_called_regression_adjustment(synthetic_pool: DataPool) -> None:
    exp = generate(synthetic_pool, "visit", 2000, replication_seeds(8, 1)[0])
    design = Design(
        outcome="visit", planned_allocation=0.5, covariates=("x",), adjust_for=("x", "x2")
    )
    data = exp.data.assign(x2=exp.data["x"] ** 2)
    result = check_cuped(data, design, CFG)
    assert result.details["method"] == "Regression adjustment"


@pytest.mark.slow
@pytest.mark.data
@pytest.mark.parametrize(
    ("dataset", "kind", "n"),
    [("hillstrom", "clean", 500), ("hillstrom", "clean", 2000), ("criteo", "aa", 10_000)],
)
def test_adjusted_coverage_on_real_data(
    request: pytest.FixtureRequest, dataset: str, kind: str, n: int
) -> None:
    pool: DataPool = request.getfixturevalue(f"{dataset}_pool")
    truth = pool.reference_effect("visit") if kind == "clean" else 0.0
    reps, hits, shares, raw_hits = 500, 0, [], 0
    for seed in replication_seeds(3003 + n, reps):
        exp = generate(pool, "visit", n, seed, kind=kind)  # type: ignore[arg-type]
        result = check_cuped(exp.data, exp.design(), CFG)
        lo, hi = result.details["adjusted_ci"]
        hits += lo <= truth <= hi
        raw_hits += abs(result.details["raw_effect"] - truth) <= 1.96 * result.details["raw_se"]
        shares.append(1 / result.details["variance_ratio"])
    rate = hits / reps
    print(
        f"\n{dataset} {kind} n={n} ({result.details['method']}): adjusted coverage {rate:.3f}, "
        f"raw {raw_hits / reps:.3f}, mean variance reduction {1 - np.mean(shares):.1%}"
    )
    assert 0.93 <= rate <= 0.985
