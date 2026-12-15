from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ab_audit.checks import CheckResult, Severity, check_balance
from ab_audit.checks.balance import omnibus_test, standardized_mean_difference
from ab_audit.config import load_config
from ab_audit.data import DataPool
from ab_audit.design import Design
from ab_audit.generator import generate, replication_seeds
from ab_audit.stats import wilson_interval

CFG = load_config().checks["balance"]


def frame(n: int, shift: float, rng: np.random.Generator, cat_shift: float = 0.0) -> pd.DataFrame:
    """Two arms of n units; covariate x shifted by ``shift`` SD in the treated arm."""
    t = np.r_[np.ones(n, np.int8), np.zeros(n, np.int8)]
    x = rng.normal(size=2 * n) + shift * t
    z = rng.normal(size=2 * n)
    p_b = 0.3 + cat_shift * t
    region = np.where(rng.random(2 * n) < p_b, "b", np.where(rng.random(2 * n) < 0.5, "a", "c"))
    return pd.DataFrame(
        {"treatment": t, "y": rng.random(2 * n), "x": x, "z": z, "region": region}
    ).astype({"region": "category"})


DESIGN = Design(outcome="y", planned_allocation=0.5, covariates=("x", "z"), categorical=("region",))


def test_smd_by_hand() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 0.0, 1.0, 2.0, 3.0])
    t = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    sd = np.sqrt((np.var([1, 2, 3, 4], ddof=1) + np.var([0, 1, 2, 3], ddof=1)) / 2)
    assert standardized_mean_difference(x, t) == pytest.approx(1.0 / sd)


def test_smd_of_constant_covariate_is_zero() -> None:
    assert standardized_mean_difference(np.ones(10), np.r_[np.ones(5), np.zeros(5)]) == 0.0


def test_known_imbalance_is_flagged() -> None:
    data = frame(2000, 0.3, np.random.default_rng(1))
    result = check_balance(data, DESIGN, CFG)
    assert result.flag
    assert result.severity is Severity.FAIL
    assert result.details["worst_covariate"] == "x"
    assert result.details["max_abs_smd"] == pytest.approx(0.3, abs=0.06)


def test_known_categorical_imbalance_is_flagged() -> None:
    data = frame(3000, 0.0, np.random.default_rng(2), cat_shift=0.15)
    result = check_balance(data, DESIGN, CFG)
    assert result.flag
    assert result.details["worst_covariate"].startswith("region=")


def test_known_balance_is_not_flagged() -> None:
    data = frame(2000, 0.0, np.random.default_rng(3))
    result = check_balance(data, DESIGN, CFG)
    assert not result.flag
    assert result.severity is Severity.PASS
    assert set(result.plot_data["covariates"]) == {"x", "z", "region=a", "region=b", "region=c"}


def test_small_shift_only_warns() -> None:
    # A shift big enough for the omnibus test but under the SMD threshold is a warning.
    data = frame(20_000, 0.05, np.random.default_rng(4))
    result = check_balance(data, DESIGN, CFG)
    assert not result.flag
    assert result.severity is Severity.WARN


def test_no_covariates_is_skipped() -> None:
    data = frame(100, 0.0, np.random.default_rng(5))
    result = check_balance(data, Design(outcome="y", planned_allocation=0.5), CFG)
    assert result.severity is Severity.SKIPPED
    assert not result.flag


def test_flag_and_severity_must_agree() -> None:
    with pytest.raises(ValueError):
        CheckResult("x", 0.0, None, True, Severity.PASS, "")


@pytest.mark.slow
def test_omnibus_is_calibrated_on_balanced_data() -> None:
    rng = np.random.default_rng(np.random.SeedSequence(3003))
    reps = 1000
    p = np.empty(reps)
    for i in range(reps):
        data = frame(500, 0.0, rng)
        x = pd.get_dummies(data[["x", "z", "region"]], drop_first=True).astype(float)
        p[i] = omnibus_test(x, data["treatment"])[1]
    for alpha in (0.05, 0.01):
        lo, hi = wilson_interval(int((p < alpha).sum()), reps, level=0.999)
        assert lo <= alpha <= hi, (alpha, (p < alpha).mean())


@pytest.mark.slow
def test_balance_false_alarm_rate_on_aa_runs(synthetic_pool: DataPool) -> None:
    reps = 1000
    flags = sum(
        check_balance(e.data, e.design(), CFG).flag
        for e in (
            generate(synthetic_pool, "visit", 1000, s, kind="aa")
            for s in replication_seeds(3003, reps)
        )
    )
    lo, _ = wilson_interval(flags, reps)
    assert lo <= CFG["omnibus_alpha"]


@pytest.mark.slow
@pytest.mark.data
@pytest.mark.parametrize(
    ("dataset", "kind", "n"), [("hillstrom", "clean", 2000), ("criteo", "aa", 10_000)]
)
def test_balance_false_alarm_rate_on_real_nulls(
    request: pytest.FixtureRequest, dataset: str, kind: str, n: int
) -> None:
    pool: DataPool = request.getfixturevalue(f"{dataset}_pool")
    reps = 500
    results = [
        check_balance(e.data, e.design(), CFG)
        for e in (
            generate(pool, "visit", n, s, kind=kind)  # type: ignore[arg-type]
            for s in replication_seeds(3003, reps)
        )
    ]
    flags = sum(r.flag for r in results)
    omnibus = sum(r.p_value is not None and r.p_value < CFG["omnibus_alpha"] for r in results)
    print(f"\n{dataset} {kind} n={n}: flags {flags}/{reps}, omnibus rejections {omnibus}/{reps}")
    lo, _ = wilson_interval(flags, reps)
    assert lo <= CFG["omnibus_alpha"]
