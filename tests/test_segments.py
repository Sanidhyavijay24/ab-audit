from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests

from ab_audit.checks import Severity, check_segments
from ab_audit.checks.segments import define_segments
from ab_audit.config import load_config
from ab_audit.data import DataPool
from ab_audit.design import Design
from ab_audit.generator import generate, replication_seeds
from ab_audit.stats import benjamini_hochberg, wilson_interval

CFG = load_config().checks["segments"]
DESIGN = Design(
    outcome="y", planned_allocation=0.5, covariates=("x", "flag"), categorical=("region",)
)


@pytest.mark.parametrize("m", [1, 5, 40, 300])
def test_bh_matches_statsmodels(m: int) -> None:
    p = np.random.default_rng(m).random(m) ** 3
    p[: m // 4] = p[0]  # include ties
    expected = multipletests(p, alpha=0.05, method="fdr_bh")[1]
    assert benjamini_hochberg(p) == pytest.approx(expected, rel=1e-12)


def test_bh_empty() -> None:
    assert benjamini_hochberg([]).size == 0


def frame(n: int, rng: np.random.Generator, effect: np.ndarray | float = 0.0) -> pd.DataFrame:
    t = rng.random(n) < 0.5
    x = rng.normal(size=n)
    region = rng.choice(["a", "b", "c", "d", "e"], size=n, p=[0.2, 0.2, 0.2, 0.2, 0.2])
    eff = np.asarray(effect, dtype=float)
    if eff.ndim:
        eff = eff[np.searchsorted(["a", "b", "c", "d", "e"], region)]
    y = rng.normal(size=n) + t * eff
    return pd.DataFrame(
        {
            "treatment": t.astype(np.int8),
            "y": y,
            "x": x,
            "flag": (rng.random(n) < 0.3).astype(np.int8),
            "region": region,
        }
    )


def test_segments_are_defined_from_covariates_only() -> None:
    data = frame(4000, np.random.default_rng(1))
    segs = define_segments(data, DESIGN, 4)
    names = [s.name for s in segs]
    assert names[:5] == [f"region={r}" for r in "abcde"]
    assert "flag=0" in names and "flag=1" in names
    assert sum(n.startswith("x in Q") for n in names) == 4
    shuffled = data.assign(y=data["y"].sample(frac=1, random_state=0).to_numpy())
    again = define_segments(shuffled.assign(treatment=1 - data["treatment"]), DESIGN, 4)
    assert all(np.array_equal(a.mask, b.mask) for a, b in zip(segs, again, strict=True))


def test_reversal_is_flagged() -> None:
    data = frame(40_000, np.random.default_rng(2), np.array([0.3, 0.3, 0.3, 0.3, -0.4]))
    result = check_segments(data, DESIGN, CFG)
    assert result.flag
    assert result.details["rule"] == "reversal"
    assert "region=e" in result.message
    assert "exploratory" in result.message


def test_offsetting_segments_are_flagged() -> None:
    data = frame(40_000, np.random.default_rng(3), np.array([0.3, 0.3, 0.0, -0.3, -0.3]))
    result = check_segments(data, DESIGN, CFG)
    assert result.flag
    assert result.details["rule"] == "offsetting"


def test_uniform_effect_only_warns() -> None:
    data = frame(40_000, np.random.default_rng(4), 0.2)
    result = check_segments(data, DESIGN, CFG)
    assert not result.flag
    assert result.severity is Severity.WARN


def test_null_passes() -> None:
    result = check_segments(frame(10_000, np.random.default_rng(5)), DESIGN, CFG)
    assert not result.flag


def test_no_covariates_is_skipped() -> None:
    data = frame(1000, np.random.default_rng(6))
    result = check_segments(data, Design(outcome="y", planned_allocation=0.5), CFG)
    assert result.severity is Severity.SKIPPED


@pytest.mark.slow
def test_segment_false_alarm_rate_on_aa_runs() -> None:
    rng = np.random.default_rng(np.random.SeedSequence(3003))
    reps = 1000
    flags = sum(check_segments(frame(4000, rng), DESIGN, CFG).flag for _ in range(reps))
    assert wilson_interval(flags, reps)[0] <= CFG["fdr_q"]


@pytest.mark.slow
@pytest.mark.data
@pytest.mark.parametrize(("dataset", "n"), [("hillstrom", 2000), ("criteo", 10_000)])
def test_segment_false_alarm_rate_on_real_aa_runs(
    request: pytest.FixtureRequest, dataset: str, n: int
) -> None:
    pool: DataPool = request.getfixturevalue(f"{dataset}_pool")
    reps = 500
    results = [
        check_segments(e.data, e.design(), CFG)
        for e in (generate(pool, "visit", n, s, kind="aa") for s in replication_seeds(3003, reps))
    ]
    flags = sum(r.flag for r in results)
    any_sig = sum(bool(r.details["significant"]) for r in results)
    tested = results[0].details["segments_tested"]
    print(f"\n{dataset} A/A n={n}: {tested} segments, flags {flags}/{reps}, any q<0.05 {any_sig}")
    assert wilson_interval(flags, reps)[0] <= CFG["fdr_q"]
    assert wilson_interval(any_sig, reps)[0] <= CFG["fdr_q"]
