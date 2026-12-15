from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ab_audit.data import TREATMENT, DataPool
from ab_audit.generator import (
    ARRIVAL,
    DAY,
    UNIT_ID,
    arm_sizes,
    day_index,
    generate,
    replication_seeds,
)
from ab_audit.stats import difference_in_means


@pytest.mark.parametrize("kind", ["clean", "aa"])
@pytest.mark.parametrize(("n", "allocation"), [(500, 0.5), (1000, 0.5), (1000, 0.3)])
def test_arms_have_exact_size_and_are_disjoint(
    synthetic_pool: DataPool, kind: str, n: int, allocation: float
) -> None:
    seed = replication_seeds(1, 1)[0]
    exp = generate(synthetic_pool, "visit", n, seed, allocation=allocation, kind=kind)  # type: ignore[arg-type]
    n_t, n_c = arm_sizes(n, allocation)
    t = exp.data[TREATMENT].to_numpy() == 1
    assert t.sum() == n_t
    assert (~t).sum() == n_c
    assert exp.data[UNIT_ID].is_unique


def test_clean_arms_come_from_matching_pools(synthetic_pool: DataPool) -> None:
    exp = generate(synthetic_pool, "visit", 1000, replication_seeds(2, 1)[0])
    pool_t = synthetic_pool.frame[TREATMENT].to_numpy()
    ids = exp.data[UNIT_ID].to_numpy()
    assert np.array_equal(pool_t[ids], exp.data[TREATMENT].to_numpy())


def test_rows_match_the_source_pool(synthetic_pool: DataPool) -> None:
    exp = generate(synthetic_pool, "visit", 300, replication_seeds(3, 1)[0])
    src = synthetic_pool.frame.iloc[exp.data[UNIT_ID].to_numpy()].reset_index(drop=True)
    for col in ("visit", "spend", "x", "region"):
        pd.testing.assert_series_equal(exp.data[col], src[col], check_names=False)


def test_aa_draws_only_from_control_and_has_zero_true_effect(synthetic_pool: DataPool) -> None:
    exp = generate(synthetic_pool, "visit", 1000, replication_seeds(4, 1)[0], kind="aa")
    pool_t = synthetic_pool.frame[TREATMENT].to_numpy()
    assert (pool_t[exp.data[UNIT_ID].to_numpy()] == 0).all()
    assert exp.meta.true_effect == 0.0
    assert exp.meta.kind == "aa"


def test_clean_true_effect_is_reference_effect(synthetic_pool: DataPool) -> None:
    exp = generate(synthetic_pool, "visit", 1000, replication_seeds(5, 1)[0])
    assert exp.meta.true_effect == synthetic_pool.reference_effect("visit")
    assert exp.meta.true_effect > 0


def test_same_seed_gives_identical_experiment(synthetic_pool: DataPool) -> None:
    a = generate(synthetic_pool, "visit", 800, replication_seeds(6, 3)[2])
    b = generate(synthetic_pool, "visit", 800, replication_seeds(6, 3)[2])
    pd.testing.assert_frame_equal(a.data, b.data)
    assert a.meta == b.meta


def test_different_seeds_give_different_experiments(synthetic_pool: DataPool) -> None:
    s = replication_seeds(6, 2)
    a = generate(synthetic_pool, "visit", 800, s[0])
    b = generate(synthetic_pool, "visit", 800, s[1])
    assert not np.array_equal(a.data[UNIT_ID].to_numpy(), b.data[UNIT_ID].to_numpy())


def test_meta_records_the_seed(synthetic_pool: DataPool) -> None:
    seed = replication_seeds(99, 4)[3]
    exp = generate(synthetic_pool, "visit", 200, seed)
    rebuilt = np.random.SeedSequence(exp.meta.seed_entropy, spawn_key=exp.meta.seed_spawn_key)
    again = generate(synthetic_pool, "visit", 200, rebuilt)
    pd.testing.assert_frame_equal(exp.data, again.data)


def test_arrival_is_a_permutation_and_days_follow_it(synthetic_pool: DataPool) -> None:
    exp = generate(synthetic_pool, "visit", 1000, replication_seeds(7, 1)[0], days=14)
    total = len(exp.data)
    assert np.array_equal(exp.data[ARRIVAL].to_numpy(), np.arange(total))
    days = exp.data[DAY].to_numpy()
    assert days.min() == 0
    assert days.max() == 13
    assert np.all(np.diff(days) >= 0)
    expected = np.floor(np.arange(total) / total * 14).astype(int)
    assert np.array_equal(days, expected)


def test_day_index_buckets_are_balanced() -> None:
    counts = np.bincount(day_index(np.arange(1400), 1400, 14))
    assert counts.tolist() == [100] * 14


def test_arrival_is_independent_of_treatment(synthetic_pool: DataPool) -> None:
    # Over many experiments, the treated share per day stays near the allocation.
    shares = []
    for seed in replication_seeds(8, 200):
        exp = generate(synthetic_pool, "visit", 500, seed)
        shares.append(exp.data.groupby(DAY)[TREATMENT].mean().to_numpy())
    mean_share = np.mean(shares, axis=0)
    assert np.all(np.abs(mean_share - 0.5) < 0.02)


def test_too_large_n_raises(synthetic_pool: DataPool) -> None:
    with pytest.raises(ValueError, match="control pool"):
        generate(synthetic_pool, "visit", 30_000, replication_seeds(9, 1)[0], kind="aa")


def test_unknown_outcome_raises(synthetic_pool: DataPool) -> None:
    with pytest.raises(KeyError):
        generate(synthetic_pool, "revenue", 100, replication_seeds(9, 1)[0])


@pytest.mark.parametrize(
    ("n", "alloc", "expected"), [(100, 0.5, (100, 100)), (100, 0.3, (60, 140))]
)
def test_arm_sizes(n: int, alloc: float, expected: tuple[int, int]) -> None:
    assert arm_sizes(n, alloc) == expected


def test_aa_estimate_is_unbiased(synthetic_pool: DataPool) -> None:
    effects = [
        difference_in_means(e.data["visit"], e.data[TREATMENT]).effect
        for e in (
            generate(synthetic_pool, "visit", 1000, s, kind="aa")
            for s in replication_seeds(10, 300)
        )
    ]
    se_of_mean = np.std(effects, ddof=1) / np.sqrt(len(effects))
    assert abs(np.mean(effects)) < 3 * se_of_mean


def test_bernoulli_assignment_varies_arm_sizes(synthetic_pool: DataPool) -> None:
    sizes = [
        int(
            generate(synthetic_pool, "visit", 1000, s, assignment="bernoulli").data[TREATMENT].sum()
        )
        for s in replication_seeds(13, 300)
    ]
    assert len(set(sizes)) > 20
    # Binomial(2000, 0.5): mean 1000, sd about 22.4.
    assert abs(np.mean(sizes) - 1000) < 3 * 22.4 / np.sqrt(300)
    assert np.std(sizes) == pytest.approx(22.4, rel=0.15)


def test_bernoulli_assignment_is_reproducible(synthetic_pool: DataPool) -> None:
    seed = replication_seeds(14, 1)[0]
    a = generate(synthetic_pool, "visit", 500, seed, assignment="bernoulli", kind="aa")
    b = generate(synthetic_pool, "visit", 500, seed, assignment="bernoulli", kind="aa")
    pd.testing.assert_frame_equal(a.data, b.data)
    assert a.meta.assignment == "bernoulli"


def test_design_carries_no_ground_truth(synthetic_pool: DataPool) -> None:
    exp = generate(synthetic_pool, "visit", 500, replication_seeds(15, 1)[0], allocation=0.3)
    design = exp.design()
    assert design.planned_allocation == 0.3
    assert design.covariates == ("x",)
    assert not hasattr(design, "true_effect")
    design.validate(exp.data)
