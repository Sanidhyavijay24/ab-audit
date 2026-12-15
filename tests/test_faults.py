from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ab_audit.checks import check_balance, check_srm
from ab_audit.checks.balance import standardized_mean_difference
from ab_audit.config import load_config
from ab_audit.data import TREATMENT, DataPool
from ab_audit.faults import (
    FAULTS,
    imbalance,
    loss_correlated,
    loss_random,
    novelty,
    peeking,
    reversal,
)
from ab_audit.faults.loss_correlated import drop_rates
from ab_audit.faults.novelty import decay_slope
from ab_audit.generator import ARRIVAL, DAY, UNIT_ID, Experiment, generate, replication_seeds
from ab_audit.stats import difference_in_means
from conftest import make_synthetic_pool

CHECKS = load_config().checks


@pytest.fixture(scope="module")
def big_pool() -> DataPool:
    return make_synthetic_pool(400_000, 400_000, seed=11)


def clean(pool: DataPool, n: int, i: int = 0) -> Experiment:
    return generate(pool, "visit", n, replication_seeds(500 + i, 1)[0])


def rng(i: int = 0) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(3003, spawn_key=(i,)))


def effect_where(exp: Experiment, mask: np.ndarray) -> float:
    d = exp.data
    return difference_in_means(d["visit"][mask], d[TREATMENT][mask]).effect


# --- registry and shared behaviour --------------------------------------------------------


def test_registry_names_the_intended_checks() -> None:
    assert {k: v.intended_check for k, v in FAULTS.items()} == {
        "assignment_loss_random": "srm",
        "assignment_loss_correlated": "srm",
        "covariate_imbalance": "balance",
        "peeking": "peeking",
        "novelty_decay": "drift",
        "segment_reversal": "segments",
    }


@pytest.mark.parametrize(
    ("module", "kind", "params"),
    [
        (loss_random, "clean", {"share": 0.05}),
        (loss_correlated, "clean", {"share": 0.05}),
        (imbalance, "clean", {"smd": 0.2, "covariate": "x"}),
        (peeking, "aa", {"looks": 10}),
        (novelty, "clean", {"last_share": 0.5}),
        (reversal, "clean", {"share": 0.25, "depth": 1.0}),
    ],
)
def test_injectors_label_and_do_not_mutate(
    synthetic_pool: DataPool, module: object, kind: str, params: dict[str, object]
) -> None:
    exp = generate(synthetic_pool, "visit", 3000, replication_seeds(1, 1)[0], kind=kind)  # type: ignore[arg-type]
    before = exp.data.copy()
    out = module.inject(exp, synthetic_pool, rng(), **params)  # type: ignore[attr-defined]
    pd.testing.assert_frame_equal(exp.data, before)
    assert out.meta.labels["fault"] == module.NAME  # type: ignore[attr-defined]
    assert out.meta.labels["intended_check"] == FAULTS[module.NAME].intended_check  # type: ignore[attr-defined]
    assert out.meta.seed_entropy == exp.meta.seed_entropy
    assert out.data[ARRIVAL].is_monotonic_increasing
    assert list(out.data.columns) == list(exp.data.columns)


def test_thinning_faults_refuse_aa_and_non_positive_effects(synthetic_pool: DataPool) -> None:
    aa = generate(synthetic_pool, "visit", 1000, replication_seeds(2, 1)[0], kind="aa")
    with pytest.raises(ValueError, match="clean"):
        novelty.inject(aa, synthetic_pool, rng(), last_share=0.5)
    with pytest.raises(ValueError, match="clean"):
        reversal.inject(aa, synthetic_pool, rng(), share=0.1, depth=1.0)
    exp = clean(synthetic_pool, 1000)
    flat = Experiment(
        exp.data, type(exp.meta)(**{**exp.meta.__dict__, "true_effect": 0.0}), ("x",), ()
    )
    with pytest.raises(ValueError, match="positive base effect"):
        novelty.inject(flat, synthetic_pool, rng(), last_share=0.5)
    with pytest.raises(ValueError, match="A/A"):
        peeking.inject(exp, synthetic_pool, rng(), looks=5)


# --- assignment loss ----------------------------------------------------------------------


def test_random_loss_drops_the_exact_share(synthetic_pool: DataPool) -> None:
    exp = clean(synthetic_pool, 10_000)
    out = loss_random.inject(exp, synthetic_pool, rng(), share=0.05)
    t = out.data[TREATMENT].to_numpy() == 1
    assert t.sum() == 10_000 - 500
    assert (~t).sum() == 10_000
    assert set(out.data[UNIT_ID]) <= set(exp.data[UNIT_ID])
    assert check_srm(out.data, out.design(), CHECKS["srm"]).flag


def test_drop_rates_sum_to_the_share() -> None:
    r_pos, r_neg = drop_rates(100, 900, 0.05, 5.0)
    assert r_pos == pytest.approx(5 * r_neg)
    assert r_pos * 100 + r_neg * 900 == pytest.approx(50)
    r_pos, r_neg = drop_rates(10, 990, 0.10, 20.0)  # too few positives: all go
    assert r_pos == 1.0
    assert 10 + r_neg * 990 == pytest.approx(100)


def test_correlated_loss_targets_positives_and_biases_the_effect(big_pool: DataPool) -> None:
    raw, lossy = [], []
    for i in range(10):
        exp = clean(big_pool, 40_000, i)
        out = loss_correlated.inject(exp, big_pool, rng(i), share=0.05)
        assert out.meta.labels["dropped"] == pytest.approx(0.05 * 40_000, abs=2)
        lost = exp.data[~exp.data[UNIT_ID].isin(out.data[UNIT_ID])]
        kept_t = out.data[out.data[TREATMENT] == 1]
        assert lost["visit"].mean() > 3 * kept_t["visit"].mean()
        raw.append(effect_where(exp, np.ones(len(exp.data), bool)))
        lossy.append(effect_where(out, np.ones(len(out.data), bool)))
    assert np.mean(lossy) < np.mean(raw) - 0.005


# --- covariate imbalance ------------------------------------------------------------------


@pytest.mark.parametrize("target", [0.05, 0.1, 0.2, 0.3])
@pytest.mark.parametrize("kind", ["clean", "aa"])
def test_imbalance_reaches_target_smd(big_pool: DataPool, target: float, kind: str) -> None:
    smds = []
    for i in range(5):
        exp = generate(big_pool, "visit", 20_000, replication_seeds(600 + i, 1)[0], kind=kind)  # type: ignore[arg-type]
        out = imbalance.inject(exp, big_pool, rng(i), smd=target, covariate="x")
        d = out.data
        smds.append(standardized_mean_difference(d["x"], d[TREATMENT]))
        assert d[UNIT_ID].is_unique
        assert (d[TREATMENT] == 1).sum() == 20_000
        assert sorted(d[ARRIVAL]) == sorted(exp.data[ARRIVAL])
        source = big_pool.frame[TREATMENT].to_numpy()[d.loc[d[TREATMENT] == 1, UNIT_ID]]
        assert (source == (0 if kind == "aa" else 1)).all()
    assert np.mean(smds) == pytest.approx(target, abs=0.02)


def test_imbalance_is_caught_by_the_balance_check(big_pool: DataPool) -> None:
    out = imbalance.inject(clean(big_pool, 5000), big_pool, rng(), smd=0.3, covariate="x")
    assert check_balance(out.data, out.design(), CHECKS["balance"]).flag


# --- peeking ------------------------------------------------------------------------------


def test_peeking_truncates_at_first_significant_look(synthetic_pool: DataPool) -> None:
    stopped = 0
    for i, seed in enumerate(replication_seeds(700, 200)):
        exp = generate(synthetic_pool, "visit", 4000, seed, kind="aa")
        out = peeking.inject(exp, synthetic_pool, rng(i), looks=10)
        lab = out.meta.labels
        if lab["stopped_early"]:
            stopped += 1
            assert float(lab["declared_p"]) < 0.05  # type: ignore[arg-type]
            stop = int(lab["stop_look"])  # type: ignore[call-overload]
            assert len(out.data) == int(np.ceil(stop * len(exp.data) / 10))
        else:
            assert len(out.data) == len(exp.data)
    assert 0.08 < stopped / 200 < 0.35


# --- novelty decay ------------------------------------------------------------------------


@pytest.mark.parametrize("share", [0.75, 0.5, 0.25, 0.0])
def test_decay_slope_hits_the_week_ratio(share: float) -> None:
    a = decay_slope(14, share)
    g = 1 - a * np.arange(14)
    assert g[7:].mean() == pytest.approx(share * g[:7].mean())


@pytest.mark.parametrize("share", [0.75, 0.5, 0.25, 0.0])
def test_novelty_decay_reaches_target_ratio(big_pool: DataPool, share: float) -> None:
    first, second = [], []
    for i in range(6):
        exp = clean(big_pool, 150_000, i)
        out = novelty.inject(exp, big_pool, rng(i), last_share=share)
        week2 = out.data[DAY].to_numpy() >= 7
        first.append(effect_where(out, ~week2))
        second.append(effect_where(out, week2))
        assert (
            out.data["visit"]
            <= exp.data.set_index(UNIT_ID).loc[out.data[UNIT_ID], "visit"].to_numpy()
        ).all()
    effect = big_pool.reference_effect("visit")
    assert np.mean(first) == pytest.approx(effect * (1 - decay_slope(14, share) * 3), abs=0.004)
    assert np.mean(second) / np.mean(first) == pytest.approx(share, abs=0.08)


# --- segment reversal ---------------------------------------------------------------------


@pytest.mark.parametrize(("share", "depth"), [(0.05, 1.0), (0.2, 0.5), (0.2, 1.0)])
def test_reversal_makes_the_segment_effect_negative(
    big_pool: DataPool, share: float, depth: float
) -> None:
    from ab_audit.checks.segments import define_segments

    effects = []
    for i in range(4):
        exp = clean(big_pool, 100_000, i)
        out = reversal.inject(exp, big_pool, rng(i), share=share, depth=depth)
        lab = out.meta.labels
        seg = next(
            s for s in define_segments(out.data, out.design(), 4) if s.name == lab["segment"]
        )
        effects.append(effect_where(out, seg.mask))
        outside = out.data.loc[~seg.mask, "visit"].to_numpy()
        assert np.array_equal(outside, exp.data.loc[~seg.mask, "visit"].to_numpy())
    # The synthetic pool's segments are region thirds (~33%) and x quartiles (25%).
    assert lab["segment_share"] == pytest.approx(0.25, abs=0.1)
    target = -depth * big_pool.reference_effect("visit")
    assert np.mean(effects) < 0
    assert np.mean(effects) == pytest.approx(target, abs=0.006)


# --- signatures on the real data ----------------------------------------------------------


@pytest.mark.slow
@pytest.mark.data
def test_signatures_on_criteo(criteo_pool: DataPool) -> None:
    cfg = load_config().datasets["criteo"].options
    first, second, smds, rev = [], [], [], []
    for i, seed in enumerate(replication_seeds(800, 4)):
        exp = generate(criteo_pool, "visit", 50_000, seed)
        out = novelty.inject(exp, criteo_pool, rng(i), last_share=0.5)
        week2 = out.data[DAY].to_numpy() >= 7
        first.append(effect_where(out, ~week2))
        second.append(effect_where(out, week2))
        aa = generate(criteo_pool, "visit", 50_000, seed, kind="aa")
        imb = imbalance.inject(
            aa, criteo_pool, rng(i), smd=0.1, covariate=cfg["imbalance_covariate"]
        )
        smds.append(standardized_mean_difference(imb.data["f0"], imb.data[TREATMENT]))
        r = reversal.inject(exp, criteo_pool, rng(i), share=0.2, depth=1.0)
        lab = r.meta.labels
        from ab_audit.checks.segments import define_segments

        seg = next(s for s in define_segments(r.data, r.design(), 4) if s.name == lab["segment"])
        rev.append(effect_where(r, seg.mask))
    ratio = np.mean(second) / np.mean(first)
    print(
        f"\ncriteo n=50k: decay ratio {ratio:.2f} (target 0.5), imbalance SMD "
        f"{np.mean(smds):.3f} (target 0.1), reversal effect {np.mean(rev):+.4f} "
        f"(target {-criteo_pool.reference_effect('visit'):+.4f}, segment {lab['segment']}, "
        f"share {lab['segment_share']:.2f})"
    )
    assert ratio == pytest.approx(0.5, abs=0.15)
    assert np.mean(smds) == pytest.approx(0.1, abs=0.02)
    assert np.mean(rev) < 0
