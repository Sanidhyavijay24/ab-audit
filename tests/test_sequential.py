from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from ab_audit.checks import Severity, check_peeking
from ab_audit.config import load_config
from ab_audit.data import TREATMENT, DataPool
from ab_audit.design import Design
from ab_audit.generator import ARRIVAL, generate, replication_seeds
from ab_audit.sequential import (
    always_valid_p,
    log_mixture_lr,
    look_points,
    sequential_tests,
)
from ab_audit.stats import wilson_interval

CFG = load_config().checks["peeking"]
ALPHA = 0.05


# --- the closed form against brute-force integration of the paper's Eq. (7) ---------------


def brute_force_log_lr(d: np.ndarray, sigma: float, tau: float, theta0: float) -> float:
    """log of the integral over theta of prod_i f_theta(d_i) / f_theta0(d_i) dH(theta), with
    pair differences d_i ~ N(theta, 2 sigma^2) and H = N(theta0, tau^2), integrated
    numerically from the raw observations."""
    sd = sigma * np.sqrt(2)
    log_null = stats.norm.logpdf(d, theta0, sd).sum()

    def log_integrand(theta: float) -> float:
        return float(
            stats.norm.logpdf(d, theta, sd).sum() - log_null + stats.norm.logpdf(theta, theta0, tau)
        )

    grid = np.linspace(theta0 - 12 * tau, theta0 + 12 * tau, 4001)
    peak = max(log_integrand(g) for g in grid[::40])
    value, _ = integrate.quad(
        lambda th: np.exp(log_integrand(th) - peak),
        theta0 - 12 * tau,
        theta0 + 12 * tau,
        points=[float(d.mean()), theta0],
        limit=400,
        epsabs=0,
        epsrel=1e-10,
    )
    return float(np.log(value) + peak)


@pytest.mark.parametrize(
    ("n", "sigma", "tau", "theta0", "shift"),
    [
        (1, 1.0, 0.5, 0.0, 0.0),
        (5, 1.0, 0.3, 0.0, 0.4),
        (20, 2.0, 0.2, 0.1, -0.3),
        (50, 0.5, 1.0, -0.2, 0.25),
        (200, 1.0, 0.05, 0.0, 0.1),
    ],
)
def test_closed_form_matches_brute_force(
    n: int, sigma: float, tau: float, theta0: float, shift: float
) -> None:
    rng = np.random.default_rng(n)
    d = rng.normal(theta0 + shift, sigma * np.sqrt(2), size=n)
    closed = log_mixture_lr(d.mean() - theta0, 2 * sigma**2 / n, tau)
    assert float(closed) == pytest.approx(brute_force_log_lr(d, sigma, tau, theta0), abs=1e-6)


@pytest.mark.parametrize(("z", "v", "tau"), [(0.0, 0.01, 0.1), (0.3, 0.02, 0.1), (-1.0, 0.5, 2.0)])
def test_closed_form_matches_integral_of_estimate_density(z: float, v: float, tau: float) -> None:
    # The same identity in the form used for unequal arms: z ~ N(theta, v).
    def f(theta: float) -> float:
        return float(
            stats.norm.pdf(z, theta, np.sqrt(v))
            / stats.norm.pdf(z, 0.0, np.sqrt(v))
            * stats.norm.pdf(theta, 0.0, tau)
        )

    value, _ = integrate.quad(f, -20 * tau, 20 * tau, points=[z, 0.0], limit=400)
    assert float(log_mixture_lr(z, v, tau)) == pytest.approx(np.log(value), abs=1e-7)


def test_lambda_shrinks_to_one_as_tau_shrinks() -> None:
    assert float(log_mixture_lr(0.5, 0.01, 1e-9)) == pytest.approx(0.0, abs=1e-6)


def test_always_valid_p_is_running_minimum() -> None:
    p = always_valid_p(np.log([0.5, 2.0, 10.0, 4.0, 40.0]))
    assert p.tolist() == pytest.approx([1.0, 0.5, 0.1, 0.1, 0.025])


def test_look_points() -> None:
    assert look_points(100, 4).tolist() == [25, 50, 75, 100]
    assert look_points(10, 3).tolist() == [4, 7, 10]
    assert look_points(3, 10).tolist() == [1, 2, 3]


# --- type I error under continuous and discrete monitoring --------------------------------


def test_known_variance_msprt_controls_error_under_continuous_monitoring() -> None:
    # Exact setting of the paper (Sec. 6.1): known sigma, pairs, a look after every pair.
    rng = np.random.default_rng(np.random.SeedSequence(3003))
    reps, n_max, sigma, tau = 2000, 1000, 1.0, 0.1
    d = rng.normal(0.0, sigma * np.sqrt(2), size=(reps, n_max))
    n = np.arange(1, n_max + 1)
    log_lr = log_mixture_lr(np.cumsum(d, axis=1) / n, 2 * sigma**2 / n, tau)
    rejected = int((log_lr.max(axis=1) >= np.log(1 / ALPHA)).sum())
    lo, _ = wilson_interval(rejected, reps)
    assert lo <= ALPHA, rejected / reps


def aa_stream(rng: np.random.Generator, total: int, rate: float) -> tuple[np.ndarray, np.ndarray]:
    t = rng.random(total) < 0.5
    y = (rng.random(total) < rate).astype(np.float64)
    return y, t


def peeking_rates(looks: int, tau: float, reps: int, seed: int) -> tuple[float, float]:
    """Share of A/A streams that a naive peeker and an always-valid peeker would call
    significant at some look."""
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    naive = av = 0
    for _ in range(reps):
        seq = sequential_tests(*aa_stream(rng, 20_000, 0.05), looks, tau)
        naive += bool((seq.naive_p < ALPHA).any())
        av += bool((seq.always_valid_p < ALPHA).any())
    return naive / reps, av / reps


def test_single_look_naive_rate_is_nominal() -> None:
    naive, _ = peeking_rates(1, 0.1, 2000, 3003)
    lo, hi = wilson_interval(round(naive * 2000), 2000, level=0.999)
    assert lo <= ALPHA <= hi


@pytest.mark.slow
def test_peeking_at_20_looks_inflates_naive_but_not_always_valid() -> None:
    # Phase 4 acceptance on simulated A/A binary streams.
    reps = 2000
    naive, av = peeking_rates(20, CFG["tau"], reps, 3003)
    print(f"\nK=20 A/A: naive any-look rate {naive:.3f}, always-valid {av:.3f}")
    assert naive > 0.15
    lo, _ = wilson_interval(round(av * reps), reps)
    assert lo <= ALPHA


@pytest.mark.slow
@pytest.mark.parametrize("tau", [0.02, 0.05, 0.1, 0.2, 0.5])
def test_always_valid_rate_is_stable_across_tau(tau: float) -> None:
    reps = 1000
    _, av = peeking_rates(20, tau, reps, 4004)
    print(f"\ntau={tau}: always-valid any-look rate at K=20 {av:.3f}")
    lo, _ = wilson_interval(round(av * reps), reps)
    assert lo <= ALPHA


@pytest.mark.slow
@pytest.mark.data
def test_peeking_rates_on_criteo_aa(criteo_pool: DataPool) -> None:
    reps = 1000
    naive = av = 0
    for seed in replication_seeds(3003, reps):
        e = generate(criteo_pool, "visit", 10_000, seed, kind="aa", assignment="bernoulli")
        seq = sequential_tests(e.data["visit"], e.data[TREATMENT], 20, CFG["tau"])
        naive += bool((seq.naive_p < ALPHA).any())
        av += bool((seq.always_valid_p < ALPHA).any())
    print(f"\ncriteo A/A K=20: naive {naive / reps:.3f}, always-valid {av / reps:.3f}")
    assert naive / reps > 0.15
    lo, _ = wilson_interval(av, reps)
    assert lo <= ALPHA


# --- the check -----------------------------------------------------------------------------


def stream_frame(y: np.ndarray, t: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"treatment": t.astype(np.int8), "y": y, "arrival": np.arange(len(y))})


DESIGN = Design(outcome="y", planned_allocation=0.5, arrival="arrival")


def test_no_arrival_order_is_skipped() -> None:
    data = stream_frame(*aa_stream(np.random.default_rng(1), 1000, 0.1))
    result = check_peeking(data, Design(outcome="y", planned_allocation=0.5), CFG)
    assert result.severity is Severity.SKIPPED


def test_strong_real_effect_passes() -> None:
    rng = np.random.default_rng(2)
    t = rng.random(20_000) < 0.5
    y = (rng.random(20_000) < np.where(t, 0.12, 0.08)).astype(float)
    result = check_peeking(stream_frame(y, t), DESIGN, CFG)
    assert result.severity is Severity.PASS
    assert result.details["final_always_valid_p"] < ALPHA


def test_check_sorts_by_arrival() -> None:
    y, t = aa_stream(np.random.default_rng(3), 5000, 0.1)
    data = stream_frame(y, t)
    shuffled = data.sample(frac=1.0, random_state=0)
    a = check_peeking(data, DESIGN, CFG)
    b = check_peeking(shuffled, DESIGN, CFG)
    assert a.plot_data == b.plot_data


def peeked_result(rng: np.random.Generator, looks: int) -> tuple[bool, bool]:
    """Run one A/A stream with a naive peeker; return (stopped early, check flagged)."""
    y, t = aa_stream(rng, 20_000, 0.05)
    seq = sequential_tests(y, t, looks, CFG["tau"])
    hits = np.flatnonzero(seq.naive_p < ALPHA)
    stop = int(seq.n[hits[0]]) if len(hits) else len(y)
    result = check_peeking(stream_frame(y[:stop], t[:stop]), DESIGN, CFG)
    return bool(len(hits)), result.flag


@pytest.mark.slow
def test_check_catches_peeked_results_and_rarely_flags_honest_ones() -> None:
    rng = np.random.default_rng(np.random.SeedSequence(3003))
    stopped = caught = 0
    for _ in range(1000):
        s, f = peeked_result(rng, 10)
        stopped += s
        caught += s and f
    honest_flags = sum(
        check_peeking(stream_frame(*aa_stream(rng, 20_000, 0.05)), DESIGN, CFG).flag
        for _ in range(1000)
    )
    print(
        f"\npeeked A/A K=10: {stopped} stopped early, check flagged {caught} of them; "
        f"honest A/A flags {honest_flags}/1000"
    )
    assert caught / stopped > 0.8
    lo, _ = wilson_interval(honest_flags, 1000)
    assert lo <= ALPHA


@pytest.mark.slow
@pytest.mark.data
def test_check_false_alarm_rate_on_hillstrom_aa(hillstrom_pool: DataPool) -> None:
    reps = 1000
    flags = 0
    for seed in replication_seeds(3003, reps):
        e = generate(hillstrom_pool, "visit", 2000, seed, kind="aa", assignment="bernoulli")
        flags += check_peeking(e.data, e.design(), CFG).flag
    assert e.design().arrival == ARRIVAL
    print(f"\nhillstrom A/A peeking-check flags: {flags}/{reps}")
    lo, _ = wilson_interval(flags, reps)
    assert lo <= ALPHA
