"""Always-valid p-values from the mixture sequential probability ratio test (mSPRT).

Source: Johari, Pekelis and Walsh, "Always Valid Inference: Continuous Monitoring of A/B
Tests" (arXiv:1512.04922, v3, 2019). The paper defines the mixture likelihood ratio as

    Lambda_n = integral of (f_theta(S_n) / f_theta0(S_n))^n dH(theta)            (Eq. 7)

and the two-stream model (Sec. 6.1): each pair difference Y_i - X_i ~ N(theta, 2 sigma^2),
with theta the difference in means. The paper does not print a closed form, so it is derived
here and checked against direct numerical integration in the tests.

Derivation. The likelihood depends on the data only through the difference in means
z = ybar_1 - ybar_0, which is N(theta, V) with V = 2 sigma^2 / n for n pairs (or
sigma^2 (1/n_1 + 1/n_0) for unequal arms). With H = N(theta0, tau^2) and d = z - theta0:

    Lambda = integral of N(z; theta, V) / N(z; theta0, V) * N(theta; theta0, tau^2) dtheta
           = sqrt(V / (V + tau^2)) * exp(tau^2 d^2 / (2 V (V + tau^2)))

For V = 2 sigma^2 / n this is sqrt(2s/(2s + n tau^2)) exp(n^2 tau^2 d^2 / (4s(2s + n tau^2)))
with s = sigma^2.

The always-valid p-value follows from the paper's Theorem 4.2(1) applied to the stopping
rule of Eq. (8), T(alpha) = inf{n : Lambda_n >= 1/alpha}:

    p_n = min(1, min over m <= n of 1 / Lambda_m)

Here sigma is not known. As the paper does for binary data, a plug-in is used: the pooled
within-arm variance at each look. The effect is measured in units of that standard deviation,
so tau is a standardized effect size and one value works across outcomes. The plug-in makes
the guarantee approximate; the tests check it by simulation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import stats

FloatArray = npt.NDArray[np.float64]


def log_mixture_lr(d: npt.ArrayLike, v: npt.ArrayLike, tau: float) -> FloatArray:
    """log Lambda for an estimate ``d`` (already centred at theta0) with variance ``v``,
    mixing over N(theta0, tau^2)."""
    dd = np.asarray(d, dtype=np.float64)
    vv = np.asarray(v, dtype=np.float64)
    if tau <= 0:
        raise ValueError("tau must be positive")
    t2 = tau * tau
    out: FloatArray = 0.5 * np.log(vv / (vv + t2)) + t2 * dd * dd / (2 * vv * (vv + t2))
    return out


def always_valid_p(log_lr: npt.ArrayLike) -> FloatArray:
    """Running min(1, min_m 1/Lambda_m) over a sequence of looks."""
    p = np.minimum(1.0, np.exp(-np.asarray(log_lr, dtype=np.float64)))
    out: FloatArray = np.minimum.accumulate(p)
    return out


@dataclass(frozen=True)
class LookSequence:
    """Fixed-horizon and always-valid results at each look."""

    n: npt.NDArray[np.int64]  # units seen at each look
    effect: FloatArray
    naive_p: FloatArray
    always_valid_p: FloatArray
    log_lr: FloatArray


def look_points(total: int, looks: int) -> npt.NDArray[np.int64]:
    """End index (number of units) of each of ``looks`` equally spaced looks."""
    if looks < 1:
        raise ValueError("looks must be at least 1")
    ends = np.ceil(np.arange(1, looks + 1) * total / looks).astype(np.int64)
    return np.unique(ends)


def sequential_tests(
    y: npt.ArrayLike, treatment: npt.ArrayLike, looks: int, tau: float, theta0: float = 0.0
) -> LookSequence:
    """Fixed-horizon (Welch z) and mSPRT always-valid p-values at equally spaced looks.

    ``y`` and ``treatment`` must be in arrival order. ``tau`` is in units of the pooled
    within-arm standard deviation.
    """
    yy = np.asarray(y, dtype=np.float64)
    t = np.asarray(treatment).astype(bool)
    ends = look_points(len(yy), looks)
    idx = ends - 1

    def cum(mask: npt.NDArray[np.bool_]) -> tuple[FloatArray, FloatArray, FloatArray]:
        w = mask.astype(np.float64)
        return (
            np.cumsum(w)[idx],
            np.cumsum(w * yy)[idx],
            np.cumsum(w * yy * yy)[idx],
        )

    n1, s1, q1 = cum(t)
    n0, s0, q0 = cum(~t)
    with np.errstate(divide="ignore", invalid="ignore"):
        m1, m0 = s1 / n1, s0 / n0
        ss1 = np.maximum(q1 - n1 * m1 * m1, 0.0)  # within-arm sums of squares
        ss0 = np.maximum(q0 - n0 * m0 * m0, 0.0)
        effect = m1 - m0
        welch_v = ss1 / (n1 - 1) / n1 + ss0 / (n0 - 1) / n0
        pooled_sd = np.sqrt((ss1 + ss0) / (n1 + n0 - 2))
        naive_p = 2 * stats.norm.sf(np.abs(effect - theta0) / np.sqrt(welch_v))
        d_std = (effect - theta0) / pooled_sd
        v_std = 1.0 / n1 + 1.0 / n0
        log_lr = log_mixture_lr(d_std, v_std, tau)
    usable = (n1 >= 2) & (n0 >= 2) & (welch_v > 0) & (pooled_sd > 0)
    naive_p = np.where(usable, naive_p, 1.0)
    log_lr = np.where(usable, log_lr, 0.0)
    return LookSequence(
        n=ends,
        effect=np.where(usable, effect, 0.0),
        naive_p=naive_p,
        always_valid_p=always_valid_p(log_lr),
        log_lr=log_lr,
    )
