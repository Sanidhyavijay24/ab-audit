"""Small statistical helpers shared by the checks and the evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import stats


@dataclass(frozen=True)
class Estimate:
    effect: float
    se: float
    ci_low: float
    ci_high: float

    def covers(self, value: float) -> bool:
        return self.ci_low <= value <= self.ci_high


def difference_in_means(
    y: npt.ArrayLike, treatment: npt.ArrayLike, *, level: float = 0.95
) -> Estimate:
    """Treated mean minus control mean, with an unpooled (Welch) standard error and a
    normal-approximation interval. No finite-population correction is applied."""
    yy = np.asarray(y, dtype=np.float64)
    t = np.asarray(treatment).astype(bool)
    y1, y0 = yy[t], yy[~t]
    if len(y1) < 2 or len(y0) < 2:
        raise ValueError("each arm needs at least two units")
    effect = float(y1.mean() - y0.mean())
    se = float(np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0)))
    z = float(stats.norm.ppf(0.5 + level / 2))
    return Estimate(effect, se, effect - z * se, effect + z * se)


def wilson_interval(successes: int, trials: int, *, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if trials <= 0:
        raise ValueError("trials must be positive")
    z = float(stats.norm.ppf(0.5 + level / 2))
    p = successes / trials
    denom = 1 + z**2 / trials
    centre = (p + z**2 / (2 * trials)) / denom
    half = z * np.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denom
    return float(centre - half), float(centre + half)


def benjamini_hochberg(p_values: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Benjamini-Hochberg adjusted p-values (q-values), in the input order."""
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="stable")
    scaled = p[order] * m / np.arange(1, m + 1)
    q_sorted = np.minimum.accumulate(scaled[::-1])[::-1]
    q = np.empty(m, dtype=np.float64)
    q[order] = np.minimum(q_sorted, 1.0)
    return q
