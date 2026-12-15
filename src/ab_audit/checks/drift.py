"""Check 5: novelty or primacy drift.

Treatment effect per time bucket, plus a treatment-by-time interaction test: ordinary least
squares of the outcome on treatment, centred day and their product, with heteroskedasticity-
robust (HC1) standard errors. The flag needs both a significant interaction and a clear gap
between the first and last bucket, so a slope alone or one noisy bucket does not flag.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from ab_audit.checks.base import CheckResult, Severity, format_p
from ab_audit.design import Design
from ab_audit.stats import Estimate, difference_in_means

NAME = "drift"

FloatArray = npt.NDArray[np.float64]


def interaction_test(
    y: npt.ArrayLike, treatment: npt.ArrayLike, time: npt.ArrayLike
) -> tuple[float, float, float]:
    """Coefficient, HC1 standard error and two-sided p-value of treatment x time in
    y ~ 1 + t + time_c + t * time_c, with time centred at its mean."""
    yy = np.asarray(y, dtype=np.float64)
    t = np.asarray(treatment, dtype=np.float64)
    tc = np.asarray(time, dtype=np.float64)
    tc = tc - tc.mean()
    x = np.column_stack([np.ones_like(yy), t, tc, t * tc])
    n, k = x.shape
    xtx_inv = np.linalg.inv(x.T @ x)
    beta = xtx_inv @ (x.T @ yy)
    resid = yy - x @ beta
    meat = (x * resid[:, None] ** 2).T @ x
    cov = xtx_inv @ meat @ xtx_inv * n / (n - k)
    coef, se = float(beta[3]), float(np.sqrt(cov[3, 3]))
    if se == 0.0:
        return coef, se, 1.0
    return coef, se, float(2 * stats.norm.sf(abs(coef / se)))


def bucket_of(day: npt.ArrayLike, buckets: int) -> npt.NDArray[np.int64]:
    """Group integer days into ``buckets`` equal ranges of the observed day span."""
    d = np.asarray(day, dtype=np.int64)
    lo, hi = int(np.min(d)), int(np.max(d))
    out: npt.NDArray[np.int64] = ((d - lo) * buckets // (hi - lo + 1)).astype(np.int64)
    return out


def check_drift(data: pd.DataFrame, design: Design, cfg: Mapping[str, float]) -> CheckResult:
    """Flag when the treatment effect changes over exposure time."""
    if design.day is None:
        return CheckResult(
            name=NAME,
            statistic=float("nan"),
            p_value=None,
            flag=False,
            severity=Severity.SKIPPED,
            message="No exposure day or timestamp was given, so drift cannot be checked.",
        )
    alpha = float(cfg["interaction_alpha"])
    min_shift = float(cfg["min_shift_in_se"])
    buckets = int(cfg["buckets"])
    y = data[design.outcome].to_numpy(dtype=np.float64)
    t = data[design.treatment].to_numpy()
    day = data[design.day].to_numpy()
    if len(np.unique(day)) < max(2, buckets):
        return CheckResult(
            name=NAME,
            statistic=float("nan"),
            p_value=None,
            flag=False,
            severity=Severity.SKIPPED,
            message=(
                f"The data covers {len(np.unique(day))} exposure day(s), too few to test "
                "whether the effect changes over time."
            ),
        )
    try:
        coef, se, p = interaction_test(y, t, day)
    except np.linalg.LinAlgError:
        return CheckResult(
            name=NAME,
            statistic=float("nan"),
            p_value=None,
            flag=False,
            severity=Severity.SKIPPED,
            message="Treatment and time are collinear in this data, so drift cannot be tested.",
        )

    days = np.unique(day)
    per_day = [difference_in_means(y[day == d], t[day == d]) for d in days]
    b = bucket_of(day, buckets)
    per_bucket: list[Estimate] = [difference_in_means(y[b == i], t[b == i]) for i in range(buckets)]
    first, last = per_bucket[0], per_bucket[-1]
    gap = last.effect - first.effect
    gap_se = float(np.sqrt(first.se**2 + last.se**2))
    gap_z = gap / gap_se if gap_se > 0 else 0.0

    interaction_rule = p < alpha
    gap_rule = abs(gap_z) > min_shift
    flag = interaction_rule and gap_rule
    if abs(last.effect) < abs(first.effect):
        direction = "shrinks"
    elif abs(last.effect) > abs(first.effect):
        direction = "grows"
    else:
        direction = "changes"
    head = (
        f"Effect in the first time bucket {first.effect:+.5f} (SE {first.se:.5f}), in the last "
        f"{last.effect:+.5f} (SE {last.se:.5f}): a gap of {gap_z:+.1f} standard errors. "
        f"Treatment-by-time interaction {coef:+.6f} per day, {format_p(p)}. "
    )
    if flag:
        severity = Severity.FAIL
        kind = "novelty" if direction == "shrinks" else "primacy" if direction == "grows" else ""
        tail = (
            f"The effect {direction} over the experiment"
            + (f", consistent with a {kind} effect" if kind else "")
            + ". The overall average may not describe the long-run effect; consider reporting "
            "the late-period effect or running longer."
        )
    elif interaction_rule or gap_rule:
        severity = Severity.WARN
        tail = "Only part of the flag rule fired; the effect may vary over time."
    else:
        severity = Severity.PASS
        tail = "No evidence that the effect changes over time."
    return CheckResult(
        name=NAME,
        statistic=coef / se if se > 0 else 0.0,
        p_value=p,
        flag=flag,
        severity=severity,
        message=head + tail,
        plot_data={
            "day": days.tolist(),
            "effect": [e.effect for e in per_day],
            "ci_low": [e.ci_low for e in per_day],
            "ci_high": [e.ci_high for e in per_day],
        },
        details={
            "interaction_coef": coef,
            "interaction_se": se,
            "bucket_effects": [e.effect for e in per_bucket],
            "bucket_se": [e.se for e in per_bucket],
            "gap_in_se": gap_z,
            "direction": direction,
        },
    )
