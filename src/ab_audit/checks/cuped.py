"""Check 4: variance reduction by regression adjustment (CUPED with one pre-period metric).

The outcome is adjusted as ``y - (X - mean(X)) @ theta``, where ``theta`` is estimated once on
the pooled data of both arms, never per arm, so the adjusted difference in means stays
unbiased. This check is informational: it never flags, but it warns when the adjustment looks
unsafe.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from ab_audit.checks.balance import standardized_mean_difference
from ab_audit.checks.base import CheckResult, Severity, format_p
from ab_audit.design import Design
from ab_audit.stats import Estimate, difference_in_means

NAME = "cuped"

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Adjustment:
    raw: Estimate
    adjusted: Estimate
    theta: FloatArray
    columns: tuple[str, ...]

    @property
    def variance_ratio(self) -> float:
        """Raw variance of the effect estimate divided by the adjusted variance."""
        return (self.raw.se / self.adjusted.se) ** 2

    @property
    def width_ratio(self) -> float:
        """Adjusted interval width divided by raw interval width."""
        return self.adjusted.se / self.raw.se


def pooled_theta(y: FloatArray, x: FloatArray) -> FloatArray:
    """Least-squares slope of y on x, on the pooled data, ignoring treatment."""
    xc = x - x.mean(axis=0)
    theta, *_ = np.linalg.lstsq(xc, y - y.mean(), rcond=None)
    return np.asarray(theta, dtype=np.float64)


def regression_adjust(
    y: npt.ArrayLike, treatment: npt.ArrayLike, x: npt.ArrayLike, columns: tuple[str, ...] = ()
) -> Adjustment:
    """Raw and adjusted difference in means, with one pooled coefficient per covariate."""
    yy = np.asarray(y, dtype=np.float64)
    t = np.asarray(treatment)
    xx = np.asarray(x, dtype=np.float64)
    if xx.ndim == 1:
        xx = xx[:, None]
    keep = xx.std(axis=0) > 0
    xx = xx[:, keep]
    kept = tuple(c for c, k in zip(columns, keep, strict=False) if k) if columns else ()
    raw = difference_in_means(yy, t)
    if xx.shape[1] == 0:
        return Adjustment(raw, raw, np.zeros(0), kept)
    theta = pooled_theta(yy, xx)
    y_adj = yy - (xx - xx.mean(axis=0)) @ theta
    return Adjustment(raw, difference_in_means(y_adj, t), theta, kept)


def adjustment_columns(data: pd.DataFrame, design: Design) -> tuple[str, ...]:
    if design.adjust_for:
        return design.adjust_for
    return tuple(c for c in design.covariates if pd.api.types.is_numeric_dtype(data[c]))


def check_cuped(data: pd.DataFrame, design: Design, cfg: Mapping[str, float]) -> CheckResult:
    """Report variance reduction and the adjusted effect; warn when the adjustment looks unsafe."""
    cols = adjustment_columns(data, design)
    if not cols:
        return CheckResult(
            name=NAME,
            statistic=float("nan"),
            p_value=None,
            flag=False,
            severity=Severity.SKIPPED,
            message="No numeric pre-treatment covariate was given, so no adjustment was made.",
        )
    t = data[design.treatment].to_numpy()
    y = data[design.outcome].to_numpy(dtype=np.float64)
    adj = regression_adjust(y, t, data[list(cols)].to_numpy(dtype=np.float64), cols)
    method = "CUPED" if len(adj.columns) == 1 else "Regression adjustment"
    z = adj.adjusted.effect / adj.adjusted.se
    p = float(2 * stats.norm.sf(abs(z)))

    warnings: list[str] = []
    smd_limit = float(cfg["pre_treatment_smd"])
    smds = {c: standardized_mean_difference(data[c].to_numpy(), t) for c in cols}
    suspect = [c for c, v in smds.items() if abs(v) > smd_limit]
    if suspect:
        warnings.append(
            f"{', '.join(suspect)} differ{'s' if len(suspect) == 1 else ''} by arm "
            f"(|SMD| > {smd_limit}); a covariate affected by treatment biases the adjusted "
            "effect. Use only metrics measured before assignment."
        )
    shift = abs(adj.adjusted.effect - adj.raw.effect)
    max_shift = float(cfg["max_shift_in_raw_se"]) * adj.raw.se
    if shift > max_shift:
        warnings.append(
            f"The adjusted effect moved {shift / adj.raw.se:.1f} raw standard errors from the "
            "raw effect; with a pre-treatment covariate this is rare, so check the covariate."
        )
    if set(np.unique(y).tolist()) <= {0.0, 1.0}:
        events = int(min(y[t == 1].sum(), y[t == 0].sum()))
        if events < cfg["min_events_per_arm"]:
            warnings.append(
                f"Only {events} events in the smaller arm; the normal approximation behind "
                "the interval may be poor."
            )

    message = (
        f"{method} on {', '.join(adj.columns)}: effect {adj.adjusted.effect:+.5f} "
        f"(95% CI {adj.adjusted.ci_low:+.5f} to {adj.adjusted.ci_high:+.5f}, {format_p(p)}) "
        f"against a raw {adj.raw.effect:+.5f} (95% CI {adj.raw.ci_low:+.5f} to "
        f"{adj.raw.ci_high:+.5f}). Variance of the estimate falls by "
        f"{1 - 1 / adj.variance_ratio:.1%}; the interval is {1 - adj.width_ratio:.1%} narrower."
    )
    if warnings:
        message += " Warning: " + " ".join(warnings)
    return CheckResult(
        name=NAME,
        statistic=adj.variance_ratio,
        p_value=p,
        flag=False,
        severity=Severity.WARN if warnings else Severity.INFO,
        message=message,
        plot_data={
            "labels": ["raw", "adjusted"],
            "effect": [adj.raw.effect, adj.adjusted.effect],
            "ci_low": [adj.raw.ci_low, adj.adjusted.ci_low],
            "ci_high": [adj.raw.ci_high, adj.adjusted.ci_high],
        },
        details={
            "method": method,
            "columns": list(adj.columns),
            "theta": adj.theta.tolist(),
            "raw_effect": adj.raw.effect,
            "raw_se": adj.raw.se,
            "adjusted_effect": adj.adjusted.effect,
            "adjusted_se": adj.adjusted.se,
            "adjusted_ci": [adj.adjusted.ci_low, adj.adjusted.ci_high],
            "variance_ratio": adj.variance_ratio,
            "width_ratio": adj.width_ratio,
            "covariate_smd": smds,
            "warnings": warnings,
        },
    )
