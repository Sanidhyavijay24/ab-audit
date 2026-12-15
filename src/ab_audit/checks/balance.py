"""Check 2: covariate balance.

Standardized mean difference (SMD) per pre-treatment covariate, plus an omnibus test: a
logistic regression of assignment on all covariates, compared with the intercept-only model
by a likelihood-ratio test. Categorical covariates enter as one indicator per level (one
level dropped in the regression).
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
import pandas as pd
import statsmodels.api as sm

from ab_audit.checks.base import CheckResult, Severity, format_p
from ab_audit.design import Design

NAME = "balance"

FloatArray = npt.NDArray[np.float64]


def standardized_mean_difference(x: npt.ArrayLike, treatment: npt.ArrayLike) -> float:
    """(treated mean - control mean) / sqrt((treated var + control var) / 2)."""
    xx = np.asarray(x, dtype=np.float64)
    t = np.asarray(treatment).astype(bool)
    x1, x0 = xx[t], xx[~t]
    diff = float(x1.mean() - x0.mean())
    sd = float(np.sqrt((x1.var(ddof=1) + x0.var(ddof=1)) / 2))
    if sd == 0.0:
        return 0.0 if diff == 0.0 else float(np.sign(diff) * np.inf)
    return diff / sd


def covariate_frame(data: pd.DataFrame, design: Design, *, drop_first: bool) -> pd.DataFrame:
    """Numeric covariates plus one indicator per categorical level, as floats."""
    parts = [data[list(design.covariates)].astype(np.float64)] if design.covariates else []
    for col in design.categorical:
        dummies = pd.get_dummies(data[col], prefix=col, prefix_sep="=", drop_first=drop_first)
        parts.append(dummies.astype(np.float64))
    if not parts:
        return pd.DataFrame(index=data.index)
    return pd.concat(parts, axis=1)


def omnibus_test(x: pd.DataFrame, treatment: npt.ArrayLike) -> tuple[float, float, int]:
    """Likelihood-ratio statistic, p-value and degrees of freedom for assignment ~ covariates."""
    t = np.asarray(treatment, dtype=np.float64)
    keep = x.columns[x.std(ddof=0).to_numpy() > 0]
    if len(keep) == 0:
        return 0.0, 1.0, 0
    z = x[keep]
    z = (z - z.mean()) / z.std(ddof=0)
    exog = sm.add_constant(z.to_numpy(), has_constant="add")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.Logit(t, exog).fit(disp=0, method="newton", maxiter=100)
    return float(res.llr), float(res.llr_pvalue), int(res.df_model)


def check_balance(data: pd.DataFrame, design: Design, cfg: Mapping[str, float]) -> CheckResult:
    """Flag when some covariate's |SMD| exceeds the threshold and the omnibus test rejects."""
    threshold = float(cfg["smd_threshold"])
    alpha = float(cfg["omnibus_alpha"])
    if not design.covariates and not design.categorical:
        return CheckResult(
            name=NAME,
            statistic=float("nan"),
            p_value=None,
            flag=False,
            severity=Severity.SKIPPED,
            message="No pre-treatment covariates were given, so balance cannot be checked.",
        )
    t = data[design.treatment].to_numpy()
    smd_cols = covariate_frame(data, design, drop_first=False)
    smds = {c: standardized_mean_difference(smd_cols[c].to_numpy(), t) for c in smd_cols.columns}
    worst = max(smds, key=lambda c: abs(smds[c]))
    worst_abs = abs(smds[worst])
    over = sorted((c for c, v in smds.items() if abs(v) > threshold), key=lambda c: -abs(smds[c]))

    fit_error = ""
    try:
        lr, p, df = omnibus_test(covariate_frame(data, design, drop_first=True), t)
        omnibus_ok = True
    except (np.linalg.LinAlgError, ValueError) as exc:  # singular design or failed fit
        lr, p, df, omnibus_ok = float("nan"), float("nan"), 0, False
        fit_error = str(exc)

    smd_rule = worst_abs > threshold
    omnibus_rule = omnibus_ok and p < alpha
    flag = smd_rule and omnibus_rule
    if flag:
        severity = Severity.FAIL
    elif smd_rule or omnibus_rule or not omnibus_ok:
        severity = Severity.WARN
    else:
        severity = Severity.PASS

    head = (
        f"Largest standardized difference: {worst} at {smds[worst]:+.3f} "
        f"(threshold {threshold}); {len(over)} of {len(smds)} covariates exceed it. "
    )
    if omnibus_ok:
        head += f"Omnibus likelihood-ratio test: chi-square {lr:.2f} on {df} df, {format_p(p)}. "
    else:
        head += f"The omnibus test could not be fitted ({fit_error}). "
    if flag:
        tail = (
            "The arms differ on pre-treatment covariates more than randomization explains. "
            "Check how units were assigned or filtered before trusting the effect."
        )
    elif severity is Severity.WARN:
        tail = "Only part of the flag rule fired; worth a look, but not a failure on its own."
    else:
        tail = "The arms look balanced on the covariates given."
    return CheckResult(
        name=NAME,
        statistic=lr,
        p_value=p if omnibus_ok else None,
        flag=flag,
        severity=severity,
        message=head + tail,
        plot_data={"covariates": list(smds), "smd": [smds[c] for c in smds]},
        details={
            "max_abs_smd": worst_abs,
            "worst_covariate": worst,
            "covariates_over_threshold": over,
            "omnibus_df": df,
            "smd_threshold": threshold,
            "omnibus_alpha": alpha,
        },
    )
