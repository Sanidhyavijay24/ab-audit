"""Check 1: sample ratio mismatch.

Chi-square goodness-of-fit of the observed arm counts against the planned allocation. The
expected split always comes from the design, never from the data.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy import stats

from ab_audit.checks.base import CheckResult, Severity, format_p
from ab_audit.design import Design

NAME = "srm"


def srm_test(n_treated: int, n_control: int, planned_allocation: float) -> tuple[float, float]:
    """Chi-square statistic and p-value (1 degree of freedom) for two arm counts."""
    observed = np.array([n_treated, n_control], dtype=np.float64)
    total = observed.sum()
    expected = total * np.array([planned_allocation, 1.0 - planned_allocation])
    stat, p = stats.chisquare(observed, expected)
    return float(stat), float(p)


def check_srm(data: pd.DataFrame, design: Design, cfg: Mapping[str, float]) -> CheckResult:
    """Flag when the arm counts are inconsistent with the planned allocation."""
    alpha = float(cfg["alpha"])
    t = data[design.treatment].to_numpy()
    n_t, n_c = int((t == 1).sum()), int((t == 0).sum())
    total = n_t + n_c
    p_plan = design.planned_allocation
    stat, p = srm_test(n_t, n_c, p_plan)
    flag = p < alpha
    share = n_t / total
    expected_t = total * p_plan
    message = (
        f"Treated share is {share:.2%} against a planned {p_plan:.2%} "
        f"({n_t:,} treated, {n_c:,} control; chi-square {stat:.2f}, {format_p(p)}). "
    )
    if flag:
        message += (
            "The split is very unlikely under the planned allocation: units were lost or "
            "added unevenly, so the effect estimate may be biased. Find the cause before "
            "trusting the result."
        )
    else:
        message += "The split is consistent with the planned allocation."
    return CheckResult(
        name=NAME,
        statistic=stat,
        p_value=p,
        flag=flag,
        severity=Severity.FAIL if flag else Severity.PASS,
        message=message,
        plot_data={
            "arms": ["treated", "control"],
            "observed": [n_t, n_c],
            "expected": [expected_t, total - expected_t],
        },
        details={"n_treated": n_t, "n_control": n_c, "observed_share": share, "alpha": alpha},
    )
