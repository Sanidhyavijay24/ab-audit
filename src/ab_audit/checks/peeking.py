"""Check 3: peeking sensitivity.

Runs a fixed-horizon test and an always-valid mSPRT test over the same data stream at K
equally spaced looks. It cannot prove that anyone peeked. It reports whether the declared
result (the last look of the data given) would survive always-valid testing.

Flag rule: at the declared look the fixed-horizon test is significant and the always-valid
test is not. If that happened only at an earlier look and the always-valid test never
confirmed a result, it is a warning: a peeker could have been misled there. Early looks where
only the fixed-horizon test is significant are expected with a real effect, since the
always-valid test needs more data, so they do not warn once the always-valid test confirms.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from ab_audit.checks.base import CheckResult, Severity, format_p
from ab_audit.design import Design
from ab_audit.sequential import sequential_tests

NAME = "peeking"


def check_peeking(data: pd.DataFrame, design: Design, cfg: Mapping[str, float]) -> CheckResult:
    """Compare fixed-horizon and always-valid verdicts across looks."""
    if design.arrival is None:
        return CheckResult(
            name=NAME,
            statistic=float("nan"),
            p_value=None,
            flag=False,
            severity=Severity.SKIPPED,
            message="No arrival order or timestamp was given, so looks cannot be rebuilt.",
        )
    alpha = float(cfg["alpha"])
    looks = int(cfg["looks"])
    tau = float(cfg["tau"])
    ordered = data.sort_values(design.arrival, kind="stable")
    seq = sequential_tests(
        ordered[design.outcome].to_numpy(dtype=np.float64),
        ordered[design.treatment].to_numpy(),
        looks,
        tau,
    )
    naive_sig = seq.naive_p < alpha
    av_sig = seq.always_valid_p < alpha
    fragile = naive_sig & ~av_sig
    final_naive, final_av = float(seq.naive_p[-1]), float(seq.always_valid_p[-1])
    flag = bool(fragile[-1])
    earlier = np.flatnonzero(fragile[:-1]) + 1  # 1-based look numbers

    head = (
        f"At the declared look ({int(seq.n[-1]):,} units, look {len(seq.n)} of {len(seq.n)}) "
        f"the fixed-horizon test gives {format_p(final_naive)} and the always-valid test "
        f"gives {format_p(final_av)} (alpha {alpha}). "
    )
    if flag:
        severity = Severity.FAIL
        tail = (
            "The result is significant only under fixed-horizon testing. If the experiment was "
            "monitored and stopped when it looked significant, this result does not survive "
            "always-valid testing. This does not prove anyone peeked."
        )
    elif len(earlier) and not av_sig[-1]:
        severity = Severity.WARN
        tail = (
            f"At earlier look(s) {', '.join(map(str, earlier.tolist()))} the fixed-horizon "
            "test was significant but the always-valid test was not; a peeker stopping there "
            "would have declared a result that does not hold up."
        )
    else:
        severity = Severity.PASS
        tail = (
            "Both procedures agree at the declared look."
            if naive_sig[-1] == av_sig[-1]
            else "The declared result is not significant under either procedure."
        )
    return CheckResult(
        name=NAME,
        statistic=float(seq.log_lr[-1]),
        p_value=final_av,
        flag=flag,
        severity=severity,
        message=head + tail,
        plot_data={
            "look": list(range(1, len(seq.n) + 1)),
            "n": seq.n.tolist(),
            "naive_p": seq.naive_p.tolist(),
            "always_valid_p": seq.always_valid_p.tolist(),
            "alpha": alpha,
        },
        details={
            "looks": len(seq.n),
            "tau": tau,
            "final_naive_p": final_naive,
            "final_always_valid_p": final_av,
            "fragile_looks": (np.flatnonzero(fragile) + 1).tolist(),
            "first_naive_significant_look": (
                int(np.argmax(naive_sig)) + 1 if naive_sig.any() else None
            ),
        },
    )
