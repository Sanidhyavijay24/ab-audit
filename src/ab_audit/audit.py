"""Run every check on one experiment and collect the results."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from ab_audit.checks import (
    CheckResult,
    Severity,
    check_balance,
    check_cuped,
    check_drift,
    check_peeking,
    check_segments,
    check_srm,
)
from ab_audit.config import Config
from ab_audit.design import Design

CheckFn = Callable[[pd.DataFrame, Design, Mapping[str, float]], CheckResult]

CHECKS: dict[str, CheckFn] = {
    "srm": check_srm,
    "balance": check_balance,
    "peeking": check_peeking,
    "cuped": check_cuped,
    "drift": check_drift,
    "segments": check_segments,
}


@dataclass(frozen=True)
class AuditReport:
    design: Design
    n_rows: int
    results: dict[str, CheckResult]

    @property
    def flags(self) -> dict[str, bool]:
        return {name: r.flag for name, r in self.results.items()}

    @property
    def any_flag(self) -> bool:
        return any(self.flags.values())

    def by_severity(self, severity: Severity) -> list[str]:
        return [n for n, r in self.results.items() if r.severity is severity]


def run_audit(
    data: pd.DataFrame,
    design: Design,
    config: Config,
    checks: Sequence[str] | None = None,
) -> AuditReport:
    """Validate the data against the design and run the named checks (all by default)."""
    design.validate(data)
    names = list(CHECKS) if checks is None else list(checks)
    unknown = set(names) - set(CHECKS)
    if unknown:
        raise KeyError(f"unknown checks {sorted(unknown)}")
    results = {name: CHECKS[name](data, design, config.checks[name]) for name in names}
    return AuditReport(design=design, n_rows=len(data), results=results)
