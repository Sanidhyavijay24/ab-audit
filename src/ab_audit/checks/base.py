"""The result type every check returns."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Severity(StrEnum):
    """How a result should be read.

    ``fail``: the flag rule fired. ``warn``: part of the rule fired, worth a look.
    ``pass``: nothing found. ``info``: the check reports but never flags (CUPED).
    ``skipped``: the data lacks what the check needs.
    """

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"
    INFO = "info"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class CheckResult:
    """One check's verdict on one experiment."""

    name: str
    statistic: float
    p_value: float | None
    flag: bool
    severity: Severity
    message: str
    plot_data: Mapping[str, Any] = field(default_factory=dict)
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.flag != (self.severity is Severity.FAIL):
            raise ValueError("flag must be True exactly when severity is FAIL")


def format_p(p: float) -> str:
    """Readable p-value for messages."""
    if p < 1e-4:
        return "p < 0.0001"
    return f"p = {p:.4f}" if p < 0.01 else f"p = {p:.3f}"
