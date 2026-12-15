"""The audit checks. Each one maps (data, design, config section) to a CheckResult."""

from ab_audit.checks.balance import check_balance
from ab_audit.checks.base import CheckResult, Severity
from ab_audit.checks.cuped import check_cuped
from ab_audit.checks.drift import check_drift
from ab_audit.checks.peeking import check_peeking
from ab_audit.checks.segments import check_segments
from ab_audit.checks.srm import check_srm

__all__ = [
    "CheckResult",
    "Severity",
    "check_balance",
    "check_cuped",
    "check_drift",
    "check_peeking",
    "check_segments",
    "check_srm",
]
