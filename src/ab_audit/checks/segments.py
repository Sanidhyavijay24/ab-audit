"""Check 6: segment scan (exploratory).

Treatment effect per pre-defined segment with a Benjamini-Hochberg correction across all
segments. Segments are fixed before any effect is looked at: each categorical covariate's
levels, and each numeric covariate cut into quantile bins of its pooled values (binary or
few-valued numerics use their own values). Segments from different covariates overlap, so
the BH assumptions hold only roughly; the output is hypothesis-generating, not conclusive.

Flag rule: (a) the overall effect is significant and some segment with q < fdr_q has the
opposite sign, or (b) the overall effect is not significant but segments with q < fdr_q go
both ways, so offsetting segments may hide an effect.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from ab_audit.checks.base import CheckResult, Severity, format_p
from ab_audit.design import Design
from ab_audit.stats import benjamini_hochberg, difference_in_means

NAME = "segments"


@dataclass(frozen=True)
class Segment:
    name: str
    covariate: str
    mask: npt.NDArray[np.bool_]


def define_segments(data: pd.DataFrame, design: Design, bins: int) -> list[Segment]:
    """Pre-defined segments from covariates only (never the outcome or treatment)."""
    segments: list[Segment] = []
    for col in design.categorical:
        values = data[col].astype(str).to_numpy()
        for level in sorted(set(values.tolist())):
            segments.append(Segment(f"{col}={level}", col, values == level))
    for col in design.covariates:
        x = data[col].to_numpy(dtype=np.float64)
        uniq = np.unique(x)
        if len(uniq) <= bins:
            for v in uniq:
                label = f"{v:g}"
                segments.append(Segment(f"{col}={label}", col, x == v))
            continue
        edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
        idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
        for i in range(len(edges) - 1):
            mask = idx == i
            if mask.any():
                segments.append(Segment(f"{col} in Q{i + 1}/{len(edges) - 1}", col, mask))
    return segments


def _z_p(effect: float, se: float) -> float:
    return 1.0 if se <= 0 else float(2 * stats.norm.sf(abs(effect / se)))


def check_segments(data: pd.DataFrame, design: Design, cfg: Mapping[str, float]) -> CheckResult:
    """Scan pre-defined segments for effects that reverse or offset the overall effect."""
    q_level = float(cfg["fdr_q"])
    overall_alpha = float(cfg["overall_alpha"])
    min_units = int(cfg["min_units_per_arm"])
    segments = define_segments(data, design, int(cfg["quantile_bins"]))
    if not segments:
        return CheckResult(
            name=NAME,
            statistic=float("nan"),
            p_value=None,
            flag=False,
            severity=Severity.SKIPPED,
            message="No pre-treatment covariates were given, so there are no segments to scan.",
        )
    y = data[design.outcome].to_numpy(dtype=np.float64)
    t = data[design.treatment].to_numpy() == 1
    overall = difference_in_means(y, t)
    overall_p = _z_p(overall.effect, overall.se)

    rows = []
    for seg in segments:
        n1, n0 = int((seg.mask & t).sum()), int((seg.mask & ~t).sum())
        if min(n1, n0) < min_units:
            continue
        est = difference_in_means(y[seg.mask], t[seg.mask])
        rows.append((seg, n1, n0, est.effect, est.se, _z_p(est.effect, est.se)))
    if not rows:
        return CheckResult(
            name=NAME,
            statistic=float("nan"),
            p_value=None,
            flag=False,
            severity=Severity.SKIPPED,
            message=f"No segment has {min_units} units in each arm, so none were tested.",
        )
    q = benjamini_hochberg([r[5] for r in rows])
    sig = [(r, float(qi)) for r, qi in zip(rows, q, strict=True) if qi < q_level]
    pos = [s for s in sig if s[0][3] > 0]
    neg = [s for s in sig if s[0][3] < 0]

    overall_sig = overall_p < overall_alpha
    reversing = [s for s in sig if np.sign(s[0][3]) == -np.sign(overall.effect)]
    rule_a = overall_sig and bool(reversing)
    rule_b = (not overall_sig) and bool(pos) and bool(neg)
    flag = rule_a or rule_b

    head = (
        f"Overall effect {overall.effect:+.5f} ({format_p(overall_p)}). Scanned {len(rows)} "
        f"pre-defined segments; {len(sig)} have q < {q_level} after Benjamini-Hochberg "
        f"({len(pos)} positive, {len(neg)} negative). "
    )
    if rule_a:
        names = ", ".join(s[0][0].name for s in reversing[:5])
        tail = f"Segments with the opposite sign to the significant overall effect: {names}. "
    elif rule_b:
        tail = (
            "The overall effect is not significant, but segments move in opposite directions; "
            "offsetting segments may hide an effect. "
        )
    elif sig:
        tail = "Some segments differ from zero, all in the same direction as the overall effect. "
    else:
        tail = "No segment stands out. "
    tail += "This scan is exploratory: treat any finding as a hypothesis to test, not a result."
    severity = Severity.FAIL if flag else (Severity.WARN if sig else Severity.PASS)
    order = np.argsort([r[5] for r in rows])
    return CheckResult(
        name=NAME,
        statistic=float(min(q)),
        p_value=float(min(q)),
        flag=flag,
        severity=severity,
        message=head + tail,
        plot_data={
            "segment": [rows[i][0].name for i in order],
            "effect": [rows[i][3] for i in order],
            "se": [rows[i][4] for i in order],
            "q": [float(q[i]) for i in order],
            "overall_effect": overall.effect,
        },
        details={
            "overall_effect": overall.effect,
            "overall_p": overall_p,
            "segments_tested": len(rows),
            "segments_defined": len(segments),
            "significant": [
                {
                    "segment": r[0].name,
                    "effect": r[3],
                    "q": qi,
                    "n_treated": r[1],
                    "n_control": r[2],
                }
                for r, qi in sig
            ],
            "rule": "reversal" if rule_a else "offsetting" if rule_b else None,
        },
    )
