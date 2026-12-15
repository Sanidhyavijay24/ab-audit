"""Turn replication rows into the evaluation tables.

Which null runs count toward a check's false alarm rate:

- SRM and drift: clean and A/A runs.
- Balance and CUPED: A/A runs, plus clean runs on datasets whose ``covariate_null`` is
  "clean" (Hillstrom). Criteo's clean runs are excluded because the source file is not
  balanced on its covariates.
- Peeking: A/A runs only. On clean runs with a real effect the always-valid test is simply
  slower, so a flag there measures power, not error; it is reported separately.
- Segments: A/A runs only. Clean runs can contain real heterogeneity.

The any-check rate uses, for each run, only the checks that count for that kind of run.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

import numpy as np
import pandas as pd

from ab_audit.audit import CHECKS
from ab_audit.config import Config
from ab_audit.evaluation.runner import PEEK_CURVE_LOOKS
from ab_audit.stats import wilson_interval

KEYS = ["dataset", "outcome", "n"]


def counts_toward_false_alarm(check: str, kind: str, covariate_null: str) -> bool:
    if check in ("srm", "drift"):
        return True
    if check in ("balance", "cuped"):
        return kind == "aa" or covariate_null == "clean"
    return kind == "aa"  # peeking, segments


def _rate(flags: pd.Series) -> dict[str, float]:
    k, n = int(flags.sum()), int(flags.count())
    lo, hi = wilson_interval(k, n) if n else (np.nan, np.nan)
    return {"reps": n, "count": k, "rate": k / n if n else np.nan, "ci_low": lo, "ci_high": hi}


def _labels(df: pd.DataFrame, key: str) -> pd.Series:
    return df["labels"].map(lambda s: json.loads(s).get(key))


def detection(df: pd.DataFrame) -> pd.DataFrame:
    """Rate at which the intended check flags each fault, per severity and sample size."""
    from ab_audit.faults import FAULTS

    faulty = df[df["fault"] != "none"]
    rows = []
    for (fault, params, *key), g in faulty.groupby(["fault", "params", *KEYS], sort=True):
        check = FAULTS[str(fault)].intended_check
        row = {
            "fault": fault,
            "check": check,
            "params": params,
            **dict(zip(KEYS, key, strict=True)),
        }
        row["severity"] = float(g["severity"].iloc[0])
        row.update(_rate(g[f"{check}_flag"]))
        if fault == "peeking":
            stopped = _labels(g, "stopped_early").astype(bool)
            row["stopped_early"] = float(stopped.mean())
            row["rate_given_stopped"] = (
                float(g.loc[stopped, "peeking_flag"].mean()) if stopped.any() else np.nan
            )
        if fault == "segment_reversal":
            row["segment_share_actual"] = float(_labels(g, "segment_share").astype(float).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def false_alarms(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Per-check and any-check flag rates on null runs, with whether each counts as error."""
    null = df[df["fault"] == "none"]
    rows = []
    for (kind, *key), g in null.groupby(["kind", *KEYS], sort=True):
        cov_null = str(config.datasets[str(key[0])].options.get("covariate_null", "clean"))
        counted = []
        for check in CHECKS:
            counts = counts_toward_false_alarm(check, str(kind), cov_null)
            if counts:
                counted.append(check)
            rows.append(
                {
                    "kind": kind,
                    **dict(zip(KEYS, key, strict=True)),
                    "check": check,
                    "counts_as_false_alarm": counts,
                    **_rate(g[f"{check}_flag"]),
                }
            )
        any_flag = g[[f"{c}_flag" for c in counted]].any(axis=1)
        rows.append(
            {
                "kind": kind,
                **dict(zip(KEYS, key, strict=True)),
                "check": "any (" + ", ".join(counted) + ")",
                "counts_as_false_alarm": True,
                **_rate(any_flag),
            }
        )
    return pd.DataFrame(rows)


def cross_triggering(df: pd.DataFrame) -> pd.DataFrame:
    """Flag rate of every check under every fault (all severities and sizes pooled)."""
    faulty = df[df["fault"] != "none"]
    cols = [f"{c}_flag" for c in CHECKS]
    out = faulty.groupby(["dataset", "fault"])[cols].mean()
    out.columns = list(CHECKS)
    return out.reset_index()


def coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Share of clean runs whose 95% interval covers the reference effect."""
    clean = df[(df["fault"] == "none") & (df["kind"] == "clean")]
    rows = []
    for key, g in clean.groupby(KEYS, sort=True):
        row = dict(zip(KEYS, key, strict=True))
        row.update(_rate(g["covers"]))
        if "cuped_covers" in g:
            row["cuped_coverage"] = float(g["cuped_covers"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def peeking_curve(df: pd.DataFrame) -> pd.DataFrame:
    """False positive rate on A/A runs against the number of looks, naive vs always-valid."""
    aa = df[(df["fault"] == "none") & (df["kind"] == "aa")]
    rows = []
    for key, g in aa.groupby(KEYS, sort=True):
        for k in PEEK_CURVE_LOOKS:
            for method, col in (("naive", f"naive_any_k{k}"), ("always_valid", f"av_any_k{k}")):
                rows.append(
                    {
                        **dict(zip(KEYS, key, strict=True)),
                        "looks": k,
                        "method": method,
                        **_rate(g[col]),
                    }
                )
    return pd.DataFrame(rows)


def variance_reduction(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Raw over adjusted variance of the effect estimate, on each dataset's covariate null."""
    rows = []
    for key, g in df[df["fault"] == "none"].groupby(KEYS, sort=True):
        cov_null = str(config.datasets[str(key[0])].options.get("covariate_null", "clean"))
        g = g[g["kind"] == cov_null]
        if g.empty or "cuped_variance_ratio" not in g:
            continue
        ratio = g["cuped_variance_ratio"].astype(float)
        rows.append(
            {
                **dict(zip(KEYS, key, strict=True)),
                "runs": cov_null,
                "variance_ratio": float(ratio.mean()),
                "variance_reduction": float(1 - (1 / ratio).mean()),
                "ci_width_ratio": float(np.sqrt(1 / ratio).mean()),
                "empirical_ratio": float(g["effect"].var() / g["cuped_effect"].var()),
            }
        )
    return pd.DataFrame(rows)


def bias_under_loss(df: pd.DataFrame) -> pd.DataFrame:
    """Estimated minus reference effect under assignment loss, per severity."""
    loss = df[df["fault"].isin(["assignment_loss_random", "assignment_loss_correlated"])]
    rows = []
    for (fault, *key, sev), g in loss.groupby(["fault", *KEYS, "severity"], sort=True):
        err = g["effect"] - g["true_effect"]
        rows.append(
            {
                "fault": fault,
                **dict(zip(KEYS, key, strict=True)),
                "severity": sev,
                "bias": float(err.mean()),
                "bias_se": float(err.std(ddof=1) / np.sqrt(len(err))),
                "relative_bias": float(err.mean() / g["true_effect"].mean()),
                "coverage": float(g["covers"].mean()),
            }
        )
    return pd.DataFrame(rows)


def all_tables(df: pd.DataFrame, config: Config) -> Mapping[str, pd.DataFrame]:
    return {
        "detection": detection(df),
        "false_alarms": false_alarms(df, config),
        "cross_triggering": cross_triggering(df),
        "coverage": coverage(df),
        "peeking_curve": peeking_curve(df),
        "variance_reduction": variance_reduction(df, config),
        "bias_under_loss": bias_under_loss(df),
    }
