"""Write the evaluation tables (CSV) and figures (PNG) from a run directory's results."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ab_audit.config import Config
from ab_audit.evaluation import figures
from ab_audit.evaluation.metrics import all_tables
from ab_audit.evaluation.runner import load_results
from ab_audit.faults import FAULTS


def nominal_levels(config: Config) -> dict[str, float]:
    c = config.checks
    return {
        "srm": c["srm"]["alpha"],
        "balance": c["balance"]["omnibus_alpha"],
        "peeking": c["peeking"]["alpha"],
        "cuped": 0.0,
        "drift": c["drift"]["interaction_alpha"],
        "segments": c["segments"]["fdr_q"],
    }


def write_outputs(out_dir: Path, config: Config) -> dict[str, pd.DataFrame]:
    """Build every table and figure from the cell files in ``out_dir``."""
    df = load_results(out_dir)
    tables = dict(all_tables(df, config))
    table_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    table_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(
            table_dir / f"{name}.csv", index=False, float_format="%.6g", lineterminator="\n"
        )
    figures.peeking_curve(tables["peeking_curve"], fig_dir / "peeking_curve.png")
    for fault in FAULTS:
        figures.detection_curves(tables["detection"], fig_dir / f"detection_{fault}.png", fault)
    figures.false_alarm_bars(
        tables["false_alarms"], fig_dir / "false_alarms.png", nominal_levels(config)
    )
    return tables
