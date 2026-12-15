"""Command-line entry point."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Annotated

import typer

from ab_audit import __version__

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Audit the data of an A/B test.")


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)


@app.command()
def run() -> None:
    """Audit your own experiment CSV (not built yet)."""
    typer.echo("ab-audit run is not implemented yet.")
    raise typer.Exit(code=1)


@app.command("eval")
def evaluate(
    out: Annotated[Path, typer.Option(help="Run directory for result files.")] = Path(
        "results/reporting"
    ),
    config: Annotated[Path | None, typer.Option(help="Checks and grid config.")] = None,
    eval_config: Annotated[Path | None, typer.Option(help="Replications and seeds.")] = None,
    seed_set: Annotated[str, typer.Option(help="calibration, reporting or tests.")] = "reporting",
    jobs: Annotated[int, typer.Option(help="Parallel workers.")] = max(
        1, (os.cpu_count() or 2) - 4
    ),
    quick: Annotated[
        bool, typer.Option(help="Smoke run: 20 reps per fault cell, 40 per null cell.")
    ] = False,
    tables_only: Annotated[bool, typer.Option(help="Rebuild tables and figures only.")] = False,
) -> None:
    """Run the whole evaluation (resumes an interrupted run), then write tables and figures."""
    from ab_audit.config import load_config, load_eval_config
    from ab_audit.evaluation.outputs import write_outputs
    from ab_audit.evaluation.runner import run_evaluation

    cfg = load_config(config)
    ecfg = load_eval_config(eval_config)
    if quick:
        ecfg = dataclasses.replace(ecfg, fault_cell_replications=20, null_cell_replications=40)
    if not tables_only:
        summary = run_evaluation(cfg, ecfg, out, seed_set=seed_set, jobs=jobs, log=typer.echo)
        for note in summary["notes"]:
            typer.echo(f"note: {note}")
    write_outputs(out, cfg)
    typer.echo(f"Tables in {out / 'tables'}, figures in {out / 'figures'}")


if __name__ == "__main__":
    app()
