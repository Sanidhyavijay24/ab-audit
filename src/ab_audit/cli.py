"""Command-line entry point. ``run`` and ``eval`` are filled in by later phases."""

from __future__ import annotations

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


if __name__ == "__main__":
    app()
