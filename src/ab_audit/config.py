"""Load the TOML configs into typed, read-only objects."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

REPO_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


@dataclass(frozen=True)
class GeneratorConfig:
    days: int
    allocation: float
    assignment: Literal["fixed", "bernoulli"] = "fixed"


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    outcomes: tuple[str, ...]
    primary_outcome: str
    sample_sizes: tuple[int, ...]
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Config:
    generator: GeneratorConfig
    datasets: dict[str, DatasetConfig]
    checks: dict[str, dict[str, float]]
    faults: dict[str, tuple[float, ...]]


@dataclass(frozen=True)
class EvalConfig:
    fault_cell_replications: int
    null_cell_replications: int
    calibration_seed: int
    reporting_seed: int
    tests_seed: int


def _read(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _dataset(name: str, raw: dict[str, Any]) -> DatasetConfig:
    known = {"outcomes", "primary_outcome", "sample_sizes"}
    outcomes = tuple(str(o) for o in raw["outcomes"])
    primary = str(raw["primary_outcome"])
    if primary not in outcomes:
        raise ValueError(f"{name}: primary_outcome {primary!r} is not in outcomes {outcomes}")
    sizes = tuple(int(n) for n in raw["sample_sizes"])
    if any(n <= 0 for n in sizes):
        raise ValueError(f"{name}: sample sizes must be positive, got {sizes}")
    options = {k: v for k, v in raw.items() if k not in known}
    if options.get("covariate_null", "clean") not in ("clean", "aa"):
        raise ValueError(f"{name}: covariate_null must be 'clean' or 'aa'")
    return DatasetConfig(name, outcomes, primary, sizes, options)


def load_config(path: Path | str | None = None) -> Config:
    """Read ``configs/default.toml`` (or the given file) and validate it."""
    raw = _read(Path(path) if path is not None else REPO_CONFIG_DIR / "default.toml")
    gen = raw["generator"]
    assignment = str(gen.get("assignment", "fixed"))
    if assignment not in ("fixed", "bernoulli"):
        raise ValueError("generator.assignment must be 'fixed' or 'bernoulli'")
    generator = GeneratorConfig(
        days=int(gen["days"]),
        allocation=float(gen["allocation"]),
        assignment="bernoulli" if assignment == "bernoulli" else "fixed",
    )
    if generator.days < 1:
        raise ValueError("generator.days must be at least 1")
    if not 0.0 < generator.allocation < 1.0:
        raise ValueError("generator.allocation must be strictly between 0 and 1")
    datasets = {name: _dataset(name, d) for name, d in raw["datasets"].items()}
    checks = {name: {k: float(v) for k, v in c.items()} for name, c in raw["checks"].items()}
    faults = {name: tuple(float(x) for x in grid) for name, grid in raw["faults"].items()}
    return Config(generator, datasets, checks, faults)


def load_eval_config(path: Path | str | None = None) -> EvalConfig:
    """Read ``configs/eval.toml`` (or the given file) and validate it."""
    raw = _read(Path(path) if path is not None else REPO_CONFIG_DIR / "eval.toml")
    reps, seeds = raw["replications"], raw["seeds"]
    cfg = EvalConfig(
        fault_cell_replications=int(reps["fault_cell"]),
        null_cell_replications=int(reps["null_cell"]),
        calibration_seed=int(seeds["calibration"]),
        reporting_seed=int(seeds["reporting"]),
        tests_seed=int(seeds["tests"]),
    )
    seed_values = [cfg.calibration_seed, cfg.reporting_seed, cfg.tests_seed]
    if len(set(seed_values)) != len(seed_values):
        raise ValueError("calibration, reporting and tests seeds must all differ")
    return cfg
