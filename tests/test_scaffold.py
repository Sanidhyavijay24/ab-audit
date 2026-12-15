from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

import ab_audit
from ab_audit.cli import app
from ab_audit.config import REPO_CONFIG_DIR, load_config, load_eval_config


def test_version_command() -> None:
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == ab_audit.__version__


def test_default_config_loads() -> None:
    cfg = load_config()
    assert cfg.generator.days == 14
    assert cfg.generator.allocation == 0.5
    assert set(cfg.datasets) == {"criteo", "hillstrom"}
    assert cfg.datasets["criteo"].primary_outcome == "visit"
    assert cfg.datasets["hillstrom"].options["treated_arm"] == "Womens E-Mail"
    assert cfg.checks["srm"]["alpha"] == 0.001
    assert cfg.faults["peeking_looks"] == (2.0, 5.0, 10.0, 20.0)


def test_eval_config_seeds_are_distinct() -> None:
    cfg = load_eval_config()
    seeds = {cfg.calibration_seed, cfg.reporting_seed, cfg.tests_seed}
    assert len(seeds) == 3
    assert cfg.null_cell_replications >= 1000


def test_bad_allocation_is_rejected(tmp_path: Path) -> None:
    src = REPO_CONFIG_DIR / "default.toml"
    text = src.read_text().replace("allocation = 0.5", "allocation = 1.5")
    bad = tmp_path / "bad.toml"
    bad.write_text(text)
    with pytest.raises(ValueError, match="allocation"):
        load_config(bad)


def test_reused_seed_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "eval.toml"
    bad.write_text(
        "[replications]\nfault_cell = 10\nnull_cell = 10\n"
        "[seeds]\ncalibration = 1\nreporting = 1\ntests = 2\n"
    )
    with pytest.raises(ValueError, match="differ"):
        load_eval_config(bad)


def test_option_one_is_in_the_config() -> None:
    cfg = load_config()
    assert cfg.generator.assignment == "bernoulli"
    assert cfg.datasets["criteo"].options["covariate_null"] == "aa"
    assert cfg.datasets["hillstrom"].options["covariate_null"] == "clean"
