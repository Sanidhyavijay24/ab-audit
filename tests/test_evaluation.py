from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from ab_audit.cli import app
from ab_audit.config import Config, DatasetConfig, EvalConfig, load_config, load_eval_config
from ab_audit.data import DataPool
from ab_audit.evaluation.grid import Cell, build_grid, experiment_seeds, stable_key
from ab_audit.evaluation.metrics import counts_toward_false_alarm
from ab_audit.evaluation.outputs import write_outputs
from ab_audit.evaluation.runner import METADATA_KEY, load_results, run_evaluation
from conftest import make_synthetic_pool


@pytest.fixture(scope="module")
def pools() -> dict[str, DataPool]:
    return {"synthetic": make_synthetic_pool(30_000, 30_000, seed=21)}


@pytest.fixture(scope="module")
def config() -> Config:
    base = load_config()
    faults = dict(base.faults)
    for key in list(faults):  # one severity per fault keeps the test fast
        faults[key] = faults[key][-1:]
    return dataclasses.replace(
        base,
        datasets={
            "synthetic": DatasetConfig(
                "synthetic",
                ("visit",),
                "visit",
                (500,),
                {"covariate_null": "clean", "imbalance_covariate": "x", "min_events_per_arm": 20},
            )
        },
        faults=faults,
    )


@pytest.fixture(scope="module")
def eval_config() -> EvalConfig:
    return dataclasses.replace(
        load_eval_config(), fault_cell_replications=4, null_cell_replications=6
    )


def silent(_: str) -> None:
    pass


def run(
    out: Path, config: Config, eval_config: EvalConfig, pools: dict[str, DataPool], **kw: object
) -> dict[str, object]:
    return run_evaluation(config, eval_config, out, pools=pools, log=silent, **kw)  # type: ignore[arg-type]


def cell_bytes(out: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted((out / "cells").glob("*.parquet"))}


# --- grid -----------------------------------------------------------------------------------


def test_grid_has_nulls_and_every_fault(
    config: Config, eval_config: EvalConfig, pools: dict[str, DataPool]
) -> None:
    cells, notes = build_grid(config, eval_config, pools)
    faults = {c.fault for c in cells}
    assert faults == {
        None,
        "assignment_loss_random",
        "assignment_loss_correlated",
        "covariate_imbalance",
        "peeking",
        "novelty_decay",
        "segment_reversal",
    }
    assert {c.kind for c in cells if c.fault == "peeking"} == {"aa"}
    assert {c.kind for c in cells if c.fault is None} == {"clean", "aa"}
    assert notes == []


def test_rare_outcomes_are_skipped_with_a_note(
    config: Config, eval_config: EvalConfig, pools: dict[str, DataPool]
) -> None:
    ds = dataclasses.replace(
        config.datasets["synthetic"],
        options={**config.datasets["synthetic"].options, "min_events_per_arm": 10_000},
    )
    cells, notes = build_grid(
        dataclasses.replace(config, datasets={"synthetic": ds}), eval_config, pools
    )
    assert cells == []
    assert "fewer than 10000 expected events" in notes[0]


def test_seeds_are_stable_and_shared_across_faults_on_one_base() -> None:
    assert stable_key("abc") == stable_key("abc") != stable_key("abd")
    a = Cell("d", "visit", 100, "clean", "novelty_decay", (("last_share", 0.5),), 3)
    b = Cell("d", "visit", 100, "clean", "segment_reversal", (("depth", 1.0),), 3)
    keys = [s.spawn_key for s in experiment_seeds(a, 1)]
    assert keys == [s.spawn_key for s in experiment_seeds(b, 1)]
    assert a.id != b.id


def test_false_alarm_rules() -> None:
    assert counts_toward_false_alarm("srm", "clean", "aa")
    assert not counts_toward_false_alarm("balance", "clean", "aa")
    assert counts_toward_false_alarm("balance", "clean", "clean")
    assert not counts_toward_false_alarm("peeking", "clean", "clean")
    assert counts_toward_false_alarm("segments", "aa", "aa")


# --- runner: reproducible, resumable --------------------------------------------------------


def test_same_config_and_seeds_reproduce_identical_files(
    tmp_path: Path, config: Config, eval_config: EvalConfig, pools: dict[str, DataPool]
) -> None:
    run(tmp_path / "a", config, eval_config, pools)
    run(tmp_path / "b", config, eval_config, pools, jobs=2)
    a, b = cell_bytes(tmp_path / "a"), cell_bytes(tmp_path / "b")
    assert a.keys() == b.keys()
    assert a == b


def test_interrupted_run_resumes(
    tmp_path: Path, config: Config, eval_config: EvalConfig, pools: dict[str, DataPool]
) -> None:
    full = run(tmp_path / "full", config, eval_config, pools)
    part = run(tmp_path / "resumed", config, eval_config, pools, only=lambda c: c.fault is None)
    assert part["ran"] == 2
    rest = run(tmp_path / "resumed", config, eval_config, pools)
    assert rest["ran"] == int(full["cells"]) - 2  # type: ignore[call-overload]
    victim = next(iter((tmp_path / "resumed" / "cells").glob("*.parquet")))
    victim.unlink()
    assert run(tmp_path / "resumed", config, eval_config, pools)["ran"] == 1
    assert run(tmp_path / "resumed", config, eval_config, pools)["ran"] == 0
    assert cell_bytes(tmp_path / "resumed") == cell_bytes(tmp_path / "full")


def test_a_run_directory_refuses_a_different_config(
    tmp_path: Path, config: Config, eval_config: EvalConfig, pools: dict[str, DataPool]
) -> None:
    run(tmp_path, config, eval_config, pools, only=lambda c: c.fault is None)
    with pytest.raises(ValueError, match="different config or seed set"):
        run(
            tmp_path,
            config,
            eval_config,
            pools,
            seed_set="calibration",
            only=lambda c: c.fault is None,
        )


def test_files_embed_config_cell_and_seed(
    tmp_path: Path, config: Config, eval_config: EvalConfig, pools: dict[str, DataPool]
) -> None:
    run(tmp_path, config, eval_config, pools, only=lambda c: c.fault is None and c.kind == "aa")
    path = next((tmp_path / "cells").glob("*.parquet"))
    meta = json.loads(pq.read_schema(path).metadata[METADATA_KEY])
    assert meta["cell"]["kind"] == "aa"
    assert meta["run"]["root"] == eval_config.reporting_seed
    assert meta["run"]["seed_set"] == "reporting"
    assert meta["run"]["config"]["checks"]["srm"]["alpha"] == 0.001
    df = pd.read_parquet(path)
    assert len(df) == 6
    assert {"srm_flag", "peeking_p", "naive_any_k20", "av_any_k20", "labels"} <= set(df.columns)


# --- metrics, tables, figures ---------------------------------------------------------------


def test_tables_and_figures_are_written(
    tmp_path: Path, config: Config, eval_config: EvalConfig, pools: dict[str, DataPool]
) -> None:
    run(tmp_path, config, eval_config, pools)
    tables = write_outputs(tmp_path, config)
    det = tables["detection"]
    assert set(det["fault"]) == {
        "assignment_loss_random",
        "assignment_loss_correlated",
        "covariate_imbalance",
        "peeking",
        "novelty_decay",
        "segment_reversal",
    }
    assert det["reps"].eq(4).all()
    assert (det["ci_low"] <= det["rate"]).all() and (det["rate"] <= det["ci_high"]).all()
    fa = tables["false_alarms"]
    assert fa["check"].str.startswith("any").sum() == 2
    assert len(tables["peeking_curve"]) == 5 * 2
    assert set(tables["coverage"]["reps"]) == {6}
    assert len(tables["bias_under_loss"]) == 2
    for name in tables:
        assert (tmp_path / "tables" / f"{name}.csv").exists()
    pngs = {p.name for p in (tmp_path / "figures").glob("*.png")}
    assert {"peeking_curve.png", "false_alarms.png", "detection_peeking.png"} <= pngs
    assert len(load_results(tmp_path)) == sum(det["reps"]) + 12


def test_cli_lists_the_eval_command() -> None:
    result = CliRunner().invoke(app, ["eval", "--help"])
    assert result.exit_code == 0
    assert "--seed-set" in result.stdout and "--quick" in result.stdout
