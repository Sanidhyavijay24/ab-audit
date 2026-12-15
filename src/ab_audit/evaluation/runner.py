"""Run the evaluation grid: one parquet file per cell, in parallel, resumable.

Each cell file holds one row per replication with the ground truth, the raw estimate and
every check's verdict. The config, the cell definition and the seed root are embedded in the
file's metadata. A finished cell is never recomputed, so an interrupted run resumes where it
stopped; a run directory refuses to mix results from a different config or seed set.
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from ab_audit.audit import CHECKS, run_audit
from ab_audit.config import Config, EvalConfig
from ab_audit.data import load_dataset
from ab_audit.data.pool import TREATMENT, DataPool
from ab_audit.evaluation.grid import Cell, build_grid, experiment_seeds, injector_seed
from ab_audit.faults import FAULTS
from ab_audit.generator import generate
from ab_audit.sequential import sequential_tests
from ab_audit.stats import difference_in_means

PEEK_CURVE_LOOKS = (1, 2, 5, 10, 20)
SEED_SETS = ("calibration", "reporting", "tests")
METADATA_KEY = b"ab_audit"

_POOLS: dict[str, DataPool] = {}


def seed_root(eval_config: EvalConfig, seed_set: str) -> int:
    if seed_set not in SEED_SETS:
        raise ValueError(f"seed_set must be one of {SEED_SETS}")
    return int(getattr(eval_config, f"{seed_set}_seed"))


def _pool(config: Config, name: str, pools: Mapping[str, DataPool] | None) -> DataPool:
    if pools is not None:
        return pools[name]
    if name not in _POOLS:  # one load per worker process
        _POOLS[name] = load_dataset(config.datasets[name], download=False)
    return _POOLS[name]


def _injector_kwargs(params: Iterable[tuple[str, float | str]]) -> dict[str, Any]:
    ints = {"looks", "bins"}
    return {k: int(v) if k in ints else v for k, v in params}


def run_cell(cell: Cell, config: Config, root: int, pool: DataPool) -> pd.DataFrame:
    """All replications of one cell, one row each."""
    gen = config.generator
    peek_cfg = config.checks["peeking"]
    rows: list[dict[str, Any]] = []
    for rep, seed in enumerate(experiment_seeds(cell, root)):
        exp = generate(
            pool,
            cell.outcome,
            cell.n,
            seed,
            allocation=gen.allocation,
            kind=cell.kind,  # type: ignore[arg-type]
            days=gen.days,
            assignment=gen.assignment,
        )
        if cell.fault is not None:
            rng = np.random.default_rng(injector_seed(cell, root, rep))
            exp = FAULTS[cell.fault].inject(exp, pool, rng, **_injector_kwargs(cell.params))
        data = exp.data
        report = run_audit(data, exp.design(), config)
        raw = difference_in_means(data[cell.outcome], data[TREATMENT])
        truth = exp.meta.true_effect
        row: dict[str, Any] = {
            "cell_id": cell.id,
            "dataset": cell.dataset,
            "outcome": cell.outcome,
            "n": cell.n,
            "kind": cell.kind,
            "fault": cell.fault or "none",
            "severity": cell.severity if cell.severity is not None else np.nan,
            "params": json.dumps(dict(cell.params), sort_keys=True),
            "rep": rep,
            "true_effect": truth,
            "n_treated": int((data[TREATMENT] == 1).sum()),
            "n_control": int((data[TREATMENT] == 0).sum()),
            "effect": raw.effect,
            "se": raw.se,
            "covers": raw.covers(truth),
        }
        for name, res in report.results.items():
            row[f"{name}_flag"] = res.flag
            row[f"{name}_severity"] = res.severity.value
            row[f"{name}_p"] = np.nan if res.p_value is None else res.p_value
        cuped = report.results["cuped"].details
        if cuped:
            lo, hi = cuped["adjusted_ci"]
            row["cuped_effect"] = cuped["adjusted_effect"]
            row["cuped_se"] = cuped["adjusted_se"]
            row["cuped_variance_ratio"] = cuped["variance_ratio"]
            row["cuped_covers"] = bool(lo <= truth <= hi)
        if cell.fault is None and cell.kind == "aa":
            y = data[cell.outcome].to_numpy(dtype=np.float64)
            t = data[TREATMENT].to_numpy()
            for k in PEEK_CURVE_LOOKS:
                seq = sequential_tests(y, t, k, peek_cfg["tau"])
                row[f"naive_any_k{k}"] = bool((seq.naive_p < peek_cfg["alpha"]).any())
                row[f"av_any_k{k}"] = bool((seq.always_valid_p < peek_cfg["alpha"]).any())
        row["labels"] = json.dumps(dict(exp.meta.labels), sort_keys=True, default=str)
        rows.append(row)
    return pd.DataFrame(rows)


def _config_json(config: Config, eval_config: EvalConfig, seed_set: str, root: int) -> str:
    return json.dumps(
        {
            "config": dataclasses.asdict(config),
            "eval": dataclasses.asdict(eval_config),
            "seed_set": seed_set,
            "root": root,
            "checks": list(CHECKS),
        },
        sort_keys=True,
        default=list,
    )


def write_cell(df: pd.DataFrame, path: Path, cell: Cell, config_json: str) -> None:
    table = pa.Table.from_pandas(df, preserve_index=False)
    meta = dict(table.schema.metadata or {})
    meta[METADATA_KEY] = json.dumps(
        {"cell": json.loads(cell.to_json()), "run": json.loads(config_json)}, sort_keys=True
    ).encode()
    table = table.replace_schema_metadata(meta)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def _run_and_save(
    cell: Cell,
    config: Config,
    root: int,
    path: Path,
    config_json: str,
    pools: Mapping[str, DataPool] | None,
) -> tuple[str, float]:
    start = time.perf_counter()
    # One BLAS thread everywhere, so serial and parallel runs give bit-identical results.
    with threadpool_limits(limits=1):
        df = run_cell(cell, config, root, _pool(config, cell.dataset, pools))
    write_cell(df, path, cell, config_json)
    return cell.id, time.perf_counter() - start


def run_evaluation(
    config: Config,
    eval_config: EvalConfig,
    out_dir: Path,
    *,
    seed_set: str = "reporting",
    jobs: int = 1,
    pools: Mapping[str, DataPool] | None = None,
    only: Callable[[Cell], bool] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run every cell that has no result file yet. Returns a short summary."""
    root = seed_root(eval_config, seed_set)
    loaded = {n: _pool(config, n, pools) for n in config.datasets}
    cells, notes = build_grid(config, eval_config, loaded)
    if only is not None:
        cells = [c for c in cells if only(c)]
    cell_dir = out_dir / "cells"
    cell_dir.mkdir(parents=True, exist_ok=True)
    config_json = _config_json(config, eval_config, seed_set, root)
    manifest = out_dir / "manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())["run"]
        if previous != json.loads(config_json):
            raise ValueError(
                f"{out_dir} holds results from a different config or seed set; "
                "use a new run directory"
            )
    manifest.write_text(
        json.dumps({"run": json.loads(config_json), "notes": notes}, indent=2, sort_keys=True)
    )
    todo = [c for c in cells if not (cell_dir / f"{c.id}.parquet").exists()]
    todo.sort(key=lambda c: -c.n * c.reps)  # biggest first, for load balance
    log(f"{len(cells)} cells, {len(cells) - len(todo)} already done, {len(todo)} to run")
    pass_pools = pools  # None means each worker loads and caches the datasets itself
    tasks = (
        delayed(_run_and_save)(
            c, config, root, cell_dir / f"{c.id}.parquet", config_json, pass_pools
        )
        for c in todo
    )
    start = time.perf_counter()
    if jobs == 1:
        results: Iterable[tuple[str, float]] = (
            _run_and_save(c, config, root, cell_dir / f"{c.id}.parquet", config_json, pass_pools)
            for c in todo
        )
    else:
        results = Parallel(n_jobs=jobs, return_as="generator_unordered")(tasks)
    for done, (cell_id, secs) in enumerate(results, start=1):
        total = time.perf_counter() - start
        log(f"[{done}/{len(todo)}] {cell_id} ({secs:.1f}s, {total:.0f}s total)")
    return {"cells": len(cells), "ran": len(todo), "notes": notes, "root": root}


def load_results(out_dir: Path) -> pd.DataFrame:
    """All replication rows of a run directory."""
    files = sorted((out_dir / "cells").glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no result files in {out_dir / 'cells'}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
