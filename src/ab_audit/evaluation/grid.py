"""The evaluation grid: one cell per (dataset, outcome, n, kind, fault, severity).

Seeds. Each cell's experiments come from ``SeedSequence(root, spawn_key=base_key)``, where
``base_key`` is a stable hash of (dataset, outcome, n, kind). Replication ``i`` uses child
``i``. So every fault and severity on the same base reuses the same experiments (common
random numbers), which makes severity curves less noisy. Injectors draw from a separate
sequence keyed by the full cell id. Nothing depends on the order of the grid.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ab_audit.config import Config, EvalConfig
from ab_audit.data.pool import DataPool
from ab_audit.faults import FAULTS

DEFAULT_MIN_EVENTS = 50
ParamValue = float | str


@dataclass(frozen=True)
class Cell:
    dataset: str
    outcome: str
    n: int
    kind: str  # "clean" or "aa": the experiments the fault (if any) is applied to
    fault: str | None
    params: tuple[tuple[str, ParamValue], ...]
    reps: int

    @property
    def base_id(self) -> str:
        return f"{self.dataset}__{self.outcome}__n{self.n}__{self.kind}"

    @property
    def id(self) -> str:
        if self.fault is None:
            return f"{self.base_id}__none"
        p = "_".join(f"{k}={v}" for k, v in self.params)
        return f"{self.base_id}__{self.fault}__{p}"

    @property
    def severity(self) -> float | None:
        """The first numeric parameter: the value the severity grid varies."""
        for _, v in self.params:
            if isinstance(v, float | int):
                return float(v)
        return None

    def to_json(self) -> str:
        return json.dumps(
            {
                "dataset": self.dataset,
                "outcome": self.outcome,
                "n": self.n,
                "kind": self.kind,
                "fault": self.fault,
                "params": dict(self.params),
                "reps": self.reps,
            },
            sort_keys=True,
        )


def stable_key(text: str) -> tuple[int, ...]:
    """Four 32-bit words from SHA-256: a spawn key that does not depend on Python's hash."""
    digest = hashlib.sha256(text.encode()).digest()
    return tuple(int.from_bytes(digest[i : i + 4], "little") for i in range(0, 16, 4))


def experiment_seeds(cell: Cell, root: int) -> list[np.random.SeedSequence]:
    return np.random.SeedSequence(root, spawn_key=stable_key(cell.base_id)).spawn(cell.reps)


def injector_seed(cell: Cell, root: int, rep: int) -> np.random.SeedSequence:
    return np.random.SeedSequence(root, spawn_key=(*stable_key(cell.id), rep))


def _fault_params(
    config: Config, dataset_opts: Mapping[str, Any]
) -> dict[str, list[dict[str, ParamValue]]]:
    f = config.faults
    bins = float(config.checks["segments"]["quantile_bins"])
    return {
        "assignment_loss_random": [{"share": s} for s in f["assignment_loss_random"]],
        "assignment_loss_correlated": [
            {"share": s, "rate_ratio": r}
            for s in f["assignment_loss_correlated"]
            for r in f.get("assignment_loss_correlated_rate_ratio", (5.0,))
        ],
        "covariate_imbalance": [
            {"smd": s, "covariate": str(dataset_opts["imbalance_covariate"])}
            for s in f["covariate_imbalance_smd"]
        ]
        if "imbalance_covariate" in dataset_opts
        else [],
        "peeking": [{"looks": k} for k in f["peeking_looks"]],
        "novelty_decay": [{"last_share": s} for s in f["novelty_last_week_share"]],
        "segment_reversal": [
            {"share": s, "depth": d, "bins": bins}
            for s in f["segment_reversal_share"]
            for d in f["segment_reversal_depth"]
        ],
    }


def usable_outcome(pool: DataPool, outcome: str, n: int, min_events: int) -> bool:
    """Binary outcomes need ``min_events`` expected events per arm for normal approximations."""
    y = pool.frame[outcome]
    if not set(np.unique(y.to_numpy()).tolist()) <= {0, 1}:
        return True
    return n * min(pool.arm_means(outcome)) >= min_events


def build_grid(
    config: Config, eval_config: EvalConfig, pools: Mapping[str, DataPool]
) -> tuple[list[Cell], list[str]]:
    """All cells, plus a list of plain-language notes on what was skipped and why."""
    cells: list[Cell] = []
    notes: list[str] = []
    for name, dcfg in config.datasets.items():
        pool = pools[name]
        min_events = int(dcfg.options.get("min_events_per_arm", DEFAULT_MIN_EVENTS))
        covariate_null = str(dcfg.options.get("covariate_null", "clean"))
        params = _fault_params(config, dcfg.options)
        for outcome in dcfg.outcomes:
            for n in dcfg.sample_sizes:
                if not usable_outcome(pool, outcome, n, min_events):
                    notes.append(
                        f"{name} {outcome} n={n}: fewer than {min_events} expected events per "
                        "arm, skipped."
                    )
                    continue
                null_reps = eval_config.null_cell_replications
                for kind in ("clean", "aa"):
                    cells.append(Cell(name, outcome, n, kind, None, (), null_reps))
                effect = pool.reference_effect(outcome)
                for fault, grid in params.items():
                    spec = FAULTS[fault]
                    kind = covariate_null if spec.base_kind == "covariate_null" else spec.base_kind
                    if fault in ("novelty_decay", "segment_reversal") and not effect > 0:
                        notes.append(
                            f"{name} {outcome}: base effect not positive, {fault} skipped."
                        )
                        continue
                    for p in grid:
                        cells.append(
                            Cell(
                                name,
                                outcome,
                                n,
                                kind,
                                fault,
                                tuple(sorted(p.items())),
                                eval_config.fault_cell_replications,
                            )
                        )
    ids = [c.id for c in cells]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate cell ids in the grid")
    return cells, notes
