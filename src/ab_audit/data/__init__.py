"""Loaders for the base datasets."""

from __future__ import annotations

from ab_audit.config import DatasetConfig
from ab_audit.data.criteo import load_criteo
from ab_audit.data.hillstrom import load_hillstrom
from ab_audit.data.pool import TREATMENT, DataPool

__all__ = ["TREATMENT", "DataPool", "load_criteo", "load_dataset", "load_hillstrom"]


def load_dataset(cfg: DatasetConfig, *, download: bool = True) -> DataPool:
    """Load a dataset by its config section."""
    if cfg.name == "criteo":
        max_t = cfg.options.get("treated_pool_max")
        return load_criteo(
            treated_pool_max=int(max_t) if max_t is not None else None,
            treated_pool_seed=int(cfg.options.get("treated_pool_seed", 0)),
            download=download,
        )
    if cfg.name == "hillstrom":
        return load_hillstrom(
            treated_arm=str(cfg.options.get("treated_arm", "Womens E-Mail")),
            control_arm=str(cfg.options.get("control_arm", "No E-Mail")),
            download=download,
        )
    raise KeyError(f"unknown dataset {cfg.name!r}")
