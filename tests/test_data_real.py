"""Checks on the real datasets. Run with ``pytest -m data`` once the files are cached."""

from __future__ import annotations

import numpy as np
import pytest

from ab_audit.config import load_config
from ab_audit.data import TREATMENT, DataPool
from ab_audit.data.criteo import FEATURES, ROWS

pytestmark = pytest.mark.data


def _smd(pool: DataPool, col: str) -> float:
    x = pool.frame[col].to_numpy(dtype=np.float64)
    t = pool.frame[TREATMENT].to_numpy() == 1
    pooled_sd = np.sqrt((x[t].var(ddof=1) + x[~t].var(ddof=1)) / 2)
    return float((x[t].mean() - x[~t].mean()) / pooled_sd)


def test_criteo_shape_and_rates(criteo_pool: DataPool) -> None:
    cfg = load_config().datasets["criteo"].options
    assert len(criteo_pool.control_idx) == pytest.approx(0.15 * ROWS, rel=0.01)
    assert len(criteo_pool.treated_idx) == cfg["treated_pool_max"]
    assert criteo_pool.frame["visit"].mean() == pytest.approx(0.047, abs=0.003)
    assert criteo_pool.reference_effect("visit") > 0
    assert criteo_pool.reference_effect("conversion") > 0


def test_criteo_feature_imbalance_stays_at_its_known_level(criteo_pool: DataPool) -> None:
    # The released v2.1 file is not perfectly balanced: f3, f5 and f6 differ between arms by
    # SMD 0.03-0.05 (December 2026, full data), far beyond sampling noise at this size. This
    # is a property of the source, not of our subsampling. The test pins it so a change in
    # the data or the loader is noticed.
    smds = {f: _smd(criteo_pool, f) for f in FEATURES}
    assert max(abs(v) for v in smds.values()) < 0.06, smds


def test_hillstrom_arms_and_effects(hillstrom_pool: DataPool) -> None:
    n_t, n_c = len(hillstrom_pool.treated_idx), len(hillstrom_pool.control_idx)
    assert 21_000 < n_t < 21_700
    assert 21_000 < n_c < 21_700
    assert hillstrom_pool.reference_effect("visit") > 0
    assert hillstrom_pool.reference_effect("conversion") > 0
    for size in load_config().datasets["hillstrom"].sample_sizes:
        assert size <= 0.10 * min(n_t, n_c)


def test_hillstrom_covariates_are_balanced(hillstrom_pool: DataPool) -> None:
    smds = {c: _smd(hillstrom_pool, c) for c in hillstrom_pool.covariates}
    assert max(abs(v) for v in smds.values()) < 0.05, smds
