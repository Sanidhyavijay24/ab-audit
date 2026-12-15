from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ab_audit.config import load_config, load_eval_config
from ab_audit.data import DataPool, load_dataset


def make_synthetic_pool(
    n_treated: int = 40_000, n_control: int = 40_000, seed: int = 7
) -> DataPool:
    """A small randomized pool with a known positive effect on a binary outcome."""
    rng = np.random.default_rng(seed)
    total = n_treated + n_control
    treatment = np.r_[np.ones(n_treated, np.int8), np.zeros(n_control, np.int8)]
    x = rng.normal(size=total)
    p = 1 / (1 + np.exp(-(-2.5 + 0.8 * x + 0.3 * treatment)))
    frame = pd.DataFrame(
        {
            "treatment": treatment,
            "visit": (rng.random(total) < p).astype(np.int8),
            "spend": rng.lognormal(3.0, 1.0, total) * (rng.random(total) < 0.05),
            "x": x.astype(np.float32),
            "region": pd.Categorical(rng.choice(["a", "b", "c"], size=total)),
        }
    )
    return DataPool(
        name="synthetic",
        frame=frame,
        outcomes=("visit", "spend"),
        covariates=("x",),
        categorical=("region",),
    )


@pytest.fixture(scope="session")
def synthetic_pool() -> DataPool:
    return make_synthetic_pool()


@pytest.fixture(scope="session")
def tests_seed() -> int:
    return load_eval_config().tests_seed


def _real_pool(name: str) -> DataPool:
    cfg = load_config().datasets[name]
    try:
        return load_dataset(cfg, download=False)
    except FileNotFoundError:
        pytest.skip(f"{name} data is not in the local cache")


@pytest.fixture(scope="session")
def criteo_pool() -> DataPool:
    return _real_pool("criteo")


@pytest.fixture(scope="session")
def hillstrom_pool() -> DataPool:
    return _real_pool("hillstrom")
