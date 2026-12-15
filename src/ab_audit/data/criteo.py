"""Criteo Uplift Prediction dataset, v2.1 (13,979,592 rows, CC BY-NC-SA 4.0).

The original link on ailab.criteo.com returned 404 in December 2026, so the file comes from
Criteo's own Hugging Face mirror. The SHA-256 is the one Hugging Face publishes for that file.

Features f0..f11 are anonymized and randomly projected. The dataset card does not say they are
measured before treatment; they are treated as pre-treatment here, and the full-data balance of
each feature across arms is checked in the data tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ab_audit.data._cache import RemoteFile, data_dir, fetch, verify
from ab_audit.data.pool import TREATMENT, DataPool

REMOTE = RemoteFile(
    filename="criteo-research-uplift-v2.1.csv.gz",
    url="https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz",
    sha256="2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc",
)
FEATURES = tuple(f"f{i}" for i in range(12))
OUTCOMES = ("visit", "conversion")
ROWS = 13_979_592
PARQUET = "criteo-v2.1.parquet"


def _load_full(download: bool) -> pd.DataFrame:
    cached = data_dir() / PARQUET
    if cached.exists():
        return pd.read_parquet(cached)
    path = fetch(REMOTE, download=download)
    verify(REMOTE)
    dtypes: dict[str, str] = {f: "float32" for f in FEATURES}
    dtypes |= {"treatment": "int8", "conversion": "int8", "visit": "int8", "exposure": "int8"}
    frame = pd.read_csv(path, dtype=dtypes)
    if len(frame) != ROWS:
        raise ValueError(f"expected {ROWS} rows in Criteo v2.1, got {len(frame)}")
    frame.to_parquet(cached, index=False)
    return frame


def load_criteo(
    *, treated_pool_max: int | None = None, treated_pool_seed: int = 0, download: bool = True
) -> DataPool:
    """Load Criteo as a :class:`DataPool`.

    The treated arm is about 85% of the data. If ``treated_pool_max`` is set, the treated pool
    is subsampled once, with a fixed seed, to that many units to save memory. The control pool
    is always kept whole. Reference effects are computed on the pools actually used.
    """
    note = "Criteo Uplift v2.1, full"
    sub_cache = (
        data_dir() / f"criteo-v2.1-treated{treated_pool_max}-seed{treated_pool_seed}.parquet"
    )
    if treated_pool_max is not None and sub_cache.exists():
        # The subsample is cached so parallel workers do not each load all 14M rows.
        frame = pd.read_parquet(sub_cache)
        note = (
            f"Criteo Uplift v2.1, treated pool subsampled to {treated_pool_max:,} "
            f"(seed {treated_pool_seed})"
        )
        treated_pool_max = None
    else:
        frame = _load_full(download)
    if treated_pool_max is not None:
        treated = np.flatnonzero(frame[TREATMENT].to_numpy() == 1)
        if treated_pool_max < len(treated):
            rng = np.random.default_rng(treated_pool_seed)
            keep_treated = np.sort(rng.choice(treated, size=treated_pool_max, replace=False))
            control = np.flatnonzero(frame[TREATMENT].to_numpy() == 0)
            keep = np.sort(np.concatenate([keep_treated, control]))
            frame = frame.iloc[keep].reset_index(drop=True)
            frame.to_parquet(sub_cache, index=False)
            note = (
                f"Criteo Uplift v2.1, treated pool subsampled to {treated_pool_max:,} "
                f"(seed {treated_pool_seed})"
            )
    return DataPool(
        name="criteo",
        frame=frame,
        outcomes=OUTCOMES,
        covariates=FEATURES,
        categorical=(),
        source_note=note,
    )
