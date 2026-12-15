"""A randomized dataset seen as two pools of units, treated and control."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import numpy.typing as npt
import pandas as pd

TREATMENT = "treatment"

IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class DataPool:
    """Units from one randomized dataset.

    ``frame`` has one row per unit and a 0/1 ``treatment`` column. Covariates and categorical
    columns are pre-treatment. The reference effect of an outcome is the difference in means
    between the two pools, which is the quantity resampled experiments estimate.
    """

    name: str
    frame: pd.DataFrame
    outcomes: tuple[str, ...]
    covariates: tuple[str, ...]
    categorical: tuple[str, ...]
    source_note: str = ""
    pre_period: tuple[str, ...] = ()
    _effects: dict[str, float] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not set(self.pre_period) <= set(self.covariates):
            raise ValueError(f"{self.name}: pre_period columns must also be covariates")
        missing = {TREATMENT, *self.outcomes, *self.covariates, *self.categorical} - set(
            self.frame.columns
        )
        if missing:
            raise ValueError(f"{self.name}: frame lacks columns {sorted(missing)}")
        values = set(np.unique(self.frame[TREATMENT].to_numpy()).tolist())
        if not values <= {0, 1}:
            raise ValueError(f"{self.name}: treatment must be 0/1, got {sorted(values)}")

    @cached_property
    def treated_idx(self) -> IntArray:
        return np.flatnonzero(self.frame[TREATMENT].to_numpy() == 1).astype(np.int64)

    @cached_property
    def control_idx(self) -> IntArray:
        return np.flatnonzero(self.frame[TREATMENT].to_numpy() == 0).astype(np.int64)

    def reference_effect(self, outcome: str) -> float:
        """Mean outcome of the treated pool minus mean outcome of the control pool."""
        if outcome not in self.outcomes:
            raise KeyError(f"{self.name}: unknown outcome {outcome!r}")
        treated, control = self.arm_means(outcome)
        return treated - control

    def arm_means(self, outcome: str) -> tuple[float, float]:
        """Mean outcome of the treated pool and of the control pool."""
        if outcome not in self.outcomes:
            raise KeyError(f"{self.name}: unknown outcome {outcome!r}")
        if outcome not in self._effects:
            y = self.frame[outcome].to_numpy(dtype=np.float64)
            t = self.frame[TREATMENT].to_numpy() == 1
            self._effects[outcome] = float(y[t].mean())
            self._effects[f"{outcome}:control"] = float(y[~t].mean())
        return self._effects[outcome], self._effects[f"{outcome}:control"]

    def summary(self) -> dict[str, float]:
        t = self.frame[TREATMENT].to_numpy() == 1
        out: dict[str, float] = {
            "rows": float(len(self.frame)),
            "treated": float(t.sum()),
            "control": float((~t).sum()),
        }
        for o in self.outcomes:
            out[f"{o}_rate"] = float(self.frame[o].mean())
            out[f"{o}_effect"] = self.reference_effect(o)
        return out
