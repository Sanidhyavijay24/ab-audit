"""What the analyst planned. The checks see only this and the data, never the ground truth."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Design:
    """The planned design of an experiment.

    ``planned_allocation`` is the treated share the experiment was meant to have. It must come
    from the design, never from the observed data; otherwise the SRM check is vacuous.

    ``adjust_for`` names the numeric covariates used for variance reduction. One pre-period
    metric gives CUPED; several give ordinary regression adjustment. When it is empty, all
    numeric ``covariates`` are used.
    """

    outcome: str
    planned_allocation: float
    covariates: tuple[str, ...] = ()
    categorical: tuple[str, ...] = ()
    adjust_for: tuple[str, ...] = ()
    treatment: str = "treatment"
    arrival: str | None = None
    day: str | None = None

    def __post_init__(self) -> None:
        if not 0.0 < self.planned_allocation < 1.0:
            raise ValueError("planned_allocation must be strictly between 0 and 1")

    def validate(self, data: pd.DataFrame) -> None:
        """Raise if ``data`` lacks a column the design names or has a bad treatment column."""
        named = [self.treatment, self.outcome, *self.covariates, *self.categorical]
        named += list(self.adjust_for)
        named += [c for c in (self.arrival, self.day) if c is not None]
        missing = [c for c in named if c not in data.columns]
        if missing:
            raise ValueError(f"data lacks columns {missing}")
        values = set(pd.unique(data[self.treatment]).tolist())
        if not values <= {0, 1}:
            raise ValueError(f"treatment column must be 0/1, got {sorted(values)}")
