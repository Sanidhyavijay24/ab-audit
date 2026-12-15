"""Kevin Hillstrom's MineThatData E-Mail Analytics challenge (March 2008, 64,000 customers).

Three arms were randomized: Mens E-Mail, Womens E-Mail and No E-Mail. One email arm is
compared with the No E-Mail arm; the default is Womens E-Mail. The file has no published
checksum; the SHA-256 below was recorded on the first download from the author's site.
"""

from __future__ import annotations

import pandas as pd

from ab_audit.data._cache import RemoteFile, fetch, verify
from ab_audit.data.pool import TREATMENT, DataPool

REMOTE = RemoteFile(
    filename="hillstrom.csv",
    url="http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
    sha256="0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece",
)
ROWS = 64_000
ARMS = ("Mens E-Mail", "Womens E-Mail", "No E-Mail")
OUTCOMES = ("visit", "conversion", "spend")
COVARIATES = ("recency", "history", "mens", "womens", "newbie")
CATEGORICAL = ("history_segment", "zip_code", "channel")


def load_hillstrom(
    *,
    treated_arm: str = "Womens E-Mail",
    control_arm: str = "No E-Mail",
    download: bool = True,
) -> DataPool:
    """Load Hillstrom as a two-arm :class:`DataPool`."""
    if treated_arm not in ARMS or control_arm not in ARMS or treated_arm == control_arm:
        raise ValueError(f"arms must be two different values from {ARMS}")
    path = fetch(REMOTE, download=download)
    verify(REMOTE)
    raw = pd.read_csv(path)
    if len(raw) != ROWS:
        raise ValueError(f"expected {ROWS} rows in Hillstrom, got {len(raw)}")
    frame = raw[raw["segment"].isin([treated_arm, control_arm])].reset_index(drop=True)
    frame[TREATMENT] = (frame["segment"] == treated_arm).astype("int8")
    for col in ("visit", "conversion", "mens", "womens", "newbie"):
        frame[col] = frame[col].astype("int8")
    for col in CATEGORICAL:
        frame[col] = frame[col].astype("category")
    frame = frame.drop(columns=["segment"])
    return DataPool(
        name="hillstrom",
        frame=frame,
        outcomes=OUTCOMES,
        covariates=COVARIATES,
        categorical=CATEGORICAL,
        source_note=f"Hillstrom 2008, {treated_arm} vs {control_arm}",
        pre_period=("history",),
    )
