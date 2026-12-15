"""Static figures for the README, drawn only from the evaluation tables.

Colours follow a fixed categorical order (blue, orange, aqua) and a series keeps its colour
across panels. Every multi-series figure has a legend, and the matching CSV table is written
alongside as the table view.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
REFERENCE = "#8a8a8a"

STYLE: Any = {
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_2,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 11,
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "legend.frameon": False,
    "legend.labelcolor": TEXT,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "svg.hashsalt": "ab-audit",
}


def _nominal(ax: Axes, level: float, label: str) -> None:
    ax.axhline(level, color=REFERENCE, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate(
        label,
        (1.0, level),
        xycoords=("axes fraction", "data"),
        xytext=(-2, 3),
        textcoords="offset points",
        ha="right",
        va="bottom",
        color=TEXT_2,
        fontsize=8,
    )


def peeking_curve(table: pd.DataFrame, path: Path, outcome: str = "visit") -> None:
    data = table[table["outcome"] == outcome]
    datasets = sorted(data["dataset"].unique())
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 3.6), squeeze=False)
        for ax, ds in zip(axes[0], datasets, strict=True):
            d = data[data["dataset"] == ds]
            n_max = d["n"].max()
            d = d[d["n"] == n_max]
            for color, method, label, dash in (
                (SERIES[0], "naive", "Fixed-horizon test at every look", "-"),
                (SERIES[1], "always_valid", "Always-valid (mSPRT)", "--"),
            ):
                m = d[d["method"] == method].sort_values("looks")
                ax.fill_between(
                    m["looks"], m["ci_low"], m["ci_high"], color=color, alpha=0.12, lw=0
                )
                ax.plot(
                    m["looks"], m["rate"], color=color, lw=2, ls=dash, marker="o", ms=5, label=label
                )
            _nominal(ax, 0.05, "nominal 5%")
            ax.set_title(f"{ds}, {outcome}, n = {n_max:,} per arm, A/A runs")
            ax.set_xlabel("Number of looks (K)")
            ax.set_xticks(sorted(d["looks"].unique()))
            ax.set_ylabel("False positive rate")
            ax.set_ylim(0, max(0.3, float(d["ci_high"].max()) * 1.1))
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        axes[0][0].legend(loc="upper left")
        fig.savefig(path, metadata={"Software": None})
        plt.close(fig)


def detection_curves(table: pd.DataFrame, path: Path, fault: str, outcome: str = "visit") -> None:
    data = table[(table["fault"] == fault) & (table["outcome"] == outcome)]
    if data.empty:
        return
    datasets = sorted(data["dataset"].unique())
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1, len(datasets), figsize=(5 * len(datasets), 3.6), squeeze=False, layout="constrained"
        )
        for ax, ds in zip(axes[0], datasets, strict=True):
            d = data[data["dataset"] == ds]
            if "params" in d and fault == "segment_reversal":
                d = d[d["params"].str.contains('"depth": 1.0')]
            for color, n in zip(SERIES, sorted(d["n"].unique()), strict=False):
                g = d[d["n"] == n].sort_values("severity")
                ax.plot(
                    g["severity"],
                    g["rate"],
                    color=color,
                    lw=2,
                    marker="o",
                    ms=5,
                    label=f"n = {n:,} per arm",
                )
                ax.fill_between(
                    g["severity"], g["ci_low"], g["ci_high"], color=color, alpha=0.12, lw=0
                )
            ax.set_title(f"{ds}, {outcome}")
            ax.set_xlabel(_SEVERITY_LABEL.get(fault, "severity"))
            ax.set_ylabel(f"Detection rate ({d['check'].iloc[0]} check)")
            ax.set_ylim(0, 1.02)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
            ax.legend(loc="lower right")
        fig.suptitle(_TITLE.get(fault, fault), color=TEXT, fontsize=12)
        fig.savefig(path, metadata={"Software": None})
        plt.close(fig)


def false_alarm_bars(table: pd.DataFrame, path: Path, nominal: Mapping[str, float]) -> None:
    data = table[table["counts_as_false_alarm"] & ~table["check"].str.startswith("any")]
    data = data[data["outcome"] == "visit"]
    pooled = data.groupby(["dataset", "check"])[["count", "reps"]].sum().reset_index()
    pooled["rate"] = pooled["count"] / pooled["reps"]
    # CUPED is informational and never flags, so it has no false alarm rate to show.
    checks = [c for c in nominal if nominal[c] > 0 and c in set(pooled["check"])]
    datasets = sorted(pooled["dataset"].unique())
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 3.6))
        width = 0.8 / len(datasets)
        for i, ds in enumerate(datasets):
            d = pooled[pooled["dataset"] == ds].set_index("check").reindex(checks)
            xs = [j + (i - (len(datasets) - 1) / 2) * width for j in range(len(checks))]
            ax.bar(xs, d["rate"], width=width - 0.03, color=SERIES[i], label=ds, zorder=2)
        for j, c in enumerate(checks):
            ax.hlines(nominal[c], j - 0.45, j + 0.45, color=TEXT, lw=1.5, zorder=3)
        ax.set_xticks(range(len(checks)), checks)
        ax.set_ylabel("False alarm rate (visit, all n)")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
        ax.set_title("Flag rate on null runs; black ticks mark each check's nominal level")
        ax.legend(loc="upper left")
        fig.savefig(path, metadata={"Software": None})
        plt.close(fig)


_TITLE = {
    "assignment_loss_random": "Random assignment loss (SRM check)",
    "assignment_loss_correlated": "Outcome-correlated assignment loss (SRM check)",
    "covariate_imbalance": "Covariate imbalance (balance check)",
    "peeking": "Peeking (peeking-sensitivity check)",
    "novelty_decay": "Novelty decay (drift check)",
    "segment_reversal": "Segment reversal, depth 1x (segment scan)",
}
_SEVERITY_LABEL = {
    "assignment_loss_random": "Share of treated units lost",
    "assignment_loss_correlated": "Share of treated units lost",
    "covariate_imbalance": "Target standardized mean difference",
    "peeking": "Looks taken by the analyst (K)",
    "novelty_decay": "Week-2 effect as a share of week-1",
    "segment_reversal": "Target segment share",
}
