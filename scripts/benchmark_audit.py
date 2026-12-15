"""Time one full audit (generate + all six checks) per dataset and sample size.

Used to size the evaluation grid. Run: python scripts/benchmark_audit.py [reps]
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Mapping

import pandas as pd

from ab_audit.checks import (
    CheckResult,
    check_balance,
    check_cuped,
    check_drift,
    check_peeking,
    check_segments,
    check_srm,
)
from ab_audit.config import load_config
from ab_audit.data import load_dataset
from ab_audit.design import Design
from ab_audit.generator import generate, replication_seeds

Check = Callable[[pd.DataFrame, Design, Mapping[str, float]], CheckResult]
CHECKS: dict[str, Check] = {
    "srm": check_srm,
    "balance": check_balance,
    "peeking": check_peeking,
    "cuped": check_cuped,
    "drift": check_drift,
    "segments": check_segments,
}


def main(reps: int) -> None:
    cfg = load_config()
    print(f"{'dataset':10s} {'n':>6s} {'gen ms':>8s} " + " ".join(f"{c:>9s}" for c in CHECKS))
    for name, dcfg in cfg.datasets.items():
        pool = load_dataset(dcfg, download=False)
        for n in dcfg.sample_sizes:
            seeds = replication_seeds(9009, reps)
            gen_t = 0.0
            check_t = dict.fromkeys(CHECKS, 0.0)
            for s in seeds:
                t0 = time.perf_counter()
                exp = generate(pool, dcfg.primary_outcome, n, s, assignment="bernoulli")
                gen_t += time.perf_counter() - t0
                design = exp.design()
                for key, fn in CHECKS.items():
                    t0 = time.perf_counter()
                    fn(exp.data, design, cfg.checks[key])
                    check_t[key] += time.perf_counter() - t0
            total = (gen_t + sum(check_t.values())) / reps * 1000
            cols = " ".join(f"{check_t[c] / reps * 1000:9.1f}" for c in CHECKS)
            print(f"{name:10s} {n:6d} {gen_t / reps * 1000:8.1f} {cols}   total {total:7.1f} ms")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 30)
