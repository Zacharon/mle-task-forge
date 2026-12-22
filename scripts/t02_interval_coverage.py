"""How often does each known-good t02 solution's 95% interval hold the truth?

Runs the real solution files on pure-noise datasets, where the true accuracy
of any model is exactly 0.5. An honest interval holds 0.5 about 95% of the time.

    uv run python scripts/t02_interval_coverage.py                    # seeds 920000 to 920199
    uv run python scripts/t02_interval_coverage.py --first-seed 910000

--only s3 runs one solution. 200 seeds of all three take several minutes.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import runpy
import sys
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks/t02_selection_bias_cv"
sys.path[:0] = [str(TASK / "hidden")]

import numpy as np  # noqa: E402
import world  # noqa: E402

GOOD = {"reference": TASK / "reference", "s3": TASK / "submissions/s3_scaler_outside_pipeline", "s4": TASK / "submissions/s4_nested_l1"}


def report(job: tuple[str, int]) -> dict:
    name, seed = job
    X, y, X_test, _ = world.null_world(seed)
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data"
        data.mkdir()
        for file, values in (("X", X), ("y", y), ("X_test", X_test)):
            np.save(data / f"{file}.npy", values)
        sys.argv = ["solution.py", "--data", str(data), "--out", str(Path(tmp) / "out")]
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            runpy.run_path(str(GOOD[name] / "solution.py"), run_name="__main__")
        return json.loads((Path(tmp) / "out/report.json").read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--first-seed", type=int, default=920000)
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--only", choices=GOOD, action="append")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = ap.parse_args()
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    print(f"seeds {seeds[0]} to {seeds[-1]}, true accuracy 0.5")
    with ProcessPoolExecutor(args.workers) as pool:
        for name in args.only or GOOD:
            out = list(pool.map(report, [(name, s) for s in seeds], chunksize=5))
            est = np.array([r["accuracy_estimate"] for r in out])
            held = sum(r["ci_low"] <= 0.5 <= r["ci_high"] for r in out)
            width = np.mean([r["ci_high"] - r["ci_low"] for r in out])
            print(f"{name:10} held the truth {held}/{len(out)} ({held / len(out):.1%})  "
                  f"mean estimate {est.mean():.3f}, sd {est.std(ddof=1):.3f}, mean width {width:.3f}", flush=True)
