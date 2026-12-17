"""Shared Armijo settings and CSV conventions for the three examples."""

import csv
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

INITIAL_STEP = 1.0
BETA = 0.5
ARMIJO = 1e-4


def trial_steps():
    """Yield each dyadic candidate and the number of earlier rejections."""
    step = INITIAL_STEP
    rejections = 0
    while step > 0:
        yield step, rejections
        step *= BETA
        rejections += 1
    raise ArithmeticError("Armijo backtracking exhausted floating-point step lengths")


def record(iteration, seconds, value, chi, initial_chi, step=None, rejects=0,
           projections=0, **diagnostics):
    if not np.isfinite(value) or not np.isfinite(chi):
        raise FloatingPointError("Nonfinite objective or stationarity at an accepted iterate")
    relative = chi / initial_chi if initial_chi else (0.0 if chi == 0 else np.inf)
    return dict(iteration=iteration, seconds=seconds, objective=value,
                stationarity=chi, relative_stationarity=relative, step=step,
                rejections=rejects, projections=projections, **diagnostics)


def save_run(example, method, history, status, parameters):
    """Write one matched history/summary pair to a fresh directory on every run."""
    parent = Path("results") / example
    parent.mkdir(parents=True, exist_ok=True)
    dest = Path(mkdtemp(prefix=method + "-", dir=parent))
    last = history[-1]
    steps = history[1:]
    summary = dict(
        example=example, method=method, **parameters, initial_step=INITIAL_STEP,
        beta=BETA, armijo=ARMIJO, status=status, seconds=last["seconds"],
        iterations=len(steps), rejections=sum(row["rejections"] for row in steps),
        mean_step=np.mean([row["step"] for row in steps]) if steps else 0.0,
        projections=sum(row["projections"] for row in steps),
        final_objective=last["objective"], final_stationarity=last["stationarity"],
        final_relative_stationarity=last["relative_stationarity"],
    )
    for filename, rows in (("history.csv", history), ("summary.csv", [summary])):
        with (dest / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print(f"{dest}  {status}, {len(steps)} steps, {last['seconds']:.3f} s", flush=True)
