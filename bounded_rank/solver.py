"""3C-Search on the full set of matrices of rank at most r."""

from time import perf_counter

import numpy as np

from experiment import ARMIJO, record, trial_steps
from .geometry import quadratic_curve, tangent_direction
from .problem import Workspace


def solve(problem, *, tolerance=1e-5, time_limit=240.0, max_steps=12000):
    """Use the tangent-cone direction at the current rank and project once per accepted step."""
    start = perf_counter()
    state = problem.initial
    rank = problem.rank_bound
    work = Workspace(problem.target.shape)
    value, gradient = work.value_gradient(problem, state)
    tangent = tangent_direction(state, gradient, rank)
    initial_chi = np.sqrt(tangent.norm_squared)
    history = [record(0, perf_counter() - start, value, initial_chi, initial_chi,
                      rank=len(state.s))]
    while history[-1]["relative_stationarity"] > tolerance:
        if perf_counter() - start >= time_limit:
            return history, "time_limit"
        if len(history) - 1 >= max_steps:
            return history, "step_limit"
        # The symmetric core also applies at the origin, where only the normal block remains.
        symmetric = (np.linalg.norm(gradient - gradient.T)
                     <= 1e-10 * max(np.linalg.norm(gradient), 1.0))
        curve, direction, half_acceleration = quadratic_curve(state, tangent, symmetric=symmetric)
        for step, rejects in trial_steps():
            change = work.change(problem, step, direction, half_acceleration, curve.symmetric)
            if change <= -ARMIJO * step * tangent.norm_squared:
                break
        state = curve.project(step, rank)
        value, gradient = work.value_gradient(problem, state)
        tangent = tangent_direction(state, gradient, rank)
        history.append(record(len(history), perf_counter() - start, value,
                              np.sqrt(tangent.norm_squared), initial_chi, step, rejects,
                              projections=1, rank=len(state.s)))
    return history, "tolerance"
