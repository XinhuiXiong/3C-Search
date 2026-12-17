"""Cubic-order feasibility predictor and post-acceptance projection on M_r."""

from time import perf_counter

import numpy as np

from experiment import ARMIJO, record, trial_steps
from .geometry import quadratic_curve, tangent_direction


def solve(problem, *, tolerance=1e-5, time_limit=120.0, max_steps=4000):
    """Run from the supplied compact SVD and record each accepted rank-r point."""
    start = perf_counter()
    state = problem.initial
    rank = len(state.s)
    value, gradient = problem.value_gradient(state)
    tangent = tangent_direction(state, gradient)
    initial_chi = np.sqrt(tangent.norm_squared)
    history = [record(0, perf_counter() - start, value, initial_chi, initial_chi)]
    while history[-1]["relative_stationarity"] > tolerance:
        if perf_counter() - start >= time_limit:
            return history, "time_limit"
        if len(history) - 1 >= max_steps:
            return history, "step_limit"
        curve, direction, half_acceleration = quadratic_curve(state, tangent)
        for step, rejects in trial_steps():
            delta = step * direction + (step*step) * half_acceleration
            # Exact change of the weighted quadratic, avoiding subtraction of close values.
            change = np.sum(gradient * delta) + 0.5 * np.sum((problem.weights * delta) * delta)
            if change <= -ARMIJO * step * tangent.norm_squared:
                break
        state = curve.project(step, rank)
        if len(state.s) != rank:
            raise ArithmeticError("The accepted projection left the fixed-rank manifold")
        value, gradient = problem.value_gradient(state)
        tangent = tangent_direction(state, gradient)
        history.append(record(len(history), perf_counter() - start, value,
                              np.sqrt(tangent.norm_squared), initial_chi, step, rejects, 1))
    return history, "tolerance"
