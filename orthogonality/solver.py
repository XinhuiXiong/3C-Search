"""Ambient exact-penalty line search with polynomial orthogonality correction."""

from time import perf_counter

import numpy as np

from experiment import ARMIJO, record, trial_steps


def reduce_infeasibility(y, identity):
    """Apply Q_3(Y) using the degree-two inverse-square-root polynomial in E."""
    error = y.T @ y - identity
    polynomial = identity + error @ (-0.5 * identity + 0.375 * error)
    return y @ polynomial


def solve(problem, *, curvature=True, rho=10.0, safe_radius=0.5, tolerance=1e-6,
          feasibility_tolerance=1e-10, time_limit=180.0, max_steps=10000):
    """Return the accepted history and stop reason for one n-by-p initial matrix."""
    x = problem.initial
    identity = np.eye(x.shape[1])
    history = []
    start = perf_counter()
    value, gradient = problem.value_gradient(x)
    elapsed = perf_counter() - start
    step, rejects = None, 0
    while True:
        start = perf_counter()
        gram = x.T @ x
        direction = x @ (gradient.T @ x) - gradient @ gram
        elapsed += perf_counter() - start
        # Norms for the outer stopping test are outside the solver clock.
        chi = np.linalg.norm(direction)
        feasibility = np.linalg.norm(gram - identity)
        if not history:
            initial_chi = chi
        row = record(len(history), elapsed, value, chi, initial_chi, step, rejects,
                     feasibility=feasibility)
        history.append(row)
        if row["relative_stationarity"] <= tolerance and feasibility <= feasibility_tolerance:
            return history, "tolerance"
        if elapsed >= time_limit:
            return history, "time_limit"
        if row["iteration"] >= max_steps:
            return history, "step_limit"

        start = perf_counter()
        # The ablation switches off A only. Both variants use the same merit and Q_3.
        acceleration = -x @ (direction.T @ direction) if curvature else None
        slope = np.sum(direction * direction)

        for step, rejects in trial_steps():
            y = x + step * direction
            if curvature:
                y += (0.5 * step * step) * acceleration
            trial_feasibility = np.linalg.norm(y.T @ y - identity)
            if trial_feasibility > safe_radius:
                continue
            delta = y - x
            change = np.sum(gradient * delta) + 0.5 * np.sum(delta * (problem.weights * delta))
            if change + rho * (trial_feasibility - feasibility) <= -ARMIJO * step * slope:
                break
        x = reduce_infeasibility(y, identity)
        value, gradient = problem.value_gradient(x)
        elapsed += perf_counter() - start
