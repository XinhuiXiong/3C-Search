"""Symmetric weighted low-rank approximation with a quadratic penalty on skew(X)."""

from dataclasses import dataclass

import numpy as np

from .geometry import State


@dataclass
class Problem:
    target: np.ndarray
    weights: np.ndarray
    initial: State
    rank_bound: int
    penalty: float


def make_problem(n=1024, rank=256, weight_ratio=60, penalty=80.0, seed=11, jitter=0.2):
    """Generate the symmetric rank-r target, zero start and symmetric weights."""
    rng = np.random.default_rng(seed)
    u = np.linalg.qr(rng.standard_normal((n, rank)))[0]
    spectrum = rng.uniform(0.9, 1.1, rank)
    target = (u * spectrum) @ u.T
    initial = State(np.empty((n, 0)), np.empty(0), np.empty((n, 0)))
    weight_rng = np.random.default_rng(seed + 100000)
    entry = weight_rng.uniform(1.0 - jitter, 1.0 + jitter, (n, n))
    factors = np.geomspace(1.0, np.sqrt(weight_ratio), n)
    weights = np.outer(factors, factors) * (0.5 * (entry + entry.T))
    return Problem(target, weights, initial, rank, penalty)


class Workspace:
    """Dense work arrays reused across trials; the current gradient has its own buffer."""

    def __init__(self, shape):
        self.delta = np.empty(shape)
        self.temp = np.empty(shape)
        self.weighted = np.empty(shape)
        self.gradient = np.empty(shape)

    def value_gradient(self, problem, state):
        x = state.dense()
        symmetric = state.symmetric_signs() is not None
        if symmetric:
            # The signed factors encode a symmetric matrix exactly. Average roundoff
            # in its reconstruction and in the symmetric target before evaluating.
            x = 0.5 * (x + x.T)
        np.subtract(x, problem.target, out=self.delta)
        if symmetric:
            np.add(self.delta, self.delta.T, out=self.temp)
            np.multiply(self.temp, 0.5, out=self.delta)
        np.multiply(problem.weights, self.delta, out=self.gradient)
        value = np.vdot(self.gradient, self.delta)
        if not symmetric:
            np.subtract(x, x.T, out=self.temp)
            self.temp *= 0.5
            value += problem.penalty * np.vdot(self.temp, self.temp)
            self.gradient += problem.penalty * self.temp
        return 0.5 * value, self.gradient

    def change(self, problem, t, direction, half_acceleration, symmetric):
        """Exact objective change along the ambient trial, including its skew penalty."""
        np.multiply(direction, t, out=self.delta)
        if half_acceleration is not None:
            np.multiply(half_acceleration, t*t, out=self.temp)
            self.delta += self.temp
        np.multiply(problem.weights, self.delta, out=self.weighted)
        change = np.vdot(self.gradient, self.delta) + 0.5 * np.vdot(self.weighted, self.delta)
        if not symmetric:
            np.subtract(self.delta, self.delta.T, out=self.temp)
            self.temp *= 0.5
            change += 0.5 * problem.penalty * np.vdot(self.temp, self.temp)
        return change
