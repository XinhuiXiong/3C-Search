"""Fully observed weighted least squares on matrices of prescribed rank."""

from dataclasses import dataclass

import numpy as np

from .geometry import State


def positive_qr(matrix):
    q, r = np.linalg.qr(matrix)
    return q * np.where(np.diag(r) < 0, -1.0, 1.0)


def tail_frame(basis, width, rng):
    """Draw a frame in the orthogonal complement of the ordered leading vectors."""
    complement = np.linalg.qr(basis, mode="complete")[0][:, basis.shape[1]:]
    return complement @ positive_qr(rng.standard_normal((complement.shape[1], width)))


@dataclass
class Problem:
    target: np.ndarray
    weights: np.ndarray
    initial: State

    def value_gradient(self, state):
        residual = state.dense() - self.target
        gradient = self.weights * residual
        return 0.5 * np.sum(residual * gradient), gradient


def make_problem(m=1152, n=960, rank=192, weight_ratio=40, seed=11,
                 tail_seed=12, noise=0.015):
    """Reproduce the full-column-rank target and paired perturbed initial SVD (m >= n)."""
    rng = np.random.default_rng(seed)
    u = np.linalg.qr(rng.standard_normal((m, rank)))[0]
    v = np.linalg.qr(rng.standard_normal((n, rank)))[0]
    # The original generator ordered these directions by an auxiliary random spectrum.
    # Preserve that pairing before assigning the geometric head and scaling each value.
    head_order = np.argsort(-rng.uniform(0.9, 1.1, rank))
    u0 = positive_qr(u + noise * rng.standard_normal((m, rank)) / np.sqrt(m))
    v0 = positive_qr(v + noise * rng.standard_normal((n, rank)) / np.sqrt(n))
    head = np.geomspace(1.0, 0.1, rank)
    initial_s = np.empty(rank)
    initial_s[head_order] = head
    initial_s *= rng.uniform(0.98, 1.02, rank)
    order = np.argsort(-initial_s)
    initial = State(u0[:, order], initial_s[order], v0[:, order])

    tail = np.geomspace(0.05, 0.005, n - rank)
    u, v = u[:, head_order], v[:, head_order]
    tail_rng = np.random.default_rng(tail_seed)
    ut = tail_frame(u, len(tail), tail_rng)
    vt = tail_frame(v, len(tail), tail_rng)
    target = (u * head) @ v.T + (ut * tail) @ vt.T
    weight_rng = np.random.default_rng(seed + 100000)
    weights = np.geomspace(1.0, weight_ratio, m)[:, None] * weight_rng.uniform(0.5, 1.5, (m, n))
    return Problem(target, weights, initial)
