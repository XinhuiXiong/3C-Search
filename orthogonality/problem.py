"""Weighted orthogonal Procrustes: minimize ||A(X-X_star)||_F^2 / 2 on X.T X = I."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Problem:
    target: np.ndarray
    initial: np.ndarray
    weights: np.ndarray

    def value_gradient(self, x):
        residual = x - self.target
        gradient = self.weights * residual
        return 0.5 * np.sum(residual * gradient), gradient


def make_problem(n=4096, p=128, condition=100, seed=11):
    """Generate the target and start in draw order, with independent Gaussian QR factors."""
    rng = np.random.default_rng(seed)
    target = np.linalg.qr(rng.standard_normal((n, p)))[0]
    initial = np.linalg.qr(rng.standard_normal((n, p)))[0]
    weights = np.geomspace(2.0 / condition, 2.0, n)[:, None]
    return Problem(target, initial, weights)
