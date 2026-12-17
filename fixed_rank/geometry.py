"""Tangent-space projection and the quadratic search curve on the fixed-rank manifold."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import qr, svd


@dataclass
class State:
    """Compact SVD X = U diag(s) V.T, with strictly positive retained values."""
    U: np.ndarray
    s: np.ndarray
    V: np.ndarray

    def dense(self):
        return (self.U * self.s) @ self.V.T


def thin_svd(matrix):
    """Compute an economy SVD, retrying with QR iteration if divide-and-conquer fails."""
    try:
        return svd(matrix, full_matrices=False, check_finite=False)
    except np.linalg.LinAlgError:
        if not np.isfinite(matrix).all():
            raise
        u, s, vt = svd(matrix, full_matrices=False, lapack_driver="gesvd")
        if np.linalg.norm((u * s) @ vt - matrix) > 1e-11 * np.linalg.norm(matrix):
            raise ArithmeticError("SVD fallback failed its reconstruction check")
        return u, s, vt


@dataclass
class Tangent:
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    norm_squared: float


def tangent_direction(state, gradient):
    """Project -gradient onto the tangent space at U diag(s) V.T.

    At rank r the three blocks have shapes (r,r), (r,n) and (m,r).
    The dense tangent direction is U A V.T + U B + C V.T.
    """
    U, V = state.U, state.V
    z = -gradient
    zv, utz = z @ V, U.T @ z
    A = U.T @ zv
    B, C = utz - A @ V.T, zv - U @ A
    squared = sum(np.sum(block * block) for block in (A, B, C))
    return Tangent(A, B, C, squared)


def extend_basis(basis, block, scale):
    """Return [basis,Q] and coordinates M of the complementary block Q M."""
    rows, width = block.shape
    room = rows - basis.shape[1]
    if not room or not np.any(block):
        return basis, np.empty((0, width))
    clean = block - basis @ (basis.T @ block)
    q, factor, piv = qr(clean, mode="economic", pivoting=True, check_finite=False)
    diagonal = np.abs(np.diag(factor))
    eps = np.finfo(factor.dtype).eps
    tol = eps * max(rows, width) * max(scale, diagonal[0])
    count = min(room, np.count_nonzero(diagonal > tol))
    q = q[:, :count]
    coords = np.empty((count, width))
    coords[:, piv] = factor[:count]
    if count and basis.shape[1]:
        # A nearly dependent column can lose orthogonality on the first QR.
        cross = basis.T @ q
        if np.max(np.abs(cross)) > 16 * eps * max(rows, width):
            q, correction = qr(q - basis @ cross, mode="economic", check_finite=False)
            coords = correction @ coords
    return np.column_stack((basis, q)), coords


@dataclass
class Curve:
    left: np.ndarray
    right: np.ndarray
    k0: np.ndarray
    k1: np.ndarray
    k2: np.ndarray

    def project(self, t, rank):
        """Compute the truncated SVD in the two complement-augmented bases."""
        core = self.k0 + t * self.k1 + (t*t) * self.k2
        u, s, vt = thin_svd(core)
        keep = np.flatnonzero(s[:rank] > 0)
        return State(self.left @ u[:, keep], s[keep], self.right @ vt[keep].T)


def quadratic_curve(state, tangent):
    """Return the factored trial curve, its dense direction and its half acceleration."""
    U, s, V = state.U, state.s, state.V
    A, B, C = tangent.A, tangent.B, tangent.C
    scale = np.sqrt(tangent.norm_squared)
    left, mc = extend_basis(U, C, scale)
    right, mbt = extend_basis(V, B.T, scale)
    direction = np.column_stack((U @ A + C, U)) @ np.column_stack((V, B.T)).T

    rank = len(s)
    k0 = np.zeros((left.shape[1], right.shape[1]))
    k1 = np.zeros_like(k0)
    k2 = np.zeros_like(k0)
    np.fill_diagonal(k0[:rank, :rank], s)
    k1[:rank, :rank] = A
    k1[rank:, :rank] = mc
    k1[:rank, rank:] = mbt.T
    # K2 stores s_acc / 2, so the corresponding term in the core is t^2 K2.
    k2[rank:, rank:] = (mc / s) @ mbt.T
    half_acceleration = (C / s) @ B
    return Curve(left, right, k0, k1, k2), direction, half_acceleration
