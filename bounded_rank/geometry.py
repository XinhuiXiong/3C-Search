"""Tangent-cone directions and compact search curves for bounded-rank matrices."""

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

    def symmetric_signs(self):
        """Recover the signs of a symmetric eigendecomposition stored as an SVD."""
        if self.U.shape != self.V.shape:
            return None
        signs = np.sign(np.sum(self.U * self.V, axis=0))
        return signs if np.array_equal(self.V, self.U * signs) else None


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
    normal_u: np.ndarray
    normal_s: np.ndarray
    normal_v: np.ndarray
    norm_squared: float


def tangent_direction(state, gradient, rank_bound):
    """Project -gradient onto the tangent space, or the tangent cone below the rank bound.

    At rank q the three tangent blocks have shapes (q,q), (q,n) and (m,q).
    Their ambient contribution is U A V.T + U B + C V.T.
    """
    U, V = state.U, state.V
    z = -gradient
    zv, utz = z @ V, U.T @ z
    A = U.T @ zv
    B, C = utz - A @ V.T, zv - U @ A
    extra = rank_bound - len(state.s)
    normal_u, normal_v, normal_s = U[:, :0], V[:, :0], state.s[:0]
    if extra > 0:
        # Best rank-(r-q) part of the normal block, including at the zero matrix.
        u, s, vt = thin_svd(z - U @ utz - C @ V.T)
        keep = np.flatnonzero(s[:extra] > 0)
        normal_u, normal_s, normal_v = u[:, keep], s[keep], vt[keep].T
    squared = sum(np.sum(block * block) for block in (A, B, C, normal_s))
    return Tangent(A, B, C, normal_u, normal_s, normal_v, squared)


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


def include_normal(basis, vectors):
    """Express normal singular vectors in a basis that also spans the tangent blocks."""
    if not basis.shape[1]:
        return vectors, np.eye(vectors.shape[1])
    existing = basis.T @ vectors
    expanded, residual = extend_basis(basis, vectors, 1.0)
    return expanded, np.vstack((existing, residual))


@dataclass
class Curve:
    left: np.ndarray
    right: np.ndarray
    k0: np.ndarray
    k1: np.ndarray
    k2: np.ndarray
    symmetric: bool

    def project(self, t, rank):
        """Metric projection of the accepted curve point using its small core."""
        core = self.k0 + t * self.k1 + (t*t) * self.k2
        if self.symmetric:
            values, vectors = np.linalg.eigh(0.5 * (core + core.T))
            # The feasible set bounds rank, not inertia. Negative eigenvalues with
            # large magnitude survive truncation; store their signs in the right factor.
            keep = np.argsort(-np.abs(values))[:rank]
            keep = keep[values[keep] != 0]
            U = self.left @ vectors[:, keep]
            return State(U, np.abs(values[keep]), U * np.sign(values[keep]))
        u, s, vt = thin_svd(core)
        keep = np.flatnonzero(s[:rank] > 0)
        return State(self.left @ u[:, keep], s[keep], self.right @ vt[keep].T)


def quadratic_curve(state, tangent, *, symmetric=False):
    """Return the compact core curve and dense coefficients d and s_acc / 2."""
    U, s, V = state.U, state.s, state.V
    A, B, C = tangent.A, tangent.B, tangent.C
    normal_u, normal_s, normal_v = tangent.normal_u, tangent.normal_s, tangent.normal_v
    signs = state.symmetric_signs() if symmetric else None
    if signs is not None and normal_s.size:
        # Use the same basis on both sides only for aligned normal singular vectors.
        normal_signs = np.sign(np.sum(normal_u * normal_v, axis=0))
        if np.linalg.norm(normal_v - normal_u * normal_signs) > 1e-8:
            signs = None
        else:
            normal_s, normal_v = normal_s * normal_signs, normal_u
    symmetric = signs is not None
    if symmetric:
        # V = U diag(signs). Express the core in U on both sides, retaining signs.
        s, A, C = s * signs, A * signs, C * signs
    scale = np.sqrt(tangent.norm_squared)
    left, mc = extend_basis(U, C, scale)
    if symmetric:
        right, mbt = left, mc
        cross = (C + 0.5 * (U @ A)) @ U.T
        direction = cross + cross.T
    else:
        right, mbt = extend_basis(V, B.T, scale)
        direction = np.column_stack((U @ A + C, U)) @ np.column_stack((V, B.T)).T

    q = len(s)
    nl, nr = left.shape[1], right.shape[1]
    if normal_s.size:
        left, ud = include_normal(left, normal_u)
        right, vd = (left, ud) if symmetric else include_normal(right, normal_v)
        direction += (normal_u * normal_s) @ normal_v.T
    k0 = np.zeros((left.shape[1], right.shape[1]))
    k1 = np.zeros_like(k0)
    k2 = np.zeros_like(k0)
    np.fill_diagonal(k0[:q, :q], s)
    k1[:q, :q], k1[q:nl, :q], k1[:q, q:nr] = A, mc, mbt.T
    if normal_s.size:
        k1 += (ud * normal_s) @ vd.T
    half_acceleration = None
    if q:
        # K2 stores half the acceleration, so its coefficient in the core is t^2.
        k2[q:nl, q:nr] = (mc / s) @ mbt.T
        half_acceleration = (C / s) @ (C.T if symmetric else B)
    return Curve(left, right, k0, k1, k2, symmetric), direction, half_acceleration
