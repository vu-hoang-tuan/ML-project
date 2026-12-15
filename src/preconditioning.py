"""
Fixed diagonal (Jacobi) preconditioning for Silver-stepsize GD / Proximal GD.

Change of variables w = S u with S = diag(s), s_i = 1 / sqrt(G_ii + lambda_2).
The objective is left EXACTLY unchanged (F(S u) = F(w)); only the geometry in
which plain (proximal) GD runs is changed:

  * smooth part  : f~(u) = f(S u),   grad f~(u) = S grad f(S u),
                   M~ = lambda_max(S H S),  m~ = lambda_min(S H S)
  * l1 part      : h~(u) = lambda_1 * sum_i s_i |u_i|  -> still separable, its prox
                   is a coordinate-wise soft-threshold with thresholds alpha*lambda_1*s_i.

Hence every theorem of Altschuler & Parrilo (2023a,b) and Bok & Altschuler (2025)
applies verbatim to the u-problem with constants (M~, m~): the algorithm is still
momentum-free (proximal) GD with a precomputed stepsize sequence.

Why it helps here: for the non-strongly-convex / composite guarantee
F(x_n) - F* <= C_n * M ||x_0 - x*||^2, what matters is M * ||x_0 - x*||^2 measured in
the geometry the algorithm runs in. The 3,345 sparse store columns have tiny
second moments (~1/1115), so their optimal weights are large and badly scaled;
Jacobi scaling equalizes them and shrinks M~ ||u_0 - u*||^2 dramatically.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg

from src.models import GramCache, HuberL2Model, RegularizedLinearModel


def jacobi_scaling(gram: GramCache, lambda_2: float = 0.0, floor: float = 1e-12) -> np.ndarray:
    """s_i = 1 / sqrt(G_ii + lambda_2)."""
    d = np.maximum(np.diag(gram.G) + lambda_2, floor)
    return 1.0 / np.sqrt(d)


class PrecondQuadraticModel(RegularizedLinearModel):
    """
    Ridge / Lasso / Elastic Net in u-space:
        F(u) = 1/2 u^T A u - (S b)^T u + c + sum_i lambda_1 s_i |u_i|,
        A = S (G + lambda_2 I) S.
    """

    def __init__(self, gram: GramCache, s: np.ndarray, lambda_1: float, lambda_2: float, name: str):
        self.gram = gram
        self.s = np.asarray(s, dtype=np.float64)
        self.lambda_1 = float(lambda_1)
        self.lambda_2 = float(lambda_2)
        A = (self.s[:, None] * gram.G) * self.s[None, :]
        A[np.diag_indices_from(A)] += self.lambda_2 * self.s * self.s
        self.A = 0.5 * (A + A.T)
        self.c = self.s * gram.b
        self.l1w = self.lambda_1 * self.s
        self.eigvals = linalg.eigvalsh(self.A)
        self.M = float(self.eigvals[-1]) * 1.000001
        self.m = max(0.0, float(self.eigvals[0])) if self.lambda_2 > 0 else 0.0
        self.n_features = gram.n_features
        self.is_composite = self.lambda_1 > 0
        self.name = name

    def smooth_obj(self, u):
        return 0.5 * float(u @ (self.A @ u)) - float(self.c @ u) + self.gram.half_y_sq

    def smooth_grad(self, u):
        return self.A @ u - self.c

    def nonsmooth_obj(self, u):
        return float(np.sum(self.l1w * np.abs(u))) if self.is_composite else 0.0

    def prox(self, v, step_size):
        if not self.is_composite:
            return v
        return np.sign(v) * np.maximum(np.abs(v) - step_size * self.l1w, 0.0)

    def to_w(self, u):
        return self.s * u

    def to_u(self, w):
        return w / self.s

    def predict_centered(self, X, u):
        return np.asarray(X @ (self.s * u), dtype=np.float64).ravel()


class PrecondHuberModel(RegularizedLinearModel):
    """
    Huber-L2 in u-space. Since the Huber data Hessian is dominated by G,
        M~ = lambda_max(S G S) + lambda_2 max_i s_i^2,   m~ = lambda_2 min_i s_i^2
    are valid (provable) smoothness / strong-convexity constants.
    """

    def __init__(self, huber: HuberL2Model, gram: GramCache, s: np.ndarray):
        self.h = huber
        self.s = np.asarray(s, dtype=np.float64)
        SGS = (self.s[:, None] * gram.G) * self.s[None, :]
        n = gram.n_features
        lmax = float(linalg.eigvalsh(0.5 * (SGS + SGS.T), subset_by_index=[n - 1, n - 1])[0])
        self.M = lmax * 1.000001 + huber.lambda_2 * float(np.max(self.s ** 2))
        self.m = huber.lambda_2 * float(np.min(self.s ** 2))
        self.n_features = n
        self.is_composite = False
        self.name = huber.name + " [Jacobi]"

    def smooth_obj(self, u):
        return self.h.smooth_obj(self.s * u)

    def smooth_grad(self, u):
        return self.s * self.h.smooth_grad(self.s * u)

    def to_u(self, w):
        return w / self.s

    def predict_centered(self, X, u):
        return np.asarray(X @ (self.s * u), dtype=np.float64).ravel()


def block_cholesky_factor(gram: GramCache, lambda_2: float, n_dense: int, n_stores: int = 1115) -> np.ndarray:
    """
    Upper-triangular block-diagonal R with P = R^T R, where
        P = blockdiag( G_dense + l2 I ,  {G_[Store_j, Store_j x Promo, Store_j x Sat] + l2 I}_{j=1..1115} ).
    The dense block carries ~99.99% of the top eigenvector of G (highly correlated lag /
    historical-profile features); the 3x3 blocks fix the per-store scaling.
    """
    G = gram.G
    d = G.shape[0]
    R = np.zeros((d, d))
    R[:n_dense, :n_dense] = linalg.cholesky(G[:n_dense, :n_dense] + lambda_2 * np.eye(n_dense), lower=False)
    for j in range(n_stores):
        idx = [n_dense + j, n_dense + n_stores + j, n_dense + 2 * n_stores + j]
        R[np.ix_(idx, idx)] = linalg.cholesky(G[np.ix_(idx, idx)] + lambda_2 * np.eye(3), lower=False)
    return R


class BlockPrecondRidgeModel(RegularizedLinearModel):
    """
    Ridge in u = R w:  f(u) = 1/2 u^T A u - (R^{-T} b)^T u + c,  A = R^{-T} (G + l2 I) R^{-1}.
    Smooth & strongly convex quadratic -> Part-I Silver theory applies with (M~, m~) = extreme eigenvalues of A.
    (Not used for Lasso / Elastic Net: the l1 term would become non-separable in u.)
    """

    def __init__(self, gram: GramCache, lambda_2: float, n_dense: int):
        self.gram = gram
        self.lambda_2 = float(lambda_2)
        R = block_cholesky_factor(gram, lambda_2, n_dense)
        self.Rinv = linalg.solve_triangular(R, np.eye(R.shape[0]), lower=False)
        H = gram.G + self.lambda_2 * np.eye(gram.n_features)
        A = self.Rinv.T @ H @ self.Rinv
        self.A = 0.5 * (A + A.T)
        self.c = self.Rinv.T @ gram.b
        self.R = R
        ev = linalg.eigvalsh(self.A)
        self.M = float(ev[-1]) * 1.000001
        self.m = float(ev[0])
        self.n_features = gram.n_features
        self.is_composite = False
        self.name = f"Ridge (l2={lambda_2:g}) [Block]"

    def smooth_obj(self, u):
        return 0.5 * float(u @ (self.A @ u)) - float(self.c @ u) + self.gram.half_y_sq

    def smooth_grad(self, u):
        return self.A @ u - self.c

    def to_u(self, w):
        return self.R @ w

    def predict_centered(self, X, u):
        return np.asarray(X @ (self.Rinv @ u), dtype=np.float64).ravel()
