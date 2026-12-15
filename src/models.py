"""
Regularized Linear Models for Retail Demand Forecasting.

Covers the four canonical convex optimization regimes studied in the Silver
Stepsize literature:
1. RidgeModel      : Smooth & strongly convex quadratic (Paper I baseline)
2. LassoModel      : Composite smooth convex + non-smooth l1 (Paper III, Theorem 1)
3. ElasticNetModel : Composite smooth strongly convex + non-smooth l1 (Paper III, Corollary 2)
4. HuberL2Model    : Non-quadratic smooth & strongly convex (Paper I & II; robust to retail outliers)
"""

from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from scipy import linalg, optimize, sparse


@dataclass
class GramCache:
    """
    Exact full-batch sufficient statistics G = (1/N) X^T X and b = (1/N) X^T y.
    When N >> d (e.g., N ~ 800,000 rows, d ~ 3,432 features), G @ w - b computes
    the exact full-batch gradient (1/N) X^T (X w - y) ~80x faster than two sparse
    passes over X, while also giving the exact full eigenvalue spectrum of H_0.
    """
    G: np.ndarray
    b: np.ndarray
    half_y_sq: float
    eigvals: np.ndarray
    L_data: float
    mu_data: float
    n_features: int
    build_time_sec: float

    @classmethod
    def from_data(
        cls,
        X: sparse.spmatrix | np.ndarray,
        y: np.ndarray,
        safety_factor: float = 1.000001,
    ) -> "GramCache":
        t0 = time.perf_counter()
        n_samples, n_features = X.shape
        y = np.asarray(y, dtype=np.float64)

        if sparse.issparse(X):
            G_raw = (X.T @ X).toarray() / float(n_samples)
        else:
            G_raw = (X.T @ X) / float(n_samples)

        G = 0.5 * (G_raw + G_raw.T)
        b = np.asarray(X.T @ y, dtype=np.float64).ravel() / float(n_samples)
        half_y_sq = float(np.dot(y, y)) / (2.0 * float(n_samples))

        eigvals = linalg.eigvalsh(G)
        L_data = float(eigvals[-1]) * safety_factor
        mu_data = max(0.0, float(eigvals[0]))

        return cls(
            G=G,
            b=b,
            half_y_sq=half_y_sq,
            eigvals=eigvals,
            L_data=L_data,
            mu_data=mu_data,
            n_features=n_features,
            build_time_sec=time.perf_counter() - t0,
        )


def soft_threshold(u: np.ndarray, thresh: float) -> np.ndarray:
    """Proximal operator of thresh * ||w||_1: sign(u) * max(|u| - thresh, 0)."""
    if thresh <= 0.0:
        return u.copy()
    return np.sign(u) * np.maximum(np.abs(u) - thresh, 0.0)


class RegularizedLinearModel:
    """Abstract base interface for smooth and composite regularized linear models."""
    name: str
    n_features: int
    M: float
    m: float
    is_composite: bool

    @property
    def kappa(self) -> float:
        return (self.M / self.m) if self.m > 0.0 else float("inf")

    def smooth_obj(self, w: np.ndarray) -> float:
        raise NotImplementedError

    def smooth_grad(self, w: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def nonsmooth_obj(self, w: np.ndarray) -> float:
        return 0.0

    def objective(self, w: np.ndarray) -> float:
        return self.smooth_obj(w) + self.nonsmooth_obj(w)

    def prox(self, u: np.ndarray, step_size: float) -> np.ndarray:
        return u

    def grad_mapping_norm(self, w: np.ndarray) -> float:
        g = self.smooth_grad(w)
        if not self.is_composite:
            return float(np.linalg.norm(g))
        step = 1.0 / self.M
        w_prox = self.prox(w - step * g, step)
        return float(self.M * np.linalg.norm(w - w_prox))

    def predict_centered(self, X: sparse.spmatrix | np.ndarray, w: np.ndarray) -> np.ndarray:
        return np.asarray(X @ w, dtype=np.float64).ravel()


class RidgeModel(RegularizedLinearModel):
    """
    f(w) = 1/(2N) ||X w - y||_2^2 + (lambda_2 / 2) ||w||_2^2.
    M-smooth and m-strongly convex quadratic objective.
    """

    def __init__(self, gram: GramCache, lambda_2: float):
        if lambda_2 <= 0.0:
            raise ValueError("RidgeModel requires lambda_2 > 0")
        self.gram = gram
        self.lambda_2 = float(lambda_2)
        self.name = f"Ridge (l2={lambda_2:g})"
        self.n_features = gram.n_features
        self.M = gram.L_data + self.lambda_2
        self.m = gram.mu_data + self.lambda_2
        self.is_composite = False

    def smooth_obj(self, w: np.ndarray) -> float:
        gw = self.gram.G @ w
        quad = 0.5 * float(np.dot(w, gw)) - float(np.dot(self.gram.b, w)) + self.gram.half_y_sq
        reg = 0.5 * self.lambda_2 * float(np.dot(w, w))
        return quad + reg

    def smooth_grad(self, w: np.ndarray) -> np.ndarray:
        return (self.gram.G @ w) - self.gram.b + self.lambda_2 * w

    def exact_minimizer(self) -> np.ndarray:
        A = self.gram.G.copy()
        A[np.diag_indices_from(A)] += self.lambda_2
        return linalg.solve(A, self.gram.b, assume_a="pos")

    def exact_suboptimality(self, w: np.ndarray, w_star: np.ndarray) -> float:
        """Cancellation-free quadratic suboptimality 0.5 * (w - w*)^T (G + l2 I) (w - w*)."""
        diff = w - w_star
        h_diff = (self.gram.G @ diff) + self.lambda_2 * diff
        return max(0.0, 0.5 * float(np.dot(diff, h_diff)))


class LassoModel(RegularizedLinearModel):
    """
    F(w) = 1/(2N) ||X w - y||_2^2 + lambda_1 ||w||_1.
    Composite smooth (non-strongly) convex + l1 regularizer (Bok & Altschuler 2025, Thm 1).
    """

    def __init__(self, gram: GramCache, lambda_1: float):
        if lambda_1 <= 0.0:
            raise ValueError("LassoModel requires lambda_1 > 0")
        self.gram = gram
        self.lambda_1 = float(lambda_1)
        self.name = f"Lasso (l1={lambda_1:g})"
        self.n_features = gram.n_features
        self.M = gram.L_data
        self.m = 0.0
        self.is_composite = True

    def smooth_obj(self, w: np.ndarray) -> float:
        gw = self.gram.G @ w
        return 0.5 * float(np.dot(w, gw)) - float(np.dot(self.gram.b, w)) + self.gram.half_y_sq

    def smooth_grad(self, w: np.ndarray) -> np.ndarray:
        return (self.gram.G @ w) - self.gram.b

    def nonsmooth_obj(self, w: np.ndarray) -> float:
        return self.lambda_1 * float(np.sum(np.abs(w)))

    def prox(self, u: np.ndarray, step_size: float) -> np.ndarray:
        return soft_threshold(u, step_size * self.lambda_1)

    def reference_minimizer(self, max_iter: int = 6000, tol: float = 1e-12) -> np.ndarray:
        """High-precision FISTA with adaptive gradient restart (O'Donoghue & Candes 2015)."""
        w = np.zeros(self.n_features, dtype=np.float64)
        y_aux = w.copy()
        t_k = 1.0
        step = 1.0 / self.M
        for it in range(max_iter):
            g = self.smooth_grad(y_aux)
            w_next = self.prox(y_aux - step * g, step)
            diff = w_next - w
            # Adaptive restart check: <y_aux - w_next, w_next - w> > 0
            if np.dot(y_aux - w_next, diff) > 0.0:
                t_k = 1.0
                y_aux = w_next.copy()
            else:
                t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_k * t_k))
                y_aux = w_next + ((t_k - 1.0) / t_next) * diff
                t_k = t_next
            w = w_next
            if (it + 1) % 100 == 0 and self.grad_mapping_norm(w) <= tol:
                break
        return w


class ElasticNetModel(RegularizedLinearModel):
    """
    F(w) = 1/(2N) ||X w - y||_2^2 + (lambda_2 / 2) ||w||_2^2 + lambda_1 ||w||_1.
    Composite smooth & m-strongly convex + l1 regularizer (Bok & Altschuler 2025, Cor 2).
    """

    def __init__(self, gram: GramCache, lambda_1: float, lambda_2: float):
        if lambda_1 <= 0.0 or lambda_2 <= 0.0:
            raise ValueError("ElasticNetModel requires lambda_1 > 0 and lambda_2 > 0")
        self.gram = gram
        self.lambda_1 = float(lambda_1)
        self.lambda_2 = float(lambda_2)
        self.name = f"ElasticNet (l1={lambda_1:g}, l2={lambda_2:g})"
        self.n_features = gram.n_features
        self.M = gram.L_data + self.lambda_2
        self.m = gram.mu_data + self.lambda_2
        self.is_composite = True

    def smooth_obj(self, w: np.ndarray) -> float:
        gw = self.gram.G @ w
        quad = 0.5 * float(np.dot(w, gw)) - float(np.dot(self.gram.b, w)) + self.gram.half_y_sq
        reg2 = 0.5 * self.lambda_2 * float(np.dot(w, w))
        return quad + reg2

    def smooth_grad(self, w: np.ndarray) -> np.ndarray:
        return (self.gram.G @ w) - self.gram.b + self.lambda_2 * w

    def nonsmooth_obj(self, w: np.ndarray) -> float:
        return self.lambda_1 * float(np.sum(np.abs(w)))

    def prox(self, u: np.ndarray, step_size: float) -> np.ndarray:
        return soft_threshold(u, step_size * self.lambda_1)

    def reference_minimizer(self, max_iter: int = 5000, tol: float = 1e-13) -> np.ndarray:
        """High-precision V-FISTA with adaptive gradient restart."""
        w = np.zeros(self.n_features, dtype=np.float64)
        y_aux = w.copy()
        step = 1.0 / self.M
        sqrt_k = np.sqrt(self.kappa)
        beta = (sqrt_k - 1.0) / (sqrt_k + 1.0)
        for it in range(max_iter):
            g = self.smooth_grad(y_aux)
            w_next = self.prox(y_aux - step * g, step)
            diff = w_next - w
            if np.dot(y_aux - w_next, diff) > 0.0:
                y_aux = w_next.copy()
            else:
                y_aux = w_next + beta * diff
            w = w_next
            if (it + 1) % 50 == 0 and self.grad_mapping_norm(w) <= tol:
                break
        return w


class HuberL2Model(RegularizedLinearModel):
    """
    f(w) = (1/N) sum_{i=1}^N ell_delta(x_i^T w - y_i) + (lambda_2 / 2) ||w||_2^2,
    where ell_delta(r) = 0.5 * r^2 if |r| <= delta else delta * (|r| - 0.5 * delta).

    Crucial theoretical role:
    - Piecewise-quadratic smooth & m-strongly convex objective (m = lambda_2, M = L_data + lambda_2).
    - Directly corresponds to the non-quadratic Huber/piecewise-quadratic family that
      separates general smooth convex optimization from quadratics (Altschuler & Parrilo 2023a, §2.2.3).
    - Robust to extreme retail sales shocks (store renovations, clearance spikes).
    """

    def __init__(
        self,
        X: sparse.spmatrix | np.ndarray,
        y: np.ndarray,
        lambda_2: float,
        L_data: float,
        delta: float = 0.20,
    ):
        if lambda_2 <= 0.0 or delta <= 0.0:
            raise ValueError("HuberL2Model requires lambda_2 > 0 and delta > 0")
        self.X = X
        self.X_T = X.T.tocsr() if sparse.issparse(X) else X.T
        self.y = np.asarray(y, dtype=np.float64)
        self.n_samples, self.n_features = X.shape
        self.lambda_2 = float(lambda_2)
        self.delta = float(delta)
        self.name = f"Huber-L2 (delta={delta:g}, l2={lambda_2:g})"
        self.M = float(L_data) + self.lambda_2
        self.m = self.lambda_2
        self.is_composite = False

    def smooth_obj(self, w: np.ndarray) -> float:
        r = (self.X @ w) - self.y
        abs_r = np.abs(r)
        quad_mask = abs_r <= self.delta
        loss_vec = np.where(
            quad_mask,
            0.5 * (r * r),
            self.delta * (abs_r - 0.5 * self.delta),
        )
        data_loss = float(np.mean(loss_vec))
        reg = 0.5 * self.lambda_2 * float(np.dot(w, w))
        return data_loss + reg

    def smooth_grad(self, w: np.ndarray) -> np.ndarray:
        r = (self.X @ w) - self.y
        clipped = np.clip(r, -self.delta, self.delta)
        grad_data = np.asarray(self.X_T @ clipped, dtype=np.float64).ravel() / float(self.n_samples)
        return grad_data + self.lambda_2 * w

    def obj_and_grad(self, w: np.ndarray) -> tuple[float, np.ndarray]:
        """Single-pass evaluation of objective and gradient for L-BFGS-B reference solver."""
        r = (self.X @ w) - self.y
        abs_r = np.abs(r)
        loss_vec = np.where(
            abs_r <= self.delta,
            0.5 * (r * r),
            self.delta * (abs_r - 0.5 * self.delta),
        )
        obj = float(np.mean(loss_vec)) + 0.5 * self.lambda_2 * float(np.dot(w, w))
        clipped = np.clip(r, -self.delta, self.delta)
        grad = (
            np.asarray(self.X_T @ clipped, dtype=np.float64).ravel() / float(self.n_samples)
            + self.lambda_2 * w
        )
        return obj, grad

    def reference_minimizer(self, max_iter: int = 600, gtol: float = 1e-12) -> np.ndarray:
        w0 = np.zeros(self.n_features, dtype=np.float64)
        res = optimize.minimize(
            fun=self.obj_and_grad,
            x0=w0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": max_iter, "gtol": gtol, "ftol": 0.0, "maxcor": 20},
        )
        return np.asarray(res.x, dtype=np.float64)
