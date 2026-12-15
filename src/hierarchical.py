"""
Hierarchical (store-level) regularized linear model with a structured Gram matrix.

Prediction for a row i of store s(i):

    y_hat_i = x_i^T w_g  +  z_i^T W[s(i)]

x_i : global features (dense block, p columns, shared by all stores)
z_i : local features (k columns) whose coefficients W[s] are learned per store
W[s]: store-specific coefficients, shrunk towards 0 (i.e. towards the global model)

Objective (Ridge):
    f(w) = 1/(2N) ||X w - y||^2 + lam_g/2 ||w_g||^2 + lam_s/2 sum_s ||W[s]||^2

Every row belongs to exactly one store, so the store-store block of the Gram matrix
G = X^T X / N is block diagonal (S blocks of size k x k). G is therefore stored as
    G_gg (p x p),  G_gs (S x p x k),  G_ss (S x k x k)
which takes O(S p k) memory instead of O((p + S k)^2) and gives O(S p k) mat-vecs.
The same structure gives an exact solver (Schur complement) and the block
preconditioner P = blockdiag(G_gg + lam_g I, G_ss[s] + lam_s I).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh


def _group_slices(store: np.ndarray, n_stores: int):
    order = np.argsort(store, kind="stable")
    counts = np.bincount(store, minlength=n_stores)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return order, starts, counts


@dataclass
class HierGram:
    G_gg: np.ndarray
    G_gs: np.ndarray
    G_ss: np.ndarray
    b_g: np.ndarray
    b_s: np.ndarray
    yy: float

    @property
    def p(self) -> int:
        return self.G_gg.shape[0]

    @property
    def S(self) -> int:
        return self.G_ss.shape[0]

    @property
    def k(self) -> int:
        return self.G_ss.shape[1]

    @property
    def dim(self) -> int:
        return self.p + self.S * self.k

    @classmethod
    def from_data(cls, Xg: np.ndarray, L: np.ndarray, store: np.ndarray, y: np.ndarray, n_stores: int = 1115,
                  weights: np.ndarray | None = None, chunk: int = 100_000):
        """
        Build the structured Gram matrix of the weighted least-squares problem
        sum_i c_i (x_i^T w_g + z_i^T W[s(i)] - y_i)^2 / N. Inputs may be float32;
        all products are accumulated in float64, chunk by chunk, without copying Xg.
        """
        n, p = Xg.shape
        k = L.shape[1]
        c = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
        G_gg = np.zeros((p, p)); b_g = np.zeros(p)
        for a in range(0, n, chunk):
            Xc = np.asarray(Xg[a:a + chunk], dtype=np.float64)
            cw = c[a:a + chunk]
            G_gg += Xc.T @ (Xc * cw[:, None])
            b_g += Xc.T @ (cw * y[a:a + chunk])
        order, starts, counts = _group_slices(store, n_stores)
        G_gs = np.zeros((n_stores, p, k))
        G_ss = np.zeros((n_stores, k, k))
        b_s = np.zeros((n_stores, k))
        for s in range(n_stores):
            if counts[s] == 0:
                continue
            idx = order[starts[s]:starts[s] + counts[s]]
            Ls = np.asarray(L[idx], dtype=np.float64)
            Lw = Ls * c[idx][:, None]
            G_gs[s] = np.asarray(Xg[idx], dtype=np.float64).T @ Lw
            G_ss[s] = Ls.T @ Lw
            b_s[s] = Lw.T @ y[idx]
        return cls(G_gg=G_gg / n, G_gs=G_gs / n, G_ss=G_ss / n, b_g=b_g / n, b_s=b_s / n,
                   yy=float(c @ (y * y)) / n)

    # ---- vector layout: w = [w_g (p), vec(W) (S*k)] ----
    def split(self, w: np.ndarray):
        return w[: self.p], w[self.p:].reshape(self.S, self.k)

    def join(self, wg: np.ndarray, W: np.ndarray) -> np.ndarray:
        return np.concatenate([wg, W.ravel()])

    def gram_matvec(self, w: np.ndarray) -> np.ndarray:
        wg, W = self.split(w)
        out_g = self.G_gg @ wg + np.einsum("spk,sk->p", self.G_gs, W)
        out_s = np.einsum("spk,p->sk", self.G_gs, wg) + np.einsum("skl,sl->sk", self.G_ss, W)
        return self.join(out_g, out_s)

    def b(self) -> np.ndarray:
        return self.join(self.b_g, self.b_s)

    def reg_vector(self, lam_g: float, lam_s) -> np.ndarray:
        """lam_s: scalar or length-k vector (one penalty per local feature)."""
        lam_s = np.broadcast_to(np.asarray(lam_s, dtype=np.float64), (self.k,))
        return np.concatenate([np.full(self.p, lam_g), np.tile(lam_s, self.S)])


class HierRidge:
    """Smooth quadratic model f(w) = 1/2 w^T (G + Lam) w - b^T w + yy/2 on a HierGram."""

    def __init__(self, gram: HierGram, lam_g: float, lam_s):
        self.g = gram
        self.lam_g = lam_g
        self.lam_s = np.broadcast_to(np.asarray(lam_s, dtype=np.float64), (gram.k,)).copy()
        self.lam = gram.reg_vector(lam_g, lam_s)
        self._b = gram.b()
        self.dim = gram.dim

    def hess_matvec(self, w):
        return self.g.gram_matvec(w) + self.lam * w

    def grad(self, w):
        return self.hess_matvec(w) - self._b

    def objective(self, w):
        return 0.5 * w @ self.hess_matvec(w) - self._b @ w + 0.5 * self.g.yy

    def solve_exact(self) -> np.ndarray:
        """Exact minimizer via the Schur complement on the global block."""
        g = self.g
        A = g.G_ss + np.diag(self.lam_s)[None]
        Ainv_b = np.linalg.solve(A, g.b_s[..., None])[..., 0]                      # S x k
        Ainv_Gsg = np.linalg.solve(A, np.transpose(g.G_gs, (0, 2, 1)))              # S x k x p
        schur = g.G_gg + self.lam_g * np.eye(g.p) - np.einsum("spk,skq->pq", g.G_gs, Ainv_Gsg)
        rhs = g.b_g - np.einsum("spk,sk->p", g.G_gs, Ainv_b)
        wg = np.linalg.solve(schur, rhs)
        W = Ainv_b - np.einsum("skp,p->sk", Ainv_Gsg, wg)
        return g.join(wg, W)


class BlockPrecond:
    """
    Block preconditioner P = blockdiag(G_gg + lam_g I, G_ss[s] + lam_s I) = R^T R.
    GD runs on u = R w; the u-problem has Hessian A = R^{-T} H R^{-1}.
    """

    def __init__(self, model: HierRidge):
        g = model.g
        self.g = g
        Rg = np.linalg.cholesky(g.G_gg + model.lam_g * np.eye(g.p)).T            # upper
        Rs = np.transpose(np.linalg.cholesky(g.G_ss + np.diag(model.lam_s)[None]), (0, 2, 1))
        self.Rg, self.Rs = Rg, Rs
        self.Rg_inv = np.linalg.inv(Rg)
        self.Rs_inv = np.linalg.inv(Rs)

    def to_w(self, u):
        ug, U = self.g.split(u)
        return self.g.join(self.Rg_inv @ ug, np.einsum("skl,sl->sk", self.Rs_inv, U))

    def apply_RinvT(self, v):
        vg, V = self.g.split(v)
        return self.g.join(self.Rg_inv.T @ vg, np.einsum("slk,sl->sk", self.Rs_inv, V))


class PrecondModel:
    """u-space view of a smooth model (HierRidge or HierHuber) under BlockPrecond."""

    def __init__(self, model, pc: BlockPrecond):
        self.model, self.pc, self.dim = model, pc, model.dim

    def grad(self, u):
        return self.pc.apply_RinvT(self.model.grad(self.pc.to_w(u)))

    def objective(self, u):
        return self.model.objective(self.pc.to_w(u))

    def hess_matvec_ridge(self, u):
        return self.pc.apply_RinvT(self.model.hess_matvec(self.pc.to_w(u)))

    def extreme_eigs(self, tol: float = 1e-6) -> tuple[float, float]:
        mv = self.hess_matvec_ridge
        op = LinearOperator((self.dim, self.dim), matvec=mv, dtype=np.float64)
        M = float(eigsh(op, k=1, which="LA", tol=tol, return_eigenvectors=False)[0])
        shifted = LinearOperator((self.dim, self.dim), matvec=lambda v: M * v - mv(v), dtype=np.float64)
        m = M - float(eigsh(shifted, k=1, which="LA", tol=tol, return_eigenvectors=False, maxiter=20000)[0])
        return M, m


def predict(p: int, w: np.ndarray, Xg: np.ndarray, L: np.ndarray, store: np.ndarray, k: int,
            chunk: int = 100_000) -> np.ndarray:
    """y_hat = Xg w_g + rowwise <L_i, W[store_i]>, computed chunk by chunk (Xg may be float32)."""
    wg, W = w[:p], w[p:].reshape(-1, k)
    out = np.empty(len(store))
    for a in range(0, len(store), chunk):
        sl = slice(a, a + chunk)
        out[sl] = np.asarray(Xg[sl], dtype=np.float64) @ wg + np.einsum("ik,ik->i", np.asarray(L[sl], dtype=np.float64), W[store[sl]])
    return out


class GDView:
    """Adapter exposing a smooth objective to src.optimizers (run_precomputed_gd / run_momentum_baseline)."""

    is_composite = False

    def __init__(self, objective, grad, dim, M, m, name):
        self.objective, self.smooth_grad = objective, grad
        self.n_features, self.M, self.m, self.name = dim, M, m, name
        self.kappa = M / m if m > 0 else float("inf")

    def grad_mapping_norm(self, w):
        return float(np.linalg.norm(self.smooth_grad(w)))
