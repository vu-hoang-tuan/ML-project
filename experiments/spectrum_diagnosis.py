"""
Spectral diagnosis: WHERE does kappa ~ 20,000 come from, and which fixed
(precomputed) linear preconditioner actually reduces it?

Prints, for Ridge (lambda_2 = 5e-4):
  - kappa without preconditioning
  - kappa after Jacobi (diagonal) scaling
  - kappa after block preconditioning:
        P = blockdiag( G_dense + l2 I ,  per-store 3x3 blocks [Store, Store x Promo, Store x Sat] + l2 I )
  - contribution of top eigenvector (which feature group dominates L_max)
Saves results/preconditioning/spectrum.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import build_rossmann_dataset  # noqa: E402
from src.models import GramCache  # noqa: E402
from src.preconditioning import block_cholesky_factor, jacobi_scaling  # noqa: E402


def main():
    ds = build_rossmann_dataset(ROOT / "rossmann-store-sales", val_days=48, standardize_numeric=True)
    gram = GramCache.from_data(ds.X_train, ds.y_train_centered)
    G, n_dense = gram.G, ds.n_dense_features
    names = np.array(ds.feature_names)
    rows = []
    for l2 in (5e-4, 2e-3):
        H = G + l2 * np.eye(G.shape[0])
        ev, V = linalg.eigh(H)
        top = V[:, -1] ** 2
        grp_dense = top[:n_dense].sum()
        top_feats = ", ".join(names[np.argsort(-top)[:6]])
        rows.append({"lambda_2": l2, "Preconditioner": "none", "M": ev[-1], "m": ev[0], "kappa": ev[-1] / ev[0],
                     "TopEigvec_DenseShare": grp_dense, "TopEigvec_Features": top_feats})
        s = jacobi_scaling(gram, l2)
        evj = linalg.eigvalsh((s[:, None] * H) * s[None, :])
        rows.append({"lambda_2": l2, "Preconditioner": "jacobi", "M": evj[-1], "m": evj[0], "kappa": evj[-1] / evj[0]})
        R = block_cholesky_factor(gram, l2, n_dense)
        Rinv = linalg.solve_triangular(R, np.eye(R.shape[0]), lower=False)
        Hb = Rinv.T @ H @ Rinv
        evb = linalg.eigvalsh(0.5 * (Hb + Hb.T))
        rows.append({"lambda_2": l2, "Preconditioner": "block (dense + per-store 3x3)", "M": evb[-1], "m": evb[0],
                     "kappa": evb[-1] / evb[0]})
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "preconditioning"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "spectrum.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 90):
        print(df)


if __name__ == "__main__":
    main()
