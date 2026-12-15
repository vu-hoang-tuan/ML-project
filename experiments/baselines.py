"""
Forecasting baselines on the SAME leak-free 48-day holdout used by run_experiments.py.

Purpose: put the Silver-optimized regularized linear models into context.
  (a) Naive seasonal forecasts (no learning):
        - Lag-49 same-weekday value
        - Empirical-Bayes (Store, DayOfWeek, Promo) historical mean
  (b) Library linear solvers (exact / coordinate descent) on the same features:
        - scikit-learn Ridge (Cholesky on Gram matrix) -> same optimum as our Ridge
        - scikit-learn Lasso / ElasticNet (coordinate descent)
        - SGDRegressor (stochastic first-order, the usual "big data" alternative)
  Tree ensembles (LightGBM, XGBoost, HistGradientBoosting, RandomForest) are compared
  against the hierarchical model in experiments/hierarchical_forecast.py.

All models predict log1p(Sales) on open rows; closed stores are forced to 0,
and Val RMSPE is the official Kaggle Rossmann metric.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import build_rossmann_dataset  # noqa: E402
from src.metrics import evaluate_predictions  # noqa: E402

warnings.filterwarnings("ignore")


def main():
    from sklearn.linear_model import ElasticNet, Lasso, Ridge, SGDRegressor

    t0 = time.perf_counter()
    out_dir = ROOT / "results" / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = build_rossmann_dataset(ROOT / "rossmann-store-sales", val_days=48, standardize_numeric=True)
    names = ds.feature_names
    idx = {n: i for i, n in enumerate(names)}

    Xtr, ytr = ds.X_train, ds.y_train_centered
    Xva = ds.X_val_open
    rows = []

    def score(label, family, z_centered, fit_sec, note=""):
        z = ds.y_offset + np.asarray(z_centered).ravel()
        _, met = evaluate_predictions(z, ds.val_meta_all, ds.val_sales_all)
        rows.append({"Model": label, "Family": family, "Val_RMSPE": met["RMSPE"], "Val_RMSE": met["RMSE"],
                     "Val_MAE": met["MAE"], "Val_Log_R2": met.get("Log_R2", np.nan), "Fit_sec": fit_sec, "Note": note})
        print(f"  {label:<45} RMSPE={met['RMSPE']:.4f}  R2(log)={met.get('Log_R2', np.nan):.4f}  fit={fit_sec:.1f}s")

    # Dense standardized columns are stored standardized; recover raw log-scale lag from training stats is not
    # needed: we re-read the raw lag via a tiny linear fit (exact affine map) on train rows.
    def raw_feature(col):
        j = idx[col]
        xs_tr = np.asarray(Xtr[:, j].todense()).ravel()
        xs_va = np.asarray(Xva[:, j].todense()).ravel()
        return xs_tr, xs_va

    print("(a) Naive seasonal baselines")
    for col, label in (("Lag_49d", "Naive: same weekday 7 weeks ago (Lag 49)"),
                       ("Hist_StoreDOWPromo_Mean", "Naive: EB mean of (Store, DOW, Promo)")):
        xs_tr, xs_va = raw_feature(col)
        # invert standardization with an exact 1-D affine fit to the target scale (a, b) on train only
        t = time.perf_counter()
        A = np.column_stack([xs_tr, np.ones_like(xs_tr)])
        coef, *_ = np.linalg.lstsq(A, ytr, rcond=None)
        score(label, "Naive", coef[0] * xs_va + coef[1], time.perf_counter() - t, "1-D affine calibration on train")

    print("(b) Library linear solvers on identical 3,432 features")
    N = Xtr.shape[0]
    lib = [
        ("sklearn Ridge (Cholesky, alpha=5e-4)", Ridge(alpha=5e-4 * N, fit_intercept=False, solver="cholesky")),
        ("sklearn Lasso (coord. descent, l1=2e-5)", Lasso(alpha=2e-5, fit_intercept=False, max_iter=1000, tol=1e-5, selection="cyclic")),
        ("sklearn ElasticNet (coord. descent)", ElasticNet(alpha=1.5e-5 + 5e-4, l1_ratio=1.5e-5 / (1.5e-5 + 5e-4),
                                                          fit_intercept=False, max_iter=1000, tol=1e-5)),
        ("SGDRegressor (squared loss, l2, 5 epochs)", SGDRegressor(penalty="l2", alpha=5e-4, fit_intercept=False,
                                                                     max_iter=5, tol=None, learning_rate="invscaling",
                                                                     eta0=0.01, random_state=0)),
    ]
    for label, est in lib:
        t = time.perf_counter()
        est.fit(Xtr, ytr)
        fs = time.perf_counter() - t
        score(label, "Linear (library)", est.predict(Xva), fs)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "baselines_summary.csv", index=False)
    print(f"Done in {time.perf_counter() - t0:.1f}s -> {out_dir / 'baselines_summary.csv'}")


if __name__ == "__main__":
    main()
