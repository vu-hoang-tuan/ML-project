"""
Forecasting evaluation metrics for Rossmann Store Sales.
"""

from __future__ import annotations
import numpy as np


def rmspe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Official Rossmann Kaggle metric: Root Mean Square Percentage Error.
    Ignores observations where y_true == 0 (closed stores / zero-sale days).
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = y_true > 0
    if not np.any(mask):
        return 0.0
    pct_err = (y_true[mask] - y_pred[mask]) / y_true[mask]
    return float(np.sqrt(np.mean(pct_err ** 2)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(y_true - y_pred)))


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R^2."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def evaluate_predictions(
    z_pred_open: np.ndarray,
    df_meta,
    y_true_sales: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Convert log1p(Sales) predictions on open rows into actual Sales,
    enforcing Sales = 0 whenever Open == 0.
    """
    open_flag = np.asarray(df_meta["Open"].values, dtype=np.float64) > 0.5
    sales_pred = np.zeros(len(df_meta), dtype=np.float64)
    sales_pred[open_flag] = np.expm1(np.clip(z_pred_open, 0.0, 14.0))

    metrics: dict[str, float] = {}
    if y_true_sales is not None:
        y_true_sales = np.asarray(y_true_sales, dtype=np.float64)
        metrics["RMSPE"] = rmspe(y_true_sales, sales_pred)
        metrics["RMSE"] = rmse(y_true_sales, sales_pred)
        metrics["MAE"] = mae(y_true_sales, sales_pred)
        open_pos = (y_true_sales > 0) & open_flag
        if np.any(open_pos):
            z_true = np.log1p(y_true_sales[open_pos])
            z_hat = np.log1p(sales_pred[open_pos])
            metrics["Log_RMSE"] = rmse(z_true, z_hat)
            metrics["Log_R2"] = r2_score_np(z_true, z_hat)
    return sales_pred, metrics
