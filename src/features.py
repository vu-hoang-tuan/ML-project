"""
Leak-free Rossmann Store Sales feature engineering pipeline.

Constructs a high-dimensional sparse CSR design matrix combining:
1. Exact calendar-aligned multi-week sales lags (49, 56, 63, 84, 364 days — all >= 49 days
   so they are 100% observed across the entire 48-day validation and Kaggle test horizons).
2. Historical store & (Store, DayOfWeek, Promo) empirical-Bayes target profiles fit strictly
   on the training split (Date <= cutoff_date).
3. Calendar lead/lag dynamics (pent-up demand after Sunday/Holiday closures, pre-holiday
   shopping rush, Promo streak day, adjacent-week promo cannibalization).
4. Annual Fourier seasonality harmonics, payday indicators, competition tenure, and Promo2 status.
5. Sparse One-Hot Store fixed effects (1,115 stores) + Store x Promo & Store x Weekend interactions,
   creating a realistic multiscale eigenvalue spectrum (high condition number kappa) ideal for
   benchmarking precomputed stepsize schedules.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse


MONTH_ABBR = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}


@dataclass
class RossmannDataset:
    """Container for train, validation (48-day holdout), and Kaggle test splits."""
    X_train: sparse.csr_matrix
    y_train_centered: np.ndarray
    y_offset: float
    train_meta: pd.DataFrame

    X_val_open: sparse.csr_matrix
    val_sales_all: np.ndarray
    val_meta_all: pd.DataFrame

    X_test_open: sparse.csr_matrix
    test_meta_all: pd.DataFrame

    feature_names: list[str]
    n_dense_features: int
    cutoff_date: pd.Timestamp

    # Per-store ("local") design used by the hierarchical model: row i of L_* holds the
    # features whose coefficients are learned separately for store store_*[i] (0-based).
    local_names: list[str] | None = None
    E_names: list[str] | None = None
    E_train: np.ndarray | None = None
    E_val_open: np.ndarray | None = None
    E_test_open: np.ndarray | None = None
    L_train: np.ndarray | None = None
    L_val_open: np.ndarray | None = None
    L_test_open: np.ndarray | None = None
    store_train: np.ndarray | None = None
    store_val_open: np.ndarray | None = None
    store_test_open: np.ndarray | None = None


def _compute_promo2_active(df: pd.DataFrame) -> np.ndarray:
    """Vectorized check for whether continuous promotion Promo2 is active on Date."""
    promo2 = df["Promo2"].fillna(0).values.astype(np.int32)
    p_year = df["Promo2SinceYear"].fillna(9999).values.astype(np.int32)
    p_week = df["Promo2SinceWeek"].fillna(99).values.astype(np.int32)
    year = df["Year"].values.astype(np.int32)
    week = df["WeekOfYear"].values.astype(np.int32)
    month = df["Month"].values.astype(np.int32)
    intervals = df["PromoInterval"].fillna("").astype(str).to_numpy(dtype="U16")

    started = (promo2 == 1) & ((year > p_year) | ((year == p_year) & (week >= p_week)))
    active = np.zeros(len(df), dtype=np.float64)
    for m_num, m_str in MONTH_ABBR.items():
        in_month = started & (month == m_num)
        if np.any(in_month):
            has_str = np.char.find(intervals[in_month], m_str) >= 0
            idx = np.flatnonzero(in_month)[has_str]
            active[idx] = 1.0
    return active


def _closure_runs(open_grid: np.ndarray):
    """Per (day, store): days since the last reopening, length of that closed run,
    length of the closed run starting tomorrow, and days until the next closure."""
    n_days, n_st = open_grid.shape
    closed = open_grid < 0.5
    since_reopen = np.full((n_days, n_st), 99.0)
    last_run_grid = np.zeros((n_days, n_st))
    last_run = np.zeros(n_st)
    cur = np.zeros(n_st)
    since = np.full(n_st, 99.0)
    for d in range(n_days):
        reopened = (~closed[d]) & (cur > 0)
        last_run = np.where(reopened, cur, last_run)
        last_run_grid[d] = last_run
        since = np.where(reopened, 0.0, since + 1)
        since_reopen[d] = np.where(closed[d], 99.0, since)
        cur = np.where(closed[d], cur + 1, 0.0)
    run_after = np.zeros((n_days, n_st))
    until = np.full((n_days, n_st), 99.0)
    cur = np.zeros(n_st)
    u = np.full(n_st, 99.0)
    nxt = np.zeros(n_st)
    for d in range(n_days - 1, -1, -1):
        run_after[d] = np.where(closed[d], 0.0, nxt)
        until[d] = np.where(closed[d], 99.0, u)
        nxt = np.where(closed[d], cur + 1, nxt)
        u = np.where(closed[d], 1.0, u + 1)
        cur = np.where(closed[d], cur + 1, 0.0)
    return since_reopen, last_run_grid, run_after, until


def _extended_global_features(full, open_grid, d_idx, s_idx, n_days, binary_cols, X_num, num_idx, fit_mask):
    since_reopen, last_run, run_after, until = _closure_runs(open_grid)
    sr = since_reopen[d_idx, s_idx]
    lr = last_run[d_idx, s_idx]
    un = until[d_idx, s_idx]
    E: dict[str, np.ndarray] = {}
    for d_ in (1, 2, 3):
        E[f"Reopen_d{d_}_after_2plus"] = ((sr == d_ - 1) & (lr >= 2)).astype(np.float64)
    E["Reopen_d1to3_after_5plus"] = ((sr <= 2) & (lr >= 5)).astype(np.float64)
    E["Reopen_d4to14_after_5plus"] = ((sr >= 3) & (sr <= 13) & (lr >= 5)).astype(np.float64)
    E["Reopen_d15to60_after_30plus"] = ((sr >= 14) & (sr <= 59) & (lr >= 30)).astype(np.float64)
    # length of the next closed run, read at the first closed day (un days ahead)
    tgt = np.minimum(d_idx + un.astype(np.int64), n_days - 1)
    nxt_run = np.where(un < 99, run_after[np.maximum(tgt - 1, 0), s_idx], 0.0)
    for d_ in (1, 2):
        E[f"PreClosure_d{d_}_2plus"] = ((un == d_) & (nxt_run >= 2)).astype(np.float64)
    E["PreClosure_d1to7_5plus"] = ((un <= 7) & (nxt_run >= 5)).astype(np.float64)
    dow = full["DayOfWeek"].values
    month = full["Month"].values
    D = {d_: (dow == d_).astype(np.float64) for d_ in range(1, 8)}
    for name in ("Promo", "SchoolHoliday", "Payday_Start", "Payday_End", "WasClosed_Yesterday", "Closed_Tomorrow", "Promo2_Active"):
        for d_ in range(1, 8):
            E[f"{name}_x_DOW_{d_}"] = binary_cols[name] * D[d_]
    for m_num in range(1, 13):
        Mm = (month == m_num).astype(np.float64)
        E[f"Promo_x_Month_{m_num}"] = binary_cols["Promo"] * Mm
        for d_ in range(1, 8):
            E[f"Month_{m_num}_x_DOW_{d_}"] = Mm * D[d_]
        for st in ("a", "b", "c", "d"):
            E[f"StoreType_{st}_x_Month_{m_num}"] = binary_cols[f"StoreType_{st}"] * Mm
    for st in ("a", "b", "c", "d"):
        for d_ in range(1, 8):
            E[f"StoreType_{st}_x_DOW_{d_}"] = binary_cols[f"StoreType_{st}"] * D[d_]
            E[f"StoreType_{st}_x_Promo_x_DOW_{d_}"] = binary_cols[f"StoreType_{st}_x_Promo"] * D[d_]
    for a_ in ("a", "b", "c"):
        for d_ in range(1, 8):
            E[f"Assortment_{a_}_x_DOW_{d_}"] = binary_cols[f"Assortment_{a_}"] * D[d_]
    for name in ("Lag_4wk_Mean", "Hist_StoreDOWPromo_Mean", "Lag_YoY_49_364", "Lag_Momentum_49_84",
                 "Log_CompetitionDistance", "Log_CompetitionTenure", "Hist_Store_PromoLift"):
        v = X_num[:, num_idx[name]]
        for q in (0.1, 0.3, 0.5, 0.7, 0.9):
            knot = float(np.quantile(v[fit_mask], q))
            E[f"{name}_hinge_q{int(q * 100)}"] = np.maximum(0.0, v - knot)
    return E


def _origin_features(full, log_sales_grid, d_idx, s_idx, fallback, fit_mask, cutoff_idx, origin_test_idx, horizon=48, seed=0):
    """
    Forecast-origin features for direct multi-horizon forecasting.

    A row on day d forecast h days ahead may use every sale up to the origin o = d - h.
    Validation rows: o = cutoff. Test rows: o = last observed day. Training rows get a
    random horizon h ~ U{1..horizon}, so the training distribution matches deployment
    and no sale after o is used.
    """
    split = full["Split"].values
    h = np.ones(len(full), dtype=np.int64)
    rng = np.random.default_rng(seed)
    tr = split == "train"
    h[tr] = rng.integers(1, horizon + 1, size=int(tr.sum()))
    va = split == "val"
    h[va] = d_idx[va] - cutoff_idx
    te = split == "test"
    h[te] = d_idx[te] - origin_test_idx
    h = np.clip(h, 1, None)
    origin = d_idx - h
    vals = np.nan_to_num(log_sales_grid, nan=0.0)
    cnt = (~np.isnan(log_sales_grid)).astype(np.float64)
    cs = np.vstack([np.zeros((1, vals.shape[1])), np.cumsum(vals, axis=0)])
    cn = np.vstack([np.zeros((1, vals.shape[1])), np.cumsum(cnt, axis=0)])

    def window_mean(width):
        hi = np.clip(origin + 1, 0, vals.shape[0]); lo = np.clip(origin + 1 - width, 0, vals.shape[0])
        num = cs[hi, s_idx] - cs[lo, s_idx]; den = cn[hi, s_idx] - cn[lo, s_idx]
        return np.where(den > 0, num / np.maximum(den, 1), np.nan)

    same_day = d_idx - 7 * np.ceil(h / 7).astype(np.int64)
    sd_ok = same_day >= 0
    same = np.full(len(full), np.nan)
    same[sd_ok] = log_sales_grid[same_day[sd_ok], s_idx[sd_ok]]
    m4, m13 = window_mean(28), window_mean(91)
    out = {
        "Origin_SameDOW": same,
        "Origin_Mean4wk": m4,
        "Origin_Mean13wk": m13,
    }
    feats = {}
    miss = np.isnan(same) | np.isnan(m4)
    for k_, v in out.items():
        v = np.where(np.isnan(v), fallback, v)
        mu, sd = v[fit_mask].mean(), v[fit_mask].std() + 1e-8
        feats[k_] = (v - mu) / sd
    feats["Origin_Level_Shift"] = feats["Origin_Mean4wk"] - feats["Origin_Mean13wk"]
    near = (h <= 7).astype(np.float64); mid = ((h > 7) & (h <= 21)).astype(np.float64)
    for k_ in ("Origin_SameDOW", "Origin_Mean4wk"):
        feats[f"{k_}_x_H1to7"] = feats[k_] * near
        feats[f"{k_}_x_H8to21"] = feats[k_] * mid
    feats["Origin_Missing"] = miss.astype(np.float64)
    feats["Horizon_Weeks"] = (h - 24.5) / 14.0
    return feats


def build_rossmann_dataset(
    data_dir: str | Path,
    val_days: int = 48,
    standardize_numeric: bool = True,
    holdout_end: str | pd.Timestamp | None = None,
    horizon: int | None = None,
) -> RossmannDataset:
    """
    Build leak-free chronological train / validation / test matrices from Rossmann CSVs.

    holdout_end: last day of the validation window. Default: last day of train.csv.
    Rows of train.csv after holdout_end are discarded entirely, so an earlier
    holdout_end gives an earlier fold for rolling-origin cross-validation.
    Set val_days=0 to fit on 100% of train.csv up to holdout_end (for Kaggle test submission).
    """
    data_dir = Path(data_dir)
    train_df = pd.read_csv(data_dir / "train.csv", low_memory=False)
    test_df = pd.read_csv(data_dir / "test.csv", low_memory=False)
    store_df = pd.read_csv(data_dir / "store.csv", low_memory=False)

    # Normalize data types
    for df in (train_df, test_df):
        df["Date"] = pd.to_datetime(df["Date"])
        df["StateHoliday"] = df["StateHoliday"].astype(str).str.strip()

    # In Rossmann test.csv, Store 622 has 11 NaNs in Open (all Mon-Sat -> open)
    test_df["Open"] = test_df["Open"].fillna((test_df["DayOfWeek"] != 7).astype(float))
    train_df["Open"] = train_df["Open"].fillna(0.0)
    if holdout_end is None:
        holdout_end = train_df["Date"].max()
    holdout_end = pd.Timestamp(holdout_end)
    # Days after holdout_end keep their store schedule (Open, Promo are planned in
    # advance) but their sales are hidden: they are neither fitted nor evaluated.
    future = train_df["Date"] > holdout_end
    train_df.loc[future, ["Sales", "Customers"]] = np.nan

    train_df["Split"] = "train"
    cutoff_date = holdout_end - pd.Timedelta(days=val_days)
    train_df.loc[train_df["Date"] > cutoff_date, "Split"] = "val"
    train_df.loc[future, "Split"] = "future"

    test_df["Split"] = "test"
    test_df["Sales"] = np.nan
    test_df["Customers"] = np.nan

    full = pd.concat([train_df, test_df], ignore_index=True, sort=False)
    full = full.merge(store_df, on="Store", how="left")
    full.sort_values(["Date", "Store"], inplace=True, kind="mergesort")
    full.reset_index(drop=True, inplace=True)

    # Calendar attributes
    min_date = full["Date"].min()
    full["DayIdx"] = (full["Date"] - min_date).dt.days.astype(np.int32)
    full["Year"] = full["Date"].dt.year.astype(np.int32)
    full["Month"] = full["Date"].dt.month.astype(np.int32)
    full["Day"] = full["Date"].dt.day.astype(np.int32)
    full["DayOfYear"] = full["Date"].dt.dayofyear.astype(np.int32)
    full["WeekOfYear"] = full["Date"].dt.isocalendar().week.astype(np.int32)

    n_days = int(full["DayIdx"].max()) + 1
    n_stores = int(store_df["Store"].max()) + 1  # 1-indexed 1..1115

    # Build 2D (DayIdx x Store) calendar grids for exact O(1) calendar lags & leads
    log_sales_grid = np.full((n_days, n_stores), np.nan, dtype=np.float64)
    open_grid = np.zeros((n_days, n_stores), dtype=np.float64)
    promo_grid = np.zeros((n_days, n_stores), dtype=np.float64)

    d_idx = full["DayIdx"].values
    s_idx = full["Store"].values.astype(np.int32)
    open_vals = (full["Open"].values > 0.5).astype(np.float64)
    promo_vals = full["Promo"].values.astype(np.float64)

    open_grid[d_idx, s_idx] = open_vals
    promo_grid[d_idx, s_idx] = promo_vals

    # Populate observed positive sales in log_sales_grid (test has NaN; val is >=49 days ahead of its lags!)
    # Note: for val rows (Date in [cutoff+1, cutoff+48]), lags >= 49 strictly reference Date <= cutoff-1!
    pos_sales_mask = (full["Sales"].notna()) & (full["Sales"].values > 0) & (open_vals > 0.5)
    log_sales_grid[
        d_idx[pos_sales_mask],
        s_idx[pos_sales_mask],
    ] = np.log1p(full.loc[pos_sales_mask, "Sales"].values)

    def grid_shift(grid: np.ndarray, offset: int, default_val: float = np.nan) -> np.ndarray:
        """Fetch grid[d + offset, s] safely with bounds checking."""
        target_d = d_idx + offset
        valid = (target_d >= 0) & (target_d < n_days)
        out = np.full(len(full), default_val, dtype=np.float64)
        out[valid] = grid[target_d[valid], s_idx[valid]]
        return out

    # Calendar closure & promo lead/lag features (100% known from store schedule)
    was_closed_yesterday = 1.0 - grid_shift(open_grid, -1, default_val=1.0)
    was_closed_2days_ago = (1.0 - grid_shift(open_grid, -2, default_val=1.0)) * was_closed_yesterday
    closed_tomorrow = 1.0 - grid_shift(open_grid, +1, default_val=1.0)
    promo_yesterday = grid_shift(promo_grid, -1, default_val=0.0)
    promo_tomorrow = grid_shift(promo_grid, +1, default_val=0.0)
    promo_prev_week = grid_shift(promo_grid, -7, default_val=0.0)
    promo_next_week = grid_shift(promo_grid, +7, default_val=0.0)
    promo_first_day = promo_vals * (1.0 - promo_yesterday)
    promo_last_day = promo_vals * (1.0 - promo_tomorrow)

    # Strict training subset (Date <= cutoff_date, Open == 1, Sales > 0) for fitting historical profiles
    fit_mask = (full["Split"].values == "train") & pos_sales_mask
    fit_sub = full.loc[fit_mask, ["Store", "DayOfWeek", "Promo", "Sales", "Customers"]].copy()
    fit_sub["LogSales"] = np.log1p(fit_sub["Sales"].values)
    fit_sub["LogCust"] = np.log1p(fit_sub["Customers"].values)
    fit_sub["LogSpendPerCust"] = fit_sub["LogSales"] - fit_sub["LogCust"]

    global_mean = float(fit_sub["LogSales"].mean())

    # Hierarchical Empirical-Bayes Shrinkage for historical target profiles
    # Level 1: Store stats
    store_grp = fit_sub.groupby("Store")
    store_cnt = store_grp["LogSales"].count()
    store_sum = store_grp["LogSales"].sum()
    store_mean_eb = (store_sum + 10.0 * global_mean) / (store_cnt + 10.0)
    store_std = store_grp["LogSales"].std().fillna(0.2)
    store_cust_mean = store_grp["LogCust"].mean()
    store_spc_mean = store_grp["LogSpendPerCust"].mean()

    full["Hist_Store_Mean"] = full["Store"].map(store_mean_eb).fillna(global_mean).values
    full["Hist_Store_Std"] = full["Store"].map(store_std).fillna(0.2).values
    full["Hist_Store_Cust"] = full["Store"].map(store_cust_mean).fillna(float(fit_sub["LogCust"].mean())).values
    full["Hist_Store_SpendPerCust"] = full["Store"].map(store_spc_mean).fillna(float(fit_sub["LogSpendPerCust"].mean())).values

    # Level 2: (Store, DayOfWeek) stats shrunk toward Store mean
    sd_grp = fit_sub.groupby(["Store", "DayOfWeek"])["LogSales"].agg(["count", "sum"]).reset_index()
    sd_grp["StorePrior"] = sd_grp["Store"].map(store_mean_eb)
    sd_grp["Hist_StoreDOW_Mean"] = (sd_grp["sum"] + 5.0 * sd_grp["StorePrior"]) / (sd_grp["count"] + 5.0)
    full = full.merge(sd_grp[["Store", "DayOfWeek", "Hist_StoreDOW_Mean"]], on=["Store", "DayOfWeek"], how="left")
    full["Hist_StoreDOW_Mean"] = full["Hist_StoreDOW_Mean"].fillna(full["Hist_Store_Mean"])

    # Level 3: (Store, DayOfWeek, Promo) stats shrunk toward (Store, DayOfWeek) mean
    sdp_grp = fit_sub.groupby(["Store", "DayOfWeek", "Promo"])["LogSales"].agg(["count", "sum"]).reset_index()
    sdp_grp = sdp_grp.merge(sd_grp[["Store", "DayOfWeek", "Hist_StoreDOW_Mean"]], on=["Store", "DayOfWeek"], how="left")
    sdp_grp["Hist_StoreDOWPromo_Mean"] = (
        (sdp_grp["sum"] + 5.0 * sdp_grp["Hist_StoreDOW_Mean"]) / (sdp_grp["count"] + 5.0)
    )
    full = full.merge(
        sdp_grp[["Store", "DayOfWeek", "Promo", "Hist_StoreDOWPromo_Mean"]],
        on=["Store", "DayOfWeek", "Promo"],
        how="left",
    )
    full["Hist_StoreDOWPromo_Mean"] = full["Hist_StoreDOWPromo_Mean"].fillna(full["Hist_StoreDOW_Mean"])

    # Store-specific Promo uplift from training data
    sp_piv = fit_sub.groupby(["Store", "Promo"])["LogSales"].mean().unstack("Promo")
    promo_lift = (sp_piv[1] - sp_piv[0]).fillna(0.3)
    full["Hist_Store_PromoLift"] = full["Store"].map(promo_lift).fillna(0.3).values

    # Re-extract sorted indices after merges (merges preserve row order in pandas, verify)
    fallback_lag = full["Hist_StoreDOW_Mean"].values

    # Direct multi-week same-DayOfWeek lags (>= 49 days -> zero leakage across 48-day horizon!)
    lag_days = [49, 56, 63, 70, 84, 182, 364]
    lag_arrays: dict[int, np.ndarray] = {}
    lag_missing_flags: dict[int, np.ndarray] = {}
    for L in lag_days:
        raw_lag = grid_shift(log_sales_grid, -L, default_val=np.nan)
        miss = np.isnan(raw_lag).astype(np.float64)
        lag_arrays[L] = np.where(np.isnan(raw_lag), fallback_lag, raw_lag)
        lag_missing_flags[L] = miss

    lag_recent_4wk_mean = 0.25 * (lag_arrays[49] + lag_arrays[56] + lag_arrays[63] + lag_arrays[70])
    lag_recent_momentum = lag_arrays[49] - lag_arrays[84]
    lag_yoy_diff = lag_arrays[49] - lag_arrays[364]

    # Competition & Promo2 features
    comp_dist_raw = full["CompetitionDistance"].values
    comp_missing = np.isnan(comp_dist_raw).astype(np.float64)
    comp_dist_filled = np.where(np.isnan(comp_dist_raw), np.nanmedian(comp_dist_raw), comp_dist_raw)
    log_comp_dist = np.log1p(np.maximum(0.0, comp_dist_filled))

    comp_year = full["CompetitionOpenSinceYear"].fillna(full["Year"]).values
    comp_month = full["CompetitionOpenSinceMonth"].fillna(full["Month"]).values
    comp_has_date = full["CompetitionOpenSinceYear"].notna().values.astype(np.float64)
    comp_months_open = np.clip(
        12.0 * (full["Year"].values - comp_year) + (full["Month"].values - comp_month),
        0.0,
        240.0,
    ) * comp_has_date
    log_comp_tenure = np.log1p(comp_months_open)
    comp_recent_shock = ((comp_months_open > 0) & (comp_months_open <= 6)).astype(np.float64)

    promo2_active = _compute_promo2_active(full)

    # Smooth Fourier seasonal harmonics + calendar indicators
    doy_angle = 2.0 * np.pi * full["DayOfYear"].values / 365.25
    dom_angle = 2.0 * np.pi * full["Day"].values / 30.4375
    time_trend = full["DayIdx"].values / 365.25

    is_payday_start = (full["Day"].values <= 5).astype(np.float64)
    is_payday_mid = ((full["Day"].values >= 14) & (full["Day"].values <= 16)).astype(np.float64)
    is_payday_end = (full["Day"].values >= 25).astype(np.float64)
    is_december_rush = ((full["Month"].values == 12) & (full["Day"].values <= 23)).astype(np.float64)
    is_easter_christmas_pre = (closed_tomorrow * (full["DayOfWeek"].values != 6)).astype(np.float64)

    # Assemble dense numerical/binary feature dictionary
    numeric_cols: dict[str, np.ndarray] = {
        "Hist_Store_Mean": full["Hist_Store_Mean"].values,
        "Hist_Store_Std": full["Hist_Store_Std"].values,
        "Hist_Store_Cust": full["Hist_Store_Cust"].values,
        "Hist_Store_SpendPerCust": full["Hist_Store_SpendPerCust"].values,
        "Hist_StoreDOW_Mean": full["Hist_StoreDOW_Mean"].values,
        "Hist_StoreDOWPromo_Mean": full["Hist_StoreDOWPromo_Mean"].values,
        "Hist_Store_PromoLift": full["Hist_Store_PromoLift"].values,
        "PromoLift_x_Promo": full["Hist_Store_PromoLift"].values * promo_vals,
        "Lag_49d": lag_arrays[49],
        "Lag_56d": lag_arrays[56],
        "Lag_63d": lag_arrays[63],
        "Lag_70d": lag_arrays[70],
        "Lag_84d": lag_arrays[84],
        "Lag_182d": lag_arrays[182],
        "Lag_364d": lag_arrays[364],
        "Lag_4wk_Mean": lag_recent_4wk_mean,
        "Lag_Momentum_49_84": lag_recent_momentum,
        "Lag_YoY_49_364": lag_yoy_diff,
        "Log_CompetitionDistance": log_comp_dist,
        "Log_CompetitionTenure": log_comp_tenure,
        "Time_Trend_Years": time_trend,
        "Fourier_Year_Sin1": np.sin(doy_angle),
        "Fourier_Year_Cos1": np.cos(doy_angle),
        "Fourier_Year_Sin2": np.sin(2.0 * doy_angle),
        "Fourier_Year_Cos2": np.cos(2.0 * doy_angle),
        "Fourier_Year_Sin3": np.sin(3.0 * doy_angle),
        "Fourier_Year_Cos3": np.cos(3.0 * doy_angle),
        "Fourier_Year_Sin4": np.sin(4.0 * doy_angle),
        "Fourier_Year_Cos4": np.cos(4.0 * doy_angle),
        "Fourier_Month_Sin1": np.sin(dom_angle),
        "Fourier_Month_Cos1": np.cos(dom_angle),
    }

    binary_cols: dict[str, np.ndarray] = {
        "Bias_Intercept": np.ones(len(full), dtype=np.float64),
        "Promo": promo_vals,
        "Promo_FirstDay": promo_first_day,
        "Promo_LastDay": promo_last_day,
        "Promo_PrevWeek": promo_prev_week,
        "Promo_NextWeek": promo_next_week,
        "Promo2_Active": promo2_active,
        "SchoolHoliday": full["SchoolHoliday"].fillna(0).values.astype(np.float64),
        "WasClosed_Yesterday": was_closed_yesterday,
        "WasClosed_2Days": was_closed_2days_ago,
        "Closed_Tomorrow": closed_tomorrow,
        "PreHoliday_NonSunday": is_easter_christmas_pre,
        "Payday_Start": is_payday_start,
        "Payday_Mid": is_payday_mid,
        "Payday_End": is_payday_end,
        "December_Rush": is_december_rush,
        "Comp_Missing": comp_missing,
        "Comp_RecentShock": comp_recent_shock,
        "Lag49_Imputed": lag_missing_flags[49],
        "Lag364_Imputed": lag_missing_flags[364],
    }

    # Categorical one-hots (dense low-cardinality)
    for dow in range(1, 8):
        binary_cols[f"DOW_{dow}"] = (full["DayOfWeek"].values == dow).astype(np.float64)
    for m_num in range(1, 13):
        binary_cols[f"Month_{m_num}"] = (full["Month"].values == m_num).astype(np.float64)
    for st in ("a", "b", "c", "d"):
        st_flag = (full["StoreType"].values == st).astype(np.float64)
        binary_cols[f"StoreType_{st}"] = st_flag
        binary_cols[f"StoreType_{st}_x_Promo"] = st_flag * promo_vals
    for asst in ("a", "b", "c"):
        asst_flag = (full["Assortment"].values == asst).astype(np.float64)
        binary_cols[f"Assortment_{asst}"] = asst_flag
        binary_cols[f"Assortment_{asst}_x_Promo"] = asst_flag * promo_vals
    for sh in ("a", "b", "c"):
        binary_cols[f"StateHoliday_{sh}"] = (full["StateHoliday"].values == sh).astype(np.float64)

    num_names = list(numeric_cols.keys())
    bin_names = list(binary_cols.keys())

    X_num = np.column_stack([numeric_cols[k] for k in num_names])
    X_bin = np.column_stack([binary_cols[k] for k in bin_names])

    # Standardize continuous features using ONLY fit_mask rows (zero leakage)
    if standardize_numeric:
        num_mean = X_num[fit_mask].mean(axis=0)
        num_std = X_num[fit_mask].std(axis=0)
        num_std = np.where(num_std < 1e-8, 1.0, num_std)
        X_num = (X_num - num_mean) / num_std

    X_dense = np.hstack([X_num, X_bin])
    dense_names = num_names + bin_names
    n_dense = X_dense.shape[1]

    # Build sparse Store fixed effects (1,115 stores) + Store x Promo (1,115) + Store x Saturday (1,115)
    n_rows = len(full)
    row_arange = np.arange(n_rows, dtype=np.int32)
    store_zero_idx = s_idx - 1  # 0..1114
    n_unique_stores = 1115

    ohe_store = sparse.csr_matrix(
        (np.ones(n_rows, dtype=np.float64), (row_arange, store_zero_idx)),
        shape=(n_rows, n_unique_stores),
    )
    ohe_store_promo = sparse.csr_matrix(
        (promo_vals, (row_arange, store_zero_idx)),
        shape=(n_rows, n_unique_stores),
    )
    sat_vals = (full["DayOfWeek"].values == 6).astype(np.float64)
    ohe_store_sat = sparse.csr_matrix(
        (sat_vals, (row_arange, store_zero_idx)),
        shape=(n_rows, n_unique_stores),
    )

    sparse_names = (
        [f"Store_{i}" for i in range(1, n_unique_stores + 1)]
        + [f"Store_{i}_x_Promo" for i in range(1, n_unique_stores + 1)]
        + [f"Store_{i}_x_Saturday" for i in range(1, n_unique_stores + 1)]
    )
    feature_names = dense_names + sparse_names

    # Per-store local features (hierarchical model): store-specific weekly profile, promo
    # response by weekday, monthly seasonality, holiday/closure dynamics and trend.
    dow = full["DayOfWeek"].values
    num_idx = {k: i for i, k in enumerate(num_names)}
    local_cols: dict[str, np.ndarray] = {"Intercept": np.ones(n_rows)}
    for d_ in range(1, 7):
        local_cols[f"DOW_{d_}"] = (dow == d_).astype(np.float64)
    local_cols["Promo"] = promo_vals
    for d_ in range(1, 6):
        local_cols[f"Promo_x_DOW_{d_}"] = promo_vals * (dow == d_)
    for m_num in range(2, 13):
        local_cols[f"Month_{m_num}"] = (full["Month"].values == m_num).astype(np.float64)
    for k in ("SchoolHoliday", "WasClosed_Yesterday", "Closed_Tomorrow", "Promo2_Active",
              "Promo_FirstDay", "Payday_Start", "Payday_End", "December_Rush"):
        local_cols[k] = binary_cols[k]
    for k in ("Time_Trend_Years", "Fourier_Year_Sin1", "Fourier_Year_Cos1",
              "Fourier_Month_Sin1", "Fourier_Month_Cos1", "Lag_4wk_Mean", "Lag_49d", "Lag_364d"):
        local_cols[k] = X_num[:, num_idx[k]]
    local_names = list(local_cols.keys())

    # Extended global block (hierarchical model only): closure-run dynamics,
    # weekday interactions and hinge splines on the main continuous features.
    E_cols = _extended_global_features(full, open_grid, d_idx, s_idx, n_days, binary_cols, X_num, num_idx, fit_mask)
    cutoff_idx = int((cutoff_date - min_date).days)
    origin_test_idx = int((holdout_end - min_date).days)
    origin_horizon = horizon if horizon is not None else (val_days if val_days > 0 else 48)
    O_cols = _origin_features(
        full, log_sales_grid, d_idx, s_idx, fallback_lag, fit_mask, cutoff_idx, origin_test_idx, origin_horizon
    )
    E_cols.update(O_cols)
    E_names = list(E_cols.keys())
    E_all = np.empty((len(full), len(E_names)), dtype=np.float32)
    for j, k_ in enumerate(E_names):
        E_all[:, j] = E_cols.pop(k_)
    del E_cols
    L_all = np.column_stack([local_cols[k] for k in local_names])
    del local_cols

    X_all = sparse.hstack(
        [sparse.csr_matrix(X_dense), ohe_store, ohe_store_promo, ohe_store_sat],
        format="csr",
    )

    # Extract train (open & positive sales), validation, and test splits
    train_rows = np.flatnonzero(fit_mask)
    X_train = X_all[train_rows]
    y_train_log = np.log1p(full.loc[train_rows, "Sales"].values.astype(np.float64))
    y_offset = float(np.mean(y_train_log))
    y_train_centered = y_train_log - y_offset
    train_meta = full.loc[train_rows, ["Store", "Date", "DayOfWeek", "Open", "Promo", "Sales"]].reset_index(drop=True)

    # Validation split (preserve full validation rows for official RMSPE including closed stores)
    val_all_rows = np.flatnonzero(full["Split"].values == "val")
    val_meta_all = full.loc[val_all_rows, ["Store", "Date", "DayOfWeek", "Open", "Promo", "Sales"]].reset_index(drop=True)
    val_sales_all = val_meta_all["Sales"].values.astype(np.float64)
    val_open_submask = val_meta_all["Open"].values > 0.5
    X_val_open = X_all[val_all_rows[val_open_submask]]

    # Kaggle test split (sorted back by test Id 1..41088!)
    test_all_rows = np.flatnonzero(full["Split"].values == "test")
    test_sub = full.loc[test_all_rows, ["Id", "Store", "Date", "DayOfWeek", "Open", "Promo"]].copy()
    order_by_id = np.argsort(test_sub["Id"].values)
    sorted_test_rows = test_all_rows[order_by_id]
    test_meta_all = full.loc[sorted_test_rows, ["Id", "Store", "Date", "DayOfWeek", "Open", "Promo"]].reset_index(drop=True)
    test_meta_all["Id"] = test_meta_all["Id"].astype(np.int32)
    test_open_submask = test_meta_all["Open"].values > 0.5
    X_test_open = X_all[sorted_test_rows[test_open_submask]]
    val_open_rows = val_all_rows[val_open_submask]
    test_open_rows = sorted_test_rows[test_open_submask]

    return RossmannDataset(
        X_train=X_train,
        y_train_centered=y_train_centered,
        y_offset=y_offset,
        train_meta=train_meta,
        X_val_open=X_val_open,
        val_sales_all=val_sales_all,
        val_meta_all=val_meta_all,
        X_test_open=X_test_open,
        test_meta_all=test_meta_all,
        feature_names=feature_names,
        n_dense_features=n_dense,
        cutoff_date=cutoff_date,
        local_names=local_names,
        E_names=E_names,
        E_train=E_all[train_rows],
        E_val_open=E_all[val_open_rows],
        E_test_open=E_all[test_open_rows],
        L_train=L_all[train_rows],
        L_val_open=L_all[val_open_rows],
        L_test_open=L_all[test_open_rows],
        store_train=store_zero_idx[train_rows].astype(np.int32),
        store_val_open=store_zero_idx[val_open_rows].astype(np.int32),
        store_test_open=store_zero_idx[test_open_rows].astype(np.int32),
    )
