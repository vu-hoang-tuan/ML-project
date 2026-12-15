"""
Hierarchical regularized linear model vs. tree ensembles, with rolling-origin evaluation.

Windows (48 days each, the forecast horizon of the Rossmann test period):
    CV folds : holdout ends 2015-03-09, 2015-04-26, 2015-06-13   (model selection)
    Holdout  : holdout ends 2015-07-31                             (final evaluation)

Models (same leak-free features for all):
    * Hierarchical Ridge: global block (dense + extended + interaction features) and
      per-store coefficients on 40 local features, time-decay sample weights.
      Exact solution by Schur complement; trained with preconditioned Silver GD.
    * LightGBM, XGBoost, HistGradientBoosting, RandomForest (store id as a feature).
    * Blend: hierarchical Ridge + LightGBM in log space, weight chosen on the CV folds.

Commands (each runs in its own process to keep RAM below ~8 GB):
    python experiments/hierarchical_forecast.py fold 2015-06-13   # one CV fold
    python experiments/hierarchical_forecast.py final             # final holdout evaluation
    python experiments/hierarchical_forecast.py optim             # solver comparison on the final model
    python experiments/hierarchical_forecast.py summarize         # tables (CSV)
    python experiments/hierarchical_forecast.py submit            # full-train Blend Kaggle submission
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import build_rossmann_dataset  # noqa: E402
from src.hierarchical import BlockPrecond, GDView, HierGram, HierRidge, PrecondModel, predict  # noqa: E402
from src.metrics import evaluate_predictions  # noqa: E402

OUT = ROOT / "results" / "hierarchical"
CV_FOLDS = ["2015-03-09", "2015-04-26", "2015-06-13"]
FINAL = "2015-07-31"
LAM_G = 5e-4
LAM_S_GRID = [2.5e-5, 5e-5, 1e-4, 2e-4, 4e-4]
TAU_GRID = [1.5, 2.0, 3.0, 5.0]        # time-decay scale (years) of the sample weights
SHIFTS = np.log(np.arange(0.95, 1.0051, 0.0025))   # multiplicative bias correction exp(shift)
INTERACT = ["Hist_StoreDOWPromo_Mean", "Lag_4wk_Mean", "Lag_364d", "Lag_YoY_49_364", "Origin_Mean4wk",
            "Origin_SameDOW", "Hist_Store_PromoLift", "Log_CompetitionDistance", "Time_Trend_Years"]
OUTLIER_K = float("inf")             # training-row outlier threshold; CV chose no filtering (results/hierarchical/outlier_cv.csv)
TREE_MODELS = ["LightGBM", "XGBoost", "HistGradientBoosting", "RandomForest"]


# ----------------------------------------------------------------------------- data
class Fold:
    """Global matrix Xg (float32), local matrix L and store index for train / val / test."""

    def __init__(self, holdout_end: str | None, data_dir: str | Path = ROOT / "rossmann-store-sales", val_days: int = 48):
        ds = build_rossmann_dataset(data_dir, val_days=val_days, holdout_end=holdout_end)
        p0 = ds.n_dense_features
        base_names = ds.feature_names[:p0] + ds.E_names
        idx = {n: i for i, n in enumerate(base_names)}
        pairs = list(itertools.combinations_with_replacement(INTERACT, 2))
        self.names = base_names + [f"{a}*{b}" for a, b in pairs] + [f"{a}*Promo" for a in INTERACT]

        def glob(Xs, E):
            D = Xs[:, :p0].toarray().astype(np.float32)
            B = np.hstack([D, E]); del D
            cols = [B[:, idx[a]] * B[:, idx[b]] for a, b in pairs] + [B[:, idx[a]] * B[:, idx["Promo"]] for a in INTERACT]
            return np.hstack([B, np.column_stack(cols).astype(np.float32)])

        keep = outlier_mask(ds.train_meta, ds.y_train_centered)
        self.n_outliers = int((~keep).sum())
        self.Xg = glob(ds.X_train[keep], ds.E_train[keep]); ds.X_train = None; ds.E_train = None; gc.collect()
        self.Xv = glob(ds.X_val_open, ds.E_val_open)
        self.Xt = glob(ds.X_test_open, ds.E_test_open)
        self.L, self.Lv, self.Lt = ds.L_train[keep].astype(np.float32), ds.L_val_open.astype(np.float32), ds.L_test_open.astype(np.float32)
        self.s, self.sv, self.st = ds.store_train[keep], ds.store_val_open, ds.store_test_open
        self.y = ds.y_train_centered[keep]
        self.offset = ds.y_offset
        self.age = ((ds.train_meta["Date"].max() - ds.train_meta["Date"]).dt.days.values / 365.25)[keep]
        self.val_meta, self.val_sales, self.test_meta = ds.val_meta_all, ds.val_sales_all, ds.test_meta_all
        self.local_names = ds.local_names
        self.p, self.k = self.Xg.shape[1], self.L.shape[1]
        del ds; gc.collect()


def outlier_mask(meta: pd.DataFrame, y: np.ndarray, k: float = OUTLIER_K) -> np.ndarray:
    """Training rows to keep. The log-sales residual is taken against the median of the row's
    (Store, DayOfWeek, Promo) group and then against the store's monthly median of that residual,
    so regular weekly, promotional and seasonal patterns are not flagged. A row is an outlier if
    the residual exceeds k robust standard deviations (1.4826 * MAD) of its store. The pre-Christmas
    peak (15-31 December) is a regular calendar effect and is never removed. Applied to training
    rows only; validation and test rows are never filtered."""
    if not np.isfinite(k):
        return np.ones(len(y), dtype=bool)
    d = pd.DataFrame({"Store": meta["Store"].values, "DOW": meta["DayOfWeek"].values,
                      "Promo": meta["Promo"].values, "Month": meta["Date"].dt.month.values, "y": y})
    r = d["y"] - d.groupby(["Store", "DOW", "Promo"])["y"].transform("median")
    r = r - r.groupby([d["Store"], d["Month"]]).transform("median")
    mad = r.abs().groupby(d["Store"]).transform("median")
    sigma = np.maximum(1.4826 * mad, 0.03)
    xmas = (d["Month"].values == 12) & (meta["Date"].dt.day.values >= 15)
    return (r.abs() <= k * sigma).values | xmas


def rmspe(fold_or_meta, z_centered, shift=0.0):
    meta, sales, off = fold_or_meta
    return evaluate_predictions(off + z_centered + shift, meta, sales)[1]["RMSPE"]


# ----------------------------------------------------------------------------- models
def fit_trees(name, F: Fold, seed=0):
    Xtr = np.column_stack([F.Xg, F.s.astype(np.float32)])
    t = time.perf_counter()
    if name == "LightGBM":
        import lightgbm as lgb
        m = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.05, num_leaves=127, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1)
        m.fit(Xtr, F.y, categorical_feature=[Xtr.shape[1] - 1])
    elif name == "XGBoost":
        import xgboost as xgb
        m = xgb.XGBRegressor(n_estimators=1500, learning_rate=0.05, max_depth=10, min_child_weight=20, subsample=0.8,
                             colsample_bytree=0.8, tree_method="hist", random_state=seed)
        m.fit(Xtr, F.y)
    elif name == "HistGradientBoosting":
        from sklearn.ensemble import HistGradientBoostingRegressor
        m = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.08, max_leaf_nodes=127, min_samples_leaf=50,
                                          random_state=seed)
        m.fit(Xtr, F.y)
    elif name == "RandomForest":
        from sklearn.ensemble import RandomForestRegressor
        m = RandomForestRegressor(n_estimators=60, max_features=0.2, min_samples_leaf=3, max_samples=0.3,
                                  n_jobs=-1, random_state=seed)
        m.fit(Xtr, F.y)
    sec = time.perf_counter() - t
    del Xtr; gc.collect()
    zv = m.predict(np.column_stack([F.Xv, F.sv.astype(np.float32)]))
    del m; gc.collect()
    return zv, sec


def hier_grid(F: Fold):
    """Exact hierarchical Ridge for every (tau, lam_s) in the grid. Returns {config: z_val}."""
    out, times = {}, {}
    for tau in TAU_GRID:
        t = time.perf_counter()
        g = HierGram.from_data(F.Xg, F.L, F.s, F.y, weights=np.exp(-F.age / tau))
        tg = time.perf_counter() - t
        for ls in LAM_S_GRID:
            t = time.perf_counter()
            w = HierRidge(g, LAM_G, ls).solve_exact()
            key = f"tau={tau},lam_s={ls}"
            out[key] = predict(F.p, w, F.Xv, F.Lv, F.sv, F.k)
            times[key] = tg + time.perf_counter() - t
        del g; gc.collect()
    return out, times


# ----------------------------------------------------------------------------- commands
def cmd_fold(holdout_end: str):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    F = Fold(holdout_end)
    print(f"[{holdout_end}] data ready: train {F.Xg.shape} ({F.n_outliers} outlier rows removed), local k={F.k}, "
          f"{time.perf_counter() - t0:.0f}s", flush=True)
    preds, times = hier_grid(F)
    print(f"[{holdout_end}] hierarchical grid done", flush=True)
    for name in TREE_MODELS:
        zv, sec = fit_trees(name, F)
        preds[name], times[name] = zv, sec
        print(f"[{holdout_end}] {name}: {rmspe((F.val_meta, F.val_sales, F.offset), zv):.4f} ({sec:.0f}s)", flush=True)
    np.savez_compressed(OUT / f"fold_{holdout_end}.npz", **{k: v for k, v in preds.items()})
    meta = {"times": times, "offset": F.offset, "n_outliers": F.n_outliers, "n_train": int(len(F.y))}
    (OUT / f"fold_{holdout_end}.json").write_text(json.dumps(meta, indent=1))
    F.val_meta.assign(Sales=F.val_sales).to_pickle(OUT / f"fold_{holdout_end}_meta.pkl")


def _load_fold(he):
    z = dict(np.load(OUT / f"fold_{he}.npz"))
    meta = pd.read_pickle(OUT / f"fold_{he}_meta.pkl")
    off = json.loads((OUT / f"fold_{he}.json").read_text())["offset"]
    return z, (meta, meta["Sales"].values.astype(float), off)


def select_on_cv():
    """Best hierarchical config, per-model bias shift and blend weight, all chosen on the CV folds."""
    folds = [_load_fold(he) for he in CV_FOLDS]
    keys = list(folds[0][0].keys())

    def mean_score(get_z, shift):
        return float(np.mean([rmspe(m, get_z(z), shift=shift) for z, m in folds]))

    shift = {}
    for key in keys:
        shift[key] = min(SHIFTS, key=lambda s: mean_score(lambda z: z[key], s))
    hier_keys = [k for k in keys if k.startswith("tau=")]
    best_hier = min(hier_keys, key=lambda k: mean_score(lambda z: z[k], shift[k]))
    best_w, best_ws = None, None
    for a in np.arange(0.0, 1.01, 0.1):
        blend = lambda z: a * z[best_hier] + (1 - a) * z["LightGBM"]  # noqa: E731
        s_ = min(SHIFTS, key=lambda s: mean_score(blend, s))
        sc = mean_score(blend, s_)
        if best_w is None or sc < best_w[0]:
            best_w, best_ws = (sc, float(a)), float(s_)
    return {"best_hier": best_hier, "shift": {k: float(v) for k, v in shift.items()},
            "blend_weight": best_w[1], "blend_shift": best_ws}


def cmd_final():
    sel = select_on_cv()
    (OUT / "selection.json").write_text(json.dumps(sel, indent=1))
    print("selection:", sel["best_hier"], "blend weight", sel["blend_weight"], flush=True)
    tau = float(sel["best_hier"].split(",")[0].split("=")[1])
    ls = float(sel["best_hier"].split(",")[1].split("=")[1])
    F = Fold(FINAL)
    t = time.perf_counter()
    g = HierGram.from_data(F.Xg, F.L, F.s, F.y, weights=np.exp(-F.age / tau))
    w = HierRidge(g, LAM_G, ls).solve_exact()
    t_hier = time.perf_counter() - t
    np.save(OUT / "hier_w_star.npy", w)
    (OUT / "hier_model.json").write_text(json.dumps({"p": F.p, "k": F.k, "global_names": F.names,
                                                       "local_names": F.local_names, "tau": tau, "lam_s": ls,
                                                       "lam_g": LAM_G, "train_rows": int(len(F.y)),
                                                       "outliers_removed": F.n_outliers}, indent=1))
    del g; gc.collect()
    zv = {"Hierarchical Ridge": predict(F.p, w, F.Xv, F.Lv, F.sv, F.k)}
    times = {"Hierarchical Ridge": t_hier}
    for name in TREE_MODELS:
        zv[name], times[name] = fit_trees(name, F)
        print(f"[final] {name} done ({times[name]:.0f}s)", flush=True)
    a = sel["blend_weight"]
    zv["Blend (Hierarchical Ridge + LightGBM)"] = a * zv["Hierarchical Ridge"] + (1 - a) * zv["LightGBM"]
    shift = dict(sel["shift"]); shift["Hierarchical Ridge"] = sel["shift"][sel["best_hier"]]
    shift["Blend (Hierarchical Ridge + LightGBM)"] = sel["blend_shift"]
    rows = []
    m = (F.val_meta, F.val_sales, F.offset)
    for name in zv:
        _, met = evaluate_predictions(F.offset + zv[name] + shift[name], F.val_meta, F.val_sales)
        rows.append({"Model": name, "Val_RMSPE": met["RMSPE"], "Val_RMSPE_no_correction": rmspe(m, zv[name]),
                     "Log_R2": met["Log_R2"], "Train_sec": times.get(name, np.nan), "Bias_factor": float(np.exp(shift[name]))})
    pd.DataFrame(rows).to_csv(OUT / "holdout_scores.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    pd.DataFrame({"Store": F.val_meta["Store"], "Date": F.val_meta["Date"], "Sales": F.val_sales,
                  "Pred_Hierarchical": evaluate_predictions(F.offset + zv["Hierarchical Ridge"] + shift["Hierarchical Ridge"], F.val_meta)[0],
                  "Pred_LightGBM": evaluate_predictions(F.offset + zv["LightGBM"] + shift["LightGBM"], F.val_meta)[0]}
                 ).to_csv(OUT / "holdout_predictions.csv", index=False)


def cmd_optim(horizon: int = 1024):
    """Solver comparison on the selected hierarchical Ridge (final training set)."""
    from src.optimizers import run_momentum_baseline, run_precomputed_gd
    from src.schedules import constant_schedule, silver_strongly_convex_schedule

    sel = json.loads((OUT / "selection.json").read_text())
    tau = float(sel["best_hier"].split(",")[0].split("=")[1])
    ls = float(sel["best_hier"].split(",")[1].split("=")[1])
    F = Fold(FINAL)
    g = HierGram.from_data(F.Xg, F.L, F.s, F.y, weights=np.exp(-F.age / tau))
    meta = (F.val_meta, F.val_sales, F.offset)
    Xv, Lv, sv, p, k = F.Xv, F.Lv, F.sv, F.p, F.k
    del F; gc.collect()
    model = HierRidge(g, LAM_G, ls)
    w_star = model.solve_exact()
    f_star = model.objective(w_star)
    rows, traces = [], []

    def score(w):
        return rmspe(meta, predict(p, w, Xv, Lv, sv, k), shift=sel["shift"][sel["best_hier"]])

    # M by Lanczos; m = lambda_min(G + Lam) >= min(Lam), and G has (near-)null directions from the
    # collinear one-hot / per-store intercepts, so the bound is tight.
    from scipy.sparse.linalg import LinearOperator, eigsh
    t = time.perf_counter()
    op = LinearOperator((model.dim, model.dim), matvec=model.hess_matvec, dtype=np.float64)
    M = float(eigsh(op, k=1, which="LA", tol=1e-6, return_eigenvectors=False)[0])
    m = float(model.lam.min())
    t_eig = time.perf_counter() - t
    pc = BlockPrecond(model)
    pm = PrecondModel(model, pc)
    t = time.perf_counter(); Mu, mu = pm.extreme_eigs(tol=1e-6); t_eig_u = time.perf_counter() - t
    print(f"kappa: none={M / m:.4g} (M={M:.4g}, m={m:.4g}, {t_eig:.0f}s)  block={Mu / mu:.4g} ({t_eig_u:.0f}s)", flush=True)
    configs = [("none", GDView(model.objective, model.grad, model.dim, M, m, "none"), lambda v: v),
               ("block", GDView(pm.objective, pm.grad, model.dim, Mu, mu, "block"), pc.to_w)]
    for geo, view, to_w in configs:
        sched = {"Constant": constant_schedule(horizon, view.M, view.m, optimal_strongly_convex=True),
                 "Silver": silver_strongly_convex_schedule(horizon, view.M, view.m)}
        results = {name: run_precomputed_gd(view, sc, f_star=f_star, eval_every=1) for name, sc in sched.items()}
        results["Nesterov"] = run_momentum_baseline(view, horizon, f_star=f_star, eval_every=1)
        for name, res in results.items():
            gaps = np.asarray(res.obj_gaps)
            w_last = to_w(res.w_final)
            w_best = to_w(res.w_best_iterate) if res.w_best_iterate is not None else w_last
            first = {tol: next((int(i) for i, gp in zip(res.iters, gaps) if gp <= tol), None) for tol in (1e-6, 1e-8, 1e-10)}
            rows.append({"Preconditioner": geo, "Solver": name, "kappa": view.kappa, "Iterations": horizon,
                         "Gap_final": float(gaps[-1]), "Gap_best": float(gaps.min()),
                         "Iter_to_1e-6": first[1e-6], "Iter_to_1e-8": first[1e-8], "Iter_to_1e-10": first[1e-10],
                         "Val_RMSPE_best": score(w_best), "Sec": res.total_compute_sec})
            for i, gp in zip(res.iters, gaps):
                traces.append({"Preconditioner": geo, "Solver": name, "Iteration": i, "Gap": gp})
            print(rows[-1], flush=True)
    rows.append({"Preconditioner": "-", "Solver": "Exact (Schur complement)", "kappa": np.nan, "Iterations": 0,
                 "Gap_final": 0.0, "Gap_best": 0.0, "Val_RMSPE_best": score(w_star), "Sec": np.nan})
    pd.DataFrame(rows).to_csv(OUT / "solver_summary.csv", index=False)
    pd.DataFrame(traces).to_csv(OUT / "solver_traces.csv", index=False)


def cmd_summarize():
    sel = json.loads((OUT / "selection.json").read_text())
    rows = []
    for he in CV_FOLDS:
        z, m = _load_fold(he)
        z["Hierarchical Ridge"] = z[sel["best_hier"]]
        sh = dict(sel["shift"]); sh["Hierarchical Ridge"] = sel["shift"][sel["best_hier"]]
        a = sel["blend_weight"]
        z["Blend (Hierarchical Ridge + LightGBM)"] = a * z["Hierarchical Ridge"] + (1 - a) * z["LightGBM"]
        sh["Blend (Hierarchical Ridge + LightGBM)"] = sel["blend_shift"]
        for name in ["Hierarchical Ridge"] + TREE_MODELS + ["Blend (Hierarchical Ridge + LightGBM)"]:
            rows.append({"Fold": he, "Model": name, "Val_RMSPE": rmspe(m, z[name], shift=sh[name])})
    cv = pd.DataFrame(rows)
    hold = pd.read_csv(OUT / "holdout_scores.csv")
    cv = pd.concat([cv, hold.assign(Fold=FINAL)[["Fold", "Model", "Val_RMSPE"]]], ignore_index=True)
    cv.to_csv(OUT / "rolling_scores.csv", index=False)
    piv = cv.pivot(index="Model", columns="Fold", values="Val_RMSPE")
    piv["Mean"] = piv.mean(axis=1)
    piv.sort_values("Mean").to_csv(OUT / "rolling_scores_table.csv")
    grid = []
    for he in CV_FOLDS:
        z, m = _load_fold(he)
        for k in z:
            if k.startswith("tau="):
                grid.append({"Fold": he, "Config": k, "Val_RMSPE": rmspe(m, z[k], shift=sel["shift"][k])})
    pd.DataFrame(grid).pivot(index="Config", columns="Fold", values="Val_RMSPE").assign(
        Mean=lambda d: d.mean(axis=1)).sort_values("Mean").to_csv(OUT / "cv_grid.csv")
    print(piv.sort_values("Mean").round(4).to_string())
    error_analysis(sel)


def error_analysis(sel):
    """RMSPE of the hierarchical model and LightGBM with and without the rows where a store is open
    on a public holiday (store-specific behaviour seen only a handful of times per store)."""
    tr = pd.read_csv(ROOT / "rossmann-store-sales" / "train.csv", usecols=["Store", "Date", "StateHoliday"],
                     parse_dates=["Date"], dtype={"StateHoliday": str})
    tr["Holiday"] = tr["StateHoliday"] != "0"
    hold = pd.read_csv(OUT / "holdout_predictions.csv", parse_dates=["Date"])
    frames = {}
    for he in CV_FOLDS:
        z, (meta, sales, off) = _load_fold(he)
        d = meta[["Store", "Date"]].copy(); d["Sales"] = sales
        for name, key in (("Pred_Hierarchical", sel["best_hier"]), ("Pred_LightGBM", "LightGBM")):
            d[name] = evaluate_predictions(off + z[key] + sel["shift"][key], meta, sales)[0]
        frames[he] = d
    frames[FINAL] = hold
    rows = []
    for he, d in frames.items():
        d = d.merge(tr[["Store", "Date", "Holiday"]], on=["Store", "Date"], how="left")
        d = d[d["Sales"] > 0]
        h = d["Holiday"].fillna(False).values.astype(bool)
        row = {"Fold": he, "Rows": len(d), "Holiday_open_rows": int(h.sum())}
        for name, col in (("Hierarchical", "Pred_Hierarchical"), ("LightGBM", "Pred_LightGBM")):
            e = ((d["Sales"] - d[col]) / d["Sales"]) ** 2
            row[f"{name}_all"] = float(np.sqrt(e.mean()))
            row[f"{name}_excl_holiday_open"] = float(np.sqrt(e[~h].mean()))
        rows.append(row)
    ea = pd.DataFrame(rows)
    ea.to_csv(OUT / "error_analysis.csv", index=False)
    print(ea.round(4).to_string(index=False))


def _resolve_submit_paths(data_dir: str | None, out_path: str | None) -> tuple[Path, Path]:
    """Auto-detect Kaggle input/working directories or fall back to local workspace paths."""
    if data_dir is not None:
        resolved_data = Path(data_dir)
    else:
        candidates = [
            Path("/kaggle/input/rossmann-store-sales"),
            Path("/kaggle/input/competitions/rossmann-store-sales"),
            ROOT / "rossmann-store-sales",
        ]
        kaggle_in = Path("/kaggle/input")
        if kaggle_in.is_dir():
            for child in sorted(kaggle_in.iterdir()):
                if child.is_dir() and child not in candidates:
                    candidates.append(child)
        resolved_data = next((p for p in candidates if (p / "train.csv").is_file()), ROOT / "rossmann-store-sales")

    if out_path is not None:
        resolved_out = Path(out_path)
    elif Path("/kaggle/working").is_dir():
        resolved_out = Path("/kaggle/working/submission.csv")
    else:
        resolved_out = ROOT / "results" / "submission_blend.csv"
    return resolved_data, resolved_out


def _load_blend_config() -> tuple[float, float, float, float]:
    """Return CV-selected (tau, lam_s, blend_weight, blend_shift)."""
    sel_path = OUT / "selection.json"
    if sel_path.is_file():
        sel = json.loads(sel_path.read_text())
        tau = float(sel["best_hier"].split(",")[0].split("=")[1])
        ls = float(sel["best_hier"].split(",")[1].split("=")[1])
        return tau, ls, float(sel["blend_weight"]), float(sel["blend_shift"])
    return 3.0, 1e-4, 0.3, -0.0075282664207925315


def cmd_submit(argv: list[str] | None = None):
    """Train the CV-selected Blend (Hierarchical Ridge + LightGBM) on 100% of train.csv
    and write a Kaggle-ready submission CSV."""
    ap = argparse.ArgumentParser(prog="hierarchical_forecast.py submit")
    ap.add_argument("--data-dir", default=None, help="Directory containing train.csv, test.csv, store.csv")
    ap.add_argument("--out", default=None, help="Output CSV path (default: /kaggle/working/submission.csv on Kaggle)")
    ap.add_argument("--solver", choices=("exact", "silver"), default="exact",
                    help="Solver for Hierarchical Ridge: exact Schur complement or block-preconditioned Silver GD")
    ap.add_argument("--seed", type=int, default=0, help="Random seed for LightGBM")
    args = ap.parse_args(argv or [])

    data_dir, out_path = _resolve_submit_paths(args.data_dir, args.out)
    if not (data_dir / "train.csv").is_file():
        raise FileNotFoundError(f"train.csv not found in {data_dir}. Pass --data-dir explicitly.")

    tau, ls, blend_weight, blend_shift = _load_blend_config()
    t0 = time.perf_counter()
    print(f"[submit] data_dir={data_dir} | out={out_path} | solver={args.solver}", flush=True)
    print(f"[submit] config: tau={tau}, lam_g={LAM_G}, lam_s={ls}, "
          f"blend_weight={blend_weight:.2f}, bias_factor={np.exp(blend_shift):.4f}", flush=True)

    F = Fold(holdout_end=None, data_dir=data_dir, val_days=0)
    print(f"[submit] full train ready: Xg={F.Xg.shape}, test_open={F.Xt.shape}, "
          f"local k={F.k} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 1. Hierarchical Ridge on 100% of train.csv
    t1 = time.perf_counter()
    g = HierGram.from_data(F.Xg, F.L, F.s, F.y, weights=np.exp(-F.age / tau))
    model = HierRidge(g, LAM_G, ls)
    if args.solver == "silver":
        from src.optimizers import run_precomputed_gd
        from src.schedules import silver_strongly_convex_schedule

        pc = BlockPrecond(model)
        pm = PrecondModel(model, pc)
        Mu, mu = pm.extreme_eigs(tol=1e-6)
        view = GDView(pm.objective, pm.grad, model.dim, Mu, mu, "block")
        res = run_precomputed_gd(view, silver_strongly_convex_schedule(512, view.M, view.m), eval_every=1)
        w = pc.to_w(res.w_best_iterate if res.w_best_iterate is not None else res.w_final)
        del pc, pm, view, res
    else:
        w = model.solve_exact()
    z_hier = predict(F.p, w, F.Xt, F.Lt, F.st, F.k)
    print(f"[submit] Hierarchical Ridge ({args.solver}) done in {time.perf_counter() - t1:.1f}s", flush=True)
    del g, model, w, F.L, F.Lv, F.Lt
    gc.collect()

    # 2. LightGBM on 100% of train.csv
    import lightgbm as lgb

    t2 = time.perf_counter()
    Xtr = np.column_stack([F.Xg, F.s.astype(np.float32)])
    F.Xg = None
    F.s = None
    gc.collect()
    lgb_model = lgb.LGBMRegressor(
        n_estimators=1500, learning_rate=0.05, num_leaves=127, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=args.seed,
        n_jobs=-1, verbose=-1,
    )
    lgb_model.fit(Xtr, F.y, categorical_feature=[Xtr.shape[1] - 1])
    del Xtr
    gc.collect()
    z_lgb = lgb_model.predict(np.column_stack([F.Xt, F.st.astype(np.float32)]))
    del lgb_model
    gc.collect()
    print(f"[submit] LightGBM done in {time.perf_counter() - t2:.1f}s", flush=True)

    # 3. Blend in log space + bias correction -> Kaggle submission CSV
    z_blend = F.offset + blend_weight * z_hier + (1.0 - blend_weight) * z_lgb + blend_shift
    sales_pred, _ = evaluate_predictions(z_blend, F.test_meta, y_true_sales=None)
    sub = pd.DataFrame({
        "Id": F.test_meta["Id"].values.astype(np.int32),
        "Sales": np.round(sales_pred, 2),
    })

    if len(sub) != len(F.test_meta) or sub["Sales"].isna().any() or (sub["Sales"] < 0).any():
        raise RuntimeError("Submission sanity check failed (invalid row count, NaN, or negative sales).")
    closed_mask = F.test_meta["Open"].values <= 0.5
    if np.any(sub.loc[closed_mask, "Sales"].values != 0.0):
        raise RuntimeError("Submission sanity check failed (non-zero sales on closed stores).")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_path, index=False)
    print(
        f"[submit] Saved {out_path} ({len(sub):,} rows) in {time.perf_counter() - t0:.1f}s | "
        f"open mean={sub.loc[~closed_mask, 'Sales'].mean():,.1f}, "
        f"zeros={int((sub['Sales'] == 0).sum()):,}",
        flush=True,
    )


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    if cmd == "fold":
        cmd_fold(sys.argv[2])
    elif cmd == "final":
        cmd_final()
    elif cmd == "optim":
        cmd_optim()
    elif cmd == "summarize":
        cmd_summarize()
    elif cmd == "submit":
        cmd_submit(sys.argv[2:])
    else:
        print(__doc__)
