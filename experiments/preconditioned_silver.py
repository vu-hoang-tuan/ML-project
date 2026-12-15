"""
Preconditioned Silver-stepsize GD on the four benchmark problems.

Everything stays plain (proximal) GD with precomputed, momentum-free stepsizes;
only the coordinate system and the returned iterate change:

  * Best-iterate output (Bok & Altschuler 2025, Sec. 1.1). The Part-I guarantee is
    on ||w_n - w*||^2. The last Silver step b_n is the largest one (~7,000/M for
    kappa ~ 2e4) and can inflate f(w_n) - f* although the distance contracts.
    Returning the lowest-objective iterate costs nothing extra with the Gram cache.

  * Jacobi (diagonal) preconditioning (src/preconditioning.py): w = S u leaves the
    objective unchanged and keeps the l1 prox closed-form.

  * Block preconditioning for Ridge: whiten the dense-feature block and each store's
    3x3 block (kappa 19,857 -> ~12). Smooth problems only.

Grid: {none, jacobi[, block]} x {Constant, Silver, momentum reference}.
Silver is reported with both outputs (dyadic checkpoint vs. best iterate).
All gaps are measured on the objective F(w) in the w coordinates.

usage: python experiments/preconditioned_silver.py Ridge|Lasso|ElasticNet|Huber-L2|merge
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import build_rossmann_dataset  # noqa: E402
from src.metrics import evaluate_predictions  # noqa: E402
from src.models import ElasticNetModel, GramCache, HuberL2Model, LassoModel, RidgeModel  # noqa: E402
from src.optimizers import run_momentum_baseline, run_precomputed_gd  # noqa: E402
from src.preconditioning import (
    BlockPrecondRidgeModel,
    PrecondHuberModel,
    PrecondQuadraticModel,
    jacobi_scaling,
)  # noqa: E402
from src.schedules import (  # noqa: E402
    constant_schedule,
    silver_convex_schedule,
    silver_strongly_convex_schedule,
)


PROBLEMS = ("Ridge", "Lasso", "ElasticNet", "Huber-L2")


def main(problem: str):
    """Run ONE problem per process (keeps peak RAM low) and save its CSVs immediately."""
    import gc

    t0 = time.perf_counter()
    out_dir = ROOT / "results" / "preconditioning"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[0] {problem}: building dataset & Gram matrix ...", flush=True)
    ds = build_rossmann_dataset(ROOT / "rossmann-store-sales", val_days=48, standardize_numeric=True)
    gram = GramCache.from_data(ds.X_train, ds.y_train_centered)
    if problem != "Huber-L2":  # quadratic problems only need the Gram cache -> free the big sparse matrix
        ds.X_train = None
        ds.X_test_open = None
        gc.collect()

    def val_rmspe(model, vec):
        z = ds.y_offset + model.predict_centered(ds.X_val_open, vec)
        _, met = evaluate_predictions(z, ds.val_meta_all, ds.val_sales_all)
        return met["RMSPE"]

    rows, traces = [], []

    def record(problem, geometry, model, res, f_star, kind):
        objs = np.asarray(res.objectives)
        gaps = np.maximum(objs - f_star, 0.0)
        its = np.asarray(res.iters)
        chk = np.asarray(res.is_checkpoint, dtype=bool)
        for i, g in zip(its, gaps):
            traces.append({"Problem": problem, "Geometry": geometry, "Solver": kind, "Iteration": int(i), "Gap": float(g)})
        d = np.asarray(res.dist_sqs)
        rel_dist = float(d[-1] / d[0]) if np.isfinite(d[0]) and d[0] > 0 else float("nan")
        base = {"Problem": problem, "Geometry": geometry, "Solver": kind, "M": model.M, "m": model.m,
                "Kappa": model.M / model.m if model.m > 0 else float("inf"), "T": res.total_iterations,
                "Time_sec": res.total_compute_sec, "Final_RelDist": rel_dist, "Final_Gap": float(gaps[-1])}
        if kind.startswith("Silver"):
            gap_chk = float(gaps[chk].min())
            gap_any = float(gaps.min())
            rows.append({**base, "Output": "dyadic checkpoint", "Gap": gap_chk,
                         "Val_RMSPE": val_rmspe(model, res.w_best_checkpoint)})
            rows.append({**base, "Output": "best iterate", "Gap": gap_any,
                         "Val_RMSPE": val_rmspe(model, res.w_best_iterate)})
        else:
            out = "final iterate" if kind.startswith(("Nesterov", "FISTA", "V-FISTA")) else "best iterate"
            vec = res.w_final if out == "final iterate" else res.w_best_iterate
            rows.append({**base, "Output": out, "Gap": float(gaps[-1]) if out == "final iterate" else float(gaps.min()),
                         "Val_RMSPE": val_rmspe(model, vec)})
        for r in rows[-2:] if kind.startswith("Silver") else rows[-1:]:
            print(f"   {problem:<10} {geometry:<8} {kind:<34} {r['Output']:<18} kappa={r['Kappa']:>9.1f} "
                  f"gap={r['Gap']:.3e} RMSPE={r['Val_RMSPE']:.4f}", flush=True)

    def bench(problem, pairs, T, sc_kind, f_star):
        for geometry, mdl, w_star_geom in pairs:
            if sc_kind == "strongly":
                sched = [("Constant GD 2/(M+m)", constant_schedule(T, mdl.M, mdl.m, optimal_strongly_convex=True)),
                         ("Silver Strongly-Convex (Part I)", silver_strongly_convex_schedule(T, mdl.M, mdl.m))]
            else:
                sched = [("Constant 1/M", constant_schedule(T, mdl.M)),
                         ("Silver Proximal (COLT'25)", silver_convex_schedule(T, mdl.M, proximal_bound=True))]
            for kind, sc in sched:
                res = run_precomputed_gd(mdl, sc, w_star=w_star_geom, f_star=f_star, eval_every=1)
                record(problem, geometry, mdl, res, f_star, kind)
            res = run_momentum_baseline(mdl, horizon=T, w_star=w_star_geom, f_star=f_star, eval_every=1)
            record(problem, geometry, mdl, res, f_star, res.solver_name)

    if problem == "Ridge":
        l2 = 5e-4
        ridge = RidgeModel(gram, lambda_2=l2)
        w_star = ridge.exact_minimizer()
        f_star = ridge.objective(w_star)
        pr = PrecondQuadraticModel(gram, jacobi_scaling(gram, l2), 0.0, l2, "Ridge [Jacobi]")
        pb = BlockPrecondRidgeModel(gram, l2, ds.n_dense_features)
        bench("Ridge", [("none", ridge, w_star), ("jacobi", pr, pr.to_u(w_star)), ("block", pb, pb.to_u(w_star))],
              2048, "strongly", f_star)

    elif problem in ("Lasso", "ElasticNet"):
        l1, l2p = (2e-5, 0.0) if problem == "Lasso" else (1.5e-5, 5e-4)
        orig = LassoModel(gram, l1) if l2p == 0 else ElasticNetModel(gram, l1, l2p)
        pre = PrecondQuadraticModel(gram, jacobi_scaling(gram, l2p), l1, l2p, f"{problem} [Jacobi]")
        ref_u = run_momentum_baseline(pre, horizon=20000, eval_every=0)
        cand = [pre.to_w(ref_u.w_final), orig.reference_minimizer(max_iter=8000, tol=1e-13)]
        w_ref = min(cand, key=orig.objective)
        f_star = orig.objective(w_ref)
        bench(problem, [("none", orig, w_ref), ("jacobi", pre, pre.to_u(w_ref))], 2047, "convex", f_star)

    elif problem == "Huber-L2":
        l2h = 2e-3
        huber = HuberL2Model(ds.X_train, ds.y_train_centered, lambda_2=l2h, L_data=gram.L_data, delta=0.12)
        ph = PrecondHuberModel(huber, gram, jacobi_scaling(gram, l2h))
        w_ref = huber.reference_minimizer(max_iter=1000, gtol=1e-12)
        f_star = huber.objective(w_ref)
        bench("Huber-L2", [("none", huber, w_ref), ("jacobi", ph, ph.to_u(w_ref))], 256, "strongly", f_star)
    else:
        raise ValueError(f"unknown problem {problem!r}; choose from {PROBLEMS}")

    pd.DataFrame(rows).to_csv(out_dir / f"summary_{problem}.csv", index=False)
    pd.DataFrame(traces).to_csv(out_dir / f"traces_{problem}.csv", index=False)
    print(f"Done {problem} in {time.perf_counter() - t0:.1f}s -> {out_dir}", flush=True)


def merge():
    """Concatenate per-problem CSVs into summary.csv / traces.csv."""
    out_dir = ROOT / "results" / "preconditioning"
    for kind in ("summary", "traces"):
        parts = [out_dir / f"{kind}_{p}.csv" for p in PROBLEMS if (out_dir / f"{kind}_{p}.csv").exists()]
        if parts:
            pd.concat([pd.read_csv(x) for x in parts], ignore_index=True).to_csv(out_dir / f"{kind}.csv", index=False)
    print("merged ->", out_dir)


if __name__ == "__main__":
    # usage: python experiments/preconditioned_silver.py Ridge|Lasso|ElasticNet|Huber-L2|merge
    arg = sys.argv[1] if len(sys.argv) > 1 else "merge"
    merge() if arg == "merge" else main(arg)
