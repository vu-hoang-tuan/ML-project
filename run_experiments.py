"""
Main End-to-End Experimental Pipeline:
"Retail Demand Forecasting Using Regularized Linear Models
 with Precomputed Gradient Descent Step Sizes"

Executes on the full Rossmann Store Sales dataset (~800k open-store training rows,
3,432 engineered dense + sparse features):
  1. Leak-free chronological feature engineering & 48-day holdout split
  2. Exact spectral precomputation of smoothness M and strong convexity m
  3. Benchmark 1: Ridge Regression (Strongly-Convex Quadratic, horizon T = 2048)
  4. Benchmark 2: Lasso Regression (Composite Smooth Convex + l1, horizon T = 2047)
  5. Benchmark 3: Elastic Net Regression (Strongly-Convex Composite, horizon T = 2047)
  6. Benchmark 4: Huber-L2 Regression (Non-Quadratic Smooth Strongly-Convex, horizon T = 256)
  7. Generates 6 publication-quality SVG figures, CSV logs, HTML dashboard, and
     Kaggle test predictions (`results/submission_silver.csv`).
"""

from __future__ import annotations
from pathlib import Path
import time
import numpy as np
import pandas as pd

from src.features import build_rossmann_dataset
from src.metrics import evaluate_predictions
from src.models import (
    ElasticNetModel,
    GramCache,
    HuberL2Model,
    LassoModel,
    RegularizedLinearModel,
    RidgeModel,
)
from src.optimizers import OptimizationResult, run_momentum_baseline, run_precomputed_gd
from src.plotting import (
    PALETTE,
    build_html_dashboard,
    render_convergence_svg,
    render_forecast_svg,
    render_fractal_schedule_svg,
)
from src.schedules import (
    chebyshev_schedule,
    constant_schedule,
    silver_convex_schedule,
    silver_restarted_proximal_schedule,
    silver_strongly_convex_schedule,
)


def summarize_run(
    res: OptimizationResult,
    model: RegularizedLinearModel,
    ds,
    use_best_checkpoint: bool = True,
) -> tuple[dict, np.ndarray]:
    """Evaluate optimization metrics and 48-day holdout retail forecasting accuracy."""
    w_eval = res.w_best_checkpoint if (use_best_checkpoint and not res.diverged) else res.w_final

    if res.diverged:
        val_pred = np.zeros(len(ds.val_meta_all), dtype=np.float64)
        f_metrics = {
            "RMSPE": float("nan"),
            "RMSE": float("nan"),
            "MAE": float("nan"),
            "Log_RMSE": float("nan"),
            "Log_R2": float("nan"),
        }
        final_gap = float("inf")
        final_gnorm = float("inf")
        sparsity_pct = 0.0
    else:
        z_val_open = ds.y_offset + model.predict_centered(ds.X_val_open, w_eval)
        val_pred, f_metrics = evaluate_predictions(z_val_open, ds.val_meta_all, ds.val_sales_all)
        # Checkpoint objective gap (or final iterate gap)
        chk_indices = [i for i, flag in enumerate(res.is_checkpoint) if flag]
        best_idx = min(chk_indices, key=lambda idx: res.objectives[idx]) if use_best_checkpoint else -1
        final_gap = float(res.obj_gaps[best_idx])
        final_gnorm = float(res.grad_norms[best_idx])
        sparsity_pct = 100.0 * float(np.mean(np.abs(w_eval) < 1e-8))

    row = {
        "Model": model.name,
        "Solver": res.solver_name,
        "M": model.M,
        "m": model.m,
        "Kappa": model.kappa,
        "Iterations": res.total_iterations,
        "Time_sec": res.total_compute_sec,
        "Final_Obj_Gap": final_gap,
        "Grad_Norm": final_gnorm,
        "Sparsity_Pct": sparsity_pct,
        "Val_RMSPE": f_metrics["RMSPE"],
        "Val_RMSE": f_metrics["RMSE"],
        "Val_MAE": f_metrics["MAE"],
        "Val_Log_R2": f_metrics.get("Log_R2", float("nan")),
        "Diverged": res.diverged,
    }
    return row, val_pred


def extract_plot_series(
    res: OptimizationResult,
    color: str,
    dashed: bool = False,
    checkpoints_only_overlay: bool = False,
) -> list[dict]:
    """Convert OptimizationResult into SVG plot series (with optional dyadic envelope)."""
    xs = np.asarray(res.iters, dtype=np.float64)
    ys = np.maximum(np.asarray(res.obj_gaps, dtype=np.float64), 1e-14)
    chk_mask = np.asarray(res.is_checkpoint, dtype=bool) & (xs > 0)

    if checkpoints_only_overlay and np.sum(chk_mask) >= 2:
        return [
            {
                "label": f"{res.solver_name} (full trajectory)",
                "x": xs,
                "y": ys,
                "color": color,
                "opacity": 0.28,
                "stroke_width": 1.3,
            },
            {
                "label": f"{res.solver_name} (dyadic checkpoints)",
                "x": xs[chk_mask],
                "y": ys[chk_mask],
                "color": color,
                "opacity": 1.0,
                "stroke_width": 2.5,
                "markers_x": xs[chk_mask],
                "markers_y": ys[chk_mask],
            },
        ]

    return [
        {
            "label": res.solver_name + (" [DIVERGED]" if res.diverged else ""),
            "x": xs,
            "y": ys,
            "color": color,
            "dashed": dashed,
            "stroke_width": 2.3,
        }
    ]


def main() -> None:
    t_global = time.perf_counter()
    root_dir = Path(__file__).resolve().parent
    data_dir = root_dir / "rossmann-store-sales"
    res_dir = root_dir / "results"
    fig_dir = res_dir / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("RETAIL DEMAND FORECASTING WITH PRECOMPUTED SILVER GD STEP SIZES")
    print("=" * 78)

    # 1. Feature Engineering
    print("\n[1/6] Building leak-free Rossmann sparse design matrices (48-day holdout)...")
    ds = build_rossmann_dataset(data_dir, val_days=48, standardize_numeric=True)
    print(
        f"  -> Train open rows : {ds.X_train.shape[0]:,} x {ds.X_train.shape[1]:,} features "
        f"(nnz = {ds.X_train.nnz:,}, density = {100.0 * ds.X_train.nnz / (ds.X_train.shape[0] * ds.X_train.shape[1]):.2f}%)"
    )
    print(f"  -> Val total rows  : {len(ds.val_meta_all):,} (open: {ds.X_val_open.shape[0]:,}, cutoff > {ds.cutoff_date.date()})")
    print(f"  -> Test total rows : {len(ds.test_meta_all):,} (open: {ds.X_test_open.shape[0]:,})")

    # 2. Spectral & Gram Precomputation
    print("\n[2/6] Precomputing exact Hessian Gram matrix & eigenvalue spectrum...")
    gram = GramCache.from_data(ds.X_train, ds.y_train_centered)
    pos_eigs = gram.eigvals[gram.eigvals > 1e-12]
    print(
        f"  -> Gram + full eigenspectrum computed in {gram.build_time_sec:.2f}s | "
        f"L_max = {gram.L_data:.6f}, min positive eig = {pos_eigs[0]:.3e}, rank = {len(pos_eigs)}/{gram.n_features}"
    )

    summary_rows: list[dict] = []
    trace_records: list[dict] = []
    svg_blocks: list[str] = []

    def record_traces(res_list: list[OptimizationResult]) -> None:
        for r in res_list:
            for it, tm, obj, gap, dsq, gn, ss, chk in zip(
                r.iters, r.times_sec, r.objectives, r.obj_gaps, r.dist_sqs, r.grad_norms, r.step_sizes, r.is_checkpoint
            ):
                trace_records.append(
                    {
                        "Model": r.model_name,
                        "Solver": r.solver_name,
                        "Iteration": it,
                        "Time_sec": tm,
                        "Objective": obj,
                        "Obj_Gap": gap,
                        "Dist_Sq": dsq,
                        "Grad_Norm": gn,
                        "Step_Size": ss,
                        "Is_Checkpoint": chk,
                    }
                )

    # Figure 1: Fractal Silver Stepsize Schedules
    conv_63 = silver_convex_schedule(63, M=1.0).stepsizes
    sc_64 = silver_strongly_convex_schedule(64, M=1.0, m=1.0 / 64.0).stepsizes
    svg1 = render_fractal_schedule_svg(
        fig_dir / "01_silver_schedules_fractal.svg",
        convex_norm_steps=conv_63,
        sc_norm_steps=sc_64,
        kappa_sc=64.0,
    )
    svg_blocks.append(svg1)

    # -------------------------------------------------------------------------
    # 3. Benchmark 1: Ridge Regression (Strongly Convex Quadratic)
    # -------------------------------------------------------------------------
    print("\n[3/6] Running Benchmark 1: Ridge Regression (Strongly-Convex Quadratic)...")
    ridge = RidgeModel(gram, lambda_2=5e-4)
    w_ridge_star = ridge.exact_minimizer()
    f_ridge_star = ridge.objective(w_ridge_star)
    z_val_exact = ds.y_offset + ridge.predict_centered(ds.X_val_open, w_ridge_star)
    _, exact_ridge_metrics = evaluate_predictions(z_val_exact, ds.val_meta_all, ds.val_sales_all)
    print(
        f"  -> {ridge.name}: M={ridge.M:.4f}, m={ridge.m:.5f}, kappa={ridge.kappa:,.1f} | "
        f"Closed-form Val RMSPE = {exact_ridge_metrics['RMSPE']:.4f}"
    )

    T_ridge = 2048
    ridge_runs = [
        run_precomputed_gd(
            ridge,
            constant_schedule(T_ridge, ridge.M, ridge.m, optimal_strongly_convex=True),
            w_star=w_ridge_star,
            f_star=f_ridge_star,
            eval_every=8,
        ),
        run_precomputed_gd(
            ridge,
            silver_strongly_convex_schedule(T_ridge, ridge.M, ridge.m),
            w_star=w_ridge_star,
            f_star=f_ridge_star,
            eval_every=4,
        ),
        run_precomputed_gd(
            ridge,
            chebyshev_schedule(T_ridge, ridge.M, ridge.m),
            w_star=w_ridge_star,
            f_star=f_ridge_star,
            eval_every=8,
        ),
        run_momentum_baseline(
            ridge,
            horizon=T_ridge,
            w_star=w_ridge_star,
            f_star=f_ridge_star,
            eval_every=8,
        ),
    ]
    record_traces(ridge_runs)

    val_preds_by_key: dict[str, np.ndarray] = {}
    for r in ridge_runs:
        row, vpred = summarize_run(r, ridge, ds)
        summary_rows.append(row)
        val_preds_by_key[f"Ridge::{r.solver_name}"] = vpred
        print(
            f"     * {r.solver_name:<34} | gap={row['Final_Obj_Gap']:.3e} | "
            f"Val RMSPE={row['Val_RMSPE']:.4f} | time={row['Time_sec']:.2f}s"
        )

    ridge_series = []
    ridge_series.extend(extract_plot_series(ridge_runs[0], PALETTE["constant"]))
    ridge_series.extend(extract_plot_series(ridge_runs[1], PALETTE["silver"], checkpoints_only_overlay=True))
    ridge_series.extend(extract_plot_series(ridge_runs[2], PALETTE["chebyshev"], checkpoints_only_overlay=True))
    ridge_series.extend(extract_plot_series(ridge_runs[3], PALETTE["momentum"], dashed=True))
    svg2 = render_convergence_svg(
        fig_dir / "02_ridge_convergence.svg",
        title=f"Benchmark 1: Ridge Regression Convergence (kappa = {ridge.kappa:,.0f}, d = {ridge.n_features:,})",
        subtitle="Strongly-Convex Silver (Paper I) accelerates pure GD without momentum; Chebyshev is optimal on pure quadratics",
        series_list=ridge_series,
        y_label="Suboptimality f(w_t) - f(w*)",
    )
    svg_blocks.append(svg2)

    # -------------------------------------------------------------------------
    # 4. Benchmark 2: Lasso Regression (Composite Smooth Convex + L1)
    # -------------------------------------------------------------------------
    print("\n[4/6] Running Benchmark 2: Lasso Regression (Composite Smooth Convex + L1)...")
    lasso = LassoModel(gram, lambda_1=2e-5)
    w_lasso_star = lasso.reference_minimizer(max_iter=8000, tol=1e-12)
    f_lasso_star = lasso.objective(w_lasso_star)
    print(
        f"  -> {lasso.name}: M={lasso.M:.4f}, m=0 (non-strongly convex) | "
        f"Ref sparsity = {100.0 * np.mean(np.abs(w_lasso_star) < 1e-8):.1f}%"
    )

    T_lasso = 2047  # 2^11 - 1 exact Silver dyadic checkpoint
    lasso_runs = [
        run_precomputed_gd(
            lasso,
            constant_schedule(T_lasso, lasso.M),
            w_star=w_lasso_star,
            f_star=f_lasso_star,
            eval_every=8,
        ),
        run_precomputed_gd(
            lasso,
            silver_convex_schedule(T_lasso, lasso.M, proximal_bound=True),
            w_star=w_lasso_star,
            f_star=f_lasso_star,
            eval_every=4,
        ),
        run_momentum_baseline(
            lasso,
            horizon=T_lasso,
            w_star=w_lasso_star,
            f_star=f_lasso_star,
            eval_every=8,
        ),
    ]
    record_traces(lasso_runs)

    for r in lasso_runs:
        row, vpred = summarize_run(r, lasso, ds)
        summary_rows.append(row)
        val_preds_by_key[f"Lasso::{r.solver_name}"] = vpred
        print(
            f"     * {r.solver_name:<34} | gap={row['Final_Obj_Gap']:.3e} | "
            f"sparsity={row['Sparsity_Pct']:.1f}% | Val RMSPE={row['Val_RMSPE']:.4f}"
        )

    lasso_series = []
    lasso_series.extend(extract_plot_series(lasso_runs[0], PALETTE["constant"]))
    lasso_series.extend(extract_plot_series(lasso_runs[1], PALETTE["silver"], checkpoints_only_overlay=True))
    lasso_series.extend(extract_plot_series(lasso_runs[2], PALETTE["momentum"], dashed=True))
    svg3 = render_convergence_svg(
        fig_dir / "03_lasso_proximal_convergence.svg",
        title=f"Benchmark 2: Lasso Proximal GD / ISTA Convergence (d = {lasso.n_features:,}, l1 = 2e-5)",
        subtitle="Silver Proximal Schedule (Bok & Altschuler COLT 2025) accelerates ISTA from O(1/t) to O(t^-1.2716) without momentum",
        series_list=lasso_series,
        x_log=True,
        x_label="Iteration t (log10 scale, dyadic checkpoints 2^k - 1 marked)",
        y_label="Composite Suboptimality F(w_t) - F(w*)",
    )
    svg_blocks.append(svg3)

    # -------------------------------------------------------------------------
    # 5. Benchmark 3: Elastic Net (Strongly-Convex Composite + Chebyshev Failure)
    # -------------------------------------------------------------------------
    print("\n[5/6] Running Benchmark 3: Elastic Net (Strongly-Convex Composite Optimization)...")
    enet = ElasticNetModel(gram, lambda_1=1.5e-5, lambda_2=5e-4)
    w_enet_star = enet.reference_minimizer(max_iter=7000, tol=1e-13)
    f_enet_star = enet.objective(w_enet_star)
    print(f"  -> {enet.name}: M={enet.M:.4f}, m={enet.m:.5f}, kappa={enet.kappa:,.1f}")

    T_enet = 2047
    enet_runs = [
        run_precomputed_gd(
            enet,
            constant_schedule(T_enet, enet.M),
            w_star=w_enet_star,
            f_star=f_enet_star,
            eval_every=8,
        ),
        run_precomputed_gd(
            enet,
            silver_convex_schedule(T_enet, enet.M, proximal_bound=True),
            w_star=w_enet_star,
            f_star=f_enet_star,
            eval_every=4,
        ),
        run_precomputed_gd(
            enet,
            silver_restarted_proximal_schedule(T_enet, enet.M, enet.m),
            w_star=w_enet_star,
            f_star=f_enet_star,
            eval_every=4,
        ),
        run_precomputed_gd(
            enet,
            chebyshev_schedule(T_enet, enet.M, enet.m, cycle_len=64),
            w_star=w_enet_star,
            f_star=f_enet_star,
            eval_every=8,
        ),
        run_momentum_baseline(
            enet,
            horizon=T_enet,
            w_star=w_enet_star,
            f_star=f_enet_star,
            eval_every=8,
        ),
    ]
    record_traces(enet_runs)

    for r in enet_runs:
        row, vpred = summarize_run(r, enet, ds)
        summary_rows.append(row)
        val_preds_by_key[f"ElasticNet::{r.solver_name}"] = vpred
        print(
            f"     * {r.solver_name:<34} | gap={row['Final_Obj_Gap']:.3e} | "
            f"sparsity={row['Sparsity_Pct']:.1f}% | Val RMSPE={row['Val_RMSPE']:.4f} | div={row['Diverged']}"
        )

    enet_series = []
    enet_series.extend(extract_plot_series(enet_runs[0], PALETTE["constant"]))
    enet_series.extend(extract_plot_series(enet_runs[1], PALETTE["silver"], checkpoints_only_overlay=True))
    enet_series.extend(extract_plot_series(enet_runs[2], PALETTE["silver_restart"], checkpoints_only_overlay=True))
    enet_series.extend(extract_plot_series(enet_runs[3], PALETTE["chebyshev"], dashed=True))
    enet_series.extend(extract_plot_series(enet_runs[4], PALETTE["momentum"], dashed=True))
    svg4 = render_convergence_svg(
        fig_dir / "04_elastic_net_convergence.svg",
        title=f"Benchmark 3: Elastic Net Proximal GD (kappa = {enet.kappa:,.0f}, l1 = 1.5e-5, l2 = 5e-4)",
        subtitle="Silver Proximal Schedules accelerate cleanly, whereas Chebyshev stepsizes break under proximal soft-thresholding",
        series_list=enet_series,
        y_label="Composite Suboptimality F(w_t) - F(w*)",
    )
    svg_blocks.append(svg4)

    # -------------------------------------------------------------------------
    # 6. Benchmark 4: Huber-L2 Regression (Non-Quadratic Smooth Strongly-Convex)
    # -------------------------------------------------------------------------
    print("\n[6/6] Running Benchmark 4: L2-Huber Regression (Non-Quadratic Smooth Convex)...")
    huber = HuberL2Model(
        ds.X_train,
        ds.y_train_centered,
        lambda_2=2e-3,
        L_data=gram.L_data,
        delta=0.12,
    )
    print(f"  -> Computing L-BFGS-B high-precision ground truth for {huber.name}...")
    w_hub_star = huber.reference_minimizer(max_iter=500, gtol=1e-11)
    f_hub_star = huber.objective(w_hub_star)
    print(f"  -> {huber.name}: M={huber.M:.4f}, m={huber.m:.5f}, kappa={huber.kappa:,.1f}")

    T_huber = 256  # 2^8 exact dyadic horizon for strongly-convex Silver
    huber_runs = [
        run_precomputed_gd(
            huber,
            constant_schedule(T_huber, huber.M, huber.m, optimal_strongly_convex=True),
            w_star=w_hub_star,
            f_star=f_hub_star,
            eval_every=8,
        ),
        run_precomputed_gd(
            huber,
            silver_strongly_convex_schedule(T_huber, huber.M, huber.m),
            w_star=w_hub_star,
            f_star=f_hub_star,
            eval_every=4,
        ),
        run_precomputed_gd(
            huber,
            chebyshev_schedule(T_huber, huber.M, huber.m),
            w_star=w_hub_star,
            f_star=f_hub_star,
            eval_every=8,
        ),
        run_momentum_baseline(
            huber,
            horizon=T_huber,
            w_star=w_hub_star,
            f_star=f_hub_star,
            eval_every=8,
        ),
    ]
    record_traces(huber_runs)

    for r in huber_runs:
        row, vpred = summarize_run(r, huber, ds)
        summary_rows.append(row)
        val_preds_by_key[f"Huber::{r.solver_name}"] = vpred
        print(
            f"     * {r.solver_name:<34} | gap={row['Final_Obj_Gap']:.3e} | "
            f"Val RMSPE={row['Val_RMSPE']:.4f} | div={row['Diverged']} | time={row['Time_sec']:.2f}s"
        )

    huber_series = []
    huber_series.extend(extract_plot_series(huber_runs[0], PALETTE["constant"]))
    huber_series.extend(extract_plot_series(huber_runs[1], PALETTE["silver"], checkpoints_only_overlay=True))
    huber_series.extend(extract_plot_series(huber_runs[2], PALETTE["chebyshev"], dashed=True))
    huber_series.extend(extract_plot_series(huber_runs[3], PALETTE["momentum"], dashed=True))
    svg5 = render_convergence_svg(
        fig_dir / "05_huber_nonquadratic_chebyshev_vs_silver.svg",
        title=f"Benchmark 4: Non-Quadratic Huber-L2 Regression (delta = 0.12, kappa = {huber.kappa:,.0f})",
        subtitle="On non-quadratic smooth objectives, Chebyshev loses quadratic polynomial cancellation while Silver guarantees acceleration",
        series_list=huber_series,
        y_label="Huber Suboptimality f(w_t) - f(w*)",
    )
    svg_blocks.append(svg5)

    # -------------------------------------------------------------------------
    # Figure 6: Holdout 48-Day Rossmann Retail Demand Forecast Visualization
    # -------------------------------------------------------------------------
    val_df_plot = ds.val_meta_all[["Date", "Sales"]].copy()
    val_df_plot["Pred_Silver_Ridge"] = val_preds_by_key[f"Ridge::{ridge_runs[1].solver_name}"]
    val_df_plot["Pred_Silver_Lasso"] = val_preds_by_key[f"Lasso::{lasso_runs[1].solver_name}"]
    val_df_plot["Pred_Silver_Huber"] = val_preds_by_key[f"Huber::{huber_runs[1].solver_name}"]

    daily_agg = val_df_plot.groupby("Date", as_index=False).sum(numeric_only=True).sort_values("Date")
    dates_str = [d.strftime("%Y-%m-%d") for d in daily_agg["Date"]]
    svg6 = render_forecast_svg(
        fig_dir / "06_rossmann_forecast_vs_actual.svg",
        dates_str=dates_str,
        actual_daily=daily_agg["Sales"].values,
        pred_series=[
            ("Silver Strongly-Convex Ridge", daily_agg["Pred_Silver_Ridge"].values, PALETTE["silver"], False),
            ("Silver Proximal Lasso (COLT'25)", daily_agg["Pred_Silver_Lasso"].values, PALETTE["momentum"], True),
            ("Silver Huber-L2 (Outlier-Robust)", daily_agg["Pred_Silver_Huber"].values, PALETTE["chebyshev"], True),
        ],
    )
    svg_blocks.append(svg6)

    # -------------------------------------------------------------------------
    # Save CSV Summaries, HTML Dashboard & Kaggle Test Submission
    # -------------------------------------------------------------------------
    summary_df = pd.DataFrame(summary_rows)
    summary_csv = res_dir / "metrics_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    traces_df = pd.DataFrame(trace_records)
    traces_csv = res_dir / "convergence_traces.csv"
    traces_df.to_csv(traces_csv, index=False)

    # Generate Kaggle test submission using the best Silver-optimized model on validation RMSPE
    valid_silver_rows = summary_df[
        summary_df["Solver"].str.contains("Silver") & (~summary_df["Diverged"])
    ].sort_values("Val_RMSPE")
    best_model_label = valid_silver_rows.iloc[0]["Model"]
    best_solver_label = valid_silver_rows.iloc[0]["Solver"]

    # Map back to best weights
    candidate_weights = {
        (ridge.name, ridge_runs[1].solver_name): (ridge, ridge_runs[1].w_best_checkpoint),
        (lasso.name, lasso_runs[1].solver_name): (lasso, lasso_runs[1].w_best_checkpoint),
        (enet.name, enet_runs[1].solver_name): (enet, enet_runs[1].w_best_checkpoint),
        (enet.name, enet_runs[2].solver_name): (enet, enet_runs[2].w_best_checkpoint),
        (huber.name, huber_runs[1].solver_name): (huber, huber_runs[1].w_best_checkpoint),
    }
    chosen_model, chosen_w = candidate_weights[(best_model_label, best_solver_label)]
    z_test_open = ds.y_offset + chosen_model.predict_centered(ds.X_test_open, chosen_w)
    test_sales_pred, _ = evaluate_predictions(z_test_open, ds.test_meta_all, y_true_sales=None)

    sub_df = pd.DataFrame(
        {
            "Id": ds.test_meta_all["Id"].values.astype(np.int32),
            "Sales": np.round(test_sales_pred, 2),
        }
    )
    sub_path = res_dir / "submission_silver.csv"
    sub_df.to_csv(sub_path, index=False)

    dashboard_path = res_dir / "dashboard.html"
    build_html_dashboard(
        dashboard_path,
        summary_rows=summary_rows,
        svg_blocks=svg_blocks,
        dataset_stats={
            "n_train": ds.X_train.shape[0],
            "n_features": ds.X_train.shape[1],
            "L_data": gram.L_data,
            "n_val": len(ds.val_meta_all),
        },
    )

    print("\n" + "=" * 78)
    print(f"DONE in {time.perf_counter() - t_global:.1f}s!")
    print(f"  * Best Silver Forecast Model : {best_model_label} [{best_solver_label}] "
          f"(Val RMSPE = {valid_silver_rows.iloc[0]['Val_RMSPE']:.4f})")
    print(f"  * Summary Table              : {summary_csv}")
    print(f"  * Convergence Traces         : {traces_csv}")
    print(f"  * Kaggle Test Submission     : {sub_path} ({len(sub_df):,} rows)")
    print(f"  * Visual HTML Dashboard      : {dashboard_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
