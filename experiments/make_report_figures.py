"""
Generate print-quality PDF figures for the LaTeX report (report/figures/*.pdf)
from the CSV outputs of run_experiments.py and experiments/*.py.

Colors follow a fixed categorical order (validated default palette):
  Silver = blue, Constant = orange, Chebyshev = aqua, Momentum = yellow (dashed).
Preconditioner variants (none / Jacobi / block) reuse the same order.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.schedules import silver_convex_schedule, silver_strongly_convex_schedule  # noqa: E402

FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600", "magenta": "#ee7fac"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.6,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def solver_style(name: str):
    n = name.lower()
    if "silver" in n:
        return C["blue"], "-"
    if "constant" in n:
        return C["orange"], "-"
    if "chebyshev" in n:
        return C["aqua"], "-"
    return C["yellow"], "--"  # momentum reference


PNG = ROOT / "results" / "figures" / "report"


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    PNG.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG / f"{name}.png", dpi=160)
    plt.close(fig)
    print("  saved", name)


def fig_schedules():
    a = silver_convex_schedule(63, M=1.0).stepsizes
    b = silver_strongly_convex_schedule(64, M=1.0, m=1 / 64).stepsizes
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4))
    ax[0].bar(np.arange(63), a, color=C["blue"], width=0.7)
    ax[0].axhline(2, color=INK2, lw=0.8, ls=":")
    ax[0].annotate("2/M threshold (constant step size)", xy=(40, 2), xytext=(62, 24), ha="right", color=INK2, fontsize=7.5,
                   arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax[0].set_title("Silver, smooth convex (n = 63): α_t·M = 1 + ρ^(ν(t+1)−1)", fontsize=8.5)
    ax[1].bar(np.arange(64), b, color=C["blue"], width=0.7)
    ax[1].axhline(2, color=INK2, lw=0.8, ls=":")
    ax[1].set_title("Silver, strongly convex (κ = 64, n = 64)", fontsize=8.5)
    for x in ax:
        x.set_xlabel("iteration t")
        x.grid(axis="x", visible=False)
    ax[0].set_ylabel("normalized step size α_t·M")
    save(fig, "fig1_silver_schedules")


def _plot_traces(ax, df, ycol="Obj_Gap", floor=1e-16):
    for solver, g in df.groupby("Solver", sort=False):
        col, ls = solver_style(solver)
        y = np.maximum(g[ycol].values, floor)
        ax.plot(g["Iteration"].values, y, color=col, ls=ls, label=solver, lw=1.4 if "Silver" in solver else 1.6,
                alpha=0.95)
    ax.set_yscale("log")
    ax.set_xlabel("iteration t")


def fig_benchmarks():
    t = pd.read_csv(ROOT / "results" / "convergence_traces.csv")
    # Ridge: gap and distance
    r = t[t.Model.str.startswith("Ridge")]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    _plot_traces(ax[0], r)
    ax[0].set_ylabel("f(w_t) − f*")
    ax[0].set_title("Ridge: objective gap", fontsize=9)
    for solver, g in r.groupby("Solver", sort=False):
        col, ls = solver_style(solver)
        ax[1].plot(g.Iteration, np.maximum(g.Dist_Sq / g.Dist_Sq.iloc[0], 1e-16), color=col, ls=ls, label=solver)
    sc = silver_strongly_convex_schedule(2048, 9.928582, 5e-4)
    xs = sorted(sc.theoretical_bound)
    ax[1].scatter(xs, [sc.theoretical_bound[k] for k in xs], marker="v", s=60, color=C["blue"], zorder=5,
                  edgecolor="white", linewidth=1.5, label="theoretical bound τ_n (Part I, Thm 1.1)")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("iteration t")
    ax[1].set_ylabel("‖w_t − w*‖² / ‖w_0 − w*‖²")
    ax[1].set_title("Ridge: distance to optimum (guaranteed quantity)", fontsize=9)
    h, l = ax[1].get_legend_handles_labels()
    fig.subplots_adjust(wspace=0.38)
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.07))
    save(fig, "fig2_ridge")

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for k, (prefix, title) in enumerate((("Lasso", "Lasso (λ₁ = 2·10⁻⁵)"), ("ElasticNet", "Elastic Net (κ ≈ 19.857)"))):
        _plot_traces(ax[k], t[t.Model.str.startswith(prefix) & ~t.Solver.str.contains("Restarted")])
        ax[k].set_title(title, fontsize=9)
        ax[k].set_xscale("log")
    ax[0].set_ylabel("F(w_t) − F*")
    h, l = ax[1].get_legend_handles_labels()
    fig.subplots_adjust(wspace=0.3)
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.07))
    save(fig, "fig3_lasso_enet")

    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    _plot_traces(ax, t[t.Model.str.startswith("Huber")])
    ax.set_ylabel("f(w_t) − f*")
    ax.set_title("Huber-L2 (non-quadratic, κ ≈ 4.965)", fontsize=9)
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    save(fig, "fig4_huber")


def fig_precond():
    p = ROOT / "results" / "preconditioning" / "traces.csv"
    if not p.exists():
        print("  (skip precond: no traces)")
        return
    t = pd.read_csv(p)
    geo_col = {"none": C["orange"], "jacobi": C["aqua"], "block": C["blue"]}
    geo_lbl = {"none": "no precond.", "jacobi": "Jacobi", "block": "block precond."}

    def panel(ax, prob, title, xlog=False):
        d = t[t.Problem == prob]
        for geo in ("none", "jacobi", "block"):
            for solver_key, ls, lw in (("Silver", "-", 1.5), ("Constant", ":", 1.3)):
                lbl_key = "Silver" if solver_key == "Silver" else "Constant"
                g = d[(d.Geometry == geo) & d.Solver.str.startswith(solver_key)]
                if g.empty:
                    continue
                ax.plot(g.Iteration, np.maximum(g.Gap, 1e-16), color=geo_col[geo], ls=ls, lw=lw,
                        label=f"{lbl_key} – {geo_lbl[geo]}")
        ax.set_yscale("log")
        if xlog:
            ax.set_xscale("log")
        ax.set_xlabel("iteration t")
        ax.set_title(title, fontsize=9)

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    panel(ax[0], "Ridge", "Ridge: none / Jacobi / block")
    ax[0].set_ylabel("f(w_t) − f*")
    panel(ax[1], "Huber-L2", "Huber-L2: none / Jacobi")
    h, l = ax[0].get_legend_handles_labels()
    fig.subplots_adjust(wspace=0.3)
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.07))
    save(fig, "fig5_precond_ridge_huber")

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    panel(ax[0], "Lasso", "Lasso: none / Jacobi", xlog=True)
    panel(ax[1], "ElasticNet", "Elastic Net: none / Jacobi", xlog=True)
    ax[0].set_ylabel("F(w_t) − F*")
    h, l = ax[0].get_legend_handles_labels()
    fig.subplots_adjust(wspace=0.3)
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.07))
    save(fig, "fig6_precond_lasso_enet")


HIER = ROOT / "results" / "hierarchical"


def fig_baselines():
    """Holdout RMSPE of every model family on the final 48-day window."""
    hb = ROOT / "results" / "baselines" / "baselines_summary.csv"
    hh = HIER / "holdout_scores.csv"
    m = ROOT / "results" / "metrics_summary.csv"
    if not (hb.exists() and hh.exists()):
        print("  (skip baselines)")
        return
    b = pd.read_csv(hb)[["Model", "Family", "Val_RMSPE"]]
    b["Family"] = b.Family.replace({"Linear (library)": "Flat linear (3,432 features)"})
    mm = pd.read_csv(m)
    r = mm[mm.Model.str.startswith("Ridge") & mm.Solver.str.startswith("Nesterov")].iloc[0]
    flat = pd.DataFrame([{"Model": "Ridge, 3,432 features (GD)", "Family": "Flat linear (3,432 features)", "Val_RMSPE": r.Val_RMSPE}])
    h = pd.read_csv(hh)
    fam = {"Hierarchical Ridge": "Hierarchical linear (this work)", "Blend (Hierarchical Ridge + LightGBM)": "Blend"}
    h = h.assign(Family=h.Model.map(fam).fillna("Tree ensembles"))[["Model", "Family", "Val_RMSPE"]]
    d = pd.concat([b, flat, h], ignore_index=True).sort_values("Val_RMSPE", ascending=False)
    fam_col = {"Hierarchical linear (this work)": C["blue"], "Blend": C["magenta"], "Tree ensembles": C["orange"],
               "Flat linear (3,432 features)": C["yellow"], "Naive": C["aqua"]}
    fig, ax = plt.subplots(figsize=(7.2, 0.3 * len(d) + 0.7))
    y = np.arange(len(d))
    ax.barh(y, d.Val_RMSPE, color=[fam_col.get(f, INK2) for f in d.Family], height=0.62)
    for yi, v in zip(y, d.Val_RMSPE):
        ax.text(v + 0.003, yi, f"{v:.4f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, d.Model, fontsize=7.5)
    ax.set_xlabel("Validation RMSPE (holdout 14/06-31/07/2015, lower is better)")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=f) for f, c in fam_col.items()], fontsize=7.5, loc="upper right")
    save(fig, "fig7_baselines")


def fig_rolling():
    p = HIER / "rolling_scores.csv"
    if not p.exists():
        print("  (skip rolling)")
        return
    d = pd.read_csv(p)
    order = d.groupby("Model").Val_RMSPE.mean().sort_values(ascending=False).index.tolist()
    folds = sorted(d.Fold.unique())
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    width = 0.8 / len(folds)
    shades = ["#c9d9ee", "#93b5e0", "#5d8fd0", "#1f5fae"]
    for j, f in enumerate(folds):
        sub = d[d.Fold == f].set_index("Model").reindex(order)
        ax.barh(np.arange(len(order)) + (j - (len(folds) - 1) / 2) * width, sub.Val_RMSPE, height=width * 0.92,
                color=shades[j % len(shades)], label=f"window ending {f}" + (" (holdout)" if j == len(folds) - 1 else " (CV)"))
    means = d.groupby("Model").Val_RMSPE.mean().reindex(order)
    for i, v in enumerate(means):
        ax.text(v + 0.012, i, f"mean {v:.4f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(np.arange(len(order)), order, fontsize=7.5)
    ax.set_xlabel("RMSPE per 48-day window (lower is better)")
    ax.set_xlim(0, d.Val_RMSPE.max() * 1.35)
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "fig9_rolling")


def fig_hier_solvers():
    p = HIER / "solver_traces.csv"
    if not p.exists():
        print("  (skip hier solvers)")
        return
    d = pd.read_csv(p)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for a_, geo, title in ((ax[0], "none", "No preconditioning"), (ax[1], "block", "Block preconditioning")):
        for solver in ("Constant", "Silver", "Nesterov"):
            sub = d[(d.Preconditioner == geo) & (d.Solver == solver)]
            col, ls = solver_style(solver if solver != "Nesterov" else "momentum")
            a_.plot(sub.Iteration, np.maximum(sub.Gap, 1e-16), color=col, ls=ls,
                    label={"Constant": "Constant 2/(M+m)", "Silver": "Silver (Part I)", "Nesterov": "Nesterov (momentum)"}[solver])
        a_.set_yscale("log"); a_.set_title(title, fontsize=9); a_.set_xlabel("iteration t")
    ax[0].set_ylabel("f(w_t) - f*")
    ax[1].legend(fontsize=7.5, loc="upper right")
    save(fig, "fig10_hier_solvers")


def fig_forecast():
    p = HIER / "holdout_predictions.csv"
    if not p.exists():
        print("  (skip forecast)")
        return
    df = pd.read_csv(p, parse_dates=["Date"])
    dd = df.groupby("Date").sum(numeric_only=True)
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.plot(dd.index, dd.Sales / 1e6, color=INK2, lw=1.6, label="Actual")
    ax.plot(dd.index, dd.Pred_Hierarchical / 1e6, color=C["blue"], lw=1.4, ls="--", label="Hierarchical Ridge")
    ax.set_ylabel("Total daily sales (million)")
    ax.legend(fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.autofmt_xdate()
    save(fig, "fig8_forecast")


if __name__ == "__main__":
    which = sys.argv[1:] or ["schedules", "benchmarks", "precond", "baselines", "forecast", "hier"]
    if "schedules" in which:
        fig_schedules()
    if "benchmarks" in which:
        fig_benchmarks()
    if "precond" in which:
        fig_precond()
    if "baselines" in which:
        fig_baselines()
    if "forecast" in which:
        fig_forecast()
    if "hier" in which:
        fig_rolling()
        fig_hier_solvers()
