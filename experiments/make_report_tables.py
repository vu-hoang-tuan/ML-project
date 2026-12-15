"""Build report/sections/precond_tables.tex from results/preconditioning/{summary,traces}.csv."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "results" / "preconditioning"


def sci(x):
    if not np.isfinite(x):
        return "--"
    if x <= 0:
        return r"$<\!10^{-16}$"
    m, e = f"{x:.1e}".split("e")
    return f"${m.replace('.', '{,}')}\\cdot10^{{{int(e)}}}$"


def num(x, d=4):
    return f"{x:.{d}f}".replace(".", "{,}")


def kap(x):
    if not np.isfinite(x):
        return r"$\infty$"
    return f"{x:,.1f}".replace(",", "X").replace(".", "{,}").replace("X", ".") if x < 100 else f"{x:,.0f}".replace(",", ".")


GEO = {"none": "none", "jacobi": "Jacobi", "block": "block"}
SOL = {"Constant": "Constant", "Silver": "Silver", "Nesterov": "Nesterov", "FISTA": "FISTA", "V-FISTA": "V-FISTA"}


def solver_label(s, out):
    for k, v in SOL.items():
        if s.startswith(k):
            lab = v
            break
    else:
        lab = s
    if s.startswith("Silver"):
        lab += " (dyadic checkpoint)" if out.startswith("dyadic") else " (best iterate)"
    if s.startswith(("Nesterov", "FISTA", "V-FISTA")):
        lab += " \\emph{(momentum)}"
    return lab


def iters_to(traces, prob, geo, solver, tol):
    d = traces[(traces.Problem == prob) & (traces.Geometry == geo) & (traces.Solver == solver)]
    h = d[d.Gap <= tol]
    return str(int(h.Iteration.iloc[0])) if len(h) else "$>$" + str(int(d.Iteration.max()))


def main():
    s = pd.read_csv(EXT / "summary.csv")
    t = pd.read_csv(EXT / "traces.csv")
    tol = {"Ridge": 1e-10, "Lasso": 1e-6, "ElasticNet": 1e-8, "Huber-L2": 1e-6}
    tol_tex = {"Ridge": "10^{-10}", "Lasso": "10^{-6}", "ElasticNet": "10^{-8}", "Huber-L2": "10^{-6}"}
    out = []
    for prob, title in (("Ridge", "Ridge ($n=2048$)"), ("Lasso", "Lasso ($n=2047$)"),
                        ("ElasticNet", "Elastic Net ($n=2047$)"), ("Huber-L2", "Huber--L2 ($n=256$)")):
        d = s[s.Problem == prob]
        if d.empty:
            continue
        out.append(r"\begin{table}[H]\centering\small")
        out.append(rf"\caption{{Kết quả trên {title}. Cột ``Iter.\ tới $\varepsilon$'' là iteration đầu tiên có $F-F^*\le{tol_tex[prob]}$.}}")
        out.append(r"\begin{tabular}{llcccc}\toprule")
        out.append(rf"Preconditioner & Solver & $\kappa$ & Gap $F-F^*$ & Iter.\ tới $\varepsilon$ & Val RMSPE\\\midrule")
        prev = None
        for _, r in d.iterrows():
            geo = GEO.get(r.Geometry, r.Geometry)
            if prev is not None and geo != prev:
                out.append(r"\midrule")
            cell_geo = geo if geo != prev else ""
            prev = geo
            it = iters_to(t, prob, r.Geometry, r.Solver, tol[prob])
            if r.Solver.startswith("Silver") and r.Output.startswith("dyadic"):
                it = ""  # same run as the best-iterate row
            out.append(f"{cell_geo} & {solver_label(r.Solver, r.Output)} & {kap(r.Kappa)} & {sci(r.Gap)} & {it} & {num(r.Val_RMSPE)}\\\\")
        out.append(r"\bottomrule\end{tabular}\end{table}")
        out.append("")
    (ROOT / "report" / "sections" / "precond_tables.tex").write_text("\n".join(out), encoding="utf-8")
    print("wrote precond_tables.tex")


if __name__ == "__main__":
    main()
