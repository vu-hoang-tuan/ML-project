"""
End-to-end pipeline:

  1. run_experiments.py              features, Gram matrix, Silver vs. constant / Chebyshev / momentum
  2. experiments/spectrum_diagnosis  spectrum of G and condition number under each preconditioner
  3. experiments/preconditioned_silver  preconditioned Silver GD on the 4 problems (one process each)
  4. experiments/baselines           naive forecasts, scikit-learn, SGD (flat feature set)
  5. experiments/hierarchical_forecast  hierarchical Ridge vs. LightGBM / XGBoost / RandomForest,
                                        rolling-origin CV, final holdout, solver comparison
  6. report figures and tables, then pdflatex (if available)

Each stage runs in its own process so peak memory stays within ~8 GB.

usage: python run_all.py [--from STAGE] [--only STAGE] [--no-report]
       STAGE in {benchmarks, spectrum, precond, baselines, hier, report}
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
STAGES = ["benchmarks", "spectrum", "precond", "baselines", "hier", "report"]


def run(args: list[str], cwd: Path = ROOT) -> None:
    print(f"\n$ {' '.join(args)}", flush=True)
    t = time.perf_counter()
    subprocess.run(args, cwd=cwd, check=True)
    print(f"  done in {time.perf_counter() - t:.0f}s", flush=True)


def stage(name: str, no_report: bool) -> None:
    if name == "benchmarks":
        run([PY, "run_experiments.py"])
    elif name == "spectrum":
        run([PY, "experiments/spectrum_diagnosis.py"])
    elif name == "precond":
        for problem in ("Ridge", "Lasso", "ElasticNet", "Huber-L2"):
            run([PY, "experiments/preconditioned_silver.py", problem])
        run([PY, "experiments/preconditioned_silver.py", "merge"])
    elif name == "baselines":
        run([PY, "experiments/baselines.py"])
    elif name == "hier":
        script = "experiments/hierarchical_forecast.py"
        for he in ("2015-03-09", "2015-04-26", "2015-06-13"):
            run([PY, script, "fold", he])
        for cmd in ("final", "optim", "summarize"):
            run([PY, script, cmd])
    elif name == "report":
        run([PY, "experiments/make_report_figures.py"])
        run([PY, "experiments/make_report_tables.py"])
        latex = shutil.which("pdflatex")
        if latex and not no_report:
            for _ in range(2):
                run([latex, "-interaction=nonstopmode", "main.tex"], cwd=ROOT / "report")
        elif not no_report:
            print("pdflatex not found: skipping report/main.pdf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", choices=STAGES, default=STAGES[0])
    ap.add_argument("--only", choices=STAGES)
    ap.add_argument("--no-report", action="store_true", help="skip pdflatex")
    a = ap.parse_args()
    todo = [a.only] if a.only else STAGES[STAGES.index(a.start):]
    t = time.perf_counter()
    for name in todo:
        print(f"\n===== stage: {name} =====", flush=True)
        stage(name, a.no_report)
    print(f"\nAll stages finished in {(time.perf_counter() - t) / 60:.1f} min")


if __name__ == "__main__":
    main()
