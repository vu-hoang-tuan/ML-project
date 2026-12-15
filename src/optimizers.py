"""
First-Order Optimization Solvers:
1. Precomputed-Stepsize Vanilla GD & Proximal GD / ISTA (zero momentum, zero internal state)
2. Momentum Baselines: Nesterov Accelerated GD (1983) and FISTA / V-FISTA (Beck & Teboulle 2009)
"""

from __future__ import annotations
from dataclasses import dataclass, field
import math
import time
import numpy as np

from src.models import RegularizedLinearModel, RidgeModel
from src.schedules import StepsizeSchedule


@dataclass
class OptimizationResult:
    """Complete optimization trajectory and final solution diagnostics."""
    solver_name: str
    model_name: str
    w_final: np.ndarray
    w_best_checkpoint: np.ndarray
    diverged: bool
    total_iterations: int
    total_compute_sec: float

    # Trajectory arrays recorded at sampled iterations (including all checkpoints)
    iters: list[int] = field(default_factory=list)
    times_sec: list[float] = field(default_factory=list)
    objectives: list[float] = field(default_factory=list)
    obj_gaps: list[float] = field(default_factory=list)
    dist_sqs: list[float] = field(default_factory=list)
    grad_norms: list[float] = field(default_factory=list)
    step_sizes: list[float] = field(default_factory=list)
    is_checkpoint: list[bool] = field(default_factory=list)
    # lowest-objective iterate among ALL logged iterates (not only checkpoints)
    w_best_iterate: np.ndarray | None = None


def _eval_gap(
    model: RegularizedLinearModel,
    w: np.ndarray,
    w_star: np.ndarray | None,
    f_star: float | None,
) -> tuple[float, float, float]:
    obj = model.objective(w)
    if isinstance(model, RidgeModel) and w_star is not None:
        gap = model.exact_suboptimality(w, w_star)
    elif f_star is not None:
        gap = max(0.0, obj - f_star)
    else:
        gap = float("nan")

    dist_sq = float(np.dot(w - w_star, w - w_star)) if w_star is not None else float("nan")
    return obj, gap, dist_sq


def run_precomputed_gd(
    model: RegularizedLinearModel,
    schedule: StepsizeSchedule,
    w0: np.ndarray | None = None,
    w_star: np.ndarray | None = None,
    f_star: float | None = None,
    eval_every: int = 1,
    divergence_norm_cap: float = 1e10,
) -> OptimizationResult:
    """
    Execute pure Gradient Descent or Proximal Gradient Descent (ISTA) using ONLY
    the precomputed stepsize sequence {alpha_t}_{t=0}^{T-1}:

        Vanilla GD  : w_{t+1} = w_t - alpha_t * grad f(w_t)
        Proximal GD : w_{t+1} = prox_{alpha_t h}(w_t - alpha_t * grad f(w_t))

    Note: Silver schedules intentionally spike above 2/M at intermediate steps
    (temporarily increasing objective/gradient norm) before cancelling errors at
    dyadic checkpoints (2^k - 1 or 2^k). We therefore track both the full trajectory
    and the best checkpoint iterate.

    `w_best_iterate` holds the iterate with the smallest objective among
    ALL logged iterates (use eval_every=1 to log all).
    This is the "output the best iterate" device of Bok & Altschuler (2025, Sec. 1.1):
    the Silver guarantee of Part I is on ||w_n - w*||^2, and the huge final step b_n
    can temporarily inflate f(w_n) - f* even while the distance contracts.
    """
    w = np.zeros(model.n_features, dtype=np.float64) if w0 is None else w0.astype(np.float64).copy()
    horizon = len(schedule.stepsizes)
    checkpoint_set = set(schedule.checkpoints)

    res = OptimizationResult(
        solver_name=schedule.name,
        model_name=model.name,
        w_final=w.copy(),
        w_best_checkpoint=w.copy(),
        diverged=False,
        total_iterations=0,
        total_compute_sec=0.0,
    )

    # Record initial state t = 0
    obj0, gap0, dist0 = _eval_gap(model, w, w_star, f_star)
    gnorm0 = model.grad_mapping_norm(w)
    res.iters.append(0)
    res.times_sec.append(0.0)
    res.objectives.append(obj0)
    res.obj_gaps.append(gap0)
    res.dist_sqs.append(dist0)
    res.grad_norms.append(gnorm0)
    res.step_sizes.append(0.0)
    res.is_checkpoint.append(True)

    best_chk_obj = obj0
    w_best_chk = w.copy()
    best_any_obj = obj0
    w_best_any = w.copy()
    cum_time = 0.0

    for t in range(horizon):
        alpha_t = float(schedule.stepsizes[t])
        t_start = time.perf_counter()
        g = model.smooth_grad(w)
        w_cand = w - alpha_t * g
        if model.is_composite:
            w_next = model.prox(w_cand, alpha_t)
        else:
            w_next = w_cand
        cum_time += time.perf_counter() - t_start

        step_num = t + 1
        w_norm = float(np.linalg.norm(w_next))
        if (not np.all(np.isfinite(w_next))) or (w_norm > divergence_norm_cap):
            res.diverged = True
            res.total_iterations = step_num
            res.total_compute_sec = cum_time
            break

        w = w_next
        res.total_iterations = step_num
        res.total_compute_sec = cum_time

        is_chk = step_num in checkpoint_set
        should_log = is_chk or (step_num == horizon) or (eval_every > 0 and step_num % eval_every == 0)

        if should_log:
            obj, gap, dist_sq = _eval_gap(model, w, w_star, f_star)
            gnorm = model.grad_mapping_norm(w)
            res.iters.append(step_num)
            res.times_sec.append(cum_time)
            res.objectives.append(obj)
            res.obj_gaps.append(gap)
            res.dist_sqs.append(dist_sq)
            res.grad_norms.append(gnorm)
            res.step_sizes.append(alpha_t)
            res.is_checkpoint.append(is_chk)

            if is_chk and obj <= best_chk_obj:
                best_chk_obj = obj
                w_best_chk = w.copy()
            if obj <= best_any_obj:
                best_any_obj = obj
                w_best_any = w.copy()

    res.w_final = w.copy()
    res.w_best_checkpoint = w_best_chk
    res.w_best_iterate = w_best_any
    return res


def run_momentum_baseline(
    model: RegularizedLinearModel,
    horizon: int,
    w0: np.ndarray | None = None,
    w_star: np.ndarray | None = None,
    f_star: float | None = None,
    eval_every: int = 1,
) -> OptimizationResult:
    """
    Reference momentum-based accelerated solver (uses internal state / auxiliary sequence y_t):
    - Unconstrained & m > 0 : Nesterov's Constant-Step AGD (beta = (sqrt(kappa)-1)/(sqrt(kappa)+1))
    - Composite & m > 0     : V-FISTA (strongly convex FISTA)
    - m == 0                : Classic FISTA (Beck & Teboulle 2009, t_{k+1} = (1 + sqrt(1 + 4 t_k^2))/2)
    """
    w = np.zeros(model.n_features, dtype=np.float64) if w0 is None else w0.astype(np.float64).copy()
    y_aux = w.copy()
    step = 1.0 / model.M

    if model.m > 0.0:
        sqrt_k = math.sqrt(model.kappa)
        fixed_beta = (sqrt_k - 1.0) / (sqrt_k + 1.0)
        solver_name = "V-FISTA (Momentum)" if model.is_composite else "Nesterov AGD (Momentum)"
    else:
        fixed_beta = None
        solver_name = "FISTA (Momentum)" if model.is_composite else "Nesterov Convex AGD"

    t_k = 1.0

    res = OptimizationResult(
        solver_name=solver_name,
        model_name=model.name,
        w_final=w.copy(),
        w_best_checkpoint=w.copy(),
        diverged=False,
        total_iterations=0,
        total_compute_sec=0.0,
    )

    obj0, gap0, dist0 = _eval_gap(model, w, w_star, f_star)
    gnorm0 = model.grad_mapping_norm(w)
    res.iters.append(0)
    res.times_sec.append(0.0)
    res.objectives.append(obj0)
    res.obj_gaps.append(gap0)
    res.dist_sqs.append(dist0)
    res.grad_norms.append(gnorm0)
    res.step_sizes.append(0.0)
    res.is_checkpoint.append(True)

    best_obj = obj0
    w_best = w.copy()
    cum_time = 0.0

    for t in range(horizon):
        t_start = time.perf_counter()
        g = model.smooth_grad(y_aux)
        w_cand = y_aux - step * g
        w_next = model.prox(w_cand, step) if model.is_composite else w_cand

        if fixed_beta is not None:
            y_next = w_next + fixed_beta * (w_next - w)
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_k * t_k))
            y_next = w_next + ((t_k - 1.0) / t_next) * (w_next - w)
            t_k = t_next

        cum_time += time.perf_counter() - t_start
        w = w_next
        y_aux = y_next

        step_num = t + 1
        res.total_iterations = step_num
        res.total_compute_sec = cum_time

        is_dyadic = ((step_num & (step_num - 1)) == 0) or (((step_num + 1) & step_num) == 0)
        should_log = is_dyadic or (step_num == horizon) or (eval_every > 0 and step_num % eval_every == 0)

        if should_log:
            obj, gap, dist_sq = _eval_gap(model, w, w_star, f_star)
            gnorm = model.grad_mapping_norm(w)
            res.iters.append(step_num)
            res.times_sec.append(cum_time)
            res.objectives.append(obj)
            res.obj_gaps.append(gap)
            res.dist_sqs.append(dist_sq)
            res.grad_norms.append(gnorm)
            res.step_sizes.append(step)
            res.is_checkpoint.append(True)
            if obj <= best_obj:
                best_obj = obj
                w_best = w.copy()

    res.w_final = w.copy()
    res.w_best_checkpoint = w_best
    return res
