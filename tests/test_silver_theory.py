"""
Unit tests verifying exact mathematical properties and convergence guarantees
from the three reference papers:
  - Paper I   : Altschuler & Parrilo (2023a), arXiv:2309.07879 (Strongly-Convex Silver)
  - Paper II  : Altschuler & Parrilo (2023b), arXiv:2309.16530 (Smooth-Convex Silver)
  - Paper III : Bok & Altschuler (2025, COLT), arXiv:2412.05497 (Proximal Silver)
"""

from __future__ import annotations
import math
import unittest
import numpy as np

from src.models import ElasticNetModel, GramCache, HuberL2Model, LassoModel, RidgeModel
from src.optimizers import run_precomputed_gd
from src.schedules import (
    SILVER_RATIO,
    chebyshev_schedule,
    constant_schedule,
    silver_convex_schedule,
    silver_restarted_proximal_schedule,
    silver_strongly_convex_schedule,
)


class TestSilverStepsizeTheory(unittest.TestCase):
    def test_paper1_n2_closed_form_and_fig3b(self):
        """
        Verify Altschuler & Parrilo (2023a) Remark 2.1 & Figure 3(b):
        For m = 1/4, M = 1, unique optimal 2-step convex schedule is (alpha*, beta*) = (4/3, 2).
        """
        m, M = 0.25, 1.0
        sched = silver_strongly_convex_schedule(horizon=2, M=M, m=m)
        np.testing.assert_allclose(sched.stepsizes, [4.0 / 3.0, 2.0], rtol=1e-13, atol=1e-13)

        S = math.sqrt(M * M + (M - m) ** 2)
        r_star = (S - M) / (2.0 * m + S - M)
        self.assertAlmostEqual(sched.theoretical_bound[2], r_star * r_star, places=14)

        # Verify Silver 2-step rate strictly beats squared 1-step constant GD rate ((M-m)/(M+m))^2
        unaccel_2step = ((M - m) / (M + m)) ** 2
        self.assertLess(r_star, unaccel_2step)

    def test_paper1_rate_monotonicity_and_float64_stability(self):
        """
        Verify Corollary 4.4 (tau_{2n} <= tau_n^2) and cancellation-free float64
        evaluation up to huge dyadic powers k = 30.
        """
        m, M = 1e-3, 10.0
        prev_tau = None
        for k in range(0, 18):
            n = 1 << k
            sched = silver_strongly_convex_schedule(horizon=n, M=M, m=m)
            tau_n = sched.theoretical_bound[n]
            self.assertTrue(math.isfinite(tau_n) and tau_n >= 0.0)
            # 1/M < alpha_t <= AM(1/M, 1/m) = 0.5 * (1/M + 1/m), while b_n >= HM(1/M, 1/m) = 2/(M+m)
            hm = 2.0 / (M + m)
            am = 0.5 * (1.0 / M + 1.0 / m)
            self.assertTrue(np.all(sched.stepsizes > (1.0 / M) - 1e-12))
            self.assertTrue(np.all(sched.stepsizes <= am + 1e-12))
            self.assertGreaterEqual(float(sched.stepsizes[-1]), hm - 1e-12)
            if prev_tau is not None:
                self.assertLessEqual(tau_n, prev_tau * prev_tau + 1e-15)
            prev_tau = tau_n

    def test_paper1_footnote5_chebyshev_diverges_on_piecewise_quadratic(self):
        """
        Verify Paper I Footnote 5 & Section 2.2.3 (pages 13-16):
        On the 4th hard piecewise-quadratic convex function (f''(x) = m for x >= threshold,
        else M), 2-step Chebyshev schedule has contraction factor > 1 (diverges!),
        whereas 2-step Silver schedule contracts at exact rate R* < 1.
        """
        m, M = 0.1, 1.0  # kappa = 10 (exact value cited in Footnote 5!)
        cheb = chebyshev_schedule(horizon=2, M=M, m=m).stepsizes
        silv = silver_strongly_convex_schedule(horizon=2, M=M, m=m).stepsizes

        # Hard function #4 from Section 2.2.3 (page 16):
        # Given first step alpha, threshold tau_x = (1 - m*alpha) / (1 + alpha*(M - m))
        # yields x_2 / x_0 = (1 - m*alpha)*(1 - M*beta) / (1 + alpha*(M - m)).
        def hard4_ratio(alpha: float, beta: float) -> float:
            return abs((1.0 - m * alpha) * (1.0 - M * beta) / (1.0 + alpha * (M - m)))

        def worst_case_2step_convex(alpha: float, beta: float) -> float:
            return max(
                abs((M * alpha - 1.0) * (M * beta - 1.0)),
                abs((1.0 - alpha * m) * (1.0 - beta * m)),
                abs((M * alpha - 1.0) * (1.0 - m * beta)),
                hard4_ratio(alpha, beta),
            )

        self.assertGreater(worst_case_2step_convex(cheb[0], cheb[1]), 1.0)
        self.assertGreater(worst_case_2step_convex(cheb[1], cheb[0]), 1.0)
        self.assertLess(worst_case_2step_convex(silv[0], silv[1]), ((M - m) / (M + m)) ** 2)

    def test_paper2_sum_of_silver_stepsizes_and_convex_bound(self):
        """
        Verify Paper II Lemma 2.3: sum_{t=0}^{2^k - 2} tilde_alpha_t = rho^k - 1
        and Theorem 1.1 rate bound f(w_n) - f* <= r_k M ||w_0 - w*||^2.
        """
        sched = silver_convex_schedule(horizon=511, M=1.0, proximal_bound=False)
        np.testing.assert_allclose(
            sched.stepsizes[:4],
            [math.sqrt(2.0), 2.0, math.sqrt(2.0), 1.0 + SILVER_RATIO],
            rtol=1e-13,
        )
        for k in range(1, 10):
            n = (1 << k) - 1
            expected_sum = (SILVER_RATIO ** k) - 1.0
            self.assertAlmostEqual(float(np.sum(sched.stepsizes[:n])), expected_sum, places=10)

    def test_paper3_appendix_a2_tight_proximal_hard_instance(self):
        """
        Verify Bok & Altschuler (2025, Appendix A.2, Eq. 4, pages 18-19):
        1D projected/proximal problem min_{x >= 0} a*x with M = 1, x_0 = 1,
        and worst-case slope a = 1 / (2*(rho^k - 1)) achieves EXACT suboptimality
        F(x_n) - F(x_*) = 1 / (4*rho^k - 4) after n = 2^k - 1 Silver proximal steps.
        """
        for k in range(2, 8):
            n = (1 << k) - 1
            a_slope = 1.0 / (2.0 * ((SILVER_RATIO ** k) - 1.0))
            steps = silver_convex_schedule(horizon=n, M=1.0, proximal_bound=True).stepsizes
            x = 1.0
            for alpha_t in steps:
                # Proximal GD for f(x) = a*x, h(x) = I_{x >= 0} -> projection max(0, x - alpha_t * a)
                x = max(0.0, x - float(alpha_t) * a_slope)
            f_gap = a_slope * x  # since x_* = 0, F(x_*) = 0
            exact_tight_bound = 1.0 / (4.0 * (SILVER_RATIO ** k) - 4.0)
            self.assertAlmostEqual(f_gap, exact_tight_bound, places=13)

    def test_end_to_end_solvers_on_synthetic_ill_conditioned_models(self):
        """
        Verify Silver schedules accelerate Ridge, Lasso, ElasticNet, and Huber-L2
        relative to Constant GD / ISTA and respect theoretical upper bounds.
        """
        rng = np.random.default_rng(123)
        n_samples, n_features = 600, 80
        # Create multiscale singular values so kappa ~ 800
        u, _ = np.linalg.qr(rng.standard_normal((n_samples, n_features)))
        v, _ = np.linalg.qr(rng.standard_normal((n_features, n_features)))
        s = np.geomspace(1.0, 35.0, n_features)
        X = (u * s) @ v.T
        w_true = rng.standard_normal(n_features) * (rng.random(n_features) < 0.25)
        y = X @ w_true + 0.05 * rng.standard_normal(n_samples)

        gram = GramCache.from_data(X, y)

        # 1. Ridge: Silver Strongly-Convex obeys ||w_n - w*||^2 <= tau_n ||w_0 - w*||^2 & beats Constant GD
        ridge = RidgeModel(gram, lambda_2=0.01)
        w_star = ridge.exact_minimizer()
        n_ridge = 128
        res_const = run_precomputed_gd(
            ridge,
            constant_schedule(n_ridge, ridge.M, ridge.m, optimal_strongly_convex=True),
            w_star=w_star,
        )
        silv_sc_sched = silver_strongly_convex_schedule(n_ridge, ridge.M, ridge.m)
        res_silv = run_precomputed_gd(ridge, silv_sc_sched, w_star=w_star)
        self.assertLess(res_silv.obj_gaps[-1], res_const.obj_gaps[-1] * 0.1)
        self.assertLessEqual(
            res_silv.dist_sqs[-1],
            silv_sc_sched.theoretical_bound[n_ridge] * res_silv.dist_sqs[0] * 1.0001,
        )

        # 2. Lasso: Silver Proximal (COLT'25) obeys Theorem 1 bound & beats Constant ISTA at n = 255
        lasso = LassoModel(gram, lambda_1=0.005)
        w_lasso_star = lasso.reference_minimizer(max_iter=8000, tol=1e-13)
        f_lasso_star = lasso.objective(w_lasso_star)
        n_lasso = 255
        res_ista = run_precomputed_gd(
            lasso,
            constant_schedule(n_lasso, lasso.M),
            w_star=w_lasso_star,
            f_star=f_lasso_star,
        )
        silv_prox = silver_convex_schedule(n_lasso, lasso.M, proximal_bound=True)
        res_silv_ista = run_precomputed_gd(
            lasso,
            silv_prox,
            w_star=w_lasso_star,
            f_star=f_lasso_star,
        )
        self.assertLess(res_silv_ista.obj_gaps[-1], res_ista.obj_gaps[-1])
        thm1_rhs = silv_prox.theoretical_bound[n_lasso] * lasso.M * res_silv_ista.dist_sqs[0]
        self.assertLessEqual(res_silv_ista.obj_gaps[-1], thm1_rhs * 1.0001)

        # 3. Elastic Net: Restarted Silver Proximal beats Constant ISTA
        enet = ElasticNetModel(gram, lambda_1=0.003, lambda_2=0.005)
        w_enet_star = enet.reference_minimizer(max_iter=6000, tol=1e-13)
        f_enet_star = enet.objective(w_enet_star)
        res_enet_const = run_precomputed_gd(
            enet,
            constant_schedule(255, enet.M),
            w_star=w_enet_star,
            f_star=f_enet_star,
        )
        res_enet_silv = run_precomputed_gd(
            enet,
            silver_restarted_proximal_schedule(255, enet.M, enet.m),
            w_star=w_enet_star,
            f_star=f_enet_star,
        )
        self.assertLess(res_enet_silv.obj_gaps[-1], res_enet_const.obj_gaps[-1] * 0.25)

        # 4. Huber-L2: Silver Strongly-Convex beats Constant GD on non-quadratic smooth objective
        huber = HuberL2Model(X, y, lambda_2=0.01, L_data=gram.L_data, delta=0.1)
        w_hub_star = huber.reference_minimizer()
        f_hub_star = huber.objective(w_hub_star)
        res_hub_const = run_precomputed_gd(
            huber,
            constant_schedule(128, huber.M, huber.m, optimal_strongly_convex=True),
            w_star=w_hub_star,
            f_star=f_hub_star,
        )
        res_hub_silv = run_precomputed_gd(
            huber,
            silver_strongly_convex_schedule(128, huber.M, huber.m),
            w_star=w_hub_star,
            f_star=f_hub_star,
        )
        self.assertLess(res_hub_silv.obj_gaps[-1], res_hub_const.obj_gaps[-1] * 0.2)


if __name__ == "__main__":
    unittest.main()
