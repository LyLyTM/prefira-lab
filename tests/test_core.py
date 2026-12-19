import math
import unittest

from prefira_lab.core import (
    SubspaceAdam, alignment_decomposition, coupling_expectations,
    jacobi_eig, make_optimizer, matrix_coupling_expectations,
    orthonormality_error, run_coupling, run_quadratic, run_zero_scaling,
    stale_momentum_q, top_svd_basis, transport_alignment, zeros,
)


class TestLinearAlgebra(unittest.TestCase):
    def test_jacobi_eig_diagonal(self):
        vals, V = jacobi_eig([[3.0, 0.0], [0.0, 1.0]])
        self.assertAlmostEqual(vals[0], 3.0)
        self.assertAlmostEqual(vals[1], 1.0)

    def test_jacobi_eig_symmetric(self):
        vals, _ = jacobi_eig([[2.0, 1.0], [1.0, 2.0]])
        self.assertAlmostEqual(vals[0], 3.0, places=9)
        self.assertAlmostEqual(vals[1], 1.0, places=9)

    def test_top_svd_basis_orthonormal(self):
        G = [[float((i * 7 + j * 3) % 5 - 2) for j in range(6)]
             for i in range(9)]
        P = top_svd_basis(G, 3)
        self.assertLess(orthonormality_error(P), 1e-9)

    def test_top_svd_basis_picks_dominant_row(self):
        G = zeros(4, 4)
        G[2][2] = 5.0
        G[0][0] = 1.0
        P = top_svd_basis(G, 1)
        self.assertAlmostEqual(abs(P[2][0]), 1.0, places=9)
        self.assertAlmostEqual(P[0][0], 0.0, places=9)


class TestZeroScaling(unittest.TestCase):
    def test_fira_stuck_forever(self):
        r = run_zero_scaling("fira", steps=2000)
        self.assertAlmostEqual(r["grad_norm"], 0.5, places=12)
        self.assertEqual(r["q1_max"], 0.0)

    def test_galore_prescale_ema_also_stuck(self):
        for name in ("galore", "prescale", "ema"):
            r = run_zero_scaling(name, steps=500)
            self.assertAlmostEqual(r["grad_norm"], 0.5, places=12, msg=name)

    def test_lower_clip_rescues(self):
        for name in ("fira_clip", "prefira"):
            r = run_zero_scaling(name, steps=2000)
            self.assertLess(r["grad_norm"], 1e-3, msg=name)

    def test_matrix_level_scaling_rescues_partially(self):
        # one scalar q > 0 from the noise columns leaks into column 1
        r = run_zero_scaling("matrix_fira", steps=2000)
        self.assertLess(r["grad_norm"], 0.01)
        self.assertGreater(r["s1_mean"], 0.0)

    def test_signal_above_noise_threshold_escapes(self):
        # rank 9: smallest noise singular value is sigma_tilde*1 = 1;
        # signal L*lam = 2 enters the subspace and PreFira converges
        r = run_zero_scaling("prefira", steps=500, rank=9, lam=2.0)
        self.assertLess(r["grad_norm"], 1e-3)

    def test_fira_q_blowup_on_escape(self):
        # ...but fresh Fira explodes on the way out: as the signal decays
        # ||R_:,1|| -> 0 while momentum keeps ||N_:,1|| alive, so
        # q_1 ~ ||N||/(||R||+eps) grows without bound (eps=1e-8) and the
        # amplified residual overshoots ever harder.  Larger eps or an
        # upper clip on q rescues it; the paper only clips below.
        r = run_zero_scaling("fira", steps=500, rank=9, lam=2.0)
        self.assertGreater(r["grad_norm"], 1e6)
        r_eps = run_zero_scaling("fira", steps=500, rank=9, lam=2.0,
                                 eps=1e-3)
        self.assertLess(r_eps["grad_norm"], 1e-3)
        r_cap = run_zero_scaling("fira", steps=500, rank=9, lam=2.0,
                                 clip_high=2.0)
        self.assertLess(r_cap["grad_norm"], 1e-3)

    def test_any_rank_below_n_stuck(self):
        for rank in (1, 4, 9):
            r = run_zero_scaling("fira", steps=300, rank=rank)
            self.assertAlmostEqual(r["grad_norm"], 0.5, places=12)


class TestCoupling(unittest.TestCase):
    def test_decomposition_exact(self):
        d = alignment_decomposition()
        self.assertAlmostEqual(d["E_qa"], -29.0 / 18.0)
        self.assertAlmostEqual(d["cov"], -26.0 / 9.0)
        self.assertAlmostEqual(d["E_q"] * d["E_a"] + d["cov"], d["E_qa"])

    def test_fresh_total_matches_figure(self):
        e = coupling_expectations()
        self.assertAlmostEqual(e["fresh_total"], -25.0 / 18.0)
        self.assertAlmostEqual(e["hist_total"], 1.5)

    def test_coupling_strength_threshold(self):
        # sign flips where Cov term outweighs product of means
        lo = coupling_expectations(coupling=0.3)["fresh_total"]
        hi = coupling_expectations(coupling=0.6)["fresh_total"]
        self.assertGreater(lo, 0.0)
        self.assertLess(hi, 0.0)

    def test_batch_averaging_dilutes_coupling(self):
        e1 = coupling_expectations(batch=1)["fresh_total"]
        e8 = coupling_expectations(batch=8)["fresh_total"]
        self.assertLess(e1, 0.0)
        self.assertGreater(e8, e1)

    def test_lower_clip_does_not_fix_coupling(self):
        e = coupling_expectations(clip_low=0.1)
        self.assertLess(e["fresh_total"], 0.0)

    def test_upper_clip_can_fix_coupling(self):
        e = coupling_expectations(clip_high=0.8)
        self.assertGreater(e["fresh_total"], 0.0)

    def test_dynamics_diverge_fresh_converge_historical(self):
        z_fira = sum(run_coupling("fira", seed=s) for s in range(16)) / 16
        z_pre = sum(run_coupling("prefira", seed=s) for s in range(16)) / 16
        self.assertGreater(z_fira, 10.0)
        self.assertLess(z_pre, 10.0)

    def test_limiter_does_not_fix_sign(self):
        z = sum(run_coupling("fira", seed=s, limiter_gamma=1.01)
                for s in range(16)) / 16
        self.assertGreater(z, 10.0)

    def test_matrix_oracle_coupling_from_q_formula(self):
        e = matrix_coupling_expectations()
        self.assertAlmostEqual(e["fresh"], -46.0 / 9.0, places=9)
        self.assertAlmostEqual(e["historical"], 34.0 / 9.0, places=9)


class TestOptimizerMechanics(unittest.TestCase):
    def test_historical_scale_fixed_before_sample(self):
        # two different current gradients, same history -> same applied s
        def run(G_last):
            opt = make_optimizer("prefira", 4, 3, rank=2, tau=1000)
            opt.step([[1.0, 0.0, 2.0]] * 4)
            opt.step(G_last)
            return opt.last["s"]
        s1 = run([[0.0, 5.0, 0.0]] * 4)
        s2 = run([[9.0, 9.0, 9.0]] * 4)
        self.assertEqual(s1, s2)

    def test_rho0_is_one_step_delay(self):
        opt = make_optimizer("prescale", 2, 1, rank=1, fixed_P=[[1.0], [0.0]],
                             beta1=0.0, beta2=0.0, eps=0.0)
        opt.step([[2.0], [0.0]])          # q = 1/2
        opt.step([[4.0], [1.0]])          # applied s must be previous q
        self.assertAlmostEqual(opt.last["s"][0], 0.5)

    def test_stale_momentum_q_blowup(self):
        r = stale_momentum_q(eps=1e-8)
        self.assertGreater(r["q"], 1e6)
        r2 = stale_momentum_q(eps=1e-2)
        self.assertLess(r2["q"], 200.0)

    def test_transport_never_worse_angle(self):
        for ang in (10, 30, 60):
            for seed in range(4):
                r = transport_alignment(ang, seed=seed)
                self.assertGreaterEqual(r["cos_transport"] + 1e-9,
                                        r["cos_retain"])

    def test_state_floats_prefira_extra_on(self):
        fira = make_optimizer("fira", 64, 64, rank=8)
        pre = make_optimizer("prefira", 64, 64, rank=8)
        self.assertEqual(pre.state_floats() - fira.state_floats(), 64)

    def test_full_rank_residual_vanishes(self):
        opt = make_optimizer("fira", 4, 3, rank=4, tau=1)
        opt.step([[1.0, 2.0, 3.0], [0.0, 1.0, 0.0],
                  [2.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
        self.assertLess(max(abs(x) for row in opt.last["E"] for x in row),
                        1e-9)


class TestBenignQuadratic(unittest.TestCase):
    def test_residual_helps_vs_galore(self):
        kw = dict(m=12, n=6, steps=250, tau=25)
        gal = sum(run_quadratic("galore", seed=s, **kw)["loss"]
                  for s in range(3)) / 3
        pre = sum(run_quadratic("prefira", seed=s, **kw)["loss"]
                  for s in range(3)) / 3
        self.assertLess(pre, gal)

    def test_deterministic_given_seed(self):
        kw = dict(m=12, n=6, steps=50, tau=25)
        a = run_quadratic("prefira", seed=3, **kw)["loss"]
        b = run_quadratic("prefira", seed=3, **kw)["loss"]
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
