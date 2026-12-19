"""Unit tests for signature.esig_mfc (signature moment matching MFC, dual optimisation).

Notation of the draft (``doc/sig-moment-matching.pdf``): dual variable ``lam`` (lambda), target ``y``,
word weights ``kappa`` (``D_kappa``), EFM rates ``mu``. Tests 9--12 are the core correctness checks:
9--10 validate the optimiser exactly on the sample-average problem, 11 validates the theory
(Boue--Dupuis log and sign) on a problem solvable by hand, and 12 pins the convention that ``lambda``
itself is the terminal tensor of ``sig_control``. Tests 25--31 cover the volatility model (spec §10).
Slow tests run only with ``RUN_SLOW=1``.
"""
from __future__ import annotations

import os
import unittest

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import signature.tensor_algebra as ta
import signature.esig_mfc as em
import signature.sig_control as sc
from signature.expected_signature import expected_bm_signature
from signature.words import number_of_words_up_to_trunc, word_to_index


RUN_SLOW = os.environ.get("RUN_SLOW", "0") == "1"
T = 1.0


def idx(word: int) -> int:
    return int(word_to_index(word, 2))


def brownian_sample(N: int, M: int, n_steps: int = 50, seed: int = 0, T: float = T):
    t_grid, W = em.brownian_paths(T, n_steps, M, seed)
    return em.path_signatures(W, t_grid, N), W


def discrete_bm_expected_signature(cone: em.ConeSpec, n_steps: int, T: float = T) -> np.ndarray:
    """Exact expected signature of the piecewise-linear interpolation of (t, W_t) on a uniform grid:
    the n-fold tensor power of E[exp(dt e1 + dW e2)], whose word-v coefficient is
    dt^{|v|_1} E[dW^{|v|_2}] / |v|! with Gaussian moments E[dW^{2j}] = (2j-1)!! dt^j."""
    from math import factorial
    dt = T / n_steps
    lengths = np.array([len(str(w)) if w else 0 for w in cone.words])
    k2 = cone.state_degree
    k1 = lengths - k2

    def gauss_moment(j):
        return 0.0 if j % 2 else float(np.prod(np.arange(j - 1, 0, -2))) * dt ** (j / 2)

    seg = np.array([dt ** k1[i] * gauss_moment(k2[i]) / factorial(lengths[i]) for i in range(cone.n_sig)])
    seg_ts = ta.TensorSequence(array=jnp.asarray(seg), trunc=cone.trunc, dim=2)
    acc = seg_ts
    for _ in range(n_steps - 1):
        acc = ta.tensor_prod(acc, seg_ts)
    return np.asarray(acc.array)


def random_cone_point(cone: em.ConeSpec, rng, scale: float, lead_low: float, lead_high: float,
                      level_decay: float = 1.0) -> jnp.ndarray:
    """A random point of K with leads in [-lead_high, -lead_low] and free coefficients of size
    ``scale * level_decay**(|v| - 1)``."""
    lengths = np.array([len(str(w)) if w else 0 for w in cone.words])
    lam = rng.normal(size=cone.n_sig) * scale * level_decay ** np.maximum(lengths - 1, 0)
    lam[list(cone.lead_idx)] = -rng.uniform(lead_low, lead_high, size=len(cone.lead_idx))
    lam = em.project(jnp.asarray(lam), cone)
    assert em.in_cone(lam, cone)
    return lam


class TestTargetPaths(unittest.TestCase):
    def test_target_paths(self):
        M, n_steps = 20_000, 50
        # OU and CIR: exact transitions, terminal mean and variance in closed form
        th, mu, x0 = 3.0, 0.5, 0.2
        _, X = em.target_paths("ou", T, n_steps, M, seed=0, theta=th, mu=mu, sigma=1.0, x0=x0)
        self.assertEqual(X.shape, (M, n_steps + 1))
        mean, var = mu + (x0 - mu) * np.exp(-th * T), (1 - np.exp(-2 * th * T)) / (2 * th)
        self.assertLess(abs(X[:, -1].mean() - mean), 5 * np.sqrt(var / M))
        self.assertLess(abs(X[:, -1].var() / var - 1), 5 * np.sqrt(2 / M))

        a, b, sg, x0 = 2.0, 1.0, 1.0, 0.5
        _, X = em.target_paths("cir", T, n_steps, M, seed=1, a=a, b=b, sigma=sg, x0=x0)
        e = np.exp(-a * T)
        mean = b + (x0 - b) * e
        var = x0 * sg ** 2 / a * (e - e ** 2) + b * sg ** 2 / (2 * a) * (1 - e) ** 2
        self.assertTrue(np.all(X >= 0))
        self.assertLess(abs(X[:, -1].mean() - mean), 5 * np.sqrt(var / M))
        self.assertLess(abs(X[:, -1].var() / var - 1), 0.1)

        # double well started at the barrier top: symmetric and bimodal around +-1
        _, X = em.target_paths("double_well", T, n_steps, M, seed=2, h=1.0)
        XT = X[:, -1]
        self.assertLess(abs(XT.mean()), 5 * XT.std() / np.sqrt(M))
        hist, edges = np.histogram(XT, bins=40, range=(-2, 2), density=True)
        centers = 0.5 * (edges[1:] + edges[:-1])
        peak = hist[np.abs(np.abs(centers) - 1) < 0.25].mean()
        self.assertGreater(peak, 1.5 * hist[np.abs(centers) < 0.1].mean())

        # W^2 from x0: X = (x0 + W)^2, so E[X_T - X_0] = T
        _, X = em.target_paths("w2", T, n_steps, M, seed=3, x0=1.0)
        np.testing.assert_allclose(X[:, 0], 1.0)
        self.assertLess(abs((X[:, -1] - 1.0).mean() - T), 5 * (X[:, -1] - 1.0).std() / np.sqrt(M))

        # RL fBM with shifted kernel: Var X_t = eta^2 ((t + delta)^{2H} - delta^{2H}) / (2H)
        for H, delta in [(0.1, 0.0), (0.1, 0.01), (0.8, 0.01)]:
            t_grid, X = em.target_paths("rl_fbm", T, n_steps, M, seed=4, H=H, delta=delta, x0=0.3)
            np.testing.assert_allclose(X[:, 0], 0.3)
            var = (t_grid + delta) ** (2 * H) - delta ** (2 * H)
            for k in (1, n_steps // 2, n_steps):
                self.assertLess(abs(X[:, k].var() / var[k] - 1), 5 * np.sqrt(2 / M))
        with self.assertRaises(ValueError):
            em.target_paths("rl_fbm", T, n_steps, 10, seed=0, H=1.2)

        # Stein-Stein log-price: S = exp(X) is a martingale, E[X_T] = -1/2 int_0^T E[vol_t^2] dt
        k, th, nu = 4.0, 0.2, 0.3
        _, X = em.target_paths("stein_stein", T, n_steps, M, seed=5, sigma0=th, kappa=k, theta=th, nu=nu,
                               rho=-0.7, x0=0.0)
        np.testing.assert_allclose(X[:, 0], 0.0)
        ST = np.exp(X[:, -1])
        self.assertLess(abs(ST.mean() - 1.0), 5 * ST.std() / np.sqrt(M))
        int_var = th ** 2 * T + nu ** 2 / (2 * k) * (T - (1 - np.exp(-2 * k * T)) / (2 * k))
        self.assertLess(abs(X[:, -1].mean() + 0.5 * int_var), 5 * X[:, -1].std() / np.sqrt(M))

        # deterministic sine: M identical paths; a single path has an exact expected signature (s.e. 0)
        t_grid, X = em.target_paths("sin", T, n_steps, 3, seed=0, a=0.3, omega=2.0, x0=0.1)
        np.testing.assert_allclose(X, np.tile(0.1 + 0.3 * np.sin(2.0 * t_grid), (3, 1)))
        S1 = em.path_signatures(X[:1], t_grid, 3)
        m1, se1 = em.expected_signature(S1)
        np.testing.assert_allclose(m1, S1[:, 0])
        np.testing.assert_array_equal(se1, 0.0)
        with self.assertRaises(ValueError):
            em.word_weights("inverse_variance", S1, em.make_b_cone(3))

        with self.assertRaises(ValueError):
            em.target_paths("nope", T, n_steps, 10, seed=0)
        with self.assertRaises(TypeError):
            em.target_paths("ou", T, n_steps, 10, seed=0, bogus=1.0)

    def test_rl_fbm_covariance(self):
        """The quadrature covariance of the shifted RL kernel against exact cases."""
        t = np.linspace(0.0, T, 101)[1:]
        # H = 1/2, eta = 1: K = 1, X = W, Cov = min(s, t)
        np.testing.assert_allclose(em.esig_mfc._rl_fbm_covariance(t, 0.5, 0.0, 1.0),
                                   np.minimum.outer(t, t), atol=1e-14)
        # H = 3/2 is outside (0, 1) but K(u) = u + delta is polynomial: Cov(X_s, X_t) in closed form
        delta = 0.1
        s_, t_ = np.minimum.outer(t, t), np.maximum.outer(t, t)
        h = t_ - s_
        u = s_
        exact = (u ** 3 / 3 + (2 * delta + h) * u ** 2 / 2 + delta * (delta + h) * u)
        np.testing.assert_allclose(em.esig_mfc._rl_fbm_covariance(t, 1.5, delta, 1.0), exact, rtol=1e-12)


class TestCone(unittest.TestCase):
    def test_cone_bookkeeping(self):
        cone = em.make_b_cone(7)
        self.assertEqual((cone.n, cone.m), (3, 3))
        self.assertEqual([int(cone.words[i]) for i in cone.lead_idx], [222222, 2222221])
        forced = sorted(int(w) for w in cone.words[cone.forced_mask])
        expected = sorted([2222222] + [int("2" * k + "1" + "2" * (6 - k)) for k in range(6)])
        self.assertEqual(forced, expected)
        self.assertEqual(int(cone.free_mask.sum()), 245)
        self.assertEqual(int(cone.active_mask.sum()), 247)
        # the three classes partition the non-empty words
        classes = cone.free_mask.astype(int) + cone.forced_mask.astype(int) + cone.lead_mask.astype(int)
        np.testing.assert_array_equal(classes[1:], 1)
        self.assertEqual(classes[0], 0)
        np.testing.assert_array_equal(cone.upper[list(cone.lead_idx)], -cone.eps)
        self.assertTrue(np.all(np.isposinf(np.delete(cone.upper, list(cone.lead_idx)))))
        self.assertIn("222222", cone.describe())

        cone1 = em.make_b_cone(1)
        self.assertEqual((cone1.n, cone1.m, cone1.lead_idx), (None, None, ()))
        self.assertTrue(cone1.free_mask[1:].all() and not cone1.forced_mask.any())

        cone2 = em.make_b_cone(2)
        self.assertEqual((cone2.n, cone2.m), (1, None))
        self.assertEqual([int(cone2.words[i]) for i in cone2.lead_idx], [22])
        self.assertFalse(cone2.forced_mask.any())

        with self.assertRaises(ValueError):
            em.make_b_cone(5, n=3)

    def test_project(self):
        rng = np.random.default_rng(0)
        cone = em.make_b_cone(7)
        for _ in range(5):
            p = jnp.asarray(rng.normal(size=cone.n_sig))
            pp = em.project(p, cone)
            np.testing.assert_array_equal(np.asarray(em.project(pp, cone)), np.asarray(pp))
            self.assertTrue(em.in_cone(pp, cone))
            self.assertEqual(float(pp[0]), 0.0)
            np.testing.assert_array_equal(np.asarray(pp)[cone.forced_mask], 0.0)
            self.assertTrue(np.all(np.asarray(pp)[list(cone.lead_idx)] <= -cone.eps))
            q = random_cone_point(cone, rng, 1.0, 0.1, 1.0)
            np.testing.assert_array_equal(np.asarray(em.project(q, cone)), np.asarray(q))
        self.assertFalse(em.in_cone(jnp.zeros(cone.n_sig), cone))   # leads must be <= -eps
        free = em.make_free_cone(3, 3)
        self.assertEqual((free.lead_idx, int(free.forced_mask.sum()), int(free.active_mask.sum())), ((), 0, 39))
        with self.assertRaises(ValueError):
            em.make_b_cone(3, dim=3)

    def test_pathwise_upper_bound(self):
        """Prop. 4.3 / note §6.4 along linear paths (t, ct): exp(T e1 + cT e2) has coordinates
        T^{|v|} c^{|v|_2} / |v|!, and <lambda, .> must tend to -inf as |c| -> inf for lambda in K."""
        N = 7
        cone = em.make_b_cone(N)
        lengths = np.array([len(str(w)) if w else 0 for w in cone.words])
        k2 = cone.state_degree
        fact = np.array([float(np.prod(np.arange(1, k + 1))) for k in lengths])

        def sig_line(c):
            return T ** lengths * c ** k2 / fact

        # the closed form is the tensor exponential of the increment
        c0 = 1.7
        exact = ta.tensor_exp(ta.from_dict({1: T, 2: c0 * T}, trunc=N, dim=2))
        np.testing.assert_allclose(np.asarray(exact.array).ravel(), sig_line(c0), rtol=1e-12, atol=1e-14)

        cs = np.linspace(-50, 50, 401)
        tail = np.abs(cs) >= 25
        rng = np.random.default_rng(1)
        for _ in range(5):
            p = np.asarray(random_cone_point(cone, rng, 0.05, 0.1, 1.0))
            f = np.array([p @ sig_line(c) for c in cs])
            self.assertTrue(np.all(np.isfinite(f)))
            right, left = f[cs >= 25], f[cs <= -25]
            self.assertTrue(np.all(np.diff(right) < 0), "not decreasing on the right tail")
            self.assertTrue(np.all(np.diff(left) > 0), "not increasing on the left tail")
            self.assertLess(max(f[0], f[-1]), f[~tail].max() - 1.0)

            # flipping the sign of the pure-state lead makes the functional unbounded above
            p_bad = p.copy()
            i6, i7 = cone.lead_idx
            p_bad[i6] = rng.uniform(0.5, 1.0)
            p_bad[i7] = -rng.uniform(0.1, 1.0)
            g = np.array([p_bad @ sig_line(c) for c in cs])
            self.assertTrue(np.all(np.diff(g[cs >= 25]) > 0))
            self.assertTrue(np.all(np.diff(g[cs <= -25]) < 0))
            self.assertGreater(min(g[0], g[-1]), g[~tail].max() + 1.0)


class TestPrependStart(unittest.TestCase):
    def test_prepend_start(self):
        N, M = 4, 6
        rng = np.random.default_rng(0)
        t_grid, W = em.brownian_paths(T, 20, M, seed=1)
        x0 = rng.normal(size=M)
        S_pre = em.prepend_start(em.path_signatures(W, t_grid, N), x0, N)
        # = exp(x0 e_2) (x) S in the tensor algebra
        n_sig = S_pre.shape[0]
        for i in range(M):
            e = ta.TensorSequence(array=jnp.zeros(n_sig).at[idx(2)].set(x0[i]), trunc=N, dim=2)
            S_i = ta.TensorSequence(array=jnp.asarray(em.path_signatures(W[i:i + 1], t_grid, N)[:, 0]), trunc=N, dim=2)
            np.testing.assert_allclose(S_pre[:, i], np.asarray(ta.tensor_prod(ta.tensor_exp(e), S_i).array),
                                       rtol=1e-10, atol=1e-12)
        # = signature of the path started at the origin with a jump to (0, x0), then x0 + W
        jump = em.path_signatures(np.concatenate([np.zeros((M, 1)), x0[:, None] + W], axis=1),
                                  np.concatenate([[0.0], t_grid]), N)
        np.testing.assert_allclose(S_pre, jump, rtol=1e-9, atol=1e-12)

        # rollout with prepend_x0: the signature state starts at exp(x0 e_2) (zero control here)
        _, Wmc = em.brownian_paths(1.0, 20, 50, seed=2)
        sigW = ta.TensorSequence(array=jnp.asarray(em.path_signatures(Wmc, np.linspace(0, 1, 21), N)), trunc=N, dim=2)
        gen = em.rollout(jnp.zeros(n_sig), T, N, 20, M, sigW, seed=3, x0=x0, prepend_x0=True)
        np.testing.assert_allclose(gen.X[:, 0], x0)
        np.testing.assert_allclose(gen.sig[:, :, -1], em.prepend_start(
            em.path_signatures(gen.X, np.linspace(0, T, 21), N), x0, N), rtol=1e-9, atol=1e-12)


class TestDualProblem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.N = 5
        cls.cone = em.make_b_cone(cls.N)
        cls.S, cls.W = brownian_sample(cls.N, 20_000, n_steps=50, seed=0)

    def _problem(self, kappa=1.0, y=None):
        if y is None:
            y = np.asarray(expected_bm_signature(T, self.N).array).ravel()
        return em.DualProblem(self.S, y, kappa, self.cone)

    def _kappa(self, seed=0, scale=1.0):
        return scale * np.exp(np.random.default_rng(seed).uniform(-1, 1, size=self.cone.n_sig))

    def test_zero_tilt_matches_bm_expectation(self):
        problem = self._problem()
        tilt = problem.tilt(jnp.zeros(self.cone.n_sig))
        self.assertAlmostEqual(float(tilt.logZ), 0.0, places=12)
        np.testing.assert_allclose(np.asarray(tilt.w), 1.0 / problem.M, rtol=1e-10)
        self.assertAlmostEqual(float(tilt.ess), problem.M, delta=1e-6 * problem.M)
        ref = np.asarray(expected_bm_signature(T, self.N).array).ravel()
        # The sample is the signature of the piecewise-linear interpolation on 50 steps, whose
        # expectation differs from exp(T(1 + 22/2)) by O(dt) on mixed words (e.g. 11212), more
        # than 5 s.e. at M = 2e4. So the z-scores are taken against the exact discrete law, and
        # that law is checked to be within O(dt) of the continuous one.
        disc = discrete_bm_expected_signature(self.cone, n_steps=self.W.shape[1] - 1)
        self.assertLess(np.abs(disc - ref).max(), T * T / (self.W.shape[1] - 1))
        _, se = em.expected_signature(self.S)
        m = np.asarray(tilt.m)
        det = se < 1e-12                   # pure-time words (and the empty word) are deterministic
        np.testing.assert_allclose(m[det], ref[det], rtol=1e-10)
        z = np.abs(m[~det] - disc[~det]) / se[~det]
        self.assertLess(z.max(), 5.0, f"max z-score {z.max():.2f}")

    def test_gaussian_closed_forms(self):
        n_sig, M = self.cone.n_sig, self.S.shape[1]
        problem = self._problem()
        S2 = self.S[idx(2)]
        # word 2: <lambda, S> = lambda W_T, Gaussian: Z = lambda^2 T / 2, m^2 = lambda T
        lv = -0.3
        tilt = problem.tilt(jnp.zeros(n_sig).at[idx(2)].set(lv))
        e = np.exp(lv * S2 - (lv * S2).max())
        se_Z = e.std(ddof=1) / (e.mean() * np.sqrt(M))
        self.assertLess(abs(float(tilt.logZ) - lv ** 2 * T / 2), 5 * se_Z)
        w = np.asarray(tilt.w)
        se_m = np.sqrt(np.sum(w ** 2 * (S2 - float(tilt.m[idx(2)])) ** 2))
        self.assertLess(abs(float(tilt.m[idx(2)]) - lv * T), 5 * se_m)

        # word 22: <lambda, S> = lambda W_T^2 / 2: Z = -1/2 log(1 - lambda T)
        lv = -0.5
        tilt = problem.tilt(jnp.zeros(n_sig).at[idx(22)].set(lv))
        ell = lv * self.S[idx(22)]
        e = np.exp(ell - ell.max())
        se_Z = e.std(ddof=1) / (e.mean() * np.sqrt(M))
        self.assertLess(abs(float(tilt.logZ) + 0.5 * np.log(1 - lv * T)), 5 * se_Z)

    def test_grad_hessian_autodiff(self):
        rng = np.random.default_rng(3)
        problem = self._problem(kappa=self._kappa(1), y=np.asarray(self.S[:, :5000].mean(axis=1)))
        ix = problem.idx
        for _ in range(2):
            lam = random_cone_point(self.cone, rng, 0.1, 0.02, 0.2, level_decay=0.5)
            g_ad = np.asarray(jax.grad(problem.value)(lam))
            g = np.asarray(problem.grad(lam))
            np.testing.assert_allclose(g[ix], g_ad[ix], rtol=1e-8, atol=1e-10 * np.abs(g_ad).max())
            np.testing.assert_array_equal(g[~self.cone.active_mask], 0.0)
            H_ad = np.asarray(jax.hessian(problem.value)(lam))[np.ix_(ix, ix)]
            H = np.asarray(problem.hessian(lam))
            self.assertEqual(H.shape, (len(ix), len(ix)))
            np.testing.assert_allclose(H, H_ad, rtol=1e-8, atol=1e-8 * np.abs(H_ad).max())

    def test_grouped_initial_point(self):
        # Random initial point: groups normalise the tilt per start, Z = sum_g pi_g Z_g.
        rng = np.random.default_rng(7)
        M = self.S.shape[1]
        lam = random_cone_point(self.cone, rng, 0.1, 0.02, 0.2, level_decay=0.5)
        one = em.DualProblem(self.S, self.S.mean(axis=1), 2.0, self.cone, groups=np.zeros(M, dtype=int))
        ref = self._problem(kappa=2.0, y=self.S.mean(axis=1))
        t1, t0 = one.tilt(lam), ref.tilt(lam)
        for a, b in zip(t1, t0):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(one.hessian(lam), ref.hessian(lam), rtol=1e-9, atol=1e-12)

        groups = np.arange(M) % 7
        x0 = rng.normal(size=7)[groups]
        S_pre = em.prepend_start(self.S, x0, self.N)
        problem = em.DualProblem(S_pre, S_pre.mean(axis=1), self._kappa(1), self.cone, groups)
        tilt = problem.tilt(lam)
        ell = np.asarray(lam) @ S_pre
        pi = np.bincount(groups) / M
        Z = sum(pi[g] * np.log(np.mean(np.exp(ell[groups == g]))) for g in range(7))
        self.assertAlmostEqual(float(tilt.logZ), Z, places=10)
        np.testing.assert_allclose(np.bincount(groups, weights=np.asarray(tilt.w)), pi, rtol=1e-10)
        ix = problem.idx
        np.testing.assert_allclose(np.asarray(problem.grad(lam))[ix], np.asarray(jax.grad(problem.value)(lam))[ix],
                                   rtol=1e-8, atol=1e-10)
        H_ad = np.asarray(jax.hessian(problem.value)(lam))[np.ix_(ix, ix)]
        np.testing.assert_allclose(problem.hessian(lam), H_ad, rtol=1e-8, atol=1e-8 * np.abs(H_ad).max())
        self.assertGreaterEqual(problem.duality_gap(lam), -1e-12)

    def test_concavity(self):
        rng = np.random.default_rng(4)
        problem = self._problem(kappa=self._kappa(2, 1.5))
        h = 0.05
        for _ in range(5):
            lam = random_cone_point(self.cone, rng, 0.1, 0.02, 0.2, level_decay=0.5)
            d = jnp.asarray(rng.normal(size=self.cone.n_sig) * 0.1) * jnp.asarray(self.cone.active_mask)
            vals = np.array([float(problem.value(lam + t * d)) for t in np.arange(-5, 6) * h])
            self.assertTrue(np.all(np.diff(vals, 2) <= 1e-10), np.diff(vals, 2).max())

    def test_weak_duality_saa(self):
        rng = np.random.default_rng(5)
        y = np.asarray(self.S[:, 10_000:].mean(axis=1)) * 1.05
        problem = self._problem(kappa=self._kappa(3, 2.5), y=y)
        for _ in range(10):
            lam = random_cone_point(self.cone, rng, 0.2, 1e-6, 0.5, level_decay=0.5)
            lam2 = random_cone_point(self.cone, rng, 0.2, 1e-6, 0.5, level_decay=0.5)
            cost = problem.primal_cost(lam)
            self.assertGreaterEqual(cost["total"], float(problem.value(lam2)))
            self.assertGreaterEqual(problem.duality_gap(lam), -1e-12)
            # the modified penalty is a relaxation of the plain one
            self.assertLessEqual(cost["penalty"], cost["penalty_unmodified"] + 1e-12)

    def _planted(self, lam_true, kappa):
        """y such that lam_true is stationary: lam = 2 D_kappa (y - m(lam))."""
        m = np.asarray(self._problem(kappa=kappa).tilt(lam_true).m)
        y = m + np.asarray(lam_true) / (2 * kappa)
        return em.DualProblem(self.S, y, kappa, self.cone)

    def test_planted_solution(self):
        rng = np.random.default_rng(6)
        kappa = self._kappa(4, 0.5)
        lam_true = random_cone_point(self.cone, rng, 0.2, 0.02, 0.1, level_decay=0.5)
        problem = self._planted(lam_true, kappa)
        self.assertGreater(float(problem.tilt(lam_true).ess) / problem.M, 0.3)
        np.testing.assert_allclose(problem.predicted_moments(lam_true)[1:], np.asarray(problem.tilt(lam_true).m)[1:],
                                   rtol=1e-12, atol=1e-14)
        for method, rel, tol in (("newton", 1e-6, 1e-10), ("gradient", 1e-4, 1e-7)):
            res = em.optimize_dual(problem, method=method, tol=tol, max_iter=5000)
            self.assertTrue(res.converged, f"{method} did not converge: {res.history[-1]}")
            err = float(jnp.linalg.norm(res.lam - lam_true) / jnp.linalg.norm(lam_true))
            self.assertLess(err, rel, f"{method}: rel err {err:.2e}")
            self.assertLess(abs(res.gap), 1e-8)
            self.assertEqual(res.active_leads, ())
            self.assertTrue(em.in_cone(res.lam, self.cone))

    def test_active_constraint(self):
        rng = np.random.default_rng(7)
        kappa = self._kappa(5, 0.5)
        lam_true = np.array(random_cone_point(self.cone, rng, 0.2, 0.02, 0.1, level_decay=0.5))
        i_lead = self.cone.lead_idx[0]
        lam_true[i_lead] = 0.05                     # stationary value above -eps
        problem = self._planted(jnp.asarray(lam_true), kappa)
        res = em.optimize_dual(problem, tol=1e-10)
        self.assertTrue(res.converged, res.history[-1])
        self.assertAlmostEqual(float(res.lam[i_lead]), -self.cone.eps, delta=1e-6)
        self.assertIn(i_lead, res.active_leads)
        self.assertGreaterEqual(float(problem.grad(res.lam)[i_lead]), 0.0)
        self.assertLess(abs(res.gap), 1e-6)
        self.assertGreater(float(jnp.linalg.norm(res.lam - lam_true)), 1e-3)   # not the planted point

    def test_policy_value_consistency(self):
        """At t=0, X=Ø and with sig_brownian_1 = problem.S (T=1), the policy value is
        log E[exp<lambda, S>] = Z(lambda) = -V_lambda: this pins lambda as the sig_control tensor."""
        rng = np.random.default_rng(8)
        problem = self._problem(kappa=2.0)
        lam = random_cone_point(self.cone, rng, 0.1, 0.02, 0.2, level_decay=0.5)
        sigW1 = ta.TensorSequence(array=jnp.asarray(self.S), trunc=self.N, dim=2)
        policy = em.optimal_policy(lam, sigW1, T, self.N)
        X0 = ta.from_array(jnp.zeros((self.cone.n_sig, 3)).at[0].set(1.0), trunc=self.N, dim=2)
        _, value, _ = policy(1, 0.0, X0)
        np.testing.assert_allclose(value, float(problem.tilt(lam).logZ), rtol=0, atol=1e-10)

    def test_resample_moments(self):
        rng = np.random.default_rng(9)
        problem = self._problem()
        lam = random_cone_point(self.cone, rng, 0.1, 0.01, 0.1, level_decay=0.5)
        n = 20_000
        paths = em.resample(problem, lam, self.W, n=n, seed=10)
        shifted = em.resample(problem, lam, self.W, n=n, seed=10, x0=0.7)
        np.testing.assert_allclose(shifted, paths + 0.7)            # Brownian paths start at 0
        t_grid = np.linspace(0.0, T, self.W.shape[1])
        S_res = em.path_signatures(paths, t_grid, self.N)
        mean, se = em.expected_signature(S_res)
        m = np.asarray(problem.tilt(lam).m)
        det = se < 1e-12
        np.testing.assert_allclose(mean[det], m[det], rtol=1e-10)
        z = np.abs(mean[~det] - m[~det]) / se[~det]
        self.assertLess(z.max(), 5.0, f"max z-score {z.max():.2f}")


class TestClosedFormN1(unittest.TestCase):
    def test_closed_form_mfc_N1(self):
        """N=1, y=(T, e), uniform kappa, penalty kappa (m - e)^2 on word 2: lambda*_2 = 2 kappa e/(1 + 2 kappa T),
        V = kappa e^2 / (1 + 2 kappa T), optimal control constant a = lambda*_2."""
        kappa, e, M = 1.0, 0.5, 50_000
        cone = em.make_b_cone(1)
        S, _ = brownian_sample(1, M, n_steps=10, seed=11)
        y = np.array([1.0, T, e])
        problem = em.DualProblem(S, y, kappa, cone)
        res = em.optimize_dual(problem, tol=1e-12)
        self.assertTrue(res.converged)

        lam_star = 2 * kappa * e / (1 + 2 * kappa * T)
        V = kappa * e ** 2 / (1 + 2 * kappa * T)
        tilt = problem.tilt(res.lam)
        se_lam = 2 * kappa * np.sqrt(T / float(tilt.ess)) / (1 + 2 * kappa * T)   # se of m-hat^2, propagated
        self.assertAlmostEqual(float(res.lam[idx(1)]), 0.0, places=12)
        self.assertLess(abs(float(res.lam[idx(2)]) - lam_star), 5 * se_lam)
        ell = np.asarray(res.lam) @ S
        w = np.exp(ell - ell.max())
        se_V = w.std(ddof=1) / (w.mean() * np.sqrt(M))
        self.assertLess(abs(res.value - V), 5 * se_V + 1e-12)
        self.assertLess(abs(res.gap), 1e-10)

        # the feedback is the constant lambda*_2; an independent sample at level 1 suffices
        S_mc, _ = brownian_sample(1, 5_000, n_steps=10, seed=12)
        sigW1 = ta.TensorSequence(array=jnp.asarray(S_mc), trunc=1, dim=2)
        policy = em.optimal_policy(res.lam, sigW1, T, 1)
        X = ta.from_array(jnp.asarray(np.array([[1.0, 1.0, 1.0], [0.0, 0.3, 0.7], [0.0, -0.4, 1.2]])),
                          trunc=1, dim=2)
        for i, t in ((1, 0.0), (5, 0.3), (9, 0.7)):
            alpha, _, _ = policy(i, t, X)
            np.testing.assert_allclose(alpha, float(res.lam[idx(2)]), rtol=1e-12)
            self.assertTrue(np.all(np.abs(alpha - lam_star) < 5 * se_lam))


class TestRolloutFrom(unittest.TestCase):
    def test_rollout_from_reproduces(self):
        """rollout_from on the rollout's own first k0 + 1 points (same seed) reproduces it: history state,
        absolute time of the feedback and Brownian increments are those of the unconditioned rollout."""
        N, n_steps, size = 3, 12, 5
        n_sig = int(number_of_words_up_to_trunc(N, 2))
        lam = np.zeros(n_sig)
        lam[1:] = 0.3 * np.random.default_rng(80).normal(size=n_sig - 1)
        S_mc, _ = brownian_sample(N, 500, n_steps=20, seed=81)
        sigW1 = ta.TensorSequence(array=jnp.asarray(S_mc), trunc=N, dim=2)
        r = em.rollout(lam, T, N, n_steps, size, sigW1, seed=82, chunk=2)
        self.assertGreater(np.abs(r.control).max(), 1e-3)
        for k0 in (0, 1, 6, n_steps - 1):
            c = em.rollout_from(lam, T, N, n_steps, r.X[:, :k0 + 1], size, sigW1, seed=82, chunk=3)
            np.testing.assert_allclose(c.X, r.X, rtol=1e-9, atol=1e-11)
            np.testing.assert_allclose(c.control[:, k0:], r.control[:, k0:], rtol=1e-8, atol=1e-10)
            np.testing.assert_allclose(c.sig[:, :, 0], r.sig[:, :, -1], rtol=1e-8, atol=1e-11)
            self.assertTrue(np.all(np.isnan(c.value[:, :k0])))
        c = em.rollout_from(lam, T, N, n_steps, r.X[0, :4], 2, sigW1, seed=83)      # shared history
        np.testing.assert_allclose(c.X[:, :4], np.broadcast_to(r.X[0, :4], (2, 4)))
        with self.assertRaises(ValueError):
            em.rollout_from(lam, T, N, n_steps, r.X, size, sigW1, seed=82)


@unittest.skipUnless(RUN_SLOW, "slow; set RUN_SLOW=1")
class TestEndToEnd(unittest.TestCase):
    def test_end_to_end_ou_small(self):
        N, kappa, n_steps = 3, 50.0, 50
        cone = em.make_b_cone(N)
        t_grid, X = em.target_paths("ou", T, n_steps, 20_000, seed=0)
        y, y_se = em.expected_signature(em.path_signatures(X, t_grid, N))
        _, W = em.brownian_paths(T, n_steps, 50_000, seed=1)
        S = em.path_signatures(W, t_grid, N)
        omega = em.word_weights("uniform", None, cone)
        res = em.continuation(S, y, cone, [0.5 * omega, 5.0 * omega, kappa * omega])[-1]
        self.assertTrue(res.converged)
        problem = em.DualProblem(S, y, kappa * omega, cone)
        tilt = problem.tilt(res.lam)
        predicted = problem.predicted_moments(res.lam)

        S_mc, _ = brownian_sample(N, 20_000, n_steps=n_steps, seed=2)
        sigW1 = ta.TensorSequence(array=jnp.asarray(S_mc), trunc=N, dim=2)
        size = 4000
        roll = em.rollout(res.lam, T, N, n_steps, size, sigW1, seed=3)
        S_roll = roll.sig[:, :, -1]
        m_roll, se_roll = em.expected_signature(S_roll)

        # rollout mean signature vs the theoretical moments y - 1/2 D_kappa^{-1} lambda*
        w = np.asarray(tilt.w)
        se_dual = np.sqrt(np.sum(w ** 2 * (S - np.asarray(tilt.m)[:, None]) ** 2, axis=1))
        se = np.sqrt(se_roll ** 2 + se_dual ** 2)
        det = se < 1e-12
        np.testing.assert_allclose(m_roll[det], predicted[det], rtol=1e-8)
        z = np.abs(m_roll[~det] - predicted[~det]) / se[~det]
        self.assertLess(z.max(), 5.0, f"max z {z.max():.2f}")

        # energy of the controlled paths vs the entropy of the optimal law (strong duality)
        dt = np.diff(t_grid)
        energy_path = 0.5 * np.sum(roll.control[:, :-1] ** 2 * dt, axis=1)
        energy = energy_path.mean()
        entropy = problem.primal_cost(res.lam)["entropy"]
        self.assertLess(abs(energy - entropy) / entropy, 0.05, f"energy {energy:.4f} vs H {entropy:.4f}")

        # auxiliary problem: E[1/2 int alpha^2 - <lambda*, Sig_T>] = -Z(lambda*)
        aux_path = energy_path - np.asarray(res.lam) @ S_roll
        self.assertLess(abs(aux_path.mean() + float(tilt.logZ)), 5 * aux_path.std() / np.sqrt(size))

        # empirical primal cost (energy + bias-corrected penalty) vs J~(lambda*). The penalty estimate is
        # noisy (kappa times squared residuals of the rollout mean), so the tolerance is 5 % or 5
        # bootstrap standard errors, whichever is larger.
        kap = np.asarray(problem.kappa)

        def cost(rows):
            m, se_m = em.expected_signature(S_roll[:, rows])
            pen = np.sum(kap[1:] * ((m - y)[1:] ** 2 - se_m[1:] ** 2))
            return energy_path[rows].mean() + pen
        boot_rng = np.random.default_rng(4)
        boot = [cost(boot_rng.integers(0, size, size)) for _ in range(200)]
        total = cost(np.arange(size))
        self.assertLess(abs(total - res.value), max(0.05 * res.value, 5 * np.std(boot)),
                        f"primal cost {total:.4f} (boot se {np.std(boot):.4f}) vs J~ {res.value:.4f}")


# ---------------------------------------------------------------------------------------------
# EFM extension (spec §9), tests 15--24
# ---------------------------------------------------------------------------------------------

MU1 = 0.8
MU = np.array([2 * MU1, MU1])          # the DDS restriction mu = mu1 (2, 1)


def gaussian_step_mean(trunc: int, tau_h: float, var: float) -> np.ndarray:
    """E[exp(tau_h e_1 + Z e_2)], Z ~ N(0, var): word coefficient tau_h^{|v|_1} E[Z^{|v|_2}] / |v|!."""
    from math import factorial
    cone = em.make_b_cone(trunc)
    lengths = np.array([len(str(w)) if w else 0 for w in cone.words])
    k2 = cone.state_degree
    k1 = lengths - k2

    def moment(j):
        return 0.0 if j % 2 else float(np.prod(np.arange(j - 1, 0, -2))) * var ** (j / 2)

    return np.array([tau_h ** k1[i] * moment(k2[i]) / factorial(lengths[i]) for i in range(cone.n_sig)])


def discrete_efm_mean(trunc: int, mu, h: float, n_steps: int, var: float, A=None) -> np.ndarray:
    """Exact mean of the discrete EFM scheme x_k = D_h x_{k-1} (x) exp(xi_k) with i.i.d. Gaussian
    xi_k = (tau(h), Z), Z ~ N(0, var), from x_0 = A (default the empty word)."""
    e = gaussian_step_mean(trunc, float(em.effective_time(h, mu[0])), var)
    n_sig = e.size
    x = np.zeros(n_sig) if A is None else np.asarray(A, dtype=float)
    if A is None:
        x[0] = 1.0
    for _ in range(n_steps):
        x = em.prepend_signature(e, x, h, mu, trunc)
    return x


def efm_states(trunc: int, M: int, seed: int, mu=MU, T_past: float = 3.0, n_steps: int = 60):
    """Group-like random initial states: EFM signatures of random paths over [0, T_past]."""
    t_grid, W = em.brownian_paths(T_past, n_steps, M, seed)
    return em.efm_signatures(1.5 * W, t_grid, trunc, mu)


def zero_policy(i, t, X_sig):
    size = X_sig.array.shape[1]
    return np.zeros(size), np.zeros(size), {}


class TestEFMSignatures(unittest.TestCase):
    def test_efm_lam0_reduces(self):
        """15: mu=None is the classical code path, and mu=0 agrees with it."""
        N, M = 4, 8
        t_grid, W = em.brownian_paths(T, 30, M, seed=20)
        S = em.path_signatures(W, t_grid, N)
        np.testing.assert_array_equal(em.efm_signatures(W, t_grid, N), S)          # delegation
        np.testing.assert_allclose(em.efm_signatures(W, t_grid, N, mu=(0.0, 0.0)), S, rtol=1e-12, atol=1e-12)
        x0 = np.random.default_rng(21).normal(size=M)
        n_sig = S.shape[0]
        unit = np.zeros((n_sig, M))
        unit[0] = 1.0
        A = em.prepend_start(unit, x0, N)                                         # exp(x0 e_2)
        np.testing.assert_allclose(em.prepend_signature(S, A, T, None, N), em.prepend_start(S, x0, N),
                                   rtol=1e-12, atol=1e-13)
        dW = np.diff(W, axis=1)
        r0 = sc.simulate(dW, t_grid, zero_policy, N, x0=x0)
        r1 = sc.simulate(dW, t_grid, zero_policy, N, x0=x0, mu=np.zeros(2))
        np.testing.assert_array_equal(r0.sig, r1.sig)

    def test_efm_innovations_level1(self):
        """16: with the innovations of the observed X^lam, level 1 reproduces X^lam (and tau(t))."""
        N, n_steps = 3, 200
        t_grid, X = em.target_paths("ou", 2.0, n_steps, 5, seed=22, theta=MU1, mu=0.0, sigma=1.0, x0=0.3)
        St = em.efm_signatures(X, t_grid, N, MU, observed="efm", stream=True)
        self.assertEqual(St.shape, (2 ** (N + 1) - 1, 5, n_steps + 1))
        np.testing.assert_allclose(St[idx(2)], X - np.exp(-MU1 * t_grid) * X[:, :1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(St[idx(1)], np.broadcast_to(em.effective_time(t_grid, MU[0]), (5, n_steps + 1)),
                                   rtol=0, atol=1e-13)
        np.testing.assert_array_equal(St[0], 1.0)
        # the plain increments of X^lam are wrong at O(1) (the correction of spec §9.3)
        naive = em.efm_signatures(X, t_grid, N, MU, observed="driving", stream=True)
        self.assertGreater(np.abs(naive[idx(2)] - St[idx(2)]).max(), 0.05)
        keep = np.array([0, 7, 50, n_steps])
        np.testing.assert_allclose(em.efm_signatures(X, t_grid, N, MU, observed="efm", stream=True, keep_idx=keep,
                                                     batch_size=2), St[:, :, keep], rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(em.efm_signatures(X, t_grid, N, MU, observed="efm"), St[:, :, -1],
                                   rtol=1e-12, atol=1e-14)

    def test_efm_chen(self):
        """17: the EFM Chen update of simulate and D_T A (x) S agree with efm_signature."""
        from efm_signature import efm_signature
        N, M, n_steps = 4, 6, 25
        A = efm_states(N, M, seed=23)
        t_grid, W = em.brownian_paths(T, n_steps, M, seed=24)
        x0 = A[idx(2)]
        r = sc.simulate(np.diff(W, axis=1), t_grid, zero_policy, N, x0=x0, sig0=A, mu=MU)
        S = em.efm_signatures(r.X, t_grid, N, MU)
        full = em.prepend_signature(S, A, T, MU, N)
        np.testing.assert_allclose(r.sig[:, :, -1], full, rtol=1e-11, atol=1e-13)
        # resuming efm_signature from A (times of length L + 1, times[0] = the state's time)
        xi = em.efm_increments(r.X, t_grid, MU)
        resumed = np.asarray(efm_signature(jnp.asarray(xi), N, jnp.asarray(MU), times=jnp.asarray(t_grid),
                                           initial=jnp.asarray(A[1:].T)))
        np.testing.assert_allclose(full[1:].T, resumed, rtol=1e-11, atol=1e-13)
        # level 1 of the rollout state is the output X^lam (efm_level1 with the driving-level convention)
        np.testing.assert_allclose(r.sig[idx(2)], em.efm_level1(r.X, t_grid, MU1), rtol=0, atol=1e-12)

    def test_increment_signature_zero_rate(self):
        """18: a rate vector with a zero entry gives a finite step signature equal to efm_signature."""
        from efm_signature import efm_signature
        lam = jnp.array([1.0, 0.0])
        dX = jnp.array([[0.1, 0.7]])
        step = np.asarray(sc._increment_signature(dX=dX, dt=jnp.array([0.1]), lam=lam, dim=2, trunc=3).array)[:, 0]
        self.assertTrue(np.all(np.isfinite(step)))
        x = np.array([[[float(em.effective_time(0.1, 1.0)), 0.7]]])
        ref = np.asarray(efm_signature(jnp.asarray(x), 3, lam, times=jnp.array([0.1])))[0]
        np.testing.assert_allclose(step[1:], ref, rtol=1e-13, atol=1e-15)

    def test_efm_dds(self):
        """19: E[Sig^lam(W)_{0,T}] = E[Sig(W)_{0,tau(T)}] (DDS) and the Brownian EFM sample."""
        N, M, n_steps = 4, 50_000, 50
        h = T / n_steps
        t_grid, W = em.brownian_paths(T, n_steps, M, seed=25)
        S = em.efm_signatures(W, t_grid, N, MU)
        mean, se = em.expected_signature(S)
        c1 = float(em.effective_time(h, MU1)) / h
        disc = discrete_efm_mean(N, MU, h, n_steps, var=c1 ** 2 * h)
        det = se < 1e-12
        np.testing.assert_allclose(mean[det], disc[det], rtol=1e-12)
        z = np.abs(mean[~det] - disc[~det]) / se[~det]
        self.assertLess(z.max(), 5.0, f"max z {z.max():.2f}")
        closed = em.expected_brownian_efm_signature(T, N, MU)
        self.assertLess(np.abs(disc - closed).max(), 2 * h)                       # O(h) scheme bias
        from signature.expected_signature import expected_bm_fm_signature
        ode = np.asarray(expected_bm_fm_signature(N, jnp.asarray(MU), t=T, n_points=400).array).ravel()
        np.testing.assert_allclose(closed, ode, rtol=0, atol=1e-6)

    def test_efm_ergodic_mean(self):
        """20: ergodic mean of an OU stream X^lam (rate lam1, mu = 0, unit vol: BM driving process)."""
        N, h, M, n_steps, burn = 4, 0.02, 200, 1500, 400
        t_grid, X = em.target_paths("ou", n_steps * h, n_steps, M, seed=26, theta=MU1, mu=0.0, sigma=1.0, x0=0.0)
        keep = np.arange(0, n_steps + 1, 5)
        St = em.efm_signatures(X, t_grid, N, MU, observed="efm", stream=True, keep_idx=keep)
        mean, se = em.ergodic_mean(St, burn_in=burn // 5)
        # exact discrete stationary mean: the OU innovation is N(0, (1 - e^{-2 lam1 h}) / (2 lam1))
        var = (1 - np.exp(-2 * MU1 * h)) / (2 * MU1)
        stat = discrete_efm_mean(N, MU, h, 4000, var=var)
        det = se < 1e-12
        np.testing.assert_allclose(mean[det], stat[det], rtol=1e-6, atol=1e-10)
        z = np.abs(mean[~det] - stat[~det]) / se[~det]
        self.assertLess(z.max(), 5.0, f"max z {z.max():.2f}")
        from signature.expected_signature import expected_bm_fm_signature
        cont = np.asarray(expected_bm_fm_signature(N, jnp.asarray(MU)).array).ravel()
        self.assertLess(np.abs(stat - cont).max(), 0.05 * np.abs(cont).max())    # O(h) scheme bias
        # blocks within paths give a comparable s.e.
        _, se_b = em.ergodic_mean(St, burn_in=burn // 5, block=110)
        self.assertTrue(np.all((se_b[~det] > 0.3 * se[~det]) & (se_b[~det] < 3 * se[~det])))


class TestEFMControl(unittest.TestCase):
    def test_efm_closed_form_N1(self):
        """21: N=1, one start A. With e' = e - exp(-mu1 T) A^2 and tau = tau(T):
        lambda*_2 = 2 kappa e'/(1 + 2 kappa tau), V = kappa e'^2 / (1 + 2 kappa tau),
        alpha*_t = lambda*_2 exp(-mu1 (T - t))."""
        kappa, e, M, n_steps = 1.0, 0.5, 50_000, 20
        A = np.array([1.0, 1.0 / MU[0], 0.4])
        tau = float(em.effective_time(T, MU[0]))
        cone = em.make_b_cone(1)
        t_grid, W = em.brownian_paths(T, n_steps, M, seed=27)
        S = em.prepend_signature(em.efm_signatures(W, t_grid, 1, MU), A, T, MU, 1)
        E = np.array([1.0, np.exp(-MU[0] * T) * A[1] + tau, e])
        np.testing.assert_allclose(S[idx(1)], E[idx(1)], rtol=1e-12)              # deterministic time word
        problem = em.DualProblem(S, E, kappa, cone)
        res = em.optimize_dual(problem, tol=1e-12)
        self.assertTrue(res.converged)

        e1 = e - np.exp(-MU1 * T) * A[2]
        lam_star = 2 * kappa * e1 / (1 + 2 * kappa * tau)
        V = kappa * e1 ** 2 / (1 + 2 * kappa * tau)
        tilt = problem.tilt(res.lam)
        se_lam = 2 * kappa * np.sqrt(tau / float(tilt.ess)) / (1 + 2 * kappa * tau)
        self.assertLess(abs(float(res.lam[idx(2)]) - lam_star), 5 * se_lam)
        ell = np.asarray(res.lam) @ S
        w = np.exp(ell - ell.max())
        se_V = w.std(ddof=1) / (w.mean() * np.sqrt(M))
        self.assertLess(abs(res.value - V), 5 * se_V + 1e-10)
        self.assertLess(abs(res.gap), 1e-10)

        S_mc, _ = brownian_sample(1, 5_000, n_steps=10, seed=28)
        sigW1 = ta.TensorSequence(array=jnp.asarray(S_mc), trunc=1, dim=2)
        policy = em.optimal_policy(res.lam, sigW1, T, 1, mu=MU)
        X = ta.from_array(jnp.asarray(np.array([[1.0, 1.0, 1.0], [0.1, 0.4, 0.6], [0.0, -0.4, 1.2]])), trunc=1, dim=2)
        for i, t in ((1, 0.0), (5, 0.3), (9, 0.7)):
            alpha, _, _ = policy(i, t, X)
            decay = np.exp(-MU1 * (T - t))
            np.testing.assert_allclose(alpha, float(res.lam[idx(2)]) * decay, rtol=1e-12)
            a_t = lam_star * decay
            self.assertTrue(np.all(np.abs(alpha - a_t) < 5 * se_lam))
        with self.assertRaises(ValueError):
            em.optimal_policy(res.lam, sigW1, T, 1, mu=(1.0, 1.0))         # outside the DDS case

    def test_efm_policy_value_consistency(self):
        """22: with the dual sample built by DDS from sig_brownian_1 itself, the policy value at t=0,
        X_sig = A, equals Z-hat(lambda): this pins D_T, the scaling tau and the sig_control tensor lambda."""
        from signature.operators import dilation
        N, kappa, T_ = 3, 2.0, 1.7
        rng = np.random.default_rng(29)
        cone = em.make_b_cone(N)
        S1, _ = brownian_sample(N, 5_000, n_steps=40, seed=30)
        tau = float(em.effective_time(T_, MU[0]))
        S_fut = np.asarray(dilation(ta.TensorSequence(array=jnp.asarray(S1), trunc=N, dim=2),
                                    jnp.array([tau, np.sqrt(tau)])).array)
        A = efm_states(N, 1, seed=31)[:, 0]
        S = em.prepend_signature(S_fut, A, T_, MU, N)
        problem = em.DualProblem(S, S.mean(axis=1), kappa, cone)
        p = random_cone_point(cone, rng, 0.05, 0.01, 0.1, level_decay=0.5)
        policy = em.optimal_policy(p, ta.TensorSequence(array=jnp.asarray(S1), trunc=N, dim=2), T_, N, mu=MU)
        X0 = ta.from_array(jnp.asarray(np.repeat(A[:, None], 3, axis=1)), trunc=N, dim=2)
        _, value, _ = policy(1, 0.0, X0)
        np.testing.assert_allclose(value, float(problem.tilt(p).logZ), rtol=0, atol=1e-10)

    def test_efm_grouped_reference(self):
        """23: random stationary-like starts with groups: m-hat(0) matches the closed form of §9.5."""
        N, M, n_steps, G = 4, 40_000, 50, 5
        h = T / n_steps
        A = efm_states(N, G, seed=32)
        g = np.arange(M) % G
        t_grid, W = em.brownian_paths(T, n_steps, M, seed=33)
        S = em.prepend_signature(em.efm_signatures(W, t_grid, N, MU), A[:, g], T, MU, N)
        cone = em.make_b_cone(N)
        problem = em.DualProblem(S, S.mean(axis=1), 1.0, cone, groups=g)
        m0 = np.asarray(problem.tilt(jnp.zeros(cone.n_sig)).m)
        c1 = float(em.effective_time(h, MU1)) / h
        ref = em.prepend_signature(discrete_efm_mean(N, MU, h, n_steps, var=c1 ** 2 * h), A[:, g].mean(axis=1),
                                   T, MU, N)
        _, se = em.expected_signature(S)
        det = se < 1e-12
        np.testing.assert_allclose(m0[det], ref[det], rtol=1e-10, atol=1e-12)
        z = np.abs(m0[~det] - ref[~det]) / se[~det]
        self.assertLess(z.max(), 5.0, f"max z {z.max():.2f}")
        closed = em.expected_brownian_efm_signature(T, N, MU, A[:, g])
        self.assertLess(np.abs(closed - ref).max(), 4 * h * max(1.0, np.abs(A).max()))

    def test_efm_rollout_resample_conventions(self):
        """Rollout with sig0 and resampling under the driving-level convention X[:, 0] = A^2."""
        N, M, n_steps = 3, 2_000, 20
        A = efm_states(N, 4, seed=34)
        g = np.arange(M) % 4
        t_grid, W = em.brownian_paths(T, n_steps, M, seed=35)
        W = W + A[idx(2), g][:, None]
        S = em.prepend_signature(em.efm_signatures(W, t_grid, N, MU), A[:, g], T, MU, N)
        problem = em.DualProblem(S, S.mean(axis=1), 1.0, em.make_b_cone(N), groups=g)
        p = random_cone_point(problem.cone, np.random.default_rng(36), 0.05, 0.01, 0.1, level_decay=0.5)
        res_paths = em.resample(problem, p, W, n=500, seed=37)
        Xl = em.efm_level1(res_paths, t_grid, MU1)
        np.testing.assert_allclose(Xl[:, 0], res_paths[:, 0])
        S1, _ = brownian_sample(N, 2_000, n_steps=20, seed=38)
        sigW1 = ta.TensorSequence(array=jnp.asarray(S1), trunc=N, dim=2)
        gen = em.rollout(p, T, N, n_steps, 8, sigW1, seed=39, x0=A[idx(2), g[:8]], mu=MU, sig0=A[:, g[:8]],
                         chunk=3)
        np.testing.assert_allclose(gen.sig[:, :, 0], A[:, g[:8]], rtol=1e-12)
        np.testing.assert_allclose(gen.sig[idx(2)], em.efm_level1(gen.X, t_grid, MU1), rtol=0, atol=1e-12)
        with self.assertRaises(ValueError):
            em.rollout(p, T, N, n_steps, 8, sigW1, seed=39, mu=MU, sig0=A[:, :1], prepend_x0=True)


@unittest.skipUnless(RUN_SLOW, "slow; set RUN_SLOW=1")
class TestEndToEndEFM(unittest.TestCase):
    def _setup(self, theta, mu, N=3, M_target=400, B=6.0, n_starts=20, M_dual=40_000, h=0.02):
        """Stationary OU target X^lam observed on [-B, T]: ergodic target, starts at t = 0, dual sample."""
        n_burn, n_win = int(round(B / h)), int(round(T / h))
        t_long, X = em.target_paths("ou", B + T, n_burn + n_win, M_target, seed=40, theta=theta, mu=mu,
                                    sigma=1.0, x0=mu)
        St = em.efm_signatures(X, t_long, N, MU, observed="efm", stream=True)
        E, E_se = em.ergodic_mean(St, burn_in=int(round(5 / MU1 / h)))
        A = St[:, :n_starts, n_burn]
        t_grid, W = em.brownian_paths(T, n_win, M_dual, seed=41)
        g = np.arange(M_dual) % n_starts
        W = W + A[idx(2), g][:, None]
        S = em.prepend_signature(em.efm_signatures(W, t_grid, N, MU), A[:, g], T, MU, N)
        return dict(E=E, E_se=E_se, A=A, g=g, S=S, W=W, t_grid=t_grid, n_win=n_win, N=N)

    def test_end_to_end_efm_ou(self):
        """24: (a) theta = mu1, mu = 0: the BM already matches, so the optimal law is ~ the BM;
        (b) theta != mu1: rollout mean EFM signature ~ y - 1/2 D_kappa^{-1} lambda*, energy ~ entropy."""
        kappa = 50.0
        d = self._setup(theta=MU1, mu=0.0)
        cone = em.make_b_cone(d["N"])
        problem = em.DualProblem(d["S"], d["E"], kappa, cone, groups=d["g"])
        m0 = np.asarray(problem.tilt(jnp.zeros(cone.n_sig)).m)
        _, se_S = em.expected_signature(d["S"])
        det = se_S < 1e-12
        z = np.abs(m0 - d["E"])[~det] / np.sqrt(se_S[~det] ** 2 + d["E_se"][~det] ** 2)
        self.assertLess(z.max(), 5.0, f"BM vs OU(theta = mu1) target: max z {z.max():.2f}")
        res = em.optimize_dual(problem)
        self.assertTrue(res.converged)
        self.assertLess(problem.primal_cost(res.lam)["entropy"], 0.02)

        d = self._setup(theta=3.0, mu=0.5)
        res = em.continuation(d["S"], d["E"], cone, [0.5, 5.0, kappa], groups=d["g"])[-1]
        self.assertTrue(res.converged)
        problem = em.DualProblem(d["S"], d["E"], kappa, cone, d["g"])
        tilt = problem.tilt(res.lam)
        S_mc, _ = brownian_sample(d["N"], 20_000, n_steps=d["n_win"], seed=42)
        sigW1 = ta.TensorSequence(array=jnp.asarray(S_mc), trunc=d["N"], dim=2)
        size = 4000
        gs = d["g"][:size]
        roll = em.rollout(res.lam, T, d["N"], d["n_win"], size, sigW1, seed=43, x0=d["A"][idx(2), gs],
                          mu=MU, sig0=d["A"][:, gs])
        S_roll = roll.sig[:, :, -1]
        m_roll, se_roll = em.expected_signature(S_roll)
        predicted = np.asarray(tilt.m)            # = y - 1/2 D_kappa^{-1} lambda* at the optimum
        w = np.asarray(tilt.w)
        se_dual = np.sqrt(np.sum(w ** 2 * (d["S"] - predicted[:, None]) ** 2, axis=1))
        se = np.sqrt(se_roll ** 2 + se_dual ** 2)
        det = se < 1e-12
        np.testing.assert_allclose(m_roll[det], predicted[det], rtol=1e-8)
        z = np.abs(m_roll[~det] - predicted[~det]) / se[~det]
        self.assertLess(z.max(), 5.0, f"max z {z.max():.2f}")
        energy = (0.5 * np.sum(roll.control[:, :-1] ** 2 * np.diff(d["t_grid"]), axis=1)).mean()
        entropy = problem.primal_cost(res.lam)["entropy"]
        self.assertLess(abs(energy - entropy) / entropy, 0.05, f"energy {energy:.4f} vs H {entropy:.4f}")


# ---------------------------------------------------------------------------------------------
# Volatility model (draft §2.4), tests 25--34
# ---------------------------------------------------------------------------------------------

import signature.esig_mfc.vol_model as vm

VOL = vm.VolModel(nu=0.8, rho=-0.6, theta=-0.4)
N_SIG3 = 85                                           # 4 letters, N = 3


def tensor_signature_jax(inc: jax.Array, trunc: int, dim: int) -> jax.Array:
    """Differentiable (reverse mode) exact signature of the piecewise-linear path with increments
    ``inc`` (n, dim): dense Chen products of the segment exponentials, level by level."""
    levels = [jnp.ones(())] + [jnp.zeros((dim,) * k) for k in range(1, trunc + 1)]
    for j in range(inc.shape[0]):
        x = inc[j]
        seg = [jnp.ones(())]
        for k in range(1, trunc + 1):
            seg.append(jnp.tensordot(seg[-1], x, axes=0) / k)
        levels = [sum(jnp.tensordot(levels[i], seg[k - i], axes=0) for i in range(k + 1))
                  for k in range(trunc + 1)]
    return jnp.concatenate([lv.reshape(-1) for lv in levels])


def left_mul_matrix(A: np.ndarray, trunc: int) -> np.ndarray:
    """Matrix of ``S -> A (x) S``."""
    n = A.shape[0]
    return vm.tensor_mul(np.repeat(A[:, None], n, axis=1), np.eye(n), trunc)


def euler_increments(dW, sigma0, h, model=VOL, xp=jnp):
    """Grid increments ``(h, dY^1, dY^2, dY^3)`` of the model (vol driver X^1, rho on dX^1), written independently of
    vol_model."""
    X1 = xp.concatenate([xp.zeros(1), xp.cumsum(dW[:, 0])])
    s = sigma0 * xp.exp(model.nu * X1[:-1])
    dY1 = -0.5 * s ** 2 * h + s * (model.rho * dW[:, 0] + model.rhobar * dW[:, 1])
    return xp.stack([xp.full(dW.shape[0], h), dY1, s ** 2 * h, model.nu * dW[:, 0]], axis=1), s


class TestVolModel(unittest.TestCase):
    def test_model_and_leverage(self):
        """25: nu > 0 and |rho| < 1 are enforced; rho is the spot-vol correlation corr(dY^1, dY^3); sigma = exp(Y^3)."""
        for bad in (dict(nu=-0.5, rho=-0.5), dict(nu=0.0, rho=0.0), dict(nu=1.0, rho=-1.0)):
            with self.assertRaises(ValueError):
                vm.VolModel(**bad)
        t_grid, X, Y = vm.reference_paths(VOL, 0.3, 0.25, 50, 4000, seed=49)
        np.testing.assert_allclose(Y[:, :, 2], np.log(0.3) + VOL.nu * X[:, :, 0], rtol=1e-13)
        dB = np.diff(Y[:, :, 0]) / np.exp(Y[:, :-1, 2])                 # price noise per unit vol
        c = np.corrcoef(dB.ravel(), np.diff(Y[:, :, 2]).ravel())[0, 1]
        self.assertAlmostEqual(c, VOL.rho, delta=0.02)

    def test_psi_and_letter_maps(self):
        """26: the matrix of operators.Psi against a brute-force enumeration of Def. 2.1, its adjoint
        Psi^lo_up = (Psi^up_lo)^T, and Sig(L x) = L^(x) Sig(x)."""
        N, rng = 3, np.random.default_rng(50)
        words = [str(w) if w else "" for w in em.make_free_cone(N, 4).words]
        index = {w: i for i, w in enumerate(words)}
        for up, lo in ((2, 2), (3, 2), (3, 3), (1, 4)):
            ref = np.zeros((len(words), len(words)))
            for i, w in enumerate(words):
                for k, c in enumerate(w):
                    if c == str(lo):
                        ref[i, index[w[:k] + str(up) + w[k + 1:]]] += 1.0
            P = vm.psi_matrix(N, up, lo)
            np.testing.assert_array_equal(P, ref)
            np.testing.assert_array_equal(P.T, vm.psi_matrix(N, lo, up))
        import iisignature
        L = rng.normal(size=(4, 4))
        t_grid = np.linspace(0, 1, 30)
        path = np.cumsum(rng.normal(size=(1, 30, 3)) * 0.2, axis=1)
        S = em.path_signatures(path, t_grid, N)[:, 0]
        mapped = np.concatenate([t_grid[None, :, None], path], axis=2)[0] @ L.T
        np.testing.assert_allclose(vm.letter_map_matrix(L, N) @ S, np.r_[1.0, iisignature.sig(mapped, N)],
                                   rtol=1e-10, atol=1e-12)

    def test_base_trajectory_and_signatures(self):
        """27: Sig(t, Y)_{0,t_k} with sigma_0 = c equals M^(x) dil_c Sig(t, U) on the same noise, with and without
        substeps (the letter 4 has degree 0); paths do not depend on the chunk; signatures() prepends
        exp((log sigma_0 - theta) 4), whose letter 4 is then log sigma_T - theta."""
        N, n_steps, M, c, T_ = 3, 20, 150, 0.7, 0.5
        for sub in (1, 4):
            base = vm.base_signature_trajectory(VOL, T_, n_steps, N, M, seed=51, substeps=sub, chunk=50)
            self.assertEqual(base.shape, (n_steps + 1, N_SIG3, M))
            t_grid, X, Y = vm.reference_paths(VOL, c, T_, n_steps, M, seed=51, substeps=sub)
            _, X2, Y2 = vm.reference_paths(VOL, c, T_, n_steps, M, seed=51, substeps=sub, chunk=40)
            np.testing.assert_array_equal(Y, Y2)
            Mt, dil = vm.letter_map_matrix(vm.BASE_MAP, N), c ** vm.dilation_degree(N)
            for k in (4, n_steps):
                S = em.path_signatures(Y[:, :k + 1], t_grid[:k + 1], N)
                np.testing.assert_allclose(S, Mt @ (dil[:, None] * base[k]), rtol=1e-9, atol=1e-13)
            if sub > 1:       # the fine-grid scheme sampled on the grid
                dW = np.random.default_rng(51).normal(size=(M, n_steps * sub, 2)) * np.sqrt(T_ / (n_steps * sub))
                np.testing.assert_allclose(Y, vm.vol_paths(dW, np.linspace(0, T_, n_steps * sub + 1), c, VOL)[:, ::sub],
                                           rtol=1e-12, atol=1e-15)
        S_full = vm.signatures(Y, t_grid, N, VOL.theta)
        A = vm.initial_jump(np.full(M, np.log(c) - VOL.theta), N)
        np.testing.assert_allclose(S_full, vm.tensor_mul(A, em.path_signatures(Y, t_grid, N), N), rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(S_full[4], Y[:, -1, 2] - VOL.theta, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(S_full[1 + 4 + 15], (Y[:, -1, 2] - VOL.theta) ** 2 / 2, rtol=1e-12, atol=1e-14)   # word 44

    def test_malliavin_switching_part_exact(self):
        """28: Prop. 2.2, Psi-part, exactly on the discrete map: scaling sigma_j by exp(nu eps) for j > k gives
        d/deps <lambda, F> = nu <lambda, Y_{t_{k+1}} (x) Psi(Y_{t_{k+1}, T})>, read off malliavin_derivative after
        removing the insertions rho sigma_t 2 (= rho / rhobar D^2) and nu 4."""
        N, n_steps, T_, k, sigma0 = 3, 16, 0.5, 6, 0.9
        h = T_ / n_steps
        dW = np.random.default_rng(52).normal(size=(n_steps, 2)) * np.sqrt(h)
        lam = np.random.default_rng(53).normal(size=N_SIG3)
        lam[0] = 0.0
        A = vm.initial_jump(np.array([np.log(sigma0) - VOL.theta]), N)[:, 0]
        lamA = jnp.asarray(lam @ left_mul_matrix(A, N))
        inc0, s = euler_increments(dW, sigma0, h, xp=np)

        def increments(eps):
            scale = jnp.where(jnp.arange(n_steps) > k, jnp.exp(VOL.nu * eps), 1.0)
            sj = jnp.asarray(s) * scale
            dY1 = -0.5 * sj ** 2 * h + sj * (VOL.rho * dW[:, 0] + VOL.rhobar * dW[:, 1])
            return jnp.stack([jnp.full(n_steps, h), dY1, sj ** 2 * h, VOL.nu * dW[:, 0]], axis=1)

        grad = float(jax.grad(lambda e: lamA @ tensor_signature_jax(increments(e), N, 4))(0.0))
        Y_left = vm.tensor_mul(A, np.asarray(tensor_signature_jax(jnp.asarray(inc0[:k + 1]), N, 4)), N)
        Y_right = np.asarray(tensor_signature_jax(jnp.asarray(inc0[k + 1:]), N, 4))
        D1, D2 = vm.malliavin_derivative(Y_left, Y_right, VOL, N)
        e4 = np.zeros(N_SIG3); e4[4] = 1.0
        psi_part = D1 - VOL.rho / VOL.rhobar * D2 - VOL.nu * vm.tensor_mul(vm.tensor_mul(Y_left, e4, N), Y_right, N)
        np.testing.assert_allclose(grad, lam @ psi_part, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(np.exp(VOL.theta + Y_left[4]), s[k + 1], rtol=1e-12)   # sigma read off F_t

    def test_malliavin_full(self):
        """29: the derivative of <lambda, F> w.r.t. the increment dW^i_k against (D^1, D^2) (O(sqrt(h)) on a grid);
        with rho and rhobar swapped the error does not vanish. With lambda on the words in {1, 4} only, the Psi-part
        and the insertions of 2 vanish and D^1 is the nu 4 insertion alone, which must then match."""
        N, T_, sigma0 = 3, 0.5, 0.8
        lam = np.random.default_rng(54).normal(size=N_SIG3) * 0.5
        lam[0] = 0.0
        A = vm.initial_jump(np.array([np.log(sigma0) - VOL.theta]), N)[:, 0]
        lamA = jnp.asarray(lam @ left_mul_matrix(A, N))
        swapped = vm.VolModel(nu=VOL.nu, rho=VOL.rhobar, theta=VOL.theta)       # rho <-> rhobar
        only14 = np.array([set(str(w)) <= {"1", "4"} for w in em.make_free_cone(N, 4).words])
        lam14 = np.where(only14, lam, 0.0)
        lamA14 = jnp.asarray(lam14 @ left_mul_matrix(A, N))
        errs, errs14, errs_swap = [], [], []
        for n_steps in (25, 400):
            h = T_ / n_steps
            dW = jnp.asarray(np.random.default_rng(56).normal(size=(n_steps, 2)) * np.sqrt(h))
            g = np.asarray(jax.grad(lambda d: lamA @ tensor_signature_jax(euler_increments(d, sigma0, h)[0], N, 4))(dW))
            inc, _ = euler_increments(dW, sigma0, h)
            e4 = np.zeros(N_SIG3); e4[4] = 1.0
            ks = (n_steps // 4, n_steps // 2, 3 * n_steps // 4)      # several times: no term is small at all of them
            g14 = np.asarray(jax.grad(lambda d: lamA14 @ tensor_signature_jax(euler_increments(d, sigma0, h)[0], N, 4))(dW))
            ref, ref14, ins4, sw = [], [], [], []
            for k in ks:
                Y_left = vm.tensor_mul(A, np.asarray(tensor_signature_jax(inc[:k], N, 4)), N)
                Y_right = np.asarray(tensor_signature_jax(inc[k:], N, 4))
                ref.append([lam @ D for D in vm.malliavin_derivative(Y_left, Y_right, VOL, N)])
                ref14.append([lam14 @ D for D in vm.malliavin_derivative(Y_left, Y_right, VOL, N)])
                ins4.append(VOL.nu * lam14 @ vm.tensor_mul(vm.tensor_mul(Y_left, e4, N), Y_right, N))
                sw.append([lam @ D for D in vm.malliavin_derivative(Y_left, Y_right, swapped, N)])
            g, g14, ref, ref14, sw = g[list(ks)], g14[list(ks)], np.array(ref), np.array(ref14), np.array(sw)
            np.testing.assert_allclose(ref14[:, 0], ins4, rtol=1e-12)      # D^1 reduces to the nu 4 insertion
            np.testing.assert_allclose(ref14[:, 1], 0.0, atol=1e-14)
            errs.append(np.abs(g - ref).max() / np.abs(ref).max())
            errs14.append(np.abs(g14 - ref14).max() / np.abs(ref14).max())
            errs_swap.append(np.abs(g - sw).max() / np.abs(ref).max())
        self.assertLess(errs[1], 0.1, errs)
        self.assertLess(errs[1], 0.5 * errs[0], errs)
        self.assertLess(errs14[1], 0.1, errs14)
        self.assertLess(errs14[1], 0.5 * errs14[0], errs14)
        self.assertGreater(errs_swap[1], 5 * errs[1], (errs, errs_swap))

    def test_vol_policy_t0(self):
        """30: at t = 0 the value is Z(lambda) on the reference sample with the same noise; alpha^1 =
        rho sigma_0 E_w[<lambda, A (x) 2 (x) S>] + d/deps Z(sigma_0 e^{nu eps}) and alpha^2 = rhobar sigma_0 E_w[...]
        (a shift of X^1 at 0 scales sigma and moves the log-vol level); sigma_0 is read off A = F_0."""
        N, n_steps, M, c, T_ = 3, 20, 3000, 0.6, 0.5
        for sub in (1, 3):
            base = vm.base_signature_trajectory(VOL, T_, n_steps, N, M, seed=56, substeps=sub)
            cone = em.make_free_cone(N, 4)
            lam = np.random.default_rng(57).normal(size=N_SIG3) * 0.3
            lam[0] = 0.0

            def Z_at(sig0):
                t_grid, _, Y = vm.reference_paths(VOL, sig0, T_, n_steps, M, seed=56, substeps=sub)
                return em.DualProblem(vm.signatures(Y, t_grid, N, VOL.theta), np.zeros(N_SIG3), 1.0, cone).tilt(lam)

            tilt = Z_at(c)
            A = vm.initial_jump(np.array([np.log(c) - VOL.theta]), N)[:, 0]
            alpha, value = vm.vol_policy(lam, VOL, base, T_, N)(1, 0.0, np.repeat(A[:, None], 2, axis=1))
            np.testing.assert_allclose(value, float(tilt.logZ), rtol=0, atol=1e-10)
            t_grid, _, Y = vm.reference_paths(VOL, c, T_, n_steps, M, seed=56, substeps=sub)
            e2 = np.zeros(N_SIG3); e2[2] = 1.0
            A2 = vm.tensor_mul(A, e2, N)
            Er = float(np.asarray(tilt.w) @ (lam @ left_mul_matrix(A2, N) @ em.path_signatures(Y, t_grid, N)))
            d = 1e-5
            dZ = (float(Z_at(c * np.exp(VOL.nu * d)).logZ) - float(Z_at(c * np.exp(-VOL.nu * d)).logZ)) / (2 * d)
            np.testing.assert_allclose(alpha[:, 0], VOL.rho * c * Er + dZ, rtol=1e-6)
            np.testing.assert_allclose(alpha[:, 1], VOL.rhobar * c * Er, rtol=1e-10)

    def test_vol_rollout_conventions(self):
        """31: zero lambda: zero control and value, the rollout is the (fine-grid) reference model on the rollout
        noise, and the terminal signature is signatures() of the generated Y."""
        N, n_steps, T_ = 3, 15, 0.5
        sigma0 = np.array([0.5, 0.8, 1.1])
        for sub in (1, 4):
            base = vm.base_signature_trajectory(VOL, T_, n_steps, N, 300, seed=58, substeps=sub)
            r = vm.vol_rollout(np.zeros(N_SIG3), VOL, base, T_, N, sigma0, size=3, seed=59, chunk=2, substeps=sub)
            np.testing.assert_array_equal(r.control, 0.0)
            np.testing.assert_allclose(r.value, 0.0, atol=1e-14)
            self.assertEqual(float(r.energy.max()), 0.0)
            dW = (np.random.default_rng(59).normal(size=(3, n_steps, sub, 2)) * np.sqrt(T_ / (n_steps * sub))
                  ).reshape(3, n_steps * sub, 2)
            Y = vm.vol_paths(dW, np.linspace(0, T_, n_steps * sub + 1), sigma0, VOL)[:, ::sub]
            np.testing.assert_allclose(r.Y, Y, rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(r.Y[:, :, 2], np.log(sigma0)[:, None] + VOL.nu * r.X[:, :, 0], rtol=1e-12)
            np.testing.assert_allclose(r.sig, vm.signatures(r.Y, r.t_grid, N, VOL.theta), rtol=1e-10, atol=1e-13)

    def test_vol_rollout_chain(self):
        """32: chained windows: window k is vol_rollout with seed + k from the previous sigma_T, log S is carried
        over, and sigma is continuous across windows."""
        N, n_steps, T_ = 3, 10, 0.5
        base = vm.base_signature_trajectory(VOL, T_, n_steps, N, 400, seed=62)
        lam = np.zeros(N_SIG3)
        lam[1:21] = 0.01 * np.random.default_rng(63).normal(size=20)
        sigma0 = np.array([0.3, 0.6])
        t, logS, sigma = vm.vol_rollout_chain(lam, VOL, base, T_, N, sigma0, n_windows=3, size=2, seed=70, chunk=1)
        self.assertEqual(t.shape, (31,))
        self.assertEqual(logS.shape, (2, 31))
        np.testing.assert_allclose(t[-1], 3 * T_)
        np.testing.assert_allclose(sigma[:, 0], sigma0)
        np.testing.assert_allclose(logS[:, 0], 0.0)
        s, y = sigma0, np.zeros(2)
        for k in range(3):
            r = vm.vol_rollout(lam, VOL, base, T_, N, s, size=2, seed=70 + k, chunk=1)
            sl = slice(k * n_steps, (k + 1) * n_steps + 1)
            np.testing.assert_allclose(sigma[:, sl], r.sigma, rtol=1e-12)
            np.testing.assert_allclose(logS[:, sl], y[:, None] + r.Y[:, :, 0], rtol=1e-12, atol=1e-14)
            s, y = r.sigma[:, -1], y + r.Y[:, -1, 0]

    def test_trailing_vol(self):
        """33: trailing realized vol uses days up to i only."""
        rng = np.random.default_rng(61)
        n, h, L = 300, 1 / 252, 21
        r2 = np.concatenate([[np.nan], (rng.normal(size=n - 1) * 0.01) ** 2])
        vol = vm.trailing_vol(r2, h, L)
        self.assertTrue(np.all(np.isnan(vol[:L])))                       # day 0 has no return: first value at L
        np.testing.assert_allclose(vol[L], np.sqrt(r2[1:L + 1].mean() / h), rtol=1e-12)
        np.testing.assert_allclose(vol[150], np.sqrt(r2[150 - L + 1:151].mean() / h), rtol=1e-12)
        with self.assertRaises(ValueError):
            vm.trailing_vol(r2, h, 0)

    def test_data_windows(self):
        """34: windows of (log S_t / S_t0, Y^2, log vol) from the first finite vol; Y^2 from squared returns or from a
        given daily realized variance (rv of day s added on the step into day s; rv = r^2 reproduces "returns")."""
        rng = np.random.default_rng(60)
        n, h, L, W = 300, 1 / 252, 21, 63
        close = 100 * np.exp(np.cumsum(rng.normal(size=n) * 0.01))
        r_all = np.concatenate([[np.nan], np.diff(np.log(close))])
        vol = vm.trailing_vol(r_all ** 2, h, L)
        t_grid, Y, starts = vm.data_windows(close, vol, window=W, step=21, h=h)
        np.testing.assert_array_equal(starts, np.arange(L, n - W, 21))
        self.assertEqual(Y.shape, (starts.size, W + 1, 3))
        np.testing.assert_allclose(t_grid[-1], W * h)
        s = starts[1]
        np.testing.assert_allclose(Y[:, 0, :2], 0.0)
        np.testing.assert_allclose(Y[1, -1, 0], np.log(close[s + W] / close[s]))
        np.testing.assert_allclose(Y[1, 1:, 1], np.cumsum(r_all[s + 1:s + W + 1] ** 2), rtol=1e-12)
        np.testing.assert_allclose(Y[1, :, 2], np.log(vol[s:s + W + 1]))
        rv = rng.uniform(1e-5, 1e-4, size=n)
        _, Y_rv, _ = vm.data_windows(close, vol, window=W, step=21, h=h, variance="rv", rv=rv)
        np.testing.assert_allclose(Y_rv[1, 1:, 1], np.cumsum(rv[s + 1:s + W + 1]), rtol=1e-12)
        np.testing.assert_allclose(Y_rv[:, :, [0, 2]], Y[:, :, [0, 2]])
        _, Y_rr, _ = vm.data_windows(close, vol, window=W, step=21, h=h, variance="rv", rv=np.nan_to_num(r_all) ** 2)
        np.testing.assert_allclose(Y_rr, Y, rtol=1e-12, atol=1e-16)
        for bad in (dict(variance="vix"), dict(variance="rv"), dict(variance="returns", rv=rv),
                    dict(variance="rv", rv=rv[:-1])):
            with self.assertRaises(ValueError):
                vm.data_windows(close, vol, window=W, step=21, h=h, **bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
