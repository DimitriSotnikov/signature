"""Signature moment matching as a mean-field control problem, solved through its dual.

Notation of the draft ``doc/sig-moment-matching.pdf`` (see ``doc/expected_signature_matching.md``).
The controlled process is ``X = int alpha dt + W`` and the matched moments are ``m^alpha = E[F(X)]``
with ``F(X) = Sig(t, Y)_T`` the signature of the time-augmented target-process path (letter ``1`` =
time, letters ``2, ...`` = the components of ``Y``; ``Y = X`` in the plain case). The primal problem is

    J(alpha) = E[1/2 int_0^T |alpha_t|^2 dt] + <m^alpha - y, D_kappa (m^alpha - y)>,
    D_kappa = diag(kappa_v),

for a target ``y`` and positive word weights ``kappa_v``. Its Lagrangian dual is the
finite-dimensional concave problem

    sup_lambda  J~(lambda) = -Z(lambda) + <lambda, y> - 1/4 <lambda, D_kappa^{-1} lambda>,
    Z(lambda) = log E[exp <lambda, F(W)>],

with maximiser ``lambda* = 2 D_kappa (y - m*)``. The expectation is replaced by a sample average over a
fixed sample of reference signatures (:class:`DualProblem`), so ``J~`` is a deterministic smooth
concave function, maximised by projected Newton or projected gradient (:func:`optimize_dual`) over
the closed convex cone ``K = B cap T^N`` of the Laplace paper, on which ``Z`` is finite
(``lambda`` on the leading words ``<= -eps``). The optimal law is the Gibbs tilt
``dQ*/dP ∝ exp <lambda*, F(W)>``, and the optimal control is the signature feedback of ``sig_control``
with terminal tensor ``lambda*`` itself (:func:`optimal_policy`, :func:`rollout`); the optimal path law
is also reachable by resampling the reference paths (:func:`resample`).

**EFM signatures** (spec §9). With EFM rates ``mu = (mu_time, mu_state)`` the matched object is the
EFM signature ``D^mu_T A (x) Sig^mu(X)_{0,T}`` from a stationary initial state ``A``, and the output is
the first state level ``Y``. The cone, the dual problem and the optimiser are unchanged; only the
sample changes (:func:`efm_signatures`, :func:`prepend_signature`, :func:`ergodic_mean`), and the
feedback (:func:`optimal_policy`, :func:`rollout` with ``mu``) discounts the state and the control.
``mu=None`` everywhere is the plain signature.

**Volatility model** (spec §10): see :mod:`signature.esig_mfc.vol_model`.

.. note::
    The module expects ``jax_enable_x64=True`` (float64 everywhere): level-7 coordinates are
    ``O(1e-4)`` and the dual Hessian mixes scales over many orders of magnitude. It does not toggle
    the global JAX config itself; set it before importing (the notebook and tests do).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
from typing import List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.linalg
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from ..tensor_sequence import TensorSequence
from ..words import number_of_words_up_to_trunc, index_to_word_vect
from ..operators import D as _discount
from .. import sig_control as sc


# ---------------------------------------------------------------------------------------------
# Word bookkeeping
# ---------------------------------------------------------------------------------------------

def _words(trunc: int, dim: int) -> np.ndarray:
    """Code words (decimal-digit encoding, ``0`` = empty word) of all indices up to ``trunc``."""
    n_sig = int(number_of_words_up_to_trunc(trunc, dim))
    return np.asarray(index_to_word_vect(jnp.arange(n_sig), dim)).astype(np.int64)


def _word_str(word: int) -> str:
    return "" if word == 0 else str(int(word))


def _letter_count(words: np.ndarray, letter: int) -> np.ndarray:
    """Number of occurrences of ``letter`` in each word."""
    return np.array([_word_str(w).count(str(letter)) for w in words], dtype=int)


def _word_lengths(words: np.ndarray) -> np.ndarray:
    return np.array([len(_word_str(w)) for w in words], dtype=int)


def _as_kappa(kappa, n_sig: int) -> np.ndarray:
    """The word weights ``kappa_v`` as a positive array of shape ``(n_sig,)`` (a scalar is broadcast);
    the empty-word entry is irrelevant and set to ``1``."""
    k = np.broadcast_to(np.asarray(kappa, dtype=float), (n_sig,)).copy()
    if np.any(~np.isfinite(k[1:])) or np.any(k[1:] <= 0):
        raise ValueError("kappa must be positive and finite on every non-empty word.")
    k[0] = 1.0
    return k


# ---------------------------------------------------------------------------------------------
# 3.1 Sampling and signatures
# ---------------------------------------------------------------------------------------------

def path_signatures(paths: np.ndarray, t_grid: np.ndarray, trunc: int,
                    batch_size: int = 10_000) -> np.ndarray:
    """Truncated Stratonovich signatures of the time-augmented piecewise-linear paths ``(t, Y_t)``.

    The signature is translation invariant, so ``Y_0 = paths[:, 0]`` need not be subtracted. The
    computation is done by ``iisignature`` in batches of ``batch_size`` paths to bound memory.

    :param paths: state values, shape ``(M, n_t)`` (one component, ``dim = 2``) or ``(M, n_t, d)``
        (``d`` components, ``dim = 1 + d``; code letter ``1 + j`` is component ``j``).
    :param t_grid: time grid, shape ``(n_t,)``.
    :param trunc: truncation order ``N``.
    :param batch_size: number of paths per ``iisignature`` call.
    :return: signatures with the empty-word row prepended, shape ``(n_sig, M)``, in package word order.
    """
    import iisignature
    paths = np.asarray(paths, dtype=float)
    if paths.ndim == 2:
        paths = paths[:, :, None]
    t_grid = np.asarray(t_grid, dtype=float)
    M, n_t, d = paths.shape
    if t_grid.shape != (n_t,):
        raise ValueError(f"t_grid has shape {t_grid.shape}, expected ({n_t},).")
    n_sig = int(number_of_words_up_to_trunc(trunc, 1 + d))
    out = np.empty((n_sig, M))
    out[0] = 1.0
    for start in range(0, M, batch_size):
        stop = min(start + batch_size, M)
        aug = np.concatenate([np.broadcast_to(t_grid[None, :, None], (stop - start, n_t, 1)),
                              paths[start:stop]], axis=2)
        out[1:, start:stop] = iisignature.sig(aug, trunc).T
    return out


def prepend_start(S: np.ndarray, x0: np.ndarray, trunc: int) -> np.ndarray:
    """``exp^{(x)}((0, x0)) (x) S``: the signatures ``S`` with the initial point prepended on the left.

    This is the signature of the path started from the origin with a jump to ``(0, x0)``, so the
    initial level enters the signature. The prefix has the coefficients ``x0^k / k!`` on the pure state
    words ``2^k``, so ``(exp(x0 e_2) (x) S)^v = sum_k x0^k / k! S^{v'}`` over the splits ``v = 2^k v'``.
    The top-level coefficients are unchanged.

    :param S: signatures, shape ``(n_sig, M)`` (or ``(n_sig,)``), in package word order.
    :param x0: initial points, shape ``(M,)`` or a scalar.
    :param trunc: truncation order of ``S``.
    :return: prepended signatures, same shape as ``S``.
    """
    S = np.asarray(S, dtype=float)
    x0 = np.asarray(x0, dtype=float)
    words = [_word_str(w) for w in _words(trunc, 2)]
    index = {w: i for i, w in enumerate(words)}
    if len(words) != S.shape[0]:
        raise ValueError(f"S has {S.shape[0]} rows, expected {len(words)} for trunc={trunc}.")
    out = np.zeros_like(S)
    fact = 1.0
    for k in range(trunc + 1):
        fact *= max(k, 1)
        coef = x0 ** k / fact
        for i, w in enumerate(words):
            if len(w) >= k and w[:k] == "2" * k:
                out[i] += coef * S[index[w[k:]]]
    return out


def brownian_paths(T: float, n_steps: int, M: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Standard Brownian paths on a uniform grid.

    :param T: horizon.
    :param n_steps: number of time steps.
    :param M: number of paths.
    :param seed: RNG seed.
    :return: ``(t_grid, W)`` with shapes ``(n_steps + 1,)`` and ``(M, n_steps + 1)``, ``W_0 = 0``.
    """
    t_grid = np.linspace(0.0, T, n_steps + 1)
    rng = np.random.default_rng(seed)
    W = np.zeros((M, n_steps + 1))
    W[:, 1:] = np.cumsum(rng.normal(size=(M, n_steps)) * np.sqrt(T / n_steps), axis=1)
    return t_grid, W


def target_paths(kind: str, T: float, n_steps: int, M: int, seed: int,
                 **params) -> Tuple[np.ndarray, np.ndarray]:
    """Sample paths of a target law on a uniform grid.

    * ``kind="ou"``: ``dX = theta (mu - X) dt + sigma dW``, ``X_0 = x0``, simulated with the exact
      Gaussian transition. Parameters ``theta=1.0, mu=0.5, sigma=1.0, x0=0.0``. With ``sigma=1``
      the OU drift is an admissible control, so the law is absolutely continuous w.r.t. Wiener
      measure and the matching problem is feasible.
    * ``kind="double_well"``: Langevin dynamics ``dX = -V'(X) dt + sigma dW`` in the double-well
      potential ``V(x) = h (x^2 - 1)^2``, simulated by Euler--Maruyama with ``substeps`` sub-steps per
      grid step. Parameters ``h=1.0, sigma=1.0, x0=0.0, substeps=10``. With ``sigma=1`` the law is
      absolutely continuous w.r.t. Wiener measure, and by Ito its density
      ``exp(-V(X_T) + V(X_0) + int (V''/2 - V'^2/2) dt)`` is a signature functional of state degree 6
      whose leading part is ``-int X^6 dt`` (the integrated leading word of the cone for ``N >= 7``).
    * ``kind="cir"``: Cox--Ingersoll--Ross ``dX = a (b - X) dt + sigma sqrt(X) dW``, simulated with
      the exact (scaled non-central chi-square) transition. Parameters ``a=2.0, b=1.0, sigma=1.0,
      x0=1.0``. The diffusion coefficient is state dependent, so the law is singular w.r.t. Wiener
      measure (stress test: only the truncated moments can be matched).
    * ``kind="w2"``: ``X_t = c (x0 + W_t)^2`` (stress test: not a Brownian-with-drift law).
      Parameters ``c=1.0, x0=0.0``. For ``x0 != 0`` the increments ``c (2 x0 W + W^2)`` are locally
      Brownian-like with volatility ``2 c x0``. The top signature moments scale like ``c^6``; for
      ``x0 = 0`` they are lighter than Brownian ones (target inside the cone) only for
      ``c < (15/10395)^{1/6} ~ 0.34``.
    * ``kind="rl_fbm"``: Riemann--Liouville fractional Brownian motion with a (possibly shifted)
      kernel, ``X_t = x0 + int_0^t K(t - s) dW_s``, ``K(u) = eta (u + delta)^{H - 1/2}``, simulated
      exactly on the grid (Gaussian vector, covariance by quadrature). Parameters ``H=0.5, delta=0.0,
      eta=sqrt(2H), x0=0.0``; ``Var X_t = eta^2 ((t + delta)^{2H} - delta^{2H}) / (2H)``. ``delta = 0``
      is the RL fBM (not a semimartingale for ``H != 1/2``). For ``delta > 0`` the kernel is smooth on
      ``[0, T]`` and ``dX_t = K(0) dW_t + (int_0^t K'(t - s) dW_s) dt`` is a semimartingale; its law is
      absolutely continuous w.r.t. Wiener measure iff ``K(0) = 1``, i.e. ``eta = delta^{1/2 - H}``.
    * ``kind="stein_stein"``: log-price ``X = log(S / S_0) + x0`` of the Stein--Stein model
      ``dS / S = vol dW``, ``d vol = kappa (theta - vol) dt + nu dB``, ``d<W, B> = rho dt``, i.e.
      ``dX = -vol^2 / 2 dt + vol dW``. The volatility uses the exact OU transition and the log-price an
      Euler step, both with ``substeps`` sub-steps per grid step. Parameters ``sigma0=0.2, kappa=4.0,
      theta=0.2, nu=0.3, rho=-0.7, x0=0.0, substeps=10`` (annualised, ``T`` in years). The local
      volatility is random, so the law is singular w.r.t. any Wiener measure.
    * ``kind="sin"``: the deterministic path ``X_t = x0 + a sin(omega t)``, repeated ``M`` times (the
      seed is unused). Parameters ``a=1.0, omega=2 pi, x0=0.0``. Its law is a Dirac mass, singular
      w.r.t. Wiener measure, and its expected signature is its signature: matching it is a
      (Brownian-regularised) signature inversion.

    :param kind: ``"ou"``, ``"double_well"``, ``"cir"``, ``"w2"``, ``"rl_fbm"``, ``"stein_stein"`` or
        ``"sin"``.
    :param T: horizon.
    :param n_steps: number of time steps.
    :param M: number of paths.
    :param seed: RNG seed.
    :return: ``(t_grid, X)`` with shapes ``(n_steps + 1,)`` and ``(M, n_steps + 1)``.
    """
    t_grid = np.linspace(0.0, T, n_steps + 1)
    dt = T / n_steps
    rng = np.random.default_rng(seed)
    if kind == "ou":
        theta = float(params.pop("theta", 1.0))
        mu = float(params.pop("mu", 0.5))
        sigma = float(params.pop("sigma", 1.0))
        x0 = float(params.pop("x0", 0.0))
        if params:
            raise TypeError(f"unexpected OU parameters: {sorted(params)}")
        decay = np.exp(-theta * dt)
        std = sigma * np.sqrt((1.0 - decay ** 2) / (2.0 * theta))
        Z = rng.normal(size=(M, n_steps))
        X = np.empty((M, n_steps + 1))
        X[:, 0] = x0
        for k in range(n_steps):
            X[:, k + 1] = mu + (X[:, k] - mu) * decay + std * Z[:, k]
        return t_grid, X
    if kind == "double_well":
        h = float(params.pop("h", 1.0))
        sigma = float(params.pop("sigma", 1.0))
        x0 = float(params.pop("x0", 0.0))
        substeps = int(params.pop("substeps", 10))
        if params:
            raise TypeError(f"unexpected double_well parameters: {sorted(params)}")
        ds = dt / substeps
        X = np.empty((M, n_steps + 1))
        X[:, 0] = x0
        x = X[:, 0].copy()
        for k in range(n_steps):
            for _ in range(substeps):
                x = x - 4.0 * h * x * (x ** 2 - 1.0) * ds + sigma * np.sqrt(ds) * rng.normal(size=M)
            X[:, k + 1] = x
        return t_grid, X
    if kind == "cir":
        a = float(params.pop("a", 2.0))
        b = float(params.pop("b", 1.0))
        sigma = float(params.pop("sigma", 1.0))
        x0 = float(params.pop("x0", 1.0))
        if params:
            raise TypeError(f"unexpected cir parameters: {sorted(params)}")
        if x0 < 0 or a <= 0 or b <= 0 or sigma <= 0:
            raise ValueError("cir needs x0 >= 0 and a, b, sigma > 0.")
        decay = np.exp(-a * dt)
        c = sigma ** 2 * (1.0 - decay) / (4.0 * a)         # X_{t+dt} = c * chi'^2(df, nc)
        df = 4.0 * a * b / sigma ** 2
        X = np.empty((M, n_steps + 1))
        X[:, 0] = x0
        for k in range(n_steps):
            X[:, k + 1] = c * rng.noncentral_chisquare(df, X[:, k] * decay / c)
        return t_grid, X
    if kind == "w2":
        c = float(params.pop("c", 1.0))
        x0 = float(params.pop("x0", 0.0))
        if params:
            raise TypeError(f"unexpected w2 parameters: {sorted(params)}")
        _, W = brownian_paths(T, n_steps, M, seed)
        return t_grid, c * (x0 + W) ** 2
    if kind == "rl_fbm":
        H = float(params.pop("H", 0.5))
        delta = float(params.pop("delta", 0.0))
        eta = params.pop("eta", None)
        eta = np.sqrt(2.0 * H) if eta is None else float(eta)
        x0 = float(params.pop("x0", 0.0))
        if params:
            raise TypeError(f"unexpected rl_fbm parameters: {sorted(params)}")
        if not 0.0 < H < 1.0 or delta < 0.0:
            raise ValueError("rl_fbm needs 0 < H < 1 and delta >= 0.")
        cov = _rl_fbm_covariance(t_grid[1:], H, delta, eta)
        vals, vecs = np.linalg.eigh(cov)
        root = vecs * np.sqrt(np.clip(vals, 0.0, None))     # cov = root @ root.T (robust to H -> 1)
        X = np.empty((M, n_steps + 1))
        X[:, 0] = x0
        X[:, 1:] = x0 + rng.normal(size=(M, n_steps)) @ root.T
        return t_grid, X
    if kind == "stein_stein":
        sigma0 = float(params.pop("sigma0", 0.2))
        kappa = float(params.pop("kappa", 4.0))
        theta = float(params.pop("theta", 0.2))
        nu = float(params.pop("nu", 0.3))
        rho = float(params.pop("rho", -0.7))
        x0 = float(params.pop("x0", 0.0))
        substeps = int(params.pop("substeps", 10))
        if params:
            raise TypeError(f"unexpected stein_stein parameters: {sorted(params)}")
        if kappa <= 0 or nu < 0 or not -1.0 <= rho <= 1.0:
            raise ValueError("stein_stein needs kappa > 0, nu >= 0 and -1 <= rho <= 1.")
        ds = dt / substeps
        decay = np.exp(-kappa * ds)
        std_vol = nu * np.sqrt((1.0 - decay ** 2) / (2.0 * kappa))
        X = np.empty((M, n_steps + 1))
        X[:, 0] = x0
        x, vol = X[:, 0].copy(), np.full(M, sigma0)
        for k in range(n_steps):
            for _ in range(substeps):
                Z_vol, Z_perp = rng.normal(size=(2, M))
                dW = np.sqrt(ds) * (rho * Z_vol + np.sqrt(1.0 - rho ** 2) * Z_perp)
                x = x - 0.5 * vol ** 2 * ds + vol * dW
                vol = theta + (vol - theta) * decay + std_vol * Z_vol
            X[:, k + 1] = x
        return t_grid, X
    if kind == "sin":
        a = float(params.pop("a", 1.0))
        omega = float(params.pop("omega", 2.0 * np.pi))
        x0 = float(params.pop("x0", 0.0))
        if params:
            raise TypeError(f"unexpected sin parameters: {sorted(params)}")
        return t_grid, np.tile(x0 + a * np.sin(omega * t_grid), (M, 1))
    raise ValueError(f"unknown target kind {kind!r}; expected 'ou', 'double_well', 'cir', 'w2', 'rl_fbm', "
                     "'stein_stein' or 'sin'.")


def _rl_fbm_covariance(t: np.ndarray, H: float, delta: float, eta: float,
                       n_nodes: int = 16) -> np.ndarray:
    """Covariance ``Cov(X_s, X_t) = int_0^{s ^ t} K(s - r) K(t - r) dr`` of the Volterra process
    ``X_t = int_0^t K(t - r) dW_r`` with ``K(u) = eta (u + delta)^{H - 1/2}``, on a uniform grid ``t``.

    With ``u = (s ^ t) - r`` and lag ``h = |t - s|`` the entry is ``C(s ^ t, h) = int_0^{s ^ t} K(u) K(u + h) du``.
    For each lag, the integral is a cumulative sum of Gauss--Legendre cell integrals on the grid, in
    the variable ``w`` with ``u + delta = w^p``, ``p = ceil(H + 1/2) / (H + 1/2)``. Then
    ``K(u) du = eta p w^{p (H + 1/2) - 1} dw`` is a polynomial in ``w``, which removes the singularity of
    ``K`` (``H < 1/2``) or of ``K'`` (``H > 1/2``) at ``u = -delta`` for every shift. The diagonal ``h = 0``
    uses the closed form ``eta^2 ((s + delta)^{2H} - delta^{2H}) / (2H)``.
    """
    n = t.size
    dt = t[0]
    a = np.concatenate([[0.0], t]) + delta               # cumulative upper limits of u + delta
    lags = dt * np.arange(n)
    x, wq = np.polynomial.legendre.leggauss(n_nodes)
    p = np.ceil(H + 0.5) / (H + 0.5)
    lo, hi = a[:-1] ** (1.0 / p), a[1:] ** (1.0 / p)     # cells in the substituted variable
    w = 0.5 * (hi - lo)[:, None] * x[None, :] + 0.5 * (hi + lo)[:, None]      # (n_cells, n_nodes)
    K_du = 0.5 * (hi - lo)[:, None] * wq[None, :] * eta * p * w ** (p * (H + 0.5) - 1.0)
    K_shift = eta * (w[None, :, :] ** p + lags[:, None, None]) ** (H - 0.5)          # K(u + h)
    cells = np.einsum("cq,lcq->lc", K_du, K_shift)       # (n_lags, n_cells)
    C = np.cumsum(cells, axis=1)                         # C[l, i] = C(t_i, lag_l)
    C[0] = eta ** 2 * ((t + delta) ** (2 * H) - delta ** (2 * H)) / (2 * H)
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return C[np.abs(i - j), np.minimum(i, j)]


def expected_signature(S: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Sample mean and standard error of a signature sample.

    :param S: signatures, shape ``(n_sig, M)``.
    :return: ``(mean, se)``, each of shape ``(n_sig,)``.
    """
    S = np.asarray(S)
    M = S.shape[1]
    if M == 1:                           # a single (e.g. deterministic) path: no sampling error
        return S[:, 0].copy(), np.zeros(S.shape[0])
    return S.mean(axis=1), S.std(axis=1, ddof=1) / np.sqrt(M)


def word_weights(kind: str, S_target: Optional[np.ndarray], cone: "ConeSpec",
                 floor: float = 1e-12) -> np.ndarray:
    """A profile ``omega_v > 0`` of word weights; the penalty weights are ``kappa_v = kappa omega_v``
    (``D_kappa = kappa diag(omega)``), so that a continuation in the scalar ``kappa`` keeps the profile.

    * ``"uniform"``: ``omega_v = 1``.
    * ``"inverse_variance"``: ``omega_v = 1 / max(Var_target(Sig^v_T), floor)``, a chi^2-type
      penalty that keeps the ``O(1e-4)`` top-level coordinates from being effectively unpenalised.
      Pure-time words ``1...1`` are deterministic (``Sig^v_T = T^k/k!`` for every path), so their
      variance is pure rounding noise; they get ``omega_v = 1`` instead of ``1/floor``, which
      would only amplify that noise. Their residual vanishes identically, so this does not change
      the primal problem.

    The empty-word weight is irrelevant and set to ``1``.

    :param kind: ``"uniform"`` or ``"inverse_variance"``.
    :param S_target: target signature sample ``(n_sig, M_target)`` (needed for ``"inverse_variance"``).
    :param cone: the cone (gives the truncation and the word list).
    :param floor: lower bound on the variance.
    :return: weights, shape ``(n_sig,)``.
    """
    n_sig = cone.words.shape[0]
    if kind == "uniform":
        return np.ones(n_sig)
    if kind == "inverse_variance":
        if S_target is None:
            raise ValueError("'inverse_variance' weights need the target sample S_target.")
        S_target = np.asarray(S_target)
        if S_target.shape[0] != n_sig:
            raise ValueError(f"S_target has {S_target.shape[0]} rows, expected {n_sig}.")
        if S_target.shape[1] < 2:
            raise ValueError("'inverse_variance' weights need at least two target paths (a single, e.g. "
                             "deterministic, path has no variance): use 'uniform'.")
        omega = 1.0 / np.maximum(S_target.var(axis=1, ddof=1), floor)
        omega[cone.pure_time_mask] = 1.0
        omega[0] = 1.0
        return omega
    raise ValueError(f"unknown weight kind {kind!r}; expected 'uniform' or 'inverse_variance'.")


# ---------------------------------------------------------------------------------------------
# 3.1b EFM signatures (spec §9)
# ---------------------------------------------------------------------------------------------

def _as_mu(mu) -> Optional[np.ndarray]:
    """``None`` or the EFM rates ``(mu_time, mu_state)`` as a float array of shape ``(2,)``."""
    if mu is None:
        return None
    mu = np.asarray(mu, dtype=float).reshape(-1)
    if mu.shape != (2,) or not np.all(np.isfinite(mu)) or np.any(mu < 0):
        raise ValueError(f"mu must be two finite non-negative rates (time, state); got {mu}.")
    return mu


def _check_dds(mu: np.ndarray) -> None:
    """The Monte-Carlo EFM feedback relies on DDS, valid for ``mu = mu1 (2, 1)`` (spec §9.1, §9.6)."""
    if not (mu[1] > 0 and np.isclose(mu[0], 2.0 * mu[1], rtol=1e-12, atol=0.0)):
        raise ValueError(f"the EFM feedback needs mu = mu1 * (2, 1) with mu1 > 0 (spec §9.1); got {mu}.")


def _phi1(x) -> np.ndarray:
    """``(1 - exp(-x)) / x``, equal to ``1`` at ``x = 0``."""
    x = np.asarray(x, dtype=float)
    pos = x > 0
    return np.where(pos, -np.expm1(-x) / np.where(pos, x, 1.0), 1.0)


def effective_time(h, mu0: float) -> np.ndarray:
    """``tau(h) = (1 - exp(-mu0 h)) / mu0`` (``= h`` for ``mu0 = 0``): the level-1 time coordinate of
    the EFM signature over ``[0, h]``. For ``mu = mu1 (2, 1)`` it is also the variance of
    ``int_0^h exp(-mu1 (h - s)) dW_s`` (spec §9.1)."""
    h = np.asarray(h, dtype=float)
    return h * _phi1(mu0 * h)


def efm_increments(paths: np.ndarray, t_grid: np.ndarray, mu, observed: str = "driving") -> np.ndarray:
    """The increments ``xi_k`` fed to the discrete EFM scheme (spec §9.3), shape ``(M, n_t - 1, 2)``.

    ``xi_k = (tau(h_k), xi^state_k)`` with, for ``observed="driving"`` (``paths`` = driving ``X``),
    ``xi^state_k = c_1(h_k) (X_{t_k} - X_{t_{k-1}})``, ``c_1(h) = (1 - exp(-mu1 h)) / (mu1 h)``, and for
    ``observed="efm"`` (``paths`` = observed output ``Y``) the innovation
    ``xi^state_k = Y_{t_k} - exp(-mu1 h_k) Y_{t_{k-1}}``. Either way level 1 is exact.

    :param paths: paths, shape ``(M, n_t)``.
    :param t_grid: increasing time grid, shape ``(n_t,)``.
    :param mu: EFM rates ``(mu_time, mu_state)`` (``None`` means ``0``).
    :param observed: ``"driving"`` or ``"efm"``.
    :return: increments, shape ``(M, n_t - 1, 2)`` (channel 0 = time, channel 1 = state).
    """
    paths = np.atleast_2d(np.asarray(paths, dtype=float))
    t_grid = np.asarray(t_grid, dtype=float)
    if t_grid.shape != (paths.shape[1],):
        raise ValueError(f"t_grid has shape {t_grid.shape}, expected ({paths.shape[1]},).")
    h = np.diff(t_grid)
    if np.any(h <= 0):
        raise ValueError("t_grid must be strictly increasing.")
    mu = np.zeros(2) if mu is None else _as_mu(mu)
    if observed == "driving":
        xi_x = _phi1(mu[1] * h) * np.diff(paths, axis=1)
    elif observed == "efm":
        xi_x = paths[:, 1:] - np.exp(-mu[1] * h) * paths[:, :-1]
    else:
        raise ValueError(f"unknown observed {observed!r}; expected 'driving' or 'efm'.")
    xi_t = np.broadcast_to(effective_time(h, mu[0]), xi_x.shape)
    return np.stack([xi_t, xi_x], axis=2)


_EFM_JIT = None


def _efm_kernel():
    """``efm_signature`` jitted once (static depth and stream); imported lazily."""
    global _EFM_JIT
    if _EFM_JIT is None:
        from efm_signature import efm_signature
        _EFM_JIT = jax.jit(efm_signature, static_argnames=("depth", "stream"))
    return _EFM_JIT


def efm_signatures(paths: np.ndarray, t_grid: np.ndarray, trunc: int, mu=None, observed: str = "driving",
                   stream: bool = False, keep_idx: Optional[np.ndarray] = None,
                   batch_size: Optional[int] = None) -> np.ndarray:
    """Discrete EFM signatures of the time-augmented paths (spec §9.3), started from the empty word at
    ``t_grid[0]``.

    The increments of :func:`efm_increments` are passed to ``efm_signature`` (package
    ``efm-signature``, which takes increments, not the path). Its output (level 0 excluded, channel 0
    = time = code letter ``1``) is in package word order once the empty-word row is prepended. With
    ``mu=None``, ``observed="driving"`` and ``stream=False`` this delegates to :func:`path_signatures`
    (``iisignature``), so the classical code path is unchanged.

    :param paths: paths, shape ``(M, n_t)``; driving ``X`` or observed ``Y`` (``observed``).
    :param t_grid: increasing time grid, shape ``(n_t,)``.
    :param trunc: truncation order ``N``.
    :param mu: EFM rates ``(mu_time, mu_state)``; ``None`` is the plain signature.
    :param observed: ``"driving"`` or ``"efm"`` (innovations of the observed output; needs ``mu``).
    :param stream: return the signature at the grid points ``keep_idx`` instead of the terminal one.
    :param keep_idx: grid indices kept in stream mode (default: all); index ``0`` is the empty word.
    :param batch_size: paths per ``efm_signature`` call (default: bounded memory).
    :return: shape ``(n_sig, M)``, or ``(n_sig, M, len(keep_idx))`` in stream mode.
    """
    mu_ = _as_mu(mu)
    if mu_ is None:
        if observed == "efm":
            raise ValueError("observed='efm' needs the EFM rates mu.")
        if not stream:
            return path_signatures(paths, t_grid, trunc, **({} if batch_size is None else {"batch_size": batch_size}))
        mu_ = np.zeros(2)
    paths = np.atleast_2d(np.asarray(paths, dtype=float))
    M, n_t = paths.shape
    L = n_t - 1
    if L < 1:
        raise ValueError("need at least two grid points.")
    n_sig = int(number_of_words_up_to_trunc(trunc, 2))
    times = jnp.asarray(np.asarray(t_grid, dtype=float)[1:])
    mu_j = jnp.asarray(mu_)
    kernel = _efm_kernel()
    if stream:
        keep = np.arange(n_t) if keep_idx is None else np.asarray(keep_idx, dtype=int).ravel()
        if keep.size == 0 or keep.min() < 0 or keep.max() > L:
            raise ValueError(f"keep_idx must be grid indices in 0..{L}.")
        pos = np.flatnonzero(keep > 0)
        stored = keep[pos] - 1                      # row n of the stream ends at grid point n + 1
        out = np.zeros((n_sig, M, keep.size))
        out[0] = 1.0
        if batch_size is None:
            batch_size = max(1, int(2.5e7 // (L * n_sig)))
    else:
        out = np.empty((n_sig, M))
        out[0] = 1.0
        if batch_size is None:
            batch_size = max(1, min(10_000, int(2.5e7 // (2 * L))))
    for start in range(0, M, batch_size):
        stop = min(start + batch_size, M)
        xi = jnp.asarray(efm_increments(paths[start:stop], t_grid, mu_, observed))
        s = np.asarray(kernel(xi, depth=trunc, lam=mu_j, times=times, stream=stream))
        if stream:
            out[1:, start:stop, pos] = np.transpose(s[:, stored, :], (2, 0, 1))
        else:
            out[1:, start:stop] = s.T
    return out


_CONCAT_CACHE = {}


def _concat_index(trunc: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """For each word ``v`` (package order), the index pairs ``(u, w)`` of all splits ``v = u w``."""
    if trunc not in _CONCAT_CACHE:
        words = [_word_str(w) for w in _words(trunc, 2)]
        index = {w: i for i, w in enumerate(words)}
        _CONCAT_CACHE[trunc] = [(np.array([index[v[:k]] for k in range(len(v) + 1)]),
                                 np.array([index[v[k:]] for k in range(len(v) + 1)])) for v in words]
    return _CONCAT_CACHE[trunc]


def discount_factors(T: float, mu, trunc: int) -> np.ndarray:
    """``exp(-mu^v T)`` for every word ``v`` (package order): the diagonal of ``D_T``. Ones for ``mu=None``."""
    words = _words(trunc, 2)
    mu_ = _as_mu(mu)
    if mu_ is None:
        return np.ones(words.shape[0])
    mu_v = mu_[0] * _letter_count(words, 1) + mu_[1] * _letter_count(words, 2)
    return np.exp(-mu_v * T)


def prepend_signature(S: np.ndarray, A: np.ndarray, T: float, mu, trunc: int) -> np.ndarray:
    """``D_T A (x) S``, column by column: the EFM signature over ``(-inf, T]`` from the initial state
    ``A`` and the signatures ``S`` over ``[0, T]`` (Chen, spec §9.2).

    With ``mu=None`` and ``A = exp(x0 e_2)`` this is :func:`prepend_start`.

    :param S: signatures, shape ``(n_sig,)`` or ``(n_sig, M)``.
    :param A: initial states, shape ``(n_sig,)`` or ``(n_sig, M)``.
    :param T: horizon of ``S`` (discount period of ``A``).
    :param mu: EFM rates, or ``None`` (no discount).
    :param trunc: truncation order.
    :return: the products, shape ``(n_sig, M)`` (``(n_sig,)`` if both inputs are 1-D).
    """
    S = np.asarray(S, dtype=float)
    A = np.asarray(A, dtype=float)
    n_sig = int(number_of_words_up_to_trunc(trunc, 2))
    if S.shape[0] != n_sig or A.shape[0] != n_sig:
        raise ValueError(f"S and A need {n_sig} rows for trunc={trunc}; got {S.shape[0]} and {A.shape[0]}.")
    squeeze = S.ndim == 1 and A.ndim == 1
    S2 = S.reshape(n_sig, -1)
    DA = (discount_factors(T, mu, trunc)[:, None] * A.reshape(n_sig, -1))
    width = max(S2.shape[1], DA.shape[1])
    if S2.shape[1] not in (1, width) or DA.shape[1] not in (1, width):
        raise ValueError(f"S and A have incompatible numbers of columns ({S2.shape[1]}, {DA.shape[1]}).")
    out = np.empty((n_sig, width))
    for v, (iu, iw) in enumerate(_concat_index(trunc)):
        out[v] = np.sum(DA[iu] * S2[iw], axis=0)
    return out[:, 0] if squeeze else out


def ergodic_mean(S_stream: np.ndarray, burn_in: int = 0, block: Optional[int] = None
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Ergodic mean of a signature stream and its batch-means standard error (spec §9.4).

    The first ``burn_in`` stored times of every path are dropped. The mean is over all remaining
    paths and times. The standard error is ``sd(block means) / sqrt(n_blocks)``, the blocks being
    contiguous runs of ``block`` stored times within each path (``block=None``: one block per path,
    the right choice for independent paths).

    :param S_stream: stream, shape ``(n_sig, M, n_keep)`` (or ``(n_sig, n_keep)`` for one path).
    :param burn_in: number of leading stored times dropped.
    :param block: stored times per block, or ``None``.
    :return: ``(mean, se)``, each of shape ``(n_sig,)``.
    """
    S = np.asarray(S_stream, dtype=float)
    if S.ndim == 2:
        S = S[:, None, :]
    post = S[:, :, burn_in:]
    n_post = post.shape[2]
    if n_post < 1:
        raise ValueError(f"burn_in={burn_in} leaves no stored time.")
    mean = post.mean(axis=(1, 2))
    if block is None:
        block_means = post.mean(axis=2)
    else:
        n_blocks = n_post // int(block)
        if n_blocks < 1:
            raise ValueError(f"block={block} is longer than the {n_post} stored times after burn-in.")
        block_means = np.concatenate([b.mean(axis=2) for b in np.array_split(post, n_blocks, axis=2)], axis=1)
    if block_means.shape[1] < 2:
        raise ValueError("need at least two blocks for the standard error.")
    return mean, block_means.std(axis=1, ddof=1) / np.sqrt(block_means.shape[1])


def efm_level1(X: np.ndarray, t_grid: np.ndarray, mu1: float, y0=None) -> np.ndarray:
    """Observed output ``Y`` (first state level of the EFM signature) of driving paths ``X`` (spec §9.6):
    ``Y_{t_k} = exp(-mu1 h) Y_{t_{k-1}} + c_1(h) (X_{t_k} - X_{t_{k-1}})``, the level-1 state
    coordinate of the discrete EFM signature.

    :param X: driving paths, shape ``(M, n_t)``.
    :param t_grid: time grid, shape ``(n_t,)``.
    :param mu1: state rate.
    :param y0: ``Y_0`` (scalar or ``(M,)``); ``None`` means ``X[:, 0]`` (the driving-level
        convention of spec §9.6).
    :return: ``Y``, shape ``(M, n_t)``.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    h = np.diff(np.asarray(t_grid, dtype=float))
    out = np.empty_like(X)
    out[:, 0] = X[:, 0] if y0 is None else np.broadcast_to(np.asarray(y0, dtype=float), X.shape[:1])
    decay, c = np.exp(-mu1 * h), _phi1(mu1 * h)
    dX = np.diff(X, axis=1)
    for k in range(h.size):
        out[:, k + 1] = decay[k] * out[:, k] + c[k] * dX[:, k]
    return out


def expected_brownian_efm_signature(T: float, trunc: int, mu=None, A: Optional[np.ndarray] = None) -> np.ndarray:
    """Closed form of ``E[D_T A (x) Sig^mu(W)_{0,T}]`` (spec §9.5).

    By DDS (``mu = mu1 (2, 1)``), ``E[Sig^mu(W)_{0,T}] = E[Sig(W)_{0, tau(T)}]``; the start is
    independent of the noise, so the columns of ``A`` are averaged first. ``mu=None`` gives
    ``E[Sig(W)_{0,T}]`` (prepended with ``A`` if given).

    :param T: horizon.
    :param trunc: truncation order.
    :param mu: EFM rates (must satisfy the DDS restriction) or ``None``.
    :param A: initial states, shape ``(n_sig,)`` or ``(n_sig, M)``, or ``None`` (the empty word).
    :return: shape ``(n_sig,)``.
    """
    from ..expected_signature import expected_bm_signature
    mu_ = _as_mu(mu)
    if mu_ is not None and np.any(mu_ > 0):
        _check_dds(mu_)
        tau = float(effective_time(T, mu_[0]))
    else:
        tau = float(T)
    E0 = np.asarray(expected_bm_signature(tau, trunc).array).ravel()
    if A is None:
        return E0
    A = np.asarray(A, dtype=float)
    return prepend_signature(E0, A.mean(axis=1) if A.ndim == 2 else A, T, mu_, trunc)


# ---------------------------------------------------------------------------------------------
# 3.2 Cone K = B cap T^N
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class ConeSpec:
    """The closed convex set ``K_eps = B cap T^N`` of admissible dual tensors ``lambda`` (spec §2.3).

    Every non-empty word is in exactly one of three classes: *free* (unconstrained coefficient),
    *lead* (coefficient ``<= -eps``) or *forced* (coefficient ``0``). The empty word is in none of
    them and its coefficient is always ``0``.
    """
    trunc: int
    dim: int
    n: Optional[int]
    m: Optional[int]
    eps: float
    lead_idx: Tuple[int, ...]
    free_mask: np.ndarray        # bool (n_sig,)
    forced_mask: np.ndarray      # bool (n_sig,)
    upper: np.ndarray            # float (n_sig,): -eps on leads, +inf elsewhere
    words: np.ndarray            # int (n_sig,): code words in package order
    time_letter: int = 1
    state_letter: int = 2

    @property
    def n_sig(self) -> int:
        return int(self.words.shape[0])

    @property
    def lead_mask(self) -> np.ndarray:
        mask = np.zeros(self.n_sig, dtype=bool)
        mask[list(self.lead_idx)] = True
        return mask

    @property
    def active_mask(self) -> np.ndarray:
        """Free or lead words: the coordinates the optimiser works on."""
        return self.free_mask | self.lead_mask

    @property
    def active_idx(self) -> np.ndarray:
        return np.flatnonzero(self.active_mask)

    @property
    def pure_time_mask(self) -> np.ndarray:
        """Non-empty words made only of the time letter (deterministic coordinates)."""
        lengths = _word_lengths(self.words)
        return (lengths > 0) & (_letter_count(self.words, self.time_letter) == lengths)

    @property
    def state_degree(self) -> np.ndarray:
        """Number of non-time letters of each word (``|v|_2`` for ``dim = 2``)."""
        return _word_lengths(self.words) - _letter_count(self.words, self.time_letter)

    def word_class(self) -> np.ndarray:
        """Class label of each word: ``"empty"``, ``"free"``, ``"lead"`` or ``"forced"``."""
        labels = np.full(self.n_sig, "free", dtype=object)
        labels[self.forced_mask] = "forced"
        labels[list(self.lead_idx)] = "lead"
        labels[0] = "empty"
        return labels

    def describe(self) -> str:
        """Human-readable summary of the three word classes."""
        lengths = _word_lengths(self.words)
        lines = [f"Cone B ∩ T^{self.trunc} (dim={self.dim}, n={self.n}, m={self.m}, eps={self.eps:g})"]
        lead_words = ", ".join(_word_str(self.words[i]) for i in self.lead_idx) or "none"
        lines.append(f"  lead words   (λ <= -eps): {lead_words}")
        forced = [_word_str(w) for w in self.words[self.forced_mask]]
        lines.append(f"  forced words (λ == 0)   : {len(forced)}"
                     + (f"  [{', '.join(forced)}]" if forced else ""))
        per_level = [int(np.sum(self.free_mask & (lengths == k))) for k in range(1, self.trunc + 1)]
        lines.append(f"  free words   (λ in R)   : {int(self.free_mask.sum())}  "
                     f"(per level 1..{self.trunc}: {per_level})")
        lines.append(f"  active coordinates      : {int(self.active_mask.sum())} of {self.n_sig - 1} non-empty words")
        return "\n".join(lines)


def make_b_cone(trunc: int, n: Optional[int] = "auto", m: Optional[int] = "auto", eps: float = 1e-6,
                dim: int = 2, time_letter: int = 1, state_letter: int = 2) -> ConeSpec:
    """Build the cone ``K_eps = B cap T^N`` of the Laplace paper (Def. 4.2), spec §2.3.

    ``lambda in B`` means that ``<lambda, Sig(t, x)_T>`` is bounded above pathwise. The leading words
    are ``state^{2n}`` and ``state^{2m} time``, with coefficients ``<= -eps``. Defaults: the largest that
    fit in ``T^N``, ``n = floor(N/2)`` (``None`` if ``N < 2``) and ``m = floor((N-1)/2)`` (``None`` if
    ``N < 3``). Free words: all words with ``|v|_2 <= 1`` (Gaussian directions); if ``n``, the pure
    state words of length ``< 2n``; if ``m``, the words ending with the time letter with fewer than
    ``2m`` state letters; if both, every word with ``|v|_2 < 2 min(m, n)``. All other non-empty
    words are forced to zero.

    :param trunc: truncation order ``N``.
    :param n: half the state degree of the pure-state leading word, ``None`` (absent) or ``"auto"``.
    :param m: half the state degree of the integrated leading word, ``None`` (absent) or ``"auto"``.
    :param eps: the leading coefficients are ``<= -eps`` (``eps > 0`` keeps the mixed part legitimate).
    :param dim: path dimension (must be 2; see :func:`make_free_cone` otherwise).
    :param time_letter: code letter of time.
    :param state_letter: code letter of the state.
    :return: a :class:`ConeSpec`.
    """
    if dim != 2:
        raise ValueError("the B cone is defined for the time-augmented 1-D state (dim=2); use make_free_cone.")
    if n == "auto":
        n = trunc // 2 if trunc >= 2 else None
    if m == "auto":
        m = (trunc - 1) // 2 if trunc >= 3 else None
    if n is not None and not (1 <= n and 2 * n <= trunc):
        raise ValueError(f"n={n}: need n >= 1 and leading word of length 2n <= trunc={trunc}.")
    if m is not None and not (1 <= m and 2 * m + 1 <= trunc):
        raise ValueError(f"m={m}: need m >= 1 and leading word of length 2m+1 <= trunc={trunc}.")

    words = _words(trunc, dim)
    lengths = _word_lengths(words)
    k_state = _letter_count(words, state_letter)
    last = np.array([int(_word_str(w)[-1]) if w else 0 for w in words])
    nonempty = lengths > 0

    free = nonempty & (k_state <= 1)
    lead_words = []
    if n is not None:
        free |= nonempty & (k_state == lengths) & (lengths < 2 * n)
        lead_words.append(int(str(state_letter) * (2 * n)))
    if m is not None:
        free |= nonempty & (last == time_letter) & (k_state < 2 * m)
        lead_words.append(int(str(state_letter) * (2 * m) + str(time_letter)))
    if n is not None and m is not None:
        free |= nonempty & (k_state < 2 * min(m, n))

    word_pos = {int(w): i for i, w in enumerate(words)}
    lead_idx = tuple(word_pos[w] for w in lead_words)
    lead = np.zeros_like(free)
    lead[list(lead_idx)] = True
    free &= ~lead
    forced = nonempty & ~free & ~lead

    upper = np.full(words.shape[0], np.inf)
    upper[list(lead_idx)] = -eps
    return ConeSpec(trunc=trunc, dim=dim, n=n, m=m, eps=float(eps), lead_idx=lead_idx,
                    free_mask=free, forced_mask=forced, upper=upper, words=words,
                    time_letter=time_letter, state_letter=state_letter)


def make_free_cone(trunc: int, dim: int, time_letter: int = 1) -> ConeSpec:
    """The whole space ``T^N``: every non-empty word is free (no leading or forced word).

    Used for multi-dimensional targets (``dim > 2``, e.g. the volatility model of spec §10), for which
    no pathwise-bounded class ``B`` is available: finiteness of ``Z`` is then not guaranteed, and the
    optimiser relies on its ESS safeguard.

    :param trunc: truncation order ``N``.
    :param dim: path dimension (time letter included).
    :param time_letter: code letter of time.
    :return: a :class:`ConeSpec` with ``n = m = None``.
    """
    words = _words(trunc, dim)
    free = _word_lengths(words) > 0
    return ConeSpec(trunc=trunc, dim=dim, n=None, m=None, eps=0.0, lead_idx=(), free_mask=free,
                    forced_mask=np.zeros_like(free), upper=np.full(words.shape[0], np.inf), words=words,
                    time_letter=time_letter, state_letter=time_letter + 1)


def project(lam: jax.Array, cone: ConeSpec) -> jax.Array:
    """Euclidean projection onto ``K_eps``: zero the forced words and the empty word, clip the
    leading words at ``-eps`` from above.

    :param lam: coefficients, shape ``(n_sig,)``.
    :param cone: the cone.
    :return: the projected coefficients, shape ``(n_sig,)``.
    """
    lam = jnp.asarray(lam) * jnp.asarray(cone.active_mask, dtype=float)
    return jnp.minimum(lam, jnp.asarray(cone.upper))


def in_cone(lam: jax.Array, cone: ConeSpec, tol: float = 0.0) -> bool:
    """Whether ``lam`` belongs to ``K_eps`` up to ``tol``.

    :param lam: coefficients, shape ``(n_sig,)``.
    :param cone: the cone.
    :param tol: tolerance on the zero and the upper-bound constraints.
    :return: ``True`` if every forced and empty entry is within ``tol`` of 0 and every lead is
        ``<= -eps + tol``.
    """
    lam = np.asarray(lam)
    inactive = ~cone.active_mask
    lead = list(cone.lead_idx)
    return bool(np.all(np.abs(lam[inactive]) <= tol) and np.all(lam[lead] <= -cone.eps + tol))


# ---------------------------------------------------------------------------------------------
# 3.3 Dual problem (sample-average approximation)
# ---------------------------------------------------------------------------------------------

class Tilt(NamedTuple):
    """Gibbs tilt ``dQ_lambda/dP ∝ exp <lambda, F(W)>`` of the empirical reference measure."""
    logZ: jax.Array    # Z(lambda) = log mean exp(ell),  ell_i = <lambda, S_i>
    w: jax.Array       # (M,) self-normalised weights softmax(ell)
    m: jax.Array       # (n_sig,) tilted mean sum_i w_i S_i
    ess: jax.Array     # effective sample size 1 / sum w_i^2


@jax.jit
def _tilt_kernel(S: jax.Array, lam: jax.Array) -> Tilt:
    ell = lam @ S
    lse = logsumexp(ell)
    w = jnp.exp(ell - lse)
    return Tilt(logZ=lse - jnp.log(S.shape[1]), w=w, m=S @ w, ess=1.0 / jnp.sum(w ** 2))


@jax.jit
def _value_kernel(S: jax.Array, lam: jax.Array, y: jax.Array, inv_kappa: jax.Array) -> jax.Array:
    logZ = logsumexp(lam @ S) - jnp.log(S.shape[1])
    return -0.25 * jnp.sum(inv_kappa * lam ** 2) + lam @ y - logZ


@jax.jit
def _cov_kernel(S: jax.Array, w: jax.Array, m: jax.Array) -> jax.Array:
    Sc = S - m[:, None]
    return (Sc * w) @ Sc.T


@partial(jax.jit, static_argnums=(3,))
def _grouped_tilt_kernel(S: jax.Array, lam: jax.Array, groups: jax.Array,
                         n_groups: int, pi: jax.Array, n: jax.Array) -> Tilt:
    """Tilt normalised within each group: ``w_i = pi_g softmax_g(ell)_i``, ``Z = sum_g pi_g Z_g``."""
    ell = lam @ S
    mx = jax.ops.segment_max(ell, groups, num_segments=n_groups)
    lse = mx + jnp.log(jax.ops.segment_sum(jnp.exp(ell - mx[groups]), groups, num_segments=n_groups))
    w = pi[groups] * jnp.exp(ell - lse[groups])
    ess = jnp.sum(pi ** 2 / jax.ops.segment_sum(w ** 2, groups, num_segments=n_groups))
    return Tilt(logZ=jnp.sum(pi * (lse - jnp.log(n))), w=w, m=S @ w, ess=ess)


@partial(jax.jit, static_argnums=(3,))
def _grouped_cov_kernel(S: jax.Array, w: jax.Array, groups: jax.Array, n_groups: int,
                        pi: jax.Array) -> jax.Array:
    """``sum_g pi_g Cov_g``: the tilted covariance within the groups."""
    m_g = jax.ops.segment_sum((S * (w / pi[groups])).T, groups, num_segments=n_groups)   # (G, n_sig)
    Sc = S - m_g[groups].T
    return (Sc * w) @ Sc.T


class DualProblem:
    """Monte-Carlo (sample-average) dual of the signature moment matching problem.

    With ``ell_i = <lambda, S_i>``, ``w = softmax(ell)`` and ``D_kappa = diag(kappa)``:

        Z(lambda)    = logsumexp(ell) - log M,
        J~(lambda)   = -Z(lambda) + <lambda, y> - 1/4 lambda^T D_kappa^{-1} lambda,
        grad J~      = y - m(lambda) - 1/2 D_kappa^{-1} lambda,
        hess J~      = -C(lambda) - 1/2 D_kappa^{-1},

    with ``m``, ``C`` the tilted mean and covariance. These are the exact derivatives of the
    sample-average ``J~``. The stationary point satisfies ``lambda = 2 D_kappa (y - m)``. All linear
    algebra is restricted to the *active* coordinates ``cone.active_idx`` (free and lead words).

    **Random initial point.** When ``S`` holds signatures from a random start that the control cannot
    change (prepended signatures :func:`prepend_start`, EFM starts :func:`prepend_signature`, or the
    initial volatility of the volatility model), the Gibbs principle holds at a fixed start: ``Z`` is
    replaced by ``sum_g pi_g Z_g``, where the groups ``g`` share the same start and ``Z_g`` is the
    log-mean of ``exp(ell)`` over group ``g``. Pass ``groups``; the tilt is then normalised within each
    group (``w_i = pi_g softmax_g(ell)_i``), ``m = sum_i w_i S_i`` and ``C = sum_g pi_g Cov_g``. The ESS is
    the sum of the group ESS. ``groups=None`` is the single group above.

    :param S: reference signatures ``F(W)`` at ``T``, shape ``(n_sig, M)`` (empty-word row included).
        Kept on device as float64; memory is about ``8 n_sig M`` bytes.
    :param y: target moments, shape ``(n_sig,)``. ``y[0]`` is ignored.
    :param kappa: word weights ``kappa_v > 0``, a scalar or an array of shape ``(n_sig,)``.
    :param cone: the feasible cone.
    :param groups: optional group label in ``0..G-1`` of each sample, shape ``(M,)``; every group is
        non-empty and gets the weight ``pi_g = n_g / M``.
    """

    def __init__(self, S: jax.Array, y: jax.Array, kappa, cone: ConeSpec,
                 groups: Optional[np.ndarray] = None):
        self.S = jnp.asarray(S, dtype=jnp.float64)
        n_sig, self.M = self.S.shape
        if n_sig != cone.n_sig:
            raise ValueError(f"S has {n_sig} rows but the cone has {cone.n_sig} words.")
        self.y = jnp.asarray(y, dtype=jnp.float64).at[0].set(0.0)
        self.cone = cone
        self.kappa = jnp.asarray(_as_kappa(kappa, n_sig))
        self.inv_kappa = 1.0 / self.kappa
        self.idx = cone.active_idx
        self._active = jnp.asarray(cone.active_mask, dtype=float)
        self.groups = None
        if groups is not None:
            groups = np.asarray(groups, dtype=np.int64)
            counts = np.bincount(groups)
            if groups.shape != (self.M,) or groups.min() < 0 or np.any(counts == 0):
                raise ValueError("groups must be labels 0..G-1 of shape (M,), every group non-empty.")
            self.groups, self.n_groups = jnp.asarray(groups), int(counts.size)
            self._group_n = jnp.asarray(counts, dtype=jnp.float64)
            self._group_pi = self._group_n / self.M

    # -- core quantities ----------------------------------------------------------------------

    def tilt(self, lam: jax.Array) -> Tilt:
        """Tilt weights, ``Z(lambda)``, tilted mean and effective sample size at ``lam``."""
        if self.groups is None:
            return _tilt_kernel(self.S, jnp.asarray(lam))
        return _grouped_tilt_kernel(self.S, jnp.asarray(lam), self.groups, self.n_groups,
                                    self._group_pi, self._group_n)

    def value(self, lam: jax.Array) -> float:
        """The sample-average dual function ``J~(lambda)`` (differentiable in ``lam``)."""
        if self.groups is None:
            return _value_kernel(self.S, jnp.asarray(lam), self.y, self.inv_kappa)
        lam = jnp.asarray(lam)
        return -0.25 * jnp.sum(self.inv_kappa * lam ** 2) + lam @ self.y - self.tilt(lam).logZ

    def value_from_tilt(self, lam: jax.Array, tilt: Tilt) -> float:
        """``J~(lambda)`` from an already computed tilt (avoids a second pass over ``S``)."""
        lam = jnp.asarray(lam)
        return float(-0.25 * jnp.sum(self.inv_kappa * lam ** 2) + lam @ self.y - tilt.logZ)

    def grad(self, lam: jax.Array, tilt: Optional[Tilt] = None) -> jax.Array:
        """Closed-form gradient ``y - m - 1/2 D_kappa^{-1} lambda``, zero on forced words and on the
        empty word. Shape ``(n_sig,)``."""
        lam = jnp.asarray(lam)
        tilt = self.tilt(lam) if tilt is None else tilt
        return (self.y - tilt.m - 0.5 * self.inv_kappa * lam) * self._active

    def hessian(self, lam: jax.Array, tilt: Optional[Tilt] = None) -> jax.Array:
        """Closed-form Hessian ``-C - 1/2 D_kappa^{-1}`` on the active coordinates.
        Shape ``(n_active, n_active)``, rows/columns ordered as ``self.idx``."""
        tilt = self.tilt(lam) if tilt is None else tilt
        if self.groups is None:
            C = _cov_kernel(self.S, tilt.w, tilt.m)
        else:
            C = _grouped_cov_kernel(self.S, tilt.w, self.groups, self.n_groups, self._group_pi)
        C = C[np.ix_(self.idx, self.idx)]
        return -0.5 * jnp.diag(self.inv_kappa[self.idx]) - C

    def predicted_moments(self, lam: jax.Array) -> np.ndarray:
        """``y - 1/2 D_kappa^{-1} lambda``: the moments of the optimal law at a stationary point
        (``lambda* = 2 D_kappa (y - m*)``). Equals the tilted mean ``m(lambda*)`` on the free words."""
        out = np.array(self.y - 0.5 * self.inv_kappa * jnp.asarray(lam))
        out[0] = 1.0
        return out

    # -- primal side and duality gap ----------------------------------------------------------

    def primal_cost(self, lam: jax.Array, tilt: Optional[Tilt] = None) -> dict:
        """Cost of the tilted law ``Q_lambda`` in the **modified primal** of spec §2.4.

        ``entropy`` is ``H(Q_lambda | P_M) = sum_i w_i log(M w_i)`` on the empirical reference measure
        (with groups, ``sum_i w_i log(n_g w_i / pi_g)``: the initial law is not tilted).
        The modified penalty is ``sum_v pen_v(z_v)``, ``z = m(lambda) - y``, with
        ``pen_v(z) = kappa_v z^2`` on free words, ``0`` on forced words, and on leading words
        the conjugate of the one-sided constraint ``lambda_v <= -eps``:
        ``kappa_v z^2`` if ``2 kappa_v z >= eps``, else ``eps z - eps^2 / (4 kappa_v)``.
        ``penalty_unmodified`` is the plain ``sum_v kappa_v z_v^2`` over all non-empty words.

        :return: dict with keys ``entropy``, ``penalty``, ``total``, ``penalty_unmodified``.
        """
        tilt = self.tilt(lam) if tilt is None else tilt
        w = np.asarray(tilt.w)
        pos = w > 0
        if self.groups is None:
            ref = np.full(self.M, 1.0 / self.M)
        else:
            g = np.asarray(self.groups)
            ref = np.asarray(self._group_pi)[g] / np.asarray(self._group_n)[g]
        entropy = float(np.sum(w[pos] * np.log(w[pos] / ref[pos])))
        z = np.asarray(tilt.m - self.y)
        kap = np.asarray(self.kappa)
        eps = self.cone.eps
        quad = kap * z ** 2
        pen = np.where(self.cone.free_mask, quad, 0.0)
        lead = list(self.cone.lead_idx)
        pen[lead] = np.where(2.0 * kap[lead] * z[lead] >= eps, quad[lead],
                             eps * z[lead] - eps ** 2 / (4.0 * kap[lead]))
        penalty = float(np.sum(pen))
        return {"entropy": entropy, "penalty": penalty, "total": entropy + penalty,
                "penalty_unmodified": float(np.sum(quad[1:]))}

    def duality_gap(self, lam: jax.Array, tilt: Optional[Tilt] = None) -> float:
        """``J(Q_lambda) - J~(lambda) >= 0`` with the modified primal; it vanishes at the constrained
        optimum."""
        tilt = self.tilt(lam) if tilt is None else tilt
        return self.primal_cost(lam, tilt)["total"] - self.value_from_tilt(lam, tilt)


# ---------------------------------------------------------------------------------------------
# 3.4 Optimiser
# ---------------------------------------------------------------------------------------------

@dataclass
class DualResult:
    """Output of :func:`optimize_dual`."""
    lam: jax.Array
    value: float                           # J~(lambda*)
    gap: float
    converged: bool
    n_iter: int
    active_leads: Tuple[int, ...]          # indices of the leading words sitting at -eps
    history: List[dict] = field(default_factory=list)   # per iter: value, grad_norm, ess_frac, step, gap
    kappa: Optional[np.ndarray] = None     # word weights (n_sig,)


def _projected_grad_norm(problem: DualProblem, lam: jax.Array, g: jax.Array) -> float:
    """``||(lambda - Pi_K(lambda + 2 D_kappa grad)) / (2 kappa)||_inf``, in moment units: on the free
    words it is ``|grad|`` (the gap between the moment residual ``m - y`` and ``-lambda / (2 kappa)``)."""
    two_k = 2.0 * problem.kappa
    return float(jnp.max(jnp.abs(lam - project(lam + two_k * g, problem.cone)) / two_k))


def _active_leads(problem: DualProblem, lam: jax.Array, atol: float) -> Tuple[int, ...]:
    lam = np.asarray(lam)
    eps = problem.cone.eps
    return tuple(int(i) for i in problem.cone.lead_idx if lam[i] >= -eps - atol)


def _newton_direction(problem: DualProblem, lam: jax.Array, g: jax.Array, tilt: Tilt,
                      delta: float) -> np.ndarray:
    """Projected-Newton direction (Bertsekas): Newton step on the free set ``F``, zero on the
    binding leads ``B = {lambda_v >= -eps - delta, g_v > 0}``."""
    idx = problem.idx
    lam_np, g_np = np.asarray(lam), np.asarray(g)
    binding = {i for i in problem.cone.lead_idx if lam_np[i] >= -problem.cone.eps - delta and g_np[i] > 0}
    keep = np.array([i not in binding for i in idx])
    negH = -np.asarray(problem.hessian(lam, tilt))[np.ix_(keep, keep)]   # >= 1/2 D_kappa^{-1} > 0
    gF = g_np[idx[keep]]
    # Jacobi scaling: the diagonal spans many orders of magnitude (1/kappa vs Var).
    s = 1.0 / np.sqrt(np.diag(negH))
    A = negH * s[:, None] * s[None, :]
    try:
        cf = scipy.linalg.cho_factor(A, lower=True, check_finite=False)
        dF = s * scipy.linalg.cho_solve(cf, s * gF, check_finite=False)
    except np.linalg.LinAlgError:
        dF = s * np.linalg.lstsq(A + 1e-12 * np.eye(A.shape[0]), s * gF, rcond=None)[0]
    d = np.zeros_like(lam_np)
    d[idx[keep]] = dF
    return d


def optimize_dual(problem: DualProblem, lam0: Optional[jax.Array] = None, method: str = "newton",
                  max_iter: int = 200, tol: float = 1e-8, step0: float = 1.0,
                  armijo: float = 1e-4, backtrack: float = 0.5, min_ess_frac: float = 1e-3,
                  verbose: bool = False, max_backtracks: int = 60) -> DualResult:
    """Maximise the sample-average dual ``J~`` over ``K_eps``.

    * ``method="newton"`` (default): projected Newton with a box on the leading coordinates. The
      binding set is ``B = {lead at -eps with dJ~/dlambda_v > 0}``, the Newton direction
      ``d_F = (-H_FF)^{-1} g_F`` is taken on the rest (``d_B = 0``) and ``Pi_K(lambda + t d)`` is
      line-searched.
    * ``method="gradient"``: projected scaled ascent ``lambda <- Pi_K(lambda + t 2 D_kappa grad J~)``. With
      ``t = eta`` this is the damped fixed point ``lambda <- (1-eta) lambda + eta 2 D_kappa (y - m)``.

    The step ``t`` starts at ``step0`` and is halved (``backtrack``) until the Armijo condition
    ``J~(lam_t) >= J~(lam) + armijo * <grad, lam_t - lam>`` holds and the ESS fraction of the tilt at
    ``lam_t`` is ``>= min_ess_frac`` (or, from a point already below that floor, does not fall below the
    current fraction). Close to the optimum, where ``J~(lam_t) - J~(lam)`` is at rounding level (a few
    ulps of ``J~``), a step is accepted instead if it decreases the projected-gradient norm. Iterations
    stop when the projected-gradient norm (in moment units, :func:`_projected_grad_norm`) is
    ``<= tol`` (``converged=True``) or when no acceptable step exists (``converged=False``).

    :param problem: the dual problem.
    :param lam0: starting point (projected onto ``K_eps``); ``None`` means ``project(0)``.
    :param method: ``"newton"`` or ``"gradient"``.
    :param max_iter: maximum number of iterations.
    :param tol: tolerance on the projected-gradient norm.
    :param step0: initial step of every line search.
    :param armijo: sufficient-increase constant.
    :param backtrack: step reduction factor.
    :param min_ess_frac: minimum accepted ESS / M.
    :param verbose: print one line per iteration.
    :param max_backtracks: maximum number of step reductions per line search.
    :return: a :class:`DualResult`.
    """
    if method not in ("newton", "gradient"):
        raise ValueError(f"unknown method {method!r}; expected 'newton' or 'gradient'.")
    cone = problem.cone
    lam = project(jnp.zeros(cone.n_sig) if lam0 is None else jnp.asarray(lam0, dtype=jnp.float64), cone)
    tilt = problem.tilt(lam)
    J = problem.value_from_tilt(lam, tilt)
    history: List[dict] = []
    converged = False
    step = 0.0
    n_iter = 0

    for n_iter in range(max_iter + 1):
        g = problem.grad(lam, tilt)
        pg = _projected_grad_norm(problem, lam, g)
        gap = problem.duality_gap(lam, tilt)
        ess_frac = float(tilt.ess) / problem.M
        history.append({"value": J, "grad_norm": pg, "ess_frac": ess_frac, "step": step, "gap": gap})
        if verbose:
            print(f"[{method}] it={n_iter:3d}  J~={J:.12g}  |pg|={pg:.3e}  ess={ess_frac:.3f}  "
                  f"step={step:.3g}  gap={gap:.3e}")
        if pg <= tol:
            converged = True
            break
        if n_iter == max_iter:
            break

        if method == "newton":
            d = jnp.asarray(_newton_direction(problem, lam, g, tilt, delta=min(1e-6, pg)))
        else:
            d = 2.0 * problem.kappa * g * problem._active

        slack = 64 * np.finfo(float).eps * (1.0 + abs(J))
        ess_floor = min(min_ess_frac, ess_frac)   # a start already below the floor may still improve
        t = step0
        accepted = False
        for _ in range(max_backtracks):
            lam_new = project(lam + t * d, cone)
            tilt_new = problem.tilt(lam_new)
            if float(tilt_new.ess) / problem.M >= ess_floor:
                J_new = problem.value_from_tilt(lam_new, tilt_new)
                if np.isfinite(J_new):
                    if J_new >= J + armijo * float(g @ (lam_new - lam)):
                        accepted = True
                    elif J_new >= J - slack:
                        # J~ differences are at rounding level: decide on the (exact, closed-form)
                        # projected gradient instead, which keeps decreasing near the optimum.
                        g_new = problem.grad(lam_new, tilt_new)
                        accepted = _projected_grad_norm(problem, lam_new, g_new) < pg
                    if accepted:
                        break
            t *= backtrack
        if not accepted:
            if verbose:
                print(f"[{method}] line search failed at it={n_iter}; stopping.")
            break
        lam, tilt, J, step = lam_new, tilt_new, J_new, t

    return DualResult(lam=lam, value=J, gap=problem.duality_gap(lam, tilt), converged=converged,
                      n_iter=n_iter, active_leads=_active_leads(problem, lam, atol=max(tol, 1e-12)),
                      history=history, kappa=np.asarray(problem.kappa))


def _warm_start(problem: DualProblem, candidates: Sequence[jax.Array], min_ess_frac: float) -> jax.Array:
    """The candidate starting point with the largest ``J~`` among those with an acceptable ESS
    (falls back to the largest ESS if none is acceptable)."""
    best, best_key = None, None
    for c in candidates:
        c = project(c, problem.cone)
        tilt = problem.tilt(c)
        ok = float(tilt.ess) / problem.M >= min_ess_frac
        J = problem.value_from_tilt(c, tilt)
        key = (ok, J if (ok and np.isfinite(J)) else float(tilt.ess))
        if best_key is None or key > best_key:
            best, best_key = c, key
    return best


def continuation(S: jax.Array, y: jax.Array, cone: ConeSpec, kappas: Sequence,
                 warm_start: str = "best", groups: Optional[np.ndarray] = None,
                 **opt_kwargs) -> List[DualResult]:
    """Warm-started sequence of dual solves for increasing word weights ``kappa_1 < kappa_2 < ...``.

    Each ``kappas[k]`` is a scalar or an array ``(n_sig,)`` (typically ``kappa omega`` for a fixed
    profile ``omega``, see :func:`word_weights`). The starting point for ``kappa_{k+1}`` is built from
    ``lambda*_k``:

    * ``warm_start="tilt"``: ``lambda*_k`` itself, i.e. the same Gibbs tilt (the right scale for large
      ``kappa``, when ``lambda*`` converges to the natural parameter of the I-projection and the residual
      decays like ``1/kappa``);
    * ``warm_start="residual"``: ``lambda*_k kappa_{k+1} / kappa_k``, which keeps the residual
      ``y - m = lambda / (2 kappa)`` fixed (the right scale while the residual does not shrink, i.e.
      for small ``kappa``);
    * ``warm_start="best"`` (default): whichever of the two, or ``project(0)``, has the largest
      ``J~`` among the points whose ESS fraction is at least ``min_ess_frac``. With large ``kappa``
      steps the residual warm start multiplies the tilt by ``kappa_{k+1}/kappa_k`` and can collapse
      the ESS, so this is the robust choice.

    :param S: reference signatures ``(n_sig, M)``.
    :param y: target moments ``(n_sig,)``.
    :param cone: the feasible cone.
    :param kappas: increasing word weights (scalars or arrays).
    :param warm_start: ``"best"``, ``"residual"`` or ``"tilt"``.
    :param groups: optional sample groups of a random initial point (see :class:`DualProblem`).
    :param opt_kwargs: forwarded to :func:`optimize_dual` (``lam0`` is used for the first ``kappa`` only).
    :return: one :class:`DualResult` per ``kappa``.
    """
    if warm_start not in ("best", "residual", "tilt"):
        raise ValueError(f"unknown warm_start {warm_start!r}; expected 'best', 'residual' or 'tilt'.")
    S = jnp.asarray(S, dtype=jnp.float64)
    results: List[DualResult] = []
    lam0 = opt_kwargs.pop("lam0", None)
    min_ess_frac = opt_kwargs.get("min_ess_frac", 1e-3)
    for kappa in kappas:
        problem = DualProblem(S, y, kappa, cone, groups)
        if results:
            prev = results[-1]
            tilt = prev.lam
            residual = prev.lam * (problem.kappa / jnp.asarray(prev.kappa))
            lam0 = {"residual": residual, "tilt": tilt}.get(warm_start)
            if lam0 is None:
                lam0 = _warm_start(problem, [tilt, residual, jnp.zeros(cone.n_sig)], min_ess_frac)
        res = optimize_dual(problem, lam0=lam0, **opt_kwargs)
        results.append(res)
    return results


# ---------------------------------------------------------------------------------------------
# 3.5 Optimal trajectories
# ---------------------------------------------------------------------------------------------

def control_tensor(lam: jax.Array, trunc: int, dim: int = 2) -> TensorSequence:
    """The terminal tensor ``lambda`` of the ``sig_control`` (maximisation) convention,
    with empty-word coefficient ``0`` (spec §1). No sign change: the auxiliary problem
    ``inf E[1/2 int alpha^2 - <lambda, F(X)>]`` is ``sig_control``'s maximisation of
    ``E[<lambda, F(X)> - 1/2 int alpha^2]``."""
    q = jnp.asarray(lam, dtype=jnp.float64)
    n_sig = int(number_of_words_up_to_trunc(trunc, dim))
    if q.shape != (n_sig,):
        raise ValueError(f"lam has shape {q.shape}, expected ({n_sig},).")
    return TensorSequence(array=q.at[0].set(0.0), trunc=trunc, dim=dim)


def optimal_policy(lam: jax.Array, sig_brownian_1: TensorSequence, T: float, trunc: int,
                   mu=None) -> sc.Policy:
    """Monte-Carlo signature feedback of the auxiliary problem at ``lam`` (draft Lemma 1.4, §2.1):

        alpha*_t = E[exp<lambda, Y_t (x) W_{t,T}> <lambda, Y_t (x) 2 (x) W_{t,T}>] / E[exp<lambda, Y_t (x) W_{t,T}>],

    with value ``log h_t = log E[exp<lambda, Y_t (x) W_{t,T}>]`` (``= Z(lambda)`` at ``t = 0``).

    ``sig_brownian_1`` must be an **independent** Brownian signature sample on ``[0, 1]``,
    truncated at ``>= deg(lambda)`` (empty-word row included); it is sliced to the words up to
    ``deg(lambda)``, as ``sc.monte_carlo_policy`` requires.

    **EFM** (``mu`` given, draft §2.2, spec §9.6). The state ``X_sig`` is the EFM signature, the base
    policy is evaluated at ``D^mu_{T-t} X_sig``, its future sample is ``Sig^mu(W)_{t,T} =d dilation(Sig(W)_{0,1},
    (tau, sqrt(tau)))``, ``tau = tau(T - t)`` (DDS, needs ``mu = mu1 (2, 1)``), and the control is
    multiplied by ``exp(-mu1 (T - t))``, from ``D_{T-t}(X (x) 2) = D_{T-t} X (x) exp(-mu1 (T - t)) 2``.
    The value is unchanged (``log h_t``).

    :param lam: dual tensor, shape ``(n_sig,)``.
    :param sig_brownian_1: sample of ``Sig(W)_{0,1}``, shape ``(n_sig_mc, N_MC)``.
    :param T: horizon.
    :param trunc: truncation order of ``lam``.
    :param mu: EFM rates ``(mu_time, mu_state)``, or ``None`` (plain signature).
    :return: a policy ``(i, t, X_sig) -> (control, value, extra)``.
    """
    mu_ = _as_mu(mu)
    if mu_ is not None:
        _check_dds(mu_)
    q = control_tensor(lam, trunc)
    nz = np.abs(np.asarray(q.array)) > 1e-12
    n_mc = sig_brownian_1.array.shape[0]
    if not nz.any():
        # lambda = 0: zero control and zero value (Z = 0); monte_carlo_policy cannot take a zero tensor.
        def zero_policy(i: int, t: float, X_sig: TensorSequence):
            size = X_sig.array.shape[1]
            return np.zeros(size), np.zeros(size), {}
        return zero_policy
    q_deg = int(np.asarray(q.get_lengths_array())[nz].max())
    n_need = int(number_of_words_up_to_trunc(q_deg, 2))
    if n_mc < n_need:
        raise ValueError(f"sig_brownian_1 has {n_mc} rows; deg(lambda)={q_deg} needs {n_need}.")
    sigW = TensorSequence(array=jnp.asarray(sig_brownian_1.array[:n_need]), trunc=q_deg, dim=2)
    if mu_ is None:
        return sc.monte_carlo_policy(q, sigW, T, trunc, dim=2)

    mu0, mu1 = float(mu_[0]), float(mu_[1])
    mu_j = jnp.asarray(mu_)

    def scaling(h):
        tau = float(effective_time(h, mu0))
        return jnp.array([tau, np.sqrt(tau)])

    base = sc.monte_carlo_policy(q, sigW, T, trunc, dim=2, scaling=scaling)

    def efm_policy(i: int, t: float, X_sig: TensorSequence):
        rem = T - t
        alpha, value, extra = base(i, t, _discount(X_sig, rem, mu_j))
        return np.exp(-mu1 * rem) * np.asarray(alpha), value, extra

    return efm_policy


def rollout(lam: jax.Array, T: float, trunc: int, n_steps: int, size: int,
            sig_brownian_1: TensorSequence, seed: int, chunk: int = 500,
            x0=0.0, last_sig_only: bool = False, prepend_x0: bool = False, mu=None,
            sig0: Optional[np.ndarray] = None) -> sc.ControlResult:
    """Closed-loop rollout ``dX = alpha*(t, Sig(X)_t) dt + dW`` of the optimal feedback at ``lam``.

    The cost per step is about ``2 size N_MC n_sig`` flops. Paths are simulated in chunks of
    ``chunk`` to bound the ``(chunk, N_MC)`` work arrays of the Monte-Carlo policy. The signature
    (hence the feedback) is translation invariant, so by default ``x0`` only shifts the state paths;
    set it to the target's initial point to compare paths on the same scale. With ``prepend_x0`` the
    signature state starts at ``exp(x0 e_2)`` instead of the unit (see :func:`prepend_start`), so the
    feedback sees the initial level. The signature trajectory takes ``n_sig size (n_steps + 1)``
    floats; on fine grids, ``last_sig_only`` keeps only the terminal signature.

    **EFM** (``mu`` given, spec §9.6): the signature state is the discrete EFM signature started at
    ``sig0`` (the stationary initial states ``A``), the feedback is that of :func:`optimal_policy` with
    ``mu``, and ``X`` is the driving path; set ``x0 = A^2`` (the level-1 state of ``A``) so that
    :func:`efm_level1` maps it to the output ``Y``.

    :param lam: dual tensor, shape ``(n_sig,)``.
    :param T: horizon.
    :param trunc: signature truncation order.
    :param n_steps: number of (uniform) time steps.
    :param size: number of controlled paths.
    :param sig_brownian_1: independent sample of ``Sig(W)_{0,1}`` (see :func:`optimal_policy`).
    :param seed: RNG seed of the Brownian increments.
    :param chunk: number of paths simulated at once.
    :param x0: initial state, a scalar or one value per path (shape ``(size,)``).
    :param last_sig_only: if True, ``sig`` has shape ``(n_sig, size, 1)``: only the terminal signature.
    :param prepend_x0: start the signature state at ``exp(x0 e_2)`` (the initial level is seen).
    :param mu: EFM rates ``(mu_time, mu_state)``, or ``None`` (plain signature).
    :param sig0: initial signature state, shape ``(n_sig,)`` or ``(n_sig, size)``; default the empty
        word. Excludes ``prepend_x0``.
    :return: a ``sc.ControlResult`` (state, signature trajectory, control, value).
    """
    mu_ = _as_mu(mu)
    if sig0 is not None and prepend_x0:
        raise ValueError("sig0 and prepend_x0 are mutually exclusive.")
    t_grid = np.linspace(0.0, T, n_steps + 1)
    dW = np.random.default_rng(seed).normal(size=(size, n_steps)) * np.sqrt(T / n_steps)
    x0 = np.broadcast_to(np.asarray(x0, dtype=float), (size,))
    n_sig = int(number_of_words_up_to_trunc(trunc, 2))
    if sig0 is not None:
        sig0 = np.asarray(sig0, dtype=float)
        sig0 = np.broadcast_to(sig0.reshape(n_sig, -1), (n_sig, size)) if sig0.shape[0] == n_sig else sig0
        if sig0.shape != (n_sig, size):
            raise ValueError(f"sig0 has shape {sig0.shape}, expected ({n_sig},) or ({n_sig}, {size}).")
    policy = optimal_policy(lam, sig_brownian_1, T, trunc, mu=mu_)
    parts = []
    for s in range(0, size, chunk):
        x0_c = x0[s:s + chunk]
        if sig0 is not None:
            sig0_c = np.ascontiguousarray(sig0[:, s:s + chunk])
        elif prepend_x0:
            unit = np.zeros((n_sig, x0_c.size))
            unit[0] = 1.0
            sig0_c = prepend_start(unit, x0_c, trunc)
        else:
            sig0_c = None
        r = sc.simulate(dW[s:s + chunk], t_grid, policy, trunc, dim=2, sigma=1.0, x0=x0_c, sig0=sig0_c,
                        mu=mu_)
        parts.append(replace(r, sig=r.sig[:, :, -1:]) if last_sig_only else r)
    if len(parts) == 1:
        return parts[0]
    return sc.ControlResult(X=np.concatenate([r.X for r in parts], axis=0),
                            sig=np.concatenate([r.sig for r in parts], axis=1),
                            control=np.concatenate([r.control for r in parts], axis=0),
                            value=np.concatenate([r.value for r in parts], axis=0),
                            extra={k: np.concatenate([r.extra[k] for r in parts], axis=0)
                                   for k in parts[0].extra})


def rollout_from(lam: jax.Array, T: float, trunc: int, n_steps: int, hist, size: int,
                 sig_brownian_1: TensorSequence, seed: int, chunk: int = 500) -> sc.ControlResult:
    """Closed-loop rollout on ``[t_k0, T]`` given a realized history ``X`` on the first ``k0`` steps of the
    uniform grid: the state ``Sig(t, X)_{0, t_k0}`` (piecewise linear on the grid, as in :func:`rollout`) is
    built from ``hist`` and the optimal feedback ``alpha*(t, Sig(X)_t)`` is run on the remaining steps. By
    dynamic programming the continuation is the optimal control of the remaining problem given the history,
    i.e. ``Q*`` conditioned on it.

    The Brownian increments are those of :func:`rollout` with the same ``seed`` (step ``i`` does not depend
    on ``k0``): conditioned on its own first ``k0 + 1`` points, a rollout is reproduced.

    :param hist: realized path on ``t_0 .. t_k0``, shape ``(k0 + 1,)`` (shared) or ``(size, k0 + 1)``.
    :return: a ``sc.ControlResult`` on the full grid: ``X`` (size, n_steps + 1) starts with ``hist``;
        ``control`` is 0 and ``value`` NaN on the history; ``sig`` is the terminal signature only,
        shape ``(n_sig, size, 1)``.
    """
    hist = np.asarray(hist, dtype=float)
    if hist.ndim == 1:
        hist = np.broadcast_to(hist, (size, hist.size))
    if hist.ndim != 2 or hist.shape[0] != size:
        raise ValueError(f"hist must have shape (k0 + 1,) or ({size}, k0 + 1); got {hist.shape}.")
    k0 = hist.shape[1] - 1
    if not 0 <= k0 < n_steps:
        raise ValueError(f"the history must have between 1 and {n_steps} points; got {k0 + 1}.")
    t_grid = np.linspace(0.0, T, n_steps + 1)
    dW = np.random.default_rng(seed).normal(size=(size, n_steps)) * np.sqrt(T / n_steps)
    n_sig = int(number_of_words_up_to_trunc(trunc, 2))
    if k0 == 0:
        sig0 = np.zeros((n_sig, size))
        sig0[0] = 1.0
    else:
        sig0 = path_signatures(hist, t_grid[:k0 + 1], trunc)
    policy = optimal_policy(lam, sig_brownian_1, T, trunc)
    X, control, value, sig = (np.zeros((size, n_steps + 1)), np.zeros((size, n_steps + 1)),
                              np.full((size, n_steps + 1), np.nan), np.zeros((n_sig, size, 1)))
    X[:, :k0 + 1] = hist
    for s in range(0, size, chunk):
        sl = slice(s, min(s + chunk, size))
        r = sc.simulate(dW[sl, k0:], t_grid[k0:], policy, trunc, dim=2, sigma=1.0, x0=hist[sl, -1],
                        sig0=np.ascontiguousarray(sig0[:, sl]))
        X[sl, k0:], control[sl, k0:], value[sl, k0:], sig[:, sl, 0] = r.X, r.control, r.value, r.sig[:, :, -1]
    return sc.ControlResult(X=X, sig=sig, control=control, value=value, extra={})


def resample(problem: DualProblem, lam: jax.Array, paths: np.ndarray, n: int, seed: int,
             x0: Optional[float] = None, return_index: bool = False):
    """Multinomial resampling of the reference paths behind ``problem.S`` with the tilt weights.

    The optimal law ``Q_lambda`` is a reweighting of the reference measure on path space, so the
    resampled paths are exact samples of the optimal path law up to Monte-Carlo error (draft
    Lemma 1.4: ``dQ*/dP ∝ exp <lambda*, F(X)>``). ``paths[i]`` must be the path whose signature is
    ``problem.S[:, i]``.

    :param problem: the dual problem.
    :param lam: dual tensor, shape ``(n_sig,)``.
    :param paths: reference paths, shape ``(M, n_t)`` or ``(M, n_t, d)``.
    :param n: number of resampled paths.
    :param seed: RNG seed.
    :param x0: if given (one-component paths only), every resampled path is translated to start at
        ``x0`` (the signature is translation invariant, so the law of the increments is unchanged).
    :param return_index: also return the sample indices (e.g. to recover the start of each path, or
        its signature ``problem.S[:, idx]``).
    :return: resampled paths, shape ``(n, n_t)`` (or ``(n, n_t, d)``), and with ``return_index`` the
        indices ``(n,)``.
    """
    paths = np.asarray(paths)
    if paths.shape[0] != problem.M:
        raise ValueError(f"paths has {paths.shape[0]} rows but problem.S has {problem.M} samples.")
    w = np.asarray(problem.tilt(lam).w, dtype=float)
    w = w / w.sum()
    idx = np.random.default_rng(seed).choice(problem.M, size=n, replace=True, p=w)
    out = paths[idx]
    if x0 is not None:
        if out.ndim != 2:
            raise ValueError("x0 is only defined for one-component paths (M, n_t).")
        out = out - out[:, :1] + x0
    return (out, idx) if return_index else out
