"""Volatility model of the draft (``doc/signature-moment-matching.pdf`` §2.4).

Under ``P`` the driving process ``X = (X^1, X^2)`` is a 2-D Brownian motion and the target process is
``Y = (Y^1, Y^2, Y^3) = (log S, int sigma^2 ds, log sigma)``:

    dY^1 = -1/2 sigma_t^2 dt + sigma_t (rho dX^1_t + rhobar dX^2_t),   dY^2 = sigma_t^2 dt,   dY^3 = nu dX^1_t,

with ``sigma_t = exp(Y^3_t)``, ``nu > 0`` and ``rhobar = sqrt(1 - rho^2)``. ``X^1`` drives the volatility, so ``rho``
is the spot-vol correlation (``rho < 0``: leverage). ``Y^3_0 = log sigma_0`` is ``F_0``-measurable (on data, the
volatility at the start of the window); the paths are written with ``X_0 = 0``.

Code letters ``1`` = time, ``2, 3, 4`` = ``Y^1, Y^2, Y^3`` (draft letters ``0..3``). The matched functional is the
signature of ``(t, Y)`` started by a jump to the centred log-vol level,

    F = exp((Y^3_0 - theta) 4) (x) Sig(t, Y)_{0,T},

where ``theta`` is a constant centring (``theta = 0`` is the draft's ``G``; any ``theta`` spans the same features).
The level-1 coefficient of ``4`` in ``Y_t := F_t`` is ``Y^3_t - theta``, so ``sigma_t = exp(theta + <4, Y_t>)``: the
optimal control is a feedback of the signature ``Y_t`` alone.

By Lemma 1.4 and Prop. 2.2,

    D^1_t F = Y_t (x) (rho sigma_t 2 + nu 4) (x) Y_{t,T} + nu Y_t (x) Psi(Y_{t,T}),
    D^2_t F = rhobar sigma_t  Y_t (x) 2 (x) Y_{t,T},
    Psi = Psi^2_2 - 1/2 Psi^3_2 + 2 Psi^3_3,

with ``Psi^j_i`` the switching operator. Given ``F_t``, with ``s_u = exp(nu (X^1_u - X^1_t))``, ``U^1 = int s dB'``
(``B' = rho X^1 + rhobar X^2``), ``U^2 = int s^2 du`` and ``U^3 = nu (X^1 - X^1_t)``,

    (t, Y)_{t,.} = M diag(1, sigma_t, sigma_t^2, 1) (u, U)_{0,.},   M: Y^1 = U^1 - 1/2 U^2,

so ``Sig(Y)_{t,T} = M^(x) dil_{sigma_t} Sig(U)_{0,T-t}``. ``Sig(U)`` is precomputed once on the rollout grid
(:func:`base_signature_trajectory`) and every linear map is moved onto ``lambda`` (:func:`vol_policy`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Optional, Tuple

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from ..tensor_sequence import TensorSequence
from ..words import number_of_words_up_to_trunc
from ..operators import Psi
from .esig_mfc import _words, _word_str, path_signatures

DIM = 4                                              # time + (Y^1, Y^2, Y^3)
TIME, LOG_PRICE, INT_VAR, LOG_VOL = 1, 2, 3, 4       # code letters (draft letters 0..3)


@dataclass(frozen=True)
class VolModel:
    """Reference dynamics (module docstring), optionally with a fast mean-reverting log-vol factor:

        log sigma_t = log sigma_0 + nu X^1_t + (Y^f_t - Y^f_0),   dY^f = -kappa Y^f dt + nu_f dX^1,

    both factors driven by ``X^1`` (``nu_f = 0``: the one-factor model). The response of ``log sigma_u`` to ``dX^1_t``
    is ``nu + nu_f e^{-kappa (u - t)}``; ``Y^f_t`` is a state variable of the feedback (see :class:`FastBase`).

    :param nu: (slow) vol-of-vol, ``nu > 0``.
    :param rho: spot-vol correlation (loading of the vol driver ``X^1`` in the price noise), in ``(-1, 1)``.
    :param theta: centring of the log-vol letter, ``F = exp((log sigma_0 - theta) 4) (x) Sig(t, Y)``.
    :param nu_f: loading of the fast factor, ``>= 0``.
    :param kappa: mean-reversion rate of the fast factor (per year), ``> 0`` when ``nu_f > 0``.
    """
    nu: float
    rho: float
    theta: float = 0.0
    nu_f: float = 0.0
    kappa: float = 0.0

    def __post_init__(self):
        if not self.nu > 0.0:
            raise ValueError(f"nu must be > 0; got {self.nu}.")
        if not -1.0 < self.rho < 1.0:
            raise ValueError(f"rho must be in (-1, 1); got {self.rho}.")
        if self.nu_f < 0.0 or (self.nu_f > 0.0 and not self.kappa > 0.0):
            raise ValueError(f"need nu_f >= 0 and kappa > 0 when nu_f > 0; got {self.nu_f}, {self.kappa}.")

    @property
    def rhobar(self) -> float:
        return float(np.sqrt(1.0 - self.rho ** 2))

    @property
    def has_fast(self) -> bool:
        return self.nu_f > 0.0

    @property
    def nu_tot(self) -> float:
        """Instantaneous loading of ``log sigma`` on ``dX^1``."""
        return self.nu + self.nu_f

    @property
    def fast_sd(self) -> float:
        """Stationary standard deviation of ``Y^f``."""
        return float(self.nu_f / np.sqrt(2.0 * self.kappa)) if self.has_fast else 0.0

    @property
    def unit(self) -> "VolModel":
        """The model with ``theta = 0`` (the standard future path, ``sigma_0 = 1``)."""
        return VolModel(nu=self.nu, rho=self.rho, nu_f=self.nu_f, kappa=self.kappa)


# ---------------------------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------------------------

def _noise(T: float, n_steps: int, substeps: int, M: int, seed: int, chunk: int = 10_000):
    """2-D Brownian increments on ``n_steps substeps`` steps, by chunks of paths: yields ``(slice, dW (m, n, 2))``.
    The chunks are consecutive draws of one generator, so a path does not depend on ``chunk``."""
    rng = np.random.default_rng(seed)
    n = n_steps * substeps
    for s0 in range(0, M, chunk):
        sl = slice(s0, min(s0 + chunk, M))
        yield sl, rng.normal(size=(sl.stop - sl.start, n, 2)) * np.sqrt(T / n)


def fast_factor_path(dX1: np.ndarray, t_grid: np.ndarray, y0, kappa: float, nu_f: float) -> np.ndarray:
    """``Y^f`` on the grid from ``dX^1`` (M, n): ``Y^f_{k+1} = e^{-kappa h_k} Y^f_k + nu_f dX^1_k`` (exact decay).
    :return: shape ``(M, n + 1)``."""
    dX1 = np.asarray(dX1, dtype=float)
    M, n = dX1.shape
    dec = np.exp(-kappa * np.diff(np.asarray(t_grid, dtype=float)))
    yf = np.empty((M, n + 1))
    yf[:, 0] = np.broadcast_to(np.asarray(y0, dtype=float), (M,))
    for k in range(n):
        yf[:, k + 1] = dec[k] * yf[:, k] + nu_f * dX1[:, k]
    return yf


def vol_paths(dX: np.ndarray, t_grid: np.ndarray, sigma0, model: VolModel, y0=0.0,
              return_fast: bool = False):
    """Target paths of driving increments ``dX`` (M, n, 2) (Euler, left point), ``Y_0 = (0, 0, log sigma_0)``:
    ``dY^1_k = -1/2 sigma_k^2 h + sigma_k (rho dX^1_k + rhobar dX^2_k)``, ``dY^2_k = sigma_k^2 h``,
    ``Y^3_k = log sigma_0 + nu X^1_{t_k} + Y^f_k - Y^f_0`` (fast factor from ``Y^f_0 = y0``, :func:`fast_factor_path`).

    :return: ``Y`` of shape ``(M, n + 1, 3)`` (and ``Y^f`` (M, n + 1) if ``return_fast``).
    """
    dX = np.asarray(dX, dtype=float)
    M, n, _ = dX.shape
    h = np.diff(np.asarray(t_grid, dtype=float))
    X1 = np.concatenate([np.zeros((M, 1)), np.cumsum(dX[:, :, 0], axis=1)], axis=1)
    Y = np.zeros((M, n + 1, 3))
    Y[:, :, 2] = np.log(np.broadcast_to(np.asarray(sigma0, dtype=float), (M,)))[:, None] + model.nu * X1
    yf = None
    if model.has_fast or return_fast:
        yf = fast_factor_path(dX[:, :, 0], t_grid, y0, model.kappa, model.nu_f)
        Y[:, :, 2] += yf - yf[:, :1]
    s = np.exp(Y[:, :-1, 2])
    Y[:, 1:, 0] = np.cumsum(-0.5 * s ** 2 * h + s * (model.rho * dX[:, :, 0] + model.rhobar * dX[:, :, 1]), axis=1)
    Y[:, 1:, 1] = np.cumsum(s ** 2 * h, axis=1)
    return (Y, yf) if return_fast else Y


def reference_paths(model: VolModel, sigma0, T: float, n_steps: int, M: int, seed: int, substeps: int = 1,
                    chunk: int = 10_000, y0=0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Paths under ``P`` on ``substeps`` Euler steps per grid step, returned on the grid ``(n_steps + 1)``.

    :param y0: initial fast factor ``Y^f_0``, a scalar or shape ``(M,)`` (ignored without a fast factor).
    :return: ``(t_grid, X (M, n_t, 2), Y (M, n_t, 3))``.
    """
    t_grid = np.linspace(0.0, T, n_steps + 1)
    t_fine = np.linspace(0.0, T, n_steps * substeps + 1)
    sigma0 = np.broadcast_to(np.asarray(sigma0, dtype=float), (M,))
    y0 = np.broadcast_to(np.asarray(y0, dtype=float), (M,))
    X, Y = np.zeros((M, n_steps + 1, 2)), np.zeros((M, n_steps + 1, 3))
    for sl, dW in _noise(T, n_steps, substeps, M, seed, chunk):
        X[sl, 1:] = np.cumsum(dW, axis=1)[:, substeps - 1::substeps]
        Y[sl] = vol_paths(dW, t_fine, sigma0[sl], model, y0=y0[sl])[:, ::substeps]
    return t_grid, X, Y


# ---------------------------------------------------------------------------------------------
# Fast factor in the feedback: Girsanov mixture over the initial fast factor
# ---------------------------------------------------------------------------------------------

@dataclass
class FastBase:
    """Fast-factor data of a base trajectory, to evaluate the feedback at any ``Y^f_t = y``.

    The base paths start from ``y0_j ~ N(0, s^2)``. Shifting ``Y^f_0`` by ``d`` shifts ``log sigma_u`` by
    ``d (e^{-kappa u} - 1)``: the same as the drift ``b(r) = c d e^{-beta r}`` on ``X^1`` and ``-rho/rhobar b`` on
    ``X^2`` (price noise unchanged), ``c = -kappa / nu_tot``, ``beta = kappa nu / nu_tot``. Girsanov over the first ``k``
    grid steps: ``log dP_y / dP_{y0_j} = c I_{k,j} (y - y0_j) - 1/2 c^2 J_k (y - y0_j)^2`` with
    ``I_k = int_0^{t_k} e^{-beta r} (dW^1 - rho/rhobar dW^2)`` (the base noise), ``J_k = int_0^{t_k} e^{-2 beta r} dr /
    rhobar^2``. The weight of path ``j`` for ``y`` is that density over the mixture density (a Gaussian integral):
    ``log w_j(y) = A (y - y0_j) - 1/2 b (y - y0_j)^2 - log D_j``, ``A = c I``, ``b = c^2 J``.
    """
    y0: np.ndarray          # (N_MC,)
    I: np.ndarray           # (n_steps + 1, N_MC)
    J: np.ndarray           # (n_steps + 1,)
    c: float
    s: float

    def log_weight_terms(self, k: int) -> Tuple[np.ndarray, float, np.ndarray]:
        """``(A (N_MC,), b, log D (N_MC,))`` over the first ``k`` grid steps."""
        A, b, s2 = self.c * self.I[k], self.c ** 2 * self.J[k], self.s ** 2
        P = 1.0 / s2 + b
        m = A - self.y0 / s2
        return A, float(b), -0.5 * np.log(s2 * P) + m ** 2 / (2 * P) - self.y0 ** 2 / (2 * s2)


def base_paths(model: VolModel, T: float, n_steps: int, N_MC: int, seed: int, substeps: int = 1,
               chunk: int = 10_000, s_mix: Optional[float] = None) -> Tuple[np.ndarray, Optional[FastBase]]:
    """The standard future paths of the base trajectories: ``U = (U^1, U^2, U^3)`` on the grid (``sigma_0 = 1``,
    ``U^1 = Y^1 + 1/2 Y^2``), shape ``(N_MC, n_steps + 1, 3)``, the noise of :func:`reference_paths` on the same seed.
    With a fast factor, ``Y^f_0 ~ N(0, s_mix^2)`` (default ``1.25 model.fast_sd``) and the :class:`FastBase` is
    returned (else ``None``)."""
    t_fine = np.linspace(0.0, T, n_steps * substeps + 1)
    U0 = model.unit
    fast = model.has_fast
    if fast:
        s = float(s_mix if s_mix is not None else 1.25 * model.fast_sd)
        y0 = np.random.default_rng([seed, 7919]).normal(size=N_MC) * s
        beta, c = model.kappa * model.nu / model.nu_tot, -model.kappa / model.nu_tot
        r = t_fine[:-1]
        e = np.exp(-beta * r)
        I = np.zeros((n_steps + 1, N_MC))
        Jf = np.concatenate([[0.0], np.cumsum(np.exp(-2 * beta * r) * np.diff(t_fine))]) / model.rhobar ** 2
    U = np.zeros((N_MC, n_steps + 1, 3))
    for sl, dW in _noise(T, n_steps, substeps, N_MC, seed, chunk):
        U[sl] = vol_paths(dW, t_fine, 1.0, U0, y0=y0[sl] if fast else 0.0)[:, ::substeps]
        if fast:
            g = np.cumsum(e[None] * (dW[:, :, 0] - model.rho / model.rhobar * dW[:, :, 1]), axis=1)
            I[1:, sl] = g[:, substeps - 1::substeps].T
    U[:, :, 0] += 0.5 * U[:, :, 1]                                  # U^1 = Y^1 + 1/2 Y^2 (undo M)
    return U, (FastBase(y0=y0, I=I, J=Jf[::substeps], c=c, s=s) if fast else None)


def split_base(base):
    """``(signatures, FastBase or None)`` of a base trajectory: the array alone or the pair."""
    if isinstance(base, tuple):
        return base
    return base, None


def trailing_vol(daily_var: np.ndarray, h: float, lookback: int) -> np.ndarray:
    """Annualised realized vol over the last ``lookback`` days, ``sqrt(mean(daily_var[i-lookback+1..i]) / h)``: day
    ``i`` uses days up to ``i`` only. NaN where fewer than ``lookback`` finite values are available."""
    v = np.asarray(daily_var, dtype=float)
    if lookback < 1 or lookback > v.size:
        raise ValueError(f"lookback must be in [1, {v.size}], got {lookback}")
    out = np.full(v.shape, np.nan)
    out[lookback - 1:] = np.sqrt(np.convolve(v, np.ones(lookback), mode="valid") / (lookback * h))
    return out


def data_windows(close: np.ndarray, vol: np.ndarray, window: int, step: int, h: float,
                 variance: str = "returns", rv: Optional[np.ndarray] = None):
    """Rolling windows of ``Y = (log(S_t / S_t0), Y^2_t, log vol_t)``, started every ``step`` days from the first day
    where ``vol`` is finite. ``Y^2`` is

    - ``"returns"``: ``sum_{t0 <= s < t} (log S_{s+1} - log S_s)^2``;
    - ``"rv"``: ``sum_{t0 < s <= t} rv_s``, with ``rv_s`` the realized variance of day ``s`` (close ``s-1`` to ``s``).

    :param close: daily closes, shape ``(n_days,)``.
    :param vol: daily annualised volatility aligned with ``close`` (e.g. :func:`trailing_vol`).
    :param rv: daily realized variances aligned with ``close``; required for ``"rv"``.
    :return: ``(t_grid (window + 1,), Y (n_win, window + 1, 3), starts (n_win,))``.
    """
    if variance not in ("returns", "rv"):
        raise ValueError(f"variance must be 'returns' or 'rv', got {variance!r}")
    if (variance == "rv") != (rv is not None):
        raise ValueError("rv must be given if and only if variance='rv'")
    close, vol = np.asarray(close, dtype=float), np.asarray(vol, dtype=float)
    if vol.shape != close.shape or (rv is not None and np.shape(rv) != close.shape):
        raise ValueError("vol and rv must be aligned with close")
    finite = np.flatnonzero(np.isfinite(vol))
    starts = np.arange(finite[0] if finite.size else close.size, close.size - window, step)
    idx = starts[:, None] + np.arange(window + 1)
    logS = np.log(close[idx])
    Y = np.zeros((starts.size, window + 1, 3))
    Y[:, :, 0] = logS - logS[:, :1]
    Y[:, 1:, 1] = np.cumsum(np.diff(logS, axis=1) ** 2 if variance == "returns" else np.asarray(rv)[idx[:, 1:]],
                            axis=1)
    Y[:, :, 2] = np.log(vol[idx])
    return np.arange(window + 1) * h, Y, starts


def initial_jump(z0, trunc: int) -> np.ndarray:
    """``exp(z0 4)``, shape ``(n_sig, M)`` for ``z0`` of shape ``(M,)``."""
    z0 = np.atleast_1d(np.asarray(z0, dtype=float))
    inc = np.zeros((z0.size, DIM))
    inc[:, LOG_VOL - 1] = z0
    return segment_signature(inc, trunc)


def signatures(Y: np.ndarray, t_grid: np.ndarray, trunc: int, theta: float = 0.0) -> np.ndarray:
    """``F = exp((Y^3_0 - theta) 4) (x) Sig(t, Y)_{0,T}`` of paths ``Y`` (M, n_t, 3): shape ``(n_sig, M)``."""
    Y = np.asarray(Y, dtype=float)
    return tensor_mul(initial_jump(Y[:, 0, 2] - theta, trunc), path_signatures(Y, t_grid, trunc), trunc)


# ---------------------------------------------------------------------------------------------
# Linear maps on words
# ---------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _word_list(trunc: int) -> Tuple[str, ...]:
    return tuple(_word_str(w) for w in _words(trunc, DIM))


def psi_matrix(trunc: int, upper: int, lower: int, dim: int = DIM) -> np.ndarray:
    """Matrix of the switching operator ``Psi^{upper}_{lower}`` (draft Def. 2.1),
    ``(Psi X)^{v0 lower v1} = sum X^{v0 upper v1}``; its transpose is ``Psi^{lower}_{upper}``."""
    return _psi_matrix_cached(trunc, upper, lower, dim).copy()


@lru_cache(maxsize=None)
def _psi_matrix_cached(trunc: int, upper: int, lower: int, dim: int) -> np.ndarray:
    n_sig = int(number_of_words_up_to_trunc(trunc, dim))
    cols = [np.asarray(Psi(TensorSequence(array=jnp.zeros(n_sig).at[j].set(1.0), trunc=trunc, dim=dim),
                           upper, lower).array) for j in range(n_sig)]
    return np.stack(cols, axis=1)


def letter_map_matrix(L: np.ndarray, trunc: int) -> np.ndarray:
    """Matrix of ``L^(x)`` on ``T^N``, ``Sig(L x) = L^(x) Sig(x)`` (block-diagonal by level, Kronecker order).

    :param L: letter map ``(dim, dim)``, row = output letter, column = input letter.
    """
    L = np.asarray(L, dtype=float)
    blocks, level = [np.ones((1, 1))], np.ones((1, 1))
    for _ in range(trunc):
        level = np.kron(level, L)
        blocks.append(level)
    n = sum(b.shape[0] for b in blocks)
    out, pos = np.zeros((n, n)), 0
    for b in blocks:
        out[pos:pos + b.shape[0], pos:pos + b.shape[0]] = b
        pos += b.shape[0]
    return out


BASE_MAP = np.eye(DIM)
BASE_MAP[LOG_PRICE - 1, INT_VAR - 1] = -0.5          # (t, U^1, U^2, U^3) -> (t, Y^1, Y^2, Y^3)


def dilation_degree(trunc: int) -> np.ndarray:
    """``#2 + 2 #3`` of each word: ``dil_sigma`` multiplies its coefficient by ``sigma^degree`` (letter 4: degree 0)."""
    return np.array([w.count(str(LOG_PRICE)) + 2 * w.count(str(INT_VAR)) for w in _word_list(trunc)])


def switching_operator(trunc: int) -> np.ndarray:
    """``Psi = Psi^2_2 - 1/2 Psi^3_2 + 2 Psi^3_3`` of Prop. 2.2 (code letters), shape ``(n_sig, n_sig)``."""
    return (psi_matrix(trunc, LOG_PRICE, LOG_PRICE) - 0.5 * psi_matrix(trunc, INT_VAR, LOG_PRICE)
            + 2.0 * psi_matrix(trunc, INT_VAR, INT_VAR))


def _level_slices(trunc: int):
    out, pos = [], 0
    for k in range(trunc + 1):
        out.append(slice(pos, pos + DIM ** k))
        pos += DIM ** k
    return out


def tensor_mul(a: np.ndarray, b: np.ndarray, trunc: int) -> np.ndarray:
    """Exact truncated tensor product ``a (x) b`` of coefficient arrays ``(n_sig,)`` or ``(n_sig, m)``
    (column-wise). ``tensor_product.tensor_prod`` drops coefficients ``<= 1e-8``, too coarse for ``Y^2``."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    vec = a.ndim == 1
    if vec:
        a, b = a[:, None], b[:, None]
    lv = _level_slices(trunc)
    out = np.zeros(np.broadcast_shapes(a.shape, b.shape))
    for k in range(trunc + 1):
        for i in range(k + 1):
            out[lv[k]] += np.einsum("im,jm->ijm", a[lv[i]], b[lv[k - i]]).reshape(DIM ** k, -1)
    return out[:, 0] if vec else out


def segment_signature(inc: np.ndarray, trunc: int) -> np.ndarray:
    """``exp^{(x)}(x)`` of linear segments ``inc`` (m, 4): shape ``(n_sig, m)``."""
    inc = np.asarray(inc, dtype=float)
    lv = _level_slices(trunc)
    out = np.zeros((lv[-1].stop, inc.shape[0]))
    out[0] = 1.0
    level = np.ones((1, inc.shape[0]))
    for k in range(1, trunc + 1):
        level = np.einsum("im,jm->ijm", level, inc.T).reshape(DIM ** k, -1) / k
        out[lv[k]] = level
    return out


def _unit(letter: int, n_sig: int) -> np.ndarray:
    e = np.zeros(n_sig)
    e[letter] = 1.0                                   # level-1 word "letter" sits at index letter
    return e


def malliavin_derivative(Y_t: np.ndarray, Y_tT: np.ndarray, model: VolModel, trunc: int
                         ) -> Tuple[np.ndarray, np.ndarray]:
    """``(D^1_t F, D^2_t F)`` (module docstring) of one path from ``Y_t = F_t`` (with the initial jump) and
    ``Y_tT = Sig(t, Y)_{t,T}``; ``sigma_t = exp(theta + <4, Y_t>)``."""
    n_sig = Y_t.shape[0]
    sigma_t = np.exp(model.theta + Y_t[LOG_VOL])
    insert = lambda a: tensor_mul(tensor_mul(Y_t, _unit(a, n_sig), trunc), Y_tT, trunc)
    J2 = insert(LOG_PRICE)
    D1 = (model.rho * sigma_t * J2 + model.nu * insert(LOG_VOL)
          + model.nu * tensor_mul(Y_t, switching_operator(trunc) @ Y_tT, trunc))
    return D1, model.rhobar * sigma_t * J2


# ---------------------------------------------------------------------------------------------
# Monte-Carlo feedback
# ---------------------------------------------------------------------------------------------

def base_signature_trajectory(model: VolModel, T: float, n_steps: int, trunc: int, N_MC: int, seed: int,
                              substeps: int = 1, chunk: int = 10_000, s_mix: Optional[float] = None):
    """``Sig(u, U)_{0, t_k}`` of the standard future path (``sigma_0 = 1``, module docstring) at every grid time
    ``t_k = k T / n_steps``, with ``substeps`` Euler steps per grid step (the noise of :func:`reference_paths` on the
    same arguments).

    :return: shape ``(n_steps + 1, n_sig, N_MC)``; slice ``k`` is ``Sig(U)_{0, t_k}``. With a fast factor, the pair
        ``(signatures, FastBase)`` (:func:`base_paths`).
    """
    import iisignature
    t_grid = np.linspace(0.0, T, n_steps + 1)
    path = np.zeros((N_MC, n_steps + 1, DIM))
    path[:, :, 0] = t_grid
    path[:, :, 1:], fast = base_paths(model, T, n_steps, N_MC, seed, substeps, chunk, s_mix)
    n_sig = int(number_of_words_up_to_trunc(trunc, DIM))
    out = np.zeros((n_steps + 1, n_sig, N_MC))
    out[:, 0, :] = 1.0
    out[1:, 1:, :] = np.transpose(iisignature.sig(path, trunc, 2), (1, 2, 0))
    return out if fast is None else (out, fast)


def _fast_terms(fast: Optional[FastBase], k: int):
    """jnp arrays ``(A, b, log D, y0)`` of the fast-factor weights over ``k`` steps (zeros without a fast factor)."""
    if fast is None:
        z = jnp.zeros(1)
        return z, 0.0, z, z
    A, b, logD = fast.log_weight_terms(k)
    return jnp.asarray(A), b, jnp.asarray(logD), jnp.asarray(fast.y0)


def _fast_log_weights(y, A, b, logD, y0):
    """``log w_j(y)`` (size, N_MC) and its ``y``-derivative (:class:`FastBase`)."""
    d = y[:, None] - y0[None, :]
    return A[None] * d - 0.5 * b * d ** 2 - logD[None], A[None] - b * d


def vol_policy(lam: np.ndarray, model: VolModel, base_traj, T: float, trunc: int) -> Callable:
    """Monte-Carlo optimal feedback. With ``q = {}_{Y_t}|lambda`` the pairings ``<q, Y_{t,T}>``,
    ``<q|^2, .>``, ``<Psi^T q, .>``, ``<q|^4, .>`` are evaluated on ``Y_{t,T} = M^(x) dil_{sigma_t} Sig(U)_{0,T-t}``;
    with ``w ∝ exp<q, Y_{t,T}>`` (times the fast-factor weight ``w_j(y)`` of :class:`FastBase`, if any),

        value   = log mean exp<q, Y_{t,T}>,
        alpha^1 = rho sigma_t E_w[<q|^2, .>] + nu_tot E_w[<Psi^T q, .> + <q|^4, .>] + nu_f E_w[d_y log w(y)],
        alpha^2 = rhobar sigma_t E_w[<q|^2, .>]

    (the gradient of ``log h(Y_t, y)`` along the diffusion of the state: the shock ``dX^1_t`` moves ``log sigma_t`` by
    ``nu_tot`` and ``Y^f_t`` by ``nu_f``).

    :param base_traj: :func:`base_signature_trajectory` (with a fast factor, the pair).
    :return: ``policy(i, t, Y_sig (n_sig, size), y=None) -> (alpha (size, 2), value (size,))``, ``i`` the 1-based
        step index, ``t = t_grid[i - 1]``; ``sigma_t = exp(theta + <4, Y_sig>)``, ``y`` the fast factor ``Y^f_t``.
    """
    base_traj, fast = split_base(base_traj)
    if (fast is not None) != model.has_fast:
        raise ValueError("the base trajectory and the model disagree on the fast factor.")
    lam = np.asarray(lam, dtype=float).copy()
    n_sig = int(number_of_words_up_to_trunc(trunc, DIM))
    if lam.shape != (n_sig,) or base_traj.shape[1] != n_sig:
        raise ValueError(f"lam {lam.shape} and base_traj {base_traj.shape} must have {n_sig} words.")
    lam[0] = 0.0
    n_dw = base_traj.shape[0]
    q = TensorSequence(array=jnp.asarray(lam), trunc=trunc, dim=DIM)
    words = [int(w) for w in _words(trunc, DIM)]
    shifted = lambda a: np.stack([np.asarray(q.proj(int(str(a) + _word_str(v)) if v else a).array)
                                  for v in words])                                # lam^{w a v}
    P_q = np.stack([np.asarray(q.proj(v).array) for v in words])                   # q^v = (lam|_v) . Y_t
    B = letter_map_matrix(BASE_MAP, trunc).T                                      # (M^(x))^T
    C = jnp.asarray(np.concatenate([B @ P_q, B @ shifted(LOG_PRICE),
                                    B @ (switching_operator(trunc).T @ P_q + shifted(LOG_VOL))]))
    deg = jnp.asarray(dilation_degree(trunc), dtype=jnp.float64)
    rho, rhobar, nu_tot, nu_f, theta = model.rho, model.rhobar, model.nu_tot, model.nu_f, model.theta
    has_fast = fast is not None

    @jax.jit
    def _eval(Y_sig, U, y, A, b, logD, y0):
        sigma = jnp.exp(theta + Y_sig[LOG_VOL])
        c = (C @ Y_sig).reshape(3, n_sig, -1) * sigma[None, None, :] ** deg[None, :, None]
        pair = jnp.einsum("kvs,vm->ksm", c, U)                                    # (3, size, N_MC)
        ell = pair[0]
        if has_fast:
            logw, dlogw = _fast_log_weights(y, A, b, logD, y0)
            ell = ell + logw
        lse = logsumexp(ell, axis=1, keepdims=True)
        w = jnp.exp(ell - lse)
        Er, Ep = jnp.sum(w * pair[1], axis=1), jnp.sum(w * pair[2], axis=1)
        a1 = rho * sigma * Er + nu_tot * Ep
        if has_fast:
            a1 = a1 + nu_f * jnp.sum(w * dlogw, axis=1)
        alpha = jnp.stack([a1, rhobar * sigma * Er], axis=1)
        return alpha, lse[:, 0] - jnp.log(pair.shape[2])

    def policy(i: int, t: float, Y_sig, y=None):
        k_rem = n_dw - i                                                          # T - t = t_grid[k_rem]
        if not np.isclose(k_rem * T / (n_dw - 1), T - t, atol=1e-9 * max(T, 1.0)):
            raise ValueError("the rollout grid must be the grid of base_traj.")
        size = np.shape(Y_sig)[1]
        y = jnp.zeros(size) if y is None else jnp.asarray(np.broadcast_to(np.asarray(y, dtype=float), (size,)))
        alpha, value = _eval(jnp.asarray(Y_sig), jnp.asarray(base_traj[k_rem], dtype=jnp.float64), y,
                             *_fast_terms(fast, k_rem))
        return np.asarray(alpha), np.asarray(value)

    return policy


@dataclass
class VolRollout:
    """Output of :func:`vol_rollout`, indexed ``[path, time(, component)]``; ``sig`` is ``F_T`` (n_sig, size)."""
    t_grid: np.ndarray
    X: np.ndarray            # (size, n_t, 2)  driving path
    Y: np.ndarray            # (size, n_t, 3)  (log S_t / S_0, int sigma^2, log sigma)
    control: np.ndarray      # (size, n_t, 2)  alpha_t (last value carried)
    value: np.ndarray        # (size, n_t)     log h_t
    sig: np.ndarray          # (n_sig, size)
    yf: Optional[np.ndarray] = None   # (size, n_t)  fast factor (None without one)

    @property
    def sigma(self) -> np.ndarray:
        return np.exp(self.Y[:, :, 2])

    @property
    def energy(self) -> np.ndarray:
        """``1/2 int |alpha_t|^2 dt`` per path."""
        return 0.5 * np.sum(np.sum(self.control[:, :-1] ** 2, axis=2) * np.diff(self.t_grid), axis=1)


def controlled_step(model: VolModel, log_sigma, yf, alpha, dW, hs: float):
    """One Euler step of the controlled dynamics, ``dX = alpha hs + dW``: returns ``(dY (m, 3), dX, yf_new)`` with
    ``dY = (d log S, sigma^2 hs, d log sigma)`` and the fast factor ``yf`` (zeros without one)."""
    sigma = np.exp(log_sigma)
    dX = alpha * hs + dW
    yf_new = np.exp(-model.kappa * hs) * yf + model.nu_f * dX[:, 0] if model.has_fast else yf
    dY = np.stack([-0.5 * sigma ** 2 * hs + sigma * (model.rho * dX[:, 0] + model.rhobar * dX[:, 1]),
                   sigma ** 2 * hs, model.nu * dX[:, 0] + (yf_new - yf)], axis=1)
    return dY, dX, yf_new


def vol_rollout(lam: np.ndarray, model: VolModel, base_traj, T: float, trunc: int, sigma0,
                size: int, seed: int, chunk: int = 250, policy: Optional[Callable] = None,
                substeps: int = 1, y0=0.0) -> VolRollout:
    """Closed loop ``dX = alpha*(t, Y_t[, Y^f_t]) dt + dW`` on the grid of ``base_traj``. Each grid step is
    ``substeps`` Euler steps (build ``base_traj`` with the same ``substeps``); the feedback is evaluated on the grid
    and held over the step.

    :param sigma0: initial volatility, a scalar or shape ``(size,)``.
    :param policy: a :func:`vol_policy` of the same arguments, to reuse across calls.
    :param y0: initial fast factor, a scalar or shape ``(size,)`` (ignored without one).
    """
    n_steps = split_base(base_traj)[0].shape[0] - 1
    t_grid = np.linspace(0.0, T, n_steps + 1)
    h, hs = T / n_steps, T / (n_steps * substeps)
    n_sig = int(number_of_words_up_to_trunc(trunc, DIM))
    if policy is None:
        policy = vol_policy(lam, model, base_traj, T, trunc)
    dW_all = np.random.default_rng(seed).normal(size=(size, n_steps, substeps, 2)) * np.sqrt(hs)
    ls0 = np.log(np.broadcast_to(np.asarray(sigma0, dtype=float), (size,)))
    X, Y = np.zeros((size, n_steps + 1, 2)), np.zeros((size, n_steps + 1, 3))
    Y[:, 0, 2] = ls0
    YF = np.zeros((size, n_steps + 1))
    YF[:, 0] = np.broadcast_to(np.asarray(y0, dtype=float), (size,)) if model.has_fast else 0.0
    control, value, sig_T = np.zeros((size, n_steps + 1, 2)), np.zeros((size, n_steps + 1)), np.zeros((n_sig, size))
    for s0 in range(0, size, chunk):
        sl = slice(s0, min(s0 + chunk, size))
        Y_sig = initial_jump(ls0[sl] - model.theta, trunc)
        for i in range(1, n_steps + 1):
            alpha, val = policy(i, t_grid[i - 1], Y_sig, YF[sl, i - 1]) if model.has_fast else \
                policy(i, t_grid[i - 1], Y_sig)
            control[sl, i - 1], value[sl, i - 1] = alpha, val
            x, dY, yf = X[sl, i - 1].copy(), np.zeros((sl.stop - sl.start, 3)), YF[sl, i - 1].copy()
            for j in range(substeps):
                d, dX, yf = controlled_step(model, model.theta + Y_sig[LOG_VOL] + dY[:, 2], yf, alpha,
                                            dW_all[sl, i - 1, j], hs)
                dY += d
                x = x + dX
            X[sl, i], Y[sl, i], YF[sl, i] = x, Y[sl, i - 1] + dY, yf
            Y_sig = tensor_mul(Y_sig, segment_signature(np.column_stack([np.full(dY.shape[0], h), dY]), trunc), trunc)
        sig_T[:, sl] = Y_sig
    control[:, -1], value[:, -1] = control[:, -2], value[:, -2]
    return VolRollout(t_grid=t_grid, X=X, Y=Y, control=control, value=value, sig=sig_T,
                      yf=YF if model.has_fast else None)


def vol_rollout_chain(lam: np.ndarray, model: VolModel, base_traj, T: float, trunc: int, sigma0,
                      n_windows: int, size: int, seed: int, chunk: int = 250, substeps: int = 1,
                      policy: Optional[Callable] = None, y0: float = 0.0
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Consecutive closed-loop windows: window ``k + 1`` (seed ``seed + k``) starts from ``sigma_T`` (and ``Y^f_T``)
    of window ``k`` and ``log S`` is carried over; the feedback restarts at each window. A path whose volatility stops
    being finite stays NaN.

    :return: ``(t (n_windows n_steps + 1,), log(S_t / S_0) (size, n_t), sigma (size, n_t))``.
    """
    n_steps = split_base(base_traj)[0].shape[0] - 1
    if policy is None:
        policy = vol_policy(lam, model, base_traj, T, trunc)
    sigma = np.broadcast_to(np.asarray(sigma0, dtype=float), (size,)).copy()
    yf = np.full(size, float(y0))
    logS, sig = [np.zeros((size, 1))], [sigma[:, None]]
    for k in range(n_windows):
        with np.errstate(over="ignore", invalid="ignore"):
            ok = np.isfinite(sigma) & np.isfinite(yf)
            ro = vol_rollout(lam, model, base_traj, T, trunc, np.where(ok, sigma, 1.0), size,
                             seed + k, chunk=chunk, policy=policy, substeps=substeps, y0=np.where(ok, yf, 0.0))
            bad = ~ok | ~np.all(np.isfinite(ro.sigma) & np.isfinite(ro.Y[:, :, 0]), axis=1)
            y1, s = ro.Y[:, 1:, 0].copy(), ro.sigma[:, 1:].copy()
        y1[bad], s[bad] = np.nan, np.nan
        logS.append(logS[-1][:, -1:] + y1)
        sig.append(s)
        sigma = s[:, -1]
        yf = np.where(bad, np.nan, ro.yf[:, -1]) if ro.yf is not None else yf
    t = np.arange(n_windows * n_steps + 1) * T / n_steps
    return t, np.concatenate(logS, axis=1), np.concatenate(sig, axis=1)
