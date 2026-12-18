# Spec — Signature moment matching MFC: dual optimisation over $\mathcal B\cap T^N$

**Draft:** [doc/sig-moment-matching.pdf](../doc/sig-moment-matching.pdf) (below: "the draft"), whose notation
is used throughout.
**Theory:** [doc/expected_signature_matching.md](../doc/expected_signature_matching.md) (below: "the note").
EFM extension (§9): [doc/Expected_Signature_Matching_EFM_extension.md](../doc/Expected_Signature_Matching_EFM_extension.md)
(below: "the EFM note").

**Deliverables:**

| file | content |
|------|---------|
| `signature/esig_mfc/__init__.py` | re-exports the public API of `esig_mfc.py` and the module `vol_model` |
| `signature/esig_mfc/esig_mfc.py` | cones, Monte-Carlo dual problem, optimiser, trajectory generation (plain and EFM signatures) |
| `signature/esig_mfc/vol_model.py` | volatility model of draft §2.3: reference paths, data windows, Malliavin feedback, rollout (§10) |
| `tests/test_esig_mfc.py` | unit tests (§6, §9.9, §10.6) |
| `notebooks/Esig-MFC.py` | notebook in percent format, many targets, four parts (§7, §9.8) |
| `notebooks/Sig-moment-matching.ipynb` | the three examples of the draft (§7.2); source in percent format: `notebooks/Sig-moment-matching.py` |

The module depends only on the existing package. The value function and the optimal feedback reuse
[signature/sig_control.py](../signature/sig_control.py) (`monte_carlo_policy`, `simulate`). No Riccati
solver is required.

---

## 1. Conventions

- **Letters.** As in the code base, `1` is time and `2`, `3`, … are the components of the target process
  $Y$. Draft letter $0$ is code `1`, and draft letter $i$ is code `i+1`. In the plain one-dimensional case,
  draft word $\mathbf 1^{\otimes k}$ is code word `22…2`, and the integrated word $\mathbf 1^{\otimes 2m}\mathbf 0$
  is code word `22…21`. $|v|_2$ is the number of state letters of a code word.
- **Arrays.** A tensor in $T^N$ is stored as a full coefficient array of length
  `n_sig = number_of_words_up_to_trunc(N, dim)` (255 for $N=7$, `dim=2`), in package word order. That
  order is identical to `iisignature` order after prepending the empty word. The empty-word entry of
  `lam` is always `0`, and the empty-word entry of signatures is `1`.
- **Signatures.** Stratonovich signature of the piecewise-linear interpolation (`iisignature.sig`),
  consistent with the rollout of `sc.simulate` and with `monte_carlo_policy`.
- **Precision.** JAX with `jax_enable_x64=True`. The notebook and the tests set it; the module does not
  toggle global config itself, but documents the requirement.
- **Symbols (draft notation).**

  | symbol | code | meaning |
  |---|---|---|
  | $\boldsymbol\lambda$ | `lam` | dual tensor; terminal tensor of the auxiliary problem |
  | $y$ | `y` (notebooks: `E`) | target moments |
  | $\kappa_v$, $D_\kappa=\operatorname{diag}(\kappa_v)$ | `kappa` (scalar or `(n_sig,)`) | word weights of the penalty |
  | $\omega_v$ | `word_weights(...)` | weight profile; the continuation uses $\kappa_v=\kappa\,\omega_v$ |
  | $Z(\boldsymbol\lambda)=\log\mathbb E[e^{\langle\boldsymbol\lambda,F\rangle}]$ | `Tilt.logZ` | log-partition function |
  | $\tilde J$ | `DualProblem.value`, `DualResult.value` | dual function |
  | $\boldsymbol\mu=(\mu_0,\mu_1)$ | `mu` | EFM rates (§9) |

- **Sign convention towards `sig_control`.** `sig_control` maximises
  $\mathbb E[\langle\boldsymbol q,\widehat{\mathbb X}_T\rangle-\frac12\int\alpha^2]$, with $\psi=\log\mathbb E e^{\langle\boldsymbol q,\cdot\rangle}$
  and $\alpha=+\partial\psi$. The auxiliary problem of the draft is
  $\inf_\alpha\mathbb E[\frac12\int\alpha^2-\langle\boldsymbol\lambda,F\rangle]=-Z(\boldsymbol\lambda)$, so
  $$\boldsymbol q=\boldsymbol\lambda,\qquad\psi_0=Z(\boldsymbol\lambda)$$
  (no sign change, note §4.4).
- **Former convention** (versions before the draft). The penalty was
  $\frac{\kappa'}2\sum_v\omega_v(m^v-\mathcal E^v)^2$, and the dual variable was
  $\boldsymbol p=\operatorname{diag}(\omega)(m-\mathcal E)$. The dictionary is
  $D_\kappa=\frac{\kappa'}2\operatorname{diag}(\omega)$, $\boldsymbol\lambda=-\kappa'\boldsymbol p$, and $y=\mathcal E$. The
  old leading bound $\boldsymbol p^v\ge\varepsilon'$ becomes $\boldsymbol\lambda^v\le-\kappa'\varepsilon'$. The refactor was
  checked against a snapshot of the old API to $10^{-12}$.

---

## 2. Mathematical problem implemented

### 2.1 Weighted primal (draft §1)

$$
\inf_\alpha J(\alpha),\qquad J(\alpha)=\mathbb E\Big[\tfrac12\int_0^T\|\alpha_t\|^2dt\Big]+\big\langle m^\alpha-y,\,D_\kappa(m^\alpha-y)\big\rangle,
\qquad m^\alpha=\mathbb E[F(X^\alpha)],\quad X=\textstyle\int\alpha\,dt+W .
$$

Here $F(X)=\widehat{\mathbb Y}_T$ is the signature of the time-augmented target process. Plain case:
$Y=X$, `dim=2`. EFM: §9. Volatility model: §10, `dim=3`.

Non-uniform weights may be needed: level-7 coordinates are $O(10^{-4})$, so with $\omega\equiv1$ they
are effectively unpenalised. `word_weights` offers two profiles:
- `"uniform"`: $\omega_v=1$;
- `"inverse_variance"`: $\omega_v=1/\mathrm{Var}_{\text{target}}(F^v)$, a $\chi^2$-type penalty estimated in Part 1.
  Pure-time words get $\omega_v=1$.

The weights do not affect the cone, since the sign of $\boldsymbol\lambda^*$ is the sign of $y-m^*$.

### 2.2 Dual (sample-average approximation)

Given a sample $S=(F^{(i)})_{i\le M}$ of reference signatures, write
$\ell_i=\langle\boldsymbol\lambda,F^{(i)}\rangle$ and $w_i=\mathrm{softmax}(\ell)_i$:

$$
\begin{aligned}
\widehat Z(\boldsymbol\lambda)&=\mathrm{logsumexp}(\ell)-\log M,\\
\tilde J(\boldsymbol\lambda)&=-\widehat Z(\boldsymbol\lambda)+\langle\boldsymbol\lambda,y\rangle-\tfrac14\,\boldsymbol\lambda^\top D_\kappa^{-1}\boldsymbol\lambda,\\
\widehat m(\boldsymbol\lambda)&=\textstyle\sum_iw_iF^{(i)},\qquad\widehat C(\boldsymbol\lambda)=\sum_iw_i(F^{(i)}-\widehat m)(\cdot)^\top,\\
\nabla\tilde J&=y-\widehat m-\tfrac12D_\kappa^{-1}\boldsymbol\lambda,\qquad\nabla^2\tilde J=-\tfrac12D_\kappa^{-1}-\widehat C .
\end{aligned}
$$

The stationary point satisfies $\boldsymbol\lambda=2D_\kappa(y-\widehat m)$. These formulas are the *exact*
derivatives of the sample-average $\tilde J$, tested against autodiff (§6).

**Random initial point (`groups`).** Some samples have a start that the control cannot change:
- a prepended level (`prepend_start`);
- an EFM start (§9);
- the initial volatility (§10).

Then $\widehat Z=\sum_g\pi_g\widehat Z_g$, where $\widehat Z_g$ is the log-mean of $e^{\ell}$ within the group of
start $g$ and $\pi_g=n_g/M$. The weights are $w_i=\pi_g\,\mathrm{softmax}_g(\ell)_i$, and
$\widehat C=\sum_g\pi_g\widehat C_g$.

**SAA primal and duality gap.** On the empirical reference measure the Gibbs principle is exact. For the
tilt weights $w(\boldsymbol\lambda)$,

$$
\widehat P(\boldsymbol\lambda):=\underbrace{\textstyle\sum_iw_i\log(Mw_i)}_{\widehat H(Q_{\boldsymbol\lambda}|\mathbb P)}
+\textstyle\sum_v\kappa_v\big(\widehat m^v-y^v\big)^2\ \ge\ \tilde J(\boldsymbol\lambda')\quad\forall\boldsymbol\lambda',
$$

and $\mathrm{gap}(\boldsymbol\lambda)=\widehat P(\boldsymbol\lambda)-\tilde J(\boldsymbol\lambda)\ge0$ vanishes at the
unconstrained optimum (note §5.3). With groups, the entropy is relative to the empirical measure with
the start law fixed. For the cone-restricted problem the gap uses the **modified primal** of §2.4.

### 2.3 Feasible sets

**$K=\mathcal B\cap T^N$** (plain and EFM, `dim=2`; note §6.2–6.3). It is built by
`make_b_cone(N, n="auto", m="auto", eps=1e-6)`:

- **Defaults.** $n=\lfloor N/2\rfloor$ and $m=\lfloor(N-1)/2\rfloor$, the largest leading words that fit in
  $\mathcal W_N$. For $N=7$ that gives $n=m=3$ and the leading words `222222` and `2222221`. Either may be
  `None` (absent); `n=None` is forced if $N<2$, and `m=None` if $N<3$.
- **Free words** (unconstrained coefficient):
  - the Gaussian words, $|v|_2\le1$;
  - if $n$: the pure state words `2…2` with $k<2n$ letters;
  - if $m$: the words `w1` ending in the time letter with $|w|_2<2m$;
  - if $n$ and $m$: every word with $|v|_2<2\min(m,n)$.
- **Leading words.** The coefficient is $\le-\varepsilon$ (upper box bound, in units of $\boldsymbol\lambda$).
  $\varepsilon>0$ keeps the mixed $\boldsymbol s$-part legitimate, since it requires $ab>0$.
- **Forced-zero words:** all the others. For $N=7$, $n=m=3$ these are `2222222` and the six words with six
  `2`s and one `1` other than `2222221`, 7 words in total.
- **`project(lam)`.** Zeroes the forced words and the empty word, and clips the leading words at $-\varepsilon$
  from above. It is the Euclidean projection onto the closed convex set $K_\varepsilon$.

**Free cone** (`make_free_cone(N, dim)`, multi-dimensional $Y$; §10). Every non-empty word is free; there
are no leading or forced words. No pathwise bound is available, so finiteness of $Z$ is not guaranteed,
and the optimiser relies on its ESS safeguard (§3.4) and on the closed-loop divergence check (§10.5).

`ConeSpec` (frozen dataclass) has the fields:
- `trunc, dim, n, m, eps`;
- `lead_idx` (`tuple[int]`), `free_mask` and `forced_mask` (`bool[n_sig]`);
- `upper` (`float[n_sig]`): `-eps` on the leads, `+inf` elsewhere;
- `words` (`int[n_sig]`), `time_letter`, `state_letter`.

Its properties are `n_sig`, `lead_mask`, `active_mask`, `active_idx`, `pure_time_mask`, `state_degree`,
`word_class()` and `describe()`.

### 2.4 Exact meaning of the restricted dual

The restriction is not a heuristic. For a leading word,
$\sup_{\lambda\le-\varepsilon}\big(\lambda(y-m)-\lambda^2/(4\kappa)\big)$ is the conjugate of a one-sided
penalty, and forced words carry $\lambda\equiv0$. So $\sup_{K_\varepsilon}\tilde J$ is the exact dual of the
**modified primal**:
- the penalty is dropped on forced-zero words;
- on leading words, with $z=m^v-y^v$, the penalty is $\kappa_vz^2$ if $2\kappa_vz\ge\varepsilon$ and
  $\varepsilon z-\varepsilon^2/(4\kappa_v)$ otherwise. Only an overshoot $z>\varepsilon/(2\kappa_v)$ is penalised
  quadratically.

`DualProblem.primal_cost(lam)` implements this modified penalty (`penalty`, and `penalty_unmodified` for
reference), so the gap is $\ge0$ and $\to0$ at the constrained optimum. The notebooks report which
leading constraints are active. An active constraint means the target asks for heavier top moments than
the cone allows (note §6.5).

---

## 3. Module API — `signature/esig_mfc/esig_mfc.py`

All public functions have type hints and reST docstrings in the style of `sig_control.py`.

### 3.1 Sampling and signatures

```python
def path_signatures(paths, t_grid, trunc, batch_size=10_000) -> np.ndarray
    # paths (M, n_t) (dim = 2) or (M, n_t, d) (dim = 1 + d); time-augment, iisignature.sig in batches,
    # prepend the empty-word row -> (n_sig, M). Translation invariant.

def prepend_start(S, x0, trunc) -> np.ndarray          # exp((0, x0)) (x) S, dim = 2
def brownian_paths(T, n_steps, M, seed) -> (t_grid, W)  # W (M, n_steps + 1), W_0 = 0
def target_paths(kind, T, n_steps, M, seed, **params) -> (t_grid, X)
    # "ou", "double_well", "cir", "w2", "rl_fbm", "stein_stein", "sin" (see the docstring)
def expected_signature(S) -> (mean, se)
def word_weights(kind, S_target, cone, floor=1e-12) -> np.ndarray      # the profile omega
```

`target_paths("ou")` with `sigma=1` keeps the target law absolutely continuous with respect to Wiener
measure, since the OU drift is an admissible control. Its moments are lighter than Brownian ones, so
the leading residuals $\mathbb E_{\mathbb P}[F]-y$ at $\boldsymbol\lambda=0$ are positive: the target is
inside the cone. The same holds for `"rl_fbm"` with $K(0)=1$ and $H<\frac12$ (draft §2.1).

### 3.2 Cone

```python
def make_b_cone(trunc, n="auto", m="auto", eps=1e-6, dim=2, time_letter=1, state_letter=2) -> ConeSpec
def make_free_cone(trunc, dim, time_letter=1) -> ConeSpec
def project(lam, cone) -> jax.Array
def in_cone(lam, cone, tol=0.0) -> bool
```

### 3.3 Dual problem

```python
class DualProblem:
    def __init__(self, S, y, kappa, cone, groups=None)
    # S: (n_sig, M) reference signatures; y: (n_sig,) target (y[0] ignored); kappa: scalar or (n_sig,)
    def tilt(self, lam) -> Tilt              # NamedTuple(logZ, w (M,), m (n_sig,), ess), jitted
    def value(self, lam) -> float            # J~
    def grad(self, lam) -> jax.Array         # zero on forced words and the empty word
    def hessian(self, lam) -> jax.Array      # on cone.active_idx
    def predicted_moments(self, lam)         # y - lam / (2 kappa): m* at the optimum (1 on the empty word)
    def primal_cost(self, lam) -> dict       # entropy, penalty (modified, §2.4), total, penalty_unmodified
    def duality_gap(self, lam) -> float
```

All linear algebra is restricted to the active coordinates (free and lead words). `S` is kept on device as
`float64`, about $8\,n_{\rm sig}M$ bytes (200 MB for $M=10^5$, $N=7$).

### 3.4 Optimiser

```python
@dataclass
class DualResult:
    lam: jax.Array; value: float; gap: float; converged: bool; n_iter: int
    active_leads: tuple[int, ...]          # leading words sitting at -eps
    history: list[dict]                    # per iteration: value, grad_norm, ess_frac, step, gap
    kappa: np.ndarray                      # the word weights (n_sig,)

def optimize_dual(problem, lam0=None, method="newton", max_iter=200, tol=1e-8, step0=1.0, armijo=1e-4,
                  backtrack=0.5, min_ess_frac=1e-3, verbose=False, max_backtracks=60) -> DualResult
def continuation(S, y, cone, kappas, warm_start="best", groups=None, **opt_kwargs) -> list[DualResult]
```

- **Start.** `lam0=None` means `project(0)`, with the leads at $-\varepsilon$.
- **`method="gradient"`.** Projected scaled ascent $\boldsymbol\lambda\leftarrow\Pi_K(\boldsymbol\lambda+t\,2D_\kappa\nabla\tilde J)$.
  With $t=\eta$ this is the damped fixed point $\boldsymbol\lambda\leftarrow(1-\eta)\boldsymbol\lambda+\eta\,2D_\kappa(y-\widehat m)$.
- **`method="newton"`** (default). Projected Newton with a box on the leading coordinates (Bertsekas):
  1. The binding set is $B=\{$leads at $-\varepsilon$ with $\partial_v\tilde J>0\}$.
  2. The direction is $d_F=(-H_{FF})^{-1}g_F$ on $F=\mathrm{active}\setminus B$, with $d_B=0$. Since
     $-H\succeq\frac12D_\kappa^{-1}$, the solve uses a Cholesky factorisation.
  3. Armijo line search on $\Pi_K(\boldsymbol\lambda+td)$.

  Close to the optimum, where the increase of $\tilde J$ is at rounding level, a step is accepted if it
  decreases the projected-gradient norm.
- **Stopping.** The projected-gradient norm in moment units,
  $\|(\boldsymbol\lambda-\Pi_K(\boldsymbol\lambda+2D_\kappa\nabla\tilde J))/(2\kappa)\|_\infty\le$ `tol`. On free words it is
  $|\nabla\tilde J|$.
- **Safeguard.** A step whose ESS fraction falls below `min_ess_frac` is rejected, and the step is halved.
  If no acceptable step exists, the result has `converged=False`.
- **Continuation.** `kappas` holds scalars or arrays, typically $\kappa\,\omega$ for increasing $\kappa$. The
  warm start for $\kappa_{k+1}$ is chosen among three candidates:
  - `"tilt"`: $\boldsymbol\lambda^*_k$, which keeps the Gibbs tilt;
  - `"residual"`: $\boldsymbol\lambda^*_k\kappa_{k+1}/\kappa_k$, which keeps the residual
    $y-m=\boldsymbol\lambda/(2\kappa)$;
  - `"best"` (default): whichever of the two, or $\Pi_K(0)$, has the largest $\tilde J$ with an ESS above the floor.

### 3.5 Optimal trajectories (Part 3)

```python
def control_tensor(lam, trunc, dim=2) -> TensorSequence      # q = lam (empty word 0)
def optimal_policy(lam, sig_brownian_1, T, trunc, mu=None) -> sc.Policy
    # sc.monte_carlo_policy(control_tensor(lam), sig_brownian_1, T, trunc); EFM wrapper if mu (§9.6)
def rollout(lam, T, trunc, n_steps, size, sig_brownian_1, seed, chunk=500, x0=0.0,
            last_sig_only=False, prepend_x0=False, mu=None, sig0=None) -> sc.ControlResult
def resample(problem, lam, paths, n, seed, x0=None, return_index=False)
    # multinomial resampling of the reference paths behind problem.S with the tilt weights: exact samples
    # of Q_lam up to MC error (draft Lemma 1.4). paths (M, n_t) or (M, n_t, d), same order as S.
```

- **`sig_brownian_1`** is an **independent** Brownian signature sample on $[0,1]$ at level $N$, with the
  empty row prepended. Using the optimisation sample would bias the validation.
- **Cost.** `rollout` costs about $2\cdot\text{size}\cdot N_{MC}\cdot n_{sig}$ flops per step.

---

## 4. Numerical defaults

`notebooks/Esig-MFC.py`:

| parameter | value | comment |
|-----------|-------|---------|
| $N$ | 5 | odd, so that both leading words fit |
| grid | 500 steps ($T=1$); data targets 63 days | target, dual sample and resampled paths share it |
| target | per `TARGET` (Part 1 table) | `M_target = 10^5` for simulated targets |
| dual sample | `M = 10^5` reference paths | paths kept for resampling |
| weights | `"uniform"` (switchable to `"inverse_variance"`) | |
| $\kappa$ | continuation `[5, 50, 500, 5000]` | $=\kappa'/2$ of the former `[10, …, 10^4]` |
| cone | $n=m=\lfloor N/2\rfloor$, $\varepsilon=10^{-6}$ | |
| rollout | `GEN_SIZE=2000`, `N_MC=2·10^4`, `MC_STEPS=500`, `GEN_STEPS=100` | |

For `notebooks/Sig-moment-matching.ipynb`, see §7.2.

---

## 5. Error budget and diagnostics to display

- **Target estimation error:** the standard error `y_se` of Part 1, per word. For EFM targets it is a
  batch-means standard error.
- **Dual SAA error:** the ESS and $\widehat Z(\boldsymbol\lambda^*)$ on the optimisation sample against an
  independent reference sample (out-of-sample check).
- **Optimisation:** the ESS fraction along the optimisation, and the gap $\widehat P-\tilde J$ at the optimum.
- **Rollout error:** the Euler step plus the MC error of the policy (`N_MC`). The rollout's expected
  signature should match $y-\frac12D_\kappa^{-1}\boldsymbol\lambda^*$ (the theoretical residual,
  `predicted_moments`), **not** $y$.
- **Value checks (strong duality, draft Thm 1.5):**
  - the energy $\frac12\mathbb E\int\|\alpha\|^2$ equals the entropy $\widehat H$;
  - the policy value at $t=0$ equals $\widehat Z(\boldsymbol\lambda^*)$;
  - the auxiliary cost $\mathbb E[\frac12\int\|\alpha\|^2-\langle\boldsymbol\lambda^*,F\rangle]$ equals $-\widehat Z$.

  The empirical penalty multiplies any bias of $m$ by $\kappa_v$, so at large $\kappa$ it is not informative.

---

## 6. Tests — `tests/test_esig_mfc.py`

`unittest`, `jax_enable_x64`, small sizes, fixed seeds. Tests tagged *(slow)* are skipped unless
`RUN_SLOW=1`. Besides the numbered tests there are `test_target_paths`, `test_rl_fbm_covariance`,
`test_prepend_start` and `test_grouped_initial_point`.

| # | name | what it checks | tolerance |
|---|------|----------------|-----------|
| 1 | `test_cone_bookkeeping` | $N=7$: the leads are `222222` and `2222221`, the forced set is exactly the 7 words of §2.3, and 245 words are free. $N=1$: no leads, everything free. $N=2$: lead `22`, `m=None`. | exact |
| 2 | `test_project` | `project` is idempotent, its output is `in_cone`, it is the identity on cone points, and the forced and empty entries are 0. `make_free_cone(3, 3)` has no leads and no forced words; `make_b_cone(dim=3)` raises. | exact |
| 3 | `test_pathwise_upper_bound` | Prop. 4.3 / note §6.4. For random $\boldsymbol\lambda\in K$ with leads $\le-0.1$, evaluate $\langle\boldsymbol\lambda,\widehat{\mathbb X}\rangle$ on linear paths $(t,ct)$, $c\in[-50,50]$: it is bounded above and $\to-\infty$ as $\lvert c\rvert\to\infty$. Flipping a lead's sign makes it $\to+\infty$. | qualitative |
| 4 | `test_zero_tilt_matches_bm_expectation` | At $\boldsymbol\lambda=0$: $\widehat Z=0$, $w$ is uniform, and $\widehat m$ ≈ `expected_bm_signature(T, N)`. | $\lvert z\rvert<5$ per word |
| 5 | `test_gaussian_closed_forms` | A tilt on word `2` only gives $Z=\lambda^2T/2$ and $m^{2}=\lambda T$. A tilt on `22` gives $Z=-\tfrac12\log(1-\lambda T)$. | MC, 5 s.e. |
| 6 | `test_grad_hessian_autodiff` | `grad` and `hessian` against `jax.grad` / `jax.hessian` of `value` (active coordinates). | rtol 1e-8 |
| 7 | `test_concavity` | $t\mapsto\tilde J(\boldsymbol\lambda+t\boldsymbol d)$ has non-positive second differences. | 1e-10 |
| 8 | `test_weak_duality_saa` | $\widehat P(\boldsymbol\lambda)\ge\tilde J(\boldsymbol\lambda')$ for random cone points. | exact inequality |
| 9 | `test_planted_solution` | Pick $\boldsymbol\lambda_{\rm true}\in K$ (leads $<-\varepsilon$) and set $y:=\widehat m(\boldsymbol\lambda_{\rm true})+\frac12D_\kappa^{-1}\boldsymbol\lambda_{\rm true}$ (scalar and array $\kappa$). Then both methods recover $\boldsymbol\lambda_{\rm true}$ from 0, with gap ≈ 0. | rel 1e-6 / 1e-4 |
| 10 | `test_active_constraint` | Planted problem with a lead whose stationary value is $>-\varepsilon$. The optimiser stops with that lead at $-\varepsilon$ and reports it in `active_leads`; its partial derivative is $\ge0$, and the modified-primal gap is ≈ 0. | 1e-6 |
| 11 | `test_closed_form_mfc_N1` | $N=1$, $y=(T,e)$, scalar $\kappa$. By hand: $\lambda^*=2\kappa e/(1+2\kappa T)$, $\tilde J(\lambda^*)=\kappa e^2/(1+2\kappa T)$, and the optimal control is the constant $\lambda^*$. Check `optimize_dual` and `optimal_policy(...)(i, t, X_sig)` at a few states. | MC, 5 s.e. |
| 12 | `test_policy_value_consistency` | With `sig_brownian_1 = problem.S` ($T=1$), the policy value at $t=0$, $X=\varnothing$ equals $\widehat Z(\boldsymbol\lambda)$. This pins $\boldsymbol q=\boldsymbol\lambda$. | 1e-10 |
| 13 | `test_resample_moments` | The mean signature of the resampled paths ≈ $\widehat m(\boldsymbol\lambda)$. | 5 s.e. |
| 14 | *(slow)* `test_end_to_end_ou_small` | $N=3$, OU target. The rollout's mean signature ≈ $y-\frac12D_\kappa^{-1}\boldsymbol\lambda^*$, and energy + penalty ≈ $\tilde J(\boldsymbol\lambda^*)$. | 5 s.e. / 5 % |

Tests 9–12 are the core correctness checks:
- 9–10 validate the optimiser exactly on the SAA problem;
- 11 validates the theory, including the Boué–Dupuis log and the sign;
- 12 validates the interface to `sig_control`.

---

## 7. Notebooks

### 7.1 `notebooks/Esig-MFC.py`

Percent format: `# %% [markdown]` for text cells and `# %%` for code cells. The header recalls the draft's
problem and the dictionary to the former convention: its run notes quote the penalty level as
$\kappa'=2\kappa$. Cell 0 contains the imports, `jax_enable_x64`, the parameter block and the seeds.

- **Part 1 — Target.** Target paths, $y$ and `y_se`, the weight profile, the cone, and the leading residuals
  at $\boldsymbol\lambda=0$. Their sign predicts whether the target is inside the cone.
- **Part 2 — Dual optimisation for $\boldsymbol\lambda^*$.** The reference sample, then `continuation` over
  `[k * weights for k in KAPPAS]`. Per $\kappa$ it plots $\tilde J$, the projected-gradient norm, the ESS
  and the gap. It also shows $\boldsymbol\lambda^*$ as bars coloured by class, and an out-of-sample check.
- **Part 3 — Optimal trajectories at $\boldsymbol\lambda^*$:**
  - the closed loop `rollout(final.lam, ...)`, with a divergence count;
  - the paths, and the feedback against the state;
  - resampling;
  - the value checks of §5.
- **Part 4 — Validation:**
  - laws (paths, marginals, std);
  - increments, and autocorrelation of the process and of the increments;
  - expected-signature bars per level;
  - a summary.

### 7.2 `notebooks/Sig-moment-matching.ipynb`

The three examples of the draft. Each example is one pipeline function (`run_volterra`, `run_cir_efm`,
`run_vol`) that returns a `Run` dataclass. The figure functions take a `Run`, so no global state is
shared:
- `plot_target`, `plot_dual`, `plot_lambda`, `plot_paths_feedback`, `print_value_checks`;
- `plot_laws`, `plot_increments`, `plot_autocorrelation` (including squared increments);
- `plot_expected_signature`, `print_summary`.

These are the figures of `Esig-MFC.py`. A last cell compares the three runs. `SIZE = "small"` runs
in about a minute; `"full"` uses the sizes of §4 and saves PDFs under `images/sig-moment-matching`.

| example | target | setting | $\kappa$ |
|---|---|---|---|
| §2.1 Gaussian Volterra | RL fBM, $K(u)=\eta(u+\delta)^{H-1/2}$, $H=0.1$, $\delta=0.1$, $\eta=\delta^{1/2-H}$ ($K(0)=1$) | $N=5$, $\mathcal B$ cone, uniform weights | 5 … 5000 |
| §2.2 EFM | stationary CIR $a=2$, $b=1$, $\sigma=0.5$ (Feller ratio 16), matched as $(V-b)/(\sigma\sqrt b)$ | $\boldsymbol\mu=(2,1)$, $\mu_1=1<a$; 200/400 stationary starts | 5 … 5000 |
| §2.3 volatility model | SPX and VIX, 386 windows of 63 days | $N=3$, free cone, uniform weights, §10 | 10 … $10^5$ |

**Reduced-size results** (`SIZE="small"`: $M=2\cdot10^4$ and 300 generated paths). No generated path
diverged, and the out-of-sample ESS equals the in-sample one.
- **Volterra:** ESS 59%, and the lead `22221` is active at $\kappa=5000$. Energy is 0.371 ± 0.013 against
  an entropy of 0.370. Std $X_T$ is 0.556 for the target and 0.562 generated.
- **CIR:**
  - The target is inside the cone (positive leading residuals), and `22221` becomes active at
    $\kappa=5000$. ESS is 82%, and energy is 0.131 ± 0.007 against an entropy of 0.134.
  - The feedback converges onto $(\mu_1-a)Y_t$ by mid-window.
- **SPX/VIX:** ESS 94%, energy 0.045 ± 0.003 against an entropy of 0.041. The matched words' $|z|$ has
  median 0.56 and max 1.8.

---

## 8. Out of scope / follow-ups

- An exact $Z$ and $\nabla Z$ via the signature Riccati equation, instead of SAA.
- `riccati_policy` / `simulate_with_recentering` as an alternative to the MC feedback.
- $\sigma\neq1$ in the controlled dynamics of the plain case (requires `scaling` in `monte_carlo_policy`
  and a matching dual sample).
- EFM (§9) beyond $\mu_0=2\mu_1$. General rates need the future sample $\widehat{\mathbb W}^{\boldsymbol\mu}_{0,s}$ for
  every remaining horizon $s$ (§9.6).
- EFM stationarity inside the window (§9.8). Candidates:
  - penalise $\mathbb E[\widehat{\mathbb Y}^{\boldsymbol\mu}_t]-y$ at several times, or on average over $t$;
  - roll the generator over consecutive windows.
- An analogue of the class $\mathcal B$ for `dim > 2`, in particular for the volatility model, where
  $\mathbb E[e^{cY^2_T}]=\infty$ for every $c>0$ (§10.5).
- **`tensor_product.tensor_prod` skips small coefficients.** It drops the coefficients of its right factor
  that are `jnp.allclose(·, 0)`, i.e. $\le10^{-8}$: an approximation visible at relative $10^{-7}$ on
  small increments. `vol_model` uses its own exact dense product (`tensor_mul`). A fix in the core
  (an exact zero test) would change other results at that level.

---

## 9. EFM extension (draft §2.2)

**Theory:** the EFM note. Every function below takes `mu=None`, and with `mu=None` it is exactly the code
of §1–§7.

### 9.1 Setting and notation

- **Rates.** $\boldsymbol\mu=(\mu_0,\mu_1)$: $\mu_0$ for time (code letter `1`, channel `0` of `efm_signature`) and
  $\mu_1$ for the state (code letter `2`, channel `1`). Code: `mu = (mu0, mu1)`. For a word $v$,
  $\mu^v:=\sum_j\mu_{v_j}$ and $(\mathcal D^{\boldsymbol\mu}_hA)^v=e^{-\mu^vh}A^v$ (`operators.D`).
- **Restriction.** $\mu_1>0$ and $\mu_0=2\mu_1$, i.e. $\boldsymbol\mu=\mu_1(2,1)$. The state rate $\mu_1$, the
  mean reversion of the output, is free; only the time rate is tied to it (§9.6). The code checks this
  restriction and raises otherwise.
- **Effective time.** $\tau(h):=(1-e^{-\mu_0h})/\mu_0=(1-e^{-2\mu_1h})/(2\mu_1)$, the variance of
  $\int_0^he^{-\mu_1(h-s)}dW_s$ (`effective_time`).
- **EFM signature.** $\widehat{\mathbb Y}^{\boldsymbol\mu}_{s,t}=\mathrm{Sig}_{[s,t]}\big(u\mapsto\int_s^ue^{-\boldsymbol\mu(t-r)}\odot d\widehat X_r\big)$,
  with Chen's identity $\widehat{\mathbb Y}^{\boldsymbol\mu}_{s,u}=\mathcal D^{\boldsymbol\mu}_{u-t}\widehat{\mathbb Y}^{\boldsymbol\mu}_{s,t}\otimes\widehat{\mathbb Y}^{\boldsymbol\mu}_{t,u}$.
- **Driving and observed processes.** The control acts on the driving process $dX=\alpha\,dt+dW$. The
  **observed output** is the first state level,
  $$Y_t=\int_{-\infty}^te^{-\mu_1(t-s)}dX_s,\qquad dY_t=-\mu_1Y_tdt+dX_t .$$
  In all EFM targets the data is a path of $Y$, and $X$ is never observed.
- **Initial state.** $A:=\widehat{\mathbb Y}^{\boldsymbol\mu}_{-\infty,0}$ is drawn from the **stationary law** of the
  target. It is independent of the future noise and cannot be controlled.

### 9.2 Problem and dual

$$
F(X)=\mathcal D^{\boldsymbol\mu}_TA\otimes\widehat{\mathbb Y}^{\boldsymbol\mu}_{0,T},\qquad
\tilde J(\boldsymbol\lambda)=-\mathbb E_A\Big[\log\mathbb E\big[e^{\langle\boldsymbol\lambda,\,\mathcal D^{\boldsymbol\mu}_TA\otimes\widehat{\mathbb W}^{\boldsymbol\mu}_{0,T}\rangle}\big]\Big]
+\langle\boldsymbol\lambda,y\rangle-\tfrac14\boldsymbol\lambda^\top D_\kappa^{-1}\boldsymbol\lambda,
$$

where $y=\mathbb E[\widehat{\mathbb Y}^{\boldsymbol\mu}_{-\infty,0}]$ is the stationary expected EFM signature (§9.4). The start is
fixed under the Gibbs principle (`groups`). The SAA (§2.2), the grouped tilt, the modified primal (§2.4)
and the optimiser (§3.4) are **unchanged**; only the sample `S` changes (§9.5).

**Why not condition on $\mathcal F_0$.** A problem conditioned on a fixed start $A$, with one
$\boldsymbol\lambda^*(A)$ per start, was considered and rejected. Conditionally on $A$, the data does not satisfy
$\mathbb E[\widehat{\mathbb Y}^{\boldsymbol\mu}_T\mid A]=y$ unless $T$ is several mixing times. Matching the stationary
target **on average over stationary starts** is consistent with the data at any $T$.

**The cone is unchanged.** $\mathcal D_TA\otimes\widehat{\mathbb Y}^{\boldsymbol\mu}_{0,T}$ is the ordinary signature of a path
whose time coordinate spans an interval of length $\le1/\mu_0$. Prop. 4.3 of the Laplace paper therefore
applies pathwise, so $K=\mathcal B\cap T^N$ and `make_b_cone` carry over. The pure-time words are still
deterministic, with stationary value $\mu_0^{-k}/k!$.

**Energy.** The control cost is not discounted, so the energy = entropy check is unchanged.

### 9.3 Discretisation: the innovation convention

Every EFM signature (target, dual sample, rollout) uses the **same** discrete scheme, that of
`efm_signature`:

$$
\mathbb y_k=\mathcal D_{h_k}\mathbb y_{k-1}\otimes\exp^{\otimes}(\xi_k),\qquad\xi_k=c(h_k)\odot\Delta_k,\qquad
c_i(h)=\frac{1-e^{-\mu_ih}}{\mu_ih}\ \ (c_i=1\text{ if }\mu_ih=0).
$$

| observed path | $\xi^0_k$ (time) | $\xi^1_k$ (state) |
|---|---|---|
| driving $X$ (dual sample, rollout) | $\tau(h_k)$ | $c_1(h_k)\,(X_{t_k}-X_{t_{k-1}})$ |
| output $Y$ (all EFM targets) | $\tau(h_k)$ | $Y_{t_k}-e^{-\mu_1h_k}Y_{t_{k-1}}$ (the **innovation**) |

The innovation is the exact discounted increment $\int_{t_{k-1}}^{t_k}e^{-\mu_1(t_k-s)}dX_s$, so level 1 is
exact. Feeding the plain increments $Y_{t_k}-Y_{t_{k-1}}$ drops a drift $\mu_1hY_{t_{k-1}}$ per step. On an
OU path ($\mu_1=1$, $h=0.01$, 5000 steps), the maximum level-1 error is 1.24 with increments and $10^{-14}$
with innovations.

**`efm_signature` conventions.** `x` holds the $\xi_k$. The flat output excludes level 0, and at
$\boldsymbol\mu=0$ it equals `iisignature` to $3\cdot10^{-14}$.

**Burn-in.** A stream started at $\varnothing$ forgets that start like $e^{-\mu_1t}$. Discard a burn-in
$B\ge5/\mu_1$.

### 9.4 Target: ergodic mean and stationary starts

- **Stream.** `S_stream = efm_signatures(Y, t_grid, N, mu, observed="efm", stream=True, keep_idx=...)`,
  of shape `(n_sig, M, n_keep)`.
- **Target.** $y$ is the mean of the stream after the burn-in (`ergodic_mean`), with a batch-means
  standard error. Blocks are $\gg1/\mu_1$ (one block per path for simulated paths). The i.i.d. standard
  error is wrong for a single autocorrelated stream.
- **Starts.** `N_STARTS` stationary states $A_g$. For data, one every `START_STEP` days. For simulated
  targets, the state at $t=0$ of `N_STARTS` paths. Groups need $\gtrsim100$ dual paths each, because
  $\log\widehat Z_g$ has a bias of about $\mathrm{Var}/(2n_g)$.
- **Target windows** (validation only): $Y$ on $[s_g,s_g+T]$ (data) or on $[0,T]$ (simulated). Their
  EFM signatures at the window end are stationary samples.

### 9.5 Dual sample

Simulate $M_{\rm dual}$ **real** Brownian driving paths, compute `efm_signatures(W, t_grid, N, mu)`, and
prepend each column with its start: `prepend_signature(S, A[:, g(i)], T, mu, N)` $=\mathcal D_TA_{g(i)}\otimes S_i$,
with `groups = g`. Real paths keep the path↔signature correspondence that `resample` needs.

**Closed-form reference** (the Part 1 leading residuals): by independence and DDS,
$\mathbb E[\mathcal D_TA\otimes\widehat{\mathbb W}^{\boldsymbol\mu}_{0,T}]=(\frac1G\sum_g\mathcal D_TA_g)\otimes$
`expected_bm_signature(τ(T))` (`expected_brownian_efm_signature`).

### 9.6 Optimal control

From the EFM note, with terminal tensor $\boldsymbol q=\boldsymbol\lambda$:

$$
h_t=\mathbb E\Big[e^{\langle\boldsymbol\lambda,\,\mathcal D_{T-t}\widehat{\mathbb Y}^{\boldsymbol\mu}_t\otimes\widehat{\mathbb W}^{\boldsymbol\mu}_{t,T}\rangle}\Big],\qquad
\alpha^*_t=\frac{\mathbb E\Big[e^{\langle\boldsymbol\lambda,\,\mathcal D_{T-t}\widehat{\mathbb Y}^{\boldsymbol\mu}_t\otimes\widehat{\mathbb W}^{\boldsymbol\mu}_{t,T}\rangle}
\langle\boldsymbol\lambda,\,\mathcal D_{T-t}(\widehat{\mathbb Y}^{\boldsymbol\mu}_t\otimes\mathbf 2)\otimes\widehat{\mathbb W}^{\boldsymbol\mu}_{t,T}\rangle\Big]}{h_t}.
$$

**DDS.** Under $\mu_0=2\mu_1$, $\widehat{\mathbb W}^{\boldsymbol\mu}_{t,T}\overset d=\mathrm{dilation}(\widehat{\mathbb W}_{0,1},(\tau,\sqrt\tau))$ with
$\tau=\tau(T-t)$. The standard sample `sig_brownian_1` is therefore unchanged.

**Implementation: a wrapper around `sc.monte_carlo_policy`, with `scaling=(τ, √τ)`.**

```
policy(i, t, Y_sig):  alpha, value, extra = base(i, t, D(Y_sig, T - t, mu))
                      return exp(-mu1 * (T - t)) * alpha, value, extra
```

The factor $e^{-\mu_1(T-t)}$ comes from the discounted inserted letter $\mathbf 2$.

**Rollout.** `sc.simulate(..., mu=mu, sig0=A[:, g])` uses the update of §9.3 with the driving increment.
The output is $Y_{t_k}=e^{-\mu_1h}Y_{t_{k-1}}+c_1(h)\Delta X_k$ (`efm_level1`).

**Driving-level convention.** Every driving path starts at the level-1 state of its start,
`X[:, 0] = A_g^{2}` $=Y_0$, for the dual paths and for the rollout (`x0 = A[2, g]`). `efm_level1` takes
`y0 = X[:, 0]` by default.

**Resampling.** `resample` is unchanged. Map its paths to $Y$ with `efm_level1(paths, t_grid, mu1)`.

### 9.7 API

`signature/esig_mfc/esig_mfc.py`:

```python
def efm_signatures(paths, t_grid, trunc, mu=None, observed="driving", stream=False, keep_idx=None,
                   batch_size=None) -> np.ndarray       # (n_sig, M) or (n_sig, M, n_keep); mu=None: path_signatures
def prepend_signature(S, A, T, mu, trunc) -> np.ndarray   # D_T A (x) S; mu=None with exp(x0 e_2): prepend_start
def ergodic_mean(S_stream, burn_in=0, block=None) -> (mean, se)
def efm_level1(X, t_grid, mu1, y0=None) -> np.ndarray     # observed output Y from driving paths X
def effective_time(h, mu0) -> np.ndarray                   # tau(h)
def efm_increments(paths, t_grid, mu, observed) -> np.ndarray
def discount_factors(T, mu, trunc) -> np.ndarray           # exp(-mu^v T)
def expected_brownian_efm_signature(T, trunc, mu=None, A=None) -> np.ndarray
def optimal_policy(lam, sig_brownian_1, T, trunc, mu=None) -> sc.Policy
def rollout(..., mu=None, sig0=None)                       # sig0 and prepend_x0 are mutually exclusive
```

`signature/sig_control.py`: `simulate(..., sig0=None, mu=None)` applies
`X_sig = tensor_prod(D(X_sig, dt, mu), inc_sig)`. `_increment_signature` computes $c_i$ per letter, which
is finite for $\boldsymbol\mu=(\mu_0,0)$.

### 9.8 Notebook (`Esig-MFC.py`)

- **Switch.** `EFM = True | False`. A target opts in with `mu1` in its `TARGETS` entry; then
  `MU = (2 * mu1, mu1)`, otherwise `MU = None` (classical).
  - EFM targets: `"ou"` ($\mu_1=1$), `"log_vix"` ($\mu_1=1.7$ per year), `"spx"` ($\mu_1=1$), `"log_rv"`
    ($\mu_1=3$ per year).
- **OU and the cone.** The uncontrolled output is an OU with rate $\mu_1$, variance $1/(2\mu_1)$ and mean $0$.
  With $\mu_1=\theta=5$ the target (mean $0.5$) is outside the cone ($y^{2222}=1.0\cdot10^{-2}$ against
  $1.25\cdot10^{-3}$); $\mu_1=1$ puts it inside. The driving drift is $(\mu_1-\theta)Y+\theta m$.
- **Parameters.** `BURN_MIXING` and `BLOCK_MIXING` (in units of $1/\mu_1$), `START_STEP`, `N_STARTS`,
  `M_STREAM`, `KEEP_EVERY`, `CENTER`.
- **Observed series.** A data target is the **full** daily series of the log level, centred at its mean
  when `CENTER` (default for data). An uncentred log-VIX is outside the cone: $y^{2222}=3.26$ against 0.75,
  ESS 1%, and every generated path diverged.
- **Parts 1–4** follow §7.1 on the output $Y$. The rollout is `rollout(..., mu=MU, sig0=A[:, g], x0=A[2, g])`,
  and paths are mapped with `efm_level1`. Figure file names carry an `_efm{mu1}` tag.
- **Caveat (`"spx"`).** $\log S$ trends, so its EFM stream is not stationary. Keep it as an experiment.
- **Reduced-size runs** ($M_{\rm dual}=3\cdot10^4$, 300 generated paths, $N_{MC}=5000$, $N=5$,
  $\kappa'\le10^4$, i.e. $\kappa\le5000$). No path diverged.

  | target | leads | ESS | energy vs entropy | std $Y_T-Y_0$: target / generated / reference |
  |---|---|---|---|---|
  | OU ($\mu_1=1$) | inactive | 43% | 0.661 ± 0.026 vs 0.670 | 0.443 / 0.431 / 0.692 |
  | log-VIX (centred) | inactive | 84% | 0.112 ± 0.007 vs 0.113 | 0.308 / 0.330 / 0.432 |
  | log-RV (centred) | inactive | 70% | 0.273 ± 0.016 vs 0.267 | 0.202 / 0.254 / 0.377 |

- **The law inside the window is not stationary.** Only the terminal EFM signature is matched, and the
  control scales like $e^{-\mu_1(T-t)}$. For OU, the std of $Y_t$ matches at $T$ (0.32) but reaches about
  0.43 at $t\approx0.3T$ (follow-up, §8).

### 9.9 Tests

| # | name | what it checks | tolerance |
|---|------|----------------|-----------|
| 15 | `test_efm_lam0_reduces` | `efm_signatures(mu=None)` = `path_signatures`; `prepend_signature(exp(x0 e_2), mu=None)` = `prepend_start`; `simulate(mu=None)` unchanged. | 1e-12 |
| 16 | `test_efm_innovations_level1` | `observed="efm"` stream: the level-1 state is $Y_t$, and level-1 time is $(1-e^{-\mu_0t})/\mu_0$. | 1e-12 |
| 17 | `test_efm_chen` | Zero-control `simulate(mu)` from `sig0=A` against `prepend_signature(efm_signatures(...), A)`; $\mathcal D_TA\otimes S$ = `efm_signature(..., initial=A)`. | 1e-12 |
| 18 | `test_increment_signature_zero_rate` | $\boldsymbol\mu=(1,0)$: finite, and equal to `efm_signature`. | 1e-12 |
| 19 | `test_efm_dds` | MC mean against the exact discrete mean; discrete against `expected_bm_signature(τ(T))` within $O(h)$; closed form against `expected_bm_fm_signature`. | 5 s.e. / $2h$ / 1e-6 |
| 20 | `test_efm_ergodic_mean` | OU stream: `ergodic_mean` against the exact discrete stationary mean; within-path blocks against one block per path. | 5 s.e. / 5 % |
| 21 | `test_efm_closed_form_N1` | $N=1$, one start $A$, $y^{2}=e$, $e'=e-e^{-\mu_1T}A^{2}$, $\tau=\tau(T)$. Then $\lambda^*=2\kappa e'/(1+2\kappa\tau)$, $\tilde J=\kappa e'^2/(1+2\kappa\tau)$ and $\alpha^*_t=\lambda^*e^{-\mu_1(T-t)}$. Checks `optimize_dual` and the wrapper policy. | MC, 5 s.e. |
| 22 | `test_efm_policy_value_consistency` | With $S$ built by DDS from `sig_brownian_1`, the policy value at $t=0$, `Y_sig = A`, equals $\widehat Z(\boldsymbol\lambda)$. | 1e-10 |
| 23 | `test_efm_grouped_reference` | Random starts with `groups`: $\widehat m(0)$ ≈ the exact discrete mean prepended with $\bar A$. | 5 s.e. |
| 23b | `test_efm_rollout_resample_conventions` | The rollout starts at $A$, and its level-1 row equals `efm_level1(gen.X)`; resampled paths keep $Y_0=A^{2}$; `sig0` with `prepend_x0` raises. | 1e-12 |
| 24 | *(slow)* `test_end_to_end_efm_ou` | (a) $\theta=\mu_1$, mean 0: $\boldsymbol\lambda^*\approx0$ and $\alpha^*\approx0$. (b) $\theta\ne\mu_1$: the rollout mean ≈ $y-\frac12D_\kappa^{-1}\boldsymbol\lambda^*$, and energy ≈ entropy. | 5 s.e. / 5 % |

---

## 10. Volatility model (draft §2.3) — `signature/esig_mfc/vol_model.py`

### 10.1 Setting

The driving process is $X=(X^1,X^2)$, a 2-D Brownian motion under $\mathbb P$. The target is
$Y=(Y^1,Y^2)=(\log S,\int\sigma^2)$, with code letters `1` = time, `2` = $Y^1$ and `3` = $Y^2$:

$$
dY^1=-\tfrac12\sigma_t^2dt+\sigma_t(\rho\,dX^1+\bar\rho\,dX^2),\qquad dY^2=\sigma_t^2dt,\qquad
\sigma_t=e^{\nu X^2_t},\quad\bar\rho=\sqrt{1-\rho^2}.
$$

- **Random initial level.** $\sigma_0=e^{\nu X^2_0}$ is random and $\mathcal F_0$-measurable: the feedback needs
  $\sigma_t$, i.e. the level of $X^2$. The code writes paths with $X_0=0$ and the factor $\sigma_0$. On
  data, $\sigma_0$ is the observed volatility at each window start. The control cannot change its law, so
  the dual uses `groups` (one per start), and the rollout starts from the same $\sigma_0$.
- **Leverage.** The spot–vol correlation is $\operatorname{sign}(\nu)\bar\rho$, a quadratic covariation that the
  drift cannot change. The negative leverage of equity data therefore needs $\nu<0$.
- **Matched functional.** $F=\widehat{\mathbb Y}_T$ with `dim=3`, on the free cone (§2.3).

### 10.2 Feedback (draft Lemma 1.4, Prop. 2.2)

$$
\alpha^{*,i}_t=\frac{\mathbb E[e^{\langle\boldsymbol\lambda,F\rangle}\langle\boldsymbol\lambda,D^i_tF\rangle\mid\mathcal F_t]}{\mathbb E[e^{\langle\boldsymbol\lambda,F\rangle}\mid\mathcal F_t]},\qquad
\begin{aligned}
D^1_tF&=\widehat{\mathbb Y}_t\otimes(\rho\sigma_t\,\mathbf 2)\otimes\widehat{\mathbb Y}_{t,T},\\
D^2_tF&=\widehat{\mathbb Y}_t\otimes(\bar\rho\sigma_t\,\mathbf 2)\otimes\widehat{\mathbb Y}_{t,T}+\nu\,\widehat{\mathbb Y}_t\otimes\Psi(\widehat{\mathbb Y}_{t,T}),
\end{aligned}
$$

with $\Psi=\Psi^2_2-\tfrac12\Psi^3_2+2\Psi^3_3$ in code letters. In draft letters this is
$\Psi^1_1-\frac12\Psi^2_1+2\Psi^2_2$, where $\Psi^{j}_{i}$ is `operators.Psi(ts, j, i)` (`switching_operator`).

**Future sample.** Given $\mathcal F_t$, with $s_u=e^{\nu(X^2_u-X^2_t)}$, $U^1=\int s\,dB'$
($B'=\rho X^1+\bar\rho X^2$) and $U^2=\int s^2du$:

$$
(t,Y^1,Y^2)_{t,\cdot}=M\operatorname{diag}(1,\sigma_t,\sigma_t^2)(u,U^1,U^2)_{0,\cdot},\qquad
M=\begin{pmatrix}1&0&0\\0&1&-\frac12\\0&0&1\end{pmatrix},
$$

so $\widehat{\mathbb Y}_{t,T}=M^{\otimes}\,\mathrm{dil}_{\sigma_t}\,\mathrm{Sig}(U)_{0,T-t}$. This identity is exact on the
discrete grid. $U$ does not depend on $\sigma_t$, but it is not self-similar, so `base_signature_trajectory`
streams $\mathrm{Sig}(U)_{0,t_k}$ along the rollout grid once ($N_{MC}$ paths), and the policy slices it at
the remaining horizon.

**Pairings.** With $\boldsymbol q={}_{\widehat{\mathbb Y}_t}|\boldsymbol\lambda$ (the shift by the current signature), the three
pairings are $\langle\boldsymbol q,\cdot\rangle$, $\langle\boldsymbol q|^{\mathbf 2},\cdot\rangle$ and $\langle\Psi^\top\boldsymbol q,\cdot\rangle$.
They are evaluated as $\langle\sigma_t^{\deg}\odot(M^{\otimes})^\top c,\mathrm{Sig}(U)\rangle$, with
$\deg=\#\mathbf 2+2\#\mathbf 3$. The adjoints are precomputed matrices, so each step costs one
`(3, size, N_MC)` contraction. The policy returns:
- value $=\log\mathrm{mean}\,e^{\langle\boldsymbol q,\cdot\rangle}$, which equals $\widehat Z$ at $t=0$;
- $\alpha^1=\rho\sigma_tE_w[\langle\boldsymbol q|^{\mathbf 2},\cdot\rangle]$;
- $\alpha^2=\bar\rho\sigma_tE_w[\cdot]+\nu E_w[\langle\Psi^\top\boldsymbol q,\cdot\rangle]$.

### 10.3 API

```python
DIM = 3; TIME, LOG_PRICE, INT_VAR = 1, 2, 3
DIM_LOG_VOL = 4; LOG_VOL = 4                              # optional log-vol letter Z = Z_0 + nu X^2
@dataclass(frozen=True) class VolModel: nu, rho          # properties rhobar, leverage
def brownian_increments(T, n_steps, M, seed) -> (t_grid, dW (M, n, 2))
def vol_paths(dX, t_grid, sigma0, model) -> (Y (M, n_t, 2), sigma (M, n_t))   # Euler, left point
def reference_paths(model, sigma0, T, n_steps, M, seed) -> (t_grid, X, Y, sigma)
def trailing_vol(daily_var, h, lookback) -> np.ndarray    # sqrt(mean of the last `lookback` daily variances / h)
def data_windows(close, vix, window, step, h, vol_scale=1.0, variance="vix", rv=None, vol=None,
                 return_starts=False) -> (t_grid, Y, sigma[, starts])
    # sigma = vol if given, else vol_scale VIX/100; windows start where sigma is defined;
    # Y^2 = int sigma^2 ("vix"), sum (d log S)^2 ("returns"),
    # or sum of the given daily realized variance rv ("rv", e.g. Oxford-Man rv5)
def variance_ratio(close, vix, h) -> float                # realized / implied variance
def psi_matrix(trunc, upper, lower, dim=3) -> np.ndarray  # matrix of operators.Psi (cached)
def letter_map_matrix(L, trunc) -> np.ndarray             # L^(x), block-diagonal Kronecker powers
BASE_MAP, BASE_MAP_LOG_VOL; def base_map(dim)
def dilation_degree(trunc, dim=3); def switching_operator(trunc, dim=3)
def tensor_mul(a, b, trunc, dim=3); def segment_signature(inc, trunc, dim=3)   # exact dense Chen products
def malliavin_derivative(Y_t, Y_tT, sigma_t, model, trunc) -> (D1, D2)          # Prop. 2.2, one path; dim from len
def base_signature_trajectory(model, T, n_steps, trunc, N_MC, seed, log_vol=False) -> (n_steps + 1, n_sig, N_MC)
def vol_policy(lam, model, base_traj, T, trunc) -> policy(i, t, Y_sig, sigma) -> (alpha (size, 2), value)
def vol_rollout(lam, model, base_traj, T, trunc, sigma0, size, seed, chunk=250, policy=None, z0=None) -> VolRollout
    # VolRollout(t_grid, X, Y, sigma, control, value, sig, Z); property energy
def vol_rollout_chain(lam, model, base_traj, T, trunc, sigma0, n_windows, size, seed, chunk=250, z0=None)
    -> (t, logS, sigma)
    # window k+1 starts from sigma_T (and Z_T) of window k (seed + k), log S carried over
def initial_jump(z0, trunc) -> (n_sig, M)                 # exp(z0 e_4), the signature of the jump 0 -> z0
def signatures(Y, t_grid, trunc, z=None) -> (n_sig, M)    # with z: initial_jump(z[:, 0]) (x) Sig(t, Y, z)
```

**Log-vol letter.** With `dim = 4` (inferred from `len(lam)`: 85 words at $N=3$, 341 at $N=4$) the matched
functional is $e^{Z_0 e_4}\otimes\mathrm{Sig}(t,Y,Z)_{0,T}$, with $Z_t=Z_0+\nu X^2_t$; on data
$Z=\log v-\theta$, $\theta$ the mean of $\log v$, with $v=\mathrm{VIX}$ (notebook `log_vol="vix"`) or $v=\sigma$,
the trailing realized vol (`"rv"`). The model has $Z_t-Z_0=\log(\sigma_t/\sigma_0)$, so with `"vix"` the ratio
$\mathrm{VIX}/\sigma$ is frozen at $t_0$; `"rv"` is consistent, and pairs with `nu_calibration="rv_window"`
($|\nu|=\operatorname{std}\log(\sigma_{t_0+T}/\sigma_{t_0})/\sqrt T\approx1.0$) and $\kappa\le10^3$. The initial jump puts the vol level into the
statistic, so the feedback depends on it (mean reversion). The $\sigma$ dynamics are unchanged, so
$D^1$ is unchanged and $D^2$ gains $\nu\,Y_t\otimes4\otimes Y_{t,T}$. In the future path letter 4 is $\nu B$,
with dilation degree 0. `vol_rollout` requires `z0` exactly when `dim = 4`.

The rollout tracks $\sigma$ explicitly, since it is not a function of a truncated signature. It updates the
signature with `tensor_mul` (§8, `tensor_prod` caveat).

### 10.4 Calibration on SPX/VIX (`Sig-moment-matching.ipynb`)

The SPX and VIX closes are aligned on their common dates: 8156 days, 1990-01-02 to 2022-05-13. The window
is 63 days with step 21, giving 386 windows and $T=0.25$.

| quantity | value | rule |
|---|---|---|
| $c$ in $\sigma=c\,\mathrm{VIX}/100$ | 0.861 | $\sqrt{\text{realized}/\text{implied}}$ ($=\sqrt{0.741}$): the model has $\langle Y^1\rangle=Y^2$ pathwise |
| $\bar\rho$, $\rho$ | 0.710, 0.704 | $\bar\rho=\lvert\operatorname{corr}(d\log S,d\log\mathrm{VIX})\rvert$ |
| $\nu$ (`nu_calibration="window"`) | $-0.578$ | $-\operatorname{std}\log(\mathrm{VIX}_{t_0+T}/\mathrm{VIX}_{t_0})/\sqrt T$ |
| $\nu$ (`"daily"`) | $-1.071$ | $-$ annualised daily vol of $\log\mathrm{VIX}$ |

The VIX mean-reverts, and $e^{\nu X^2}$ does not. With the daily $\nu$, the generated window dispersion
std $\log(\sigma_T/\sigma_0)$ is 0.49 against 0.29 in the data; the matched signature sees $\sigma$ only
through $Y^2$, so the control does not correct it. With the window $\nu$ it is 0.28 against 0.29, and the
daily vol of $\log\sigma$ is about half the data's.

### 10.5 Findings

- **Weights.** Uniform weights work, because the moments in $Y^2$ are tiny ($Y^2_T\approx0.01$).
  $\boldsymbol\lambda^*$ stays small on those words, and its largest coefficients (`3`, `22`, `23`) are negative.
  With `"inverse_variance"`, $\kappa_v\sim10^{10}$ on the words in $Y^2$ and $\lambda\sim10^5$ there. These
  coefficients scale like $\sigma_0^6$, the Monte-Carlo policy value at $t=0$ is 6.4 against $\widehat Z=0.53$, and
  the closed loop diverges.
- **Penalty level.** With uniform weights the closed loop is stable up to $\kappa=10^5$. At $\kappa=10^6$,
  0.3% of the paths diverge.
- **Truncation.** $N=4$ gives the same result as $N=3$ at uniform weights (level-4 moments are
  $O(10^{-5})$), so $N=3$ is the default.
- **Finiteness of $Z$.** $\mathbb E[e^{cY^2_T}]=\infty$ for every $c>0$ (lognormal), so $Z$ is finite only on the
  sample. An analogue of $\mathcal B$ is a follow-up (§8).
- **Small-run results** ($\kappa=10^5$, window $\nu$):
  - std $Y^1_T$ is 0.076 for the target, 0.081 generated, 0.078 resampled and 0.094 for the reference;
  - mean $Y^2_T$ is 0.0082 for the target and 0.0087 generated;
  - the pooled daily leverage is $-0.71$ for the target and $-0.65$ generated;
  - energy is 0.045 against an entropy of 0.041, and the policy value is 0.0106 against $\widehat Z=0.0109$.

### 10.6 Tests

| # | name | what it checks | tolerance |
|---|------|----------------|-----------|
| 25 | `test_psi_and_letter_maps` | `psi_matrix` (from `operators.Psi`) against a brute-force enumeration of Def. 2.1; adjoint $\Psi^{lo}_{up}=(\Psi^{up}_{lo})^\top$; $\mathrm{Sig}(Lx)=L^{\otimes}\mathrm{Sig}(x)$. | exact / 1e-10 |
| 26 | `test_base_trajectory_is_linear_image` | $\mathrm{Sig}(t,Y)_{0,t_k}=M^{\otimes}\mathrm{dil}_c\,\mathrm{Sig}(U)_{0,t_k}$ on the same noise, at several $k$. | 1e-9 |
| 27 | `test_malliavin_switching_part_exact` | Scaling $\sigma_j$ by $e^{\nu\epsilon}$ for $j>k$: $\frac{d}{d\epsilon}\langle\boldsymbol\lambda,\mathrm{Sig}(Y)_T\rangle=\nu\langle\boldsymbol\lambda,Y_{t_{k+1}}\otimes\Psi(Y_{t_{k+1},T})\rangle$ (autodiff on the discrete map). | 1e-10 |
| 28 | `test_malliavin_jump_term` | The full derivative with respect to $dW^i_k$ against Prop. 2.2. The relative error is $<0.1$ and halves from 25 to 400 steps. | $O(\sqrt h)$ |
| 29 | `test_vol_policy_t0` | At $t=0$, the policy value is $\widehat Z$ on the reference sample with the same noise, and the control is $\rho\sigma_0E_w[\cdot]$ and $\bar\rho\sigma_0E_w[\cdot]+\partial_\epsilon\widehat Z(\sigma_0e^{\nu\epsilon})$. | 1e-10 / 1e-6 |
| 30 | `test_vol_rollout_conventions` | At $\boldsymbol\lambda=0$ the control is zero and the rollout reproduces `vol_paths` on its noise. The terminal signature equals `signatures(r.Y)`. | 1e-12 / 1e-10 |
| 31 | `test_data_windows` | The window shapes, $\log(S_t/S_{t_0})$, $\int\sigma^2$ (left point), $\sum(d\log S)^2$ with `variance="returns"`, $\sum rv$ with `variance="rv"` (and `rv` $=(d\log S)^2$ reproduces `"returns"`), the argument errors, and `variance_ratio`. | exact |
| 32 | `test_trailing_vol_windows` | `trailing_vol` is the root of the mean of the last `lookback` daily variances over $h$ (NaN before), and `data_windows(vol=...)` uses it as $\sigma$, starts where it is defined, and rejects a `vol_scale`. | exact |
| 33 | `test_vol_rollout_chain` | `vol_rollout_chain` is window by window `vol_rollout` with seed $+k$, started from the previous window's $\sigma_T$ (and $Z_T$ with the log-vol letter), with $\log S$ carried over. | 1e-12 |
| 34 | `test_log_vol_base_and_signatures` | With `log_vol=True` the base trajectory is the linear image of the 4-letter signature (letter 4 not dilated), and `signatures(z=...)` is `initial_jump` $\otimes$ the window signature, with level 1 and word $44$ equal to $Z_T$ and $Z_T^2/2$. | 1e-9 / 1e-12 |
| 35 | `test_log_vol_malliavin` | $D^2$ with the jump and the inserted letter 4 against autodiff of the discrete map. The relative error is $<0.1$ and halves from 25 to 400 steps; without the letter-4 term it is 5 times larger. | $O(\sqrt h)$ |
| 36 | `test_log_vol_policy_t0` | Test 29 for `dim = 4`: the value is $\widehat Z$ on the reference sample started at $Z_0$, and the control matches the formula. | 1e-10 / 1e-6 |
| 37 | `test_log_vol_rollout_conventions` | At $\boldsymbol\lambda=0$ the 4-letter rollout reproduces `vol_paths`, $Z=Z_0+\nu X^2$, `sig` equals `signatures(z=Z)`, and `z0` is required exactly when `dim = 4`. | 1e-12 / 1e-10 |

The test helper `tensor_signature_jax` is an exact dense Chen product in pure `jnp`, differentiable in
reverse mode. `ta.tensor_exp` and `ta.tensor_prod` use loops with dynamic bounds and the
`allclose`-skipping of §8.
