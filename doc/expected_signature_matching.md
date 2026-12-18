# Signature moment matching: a mean-field control problem and its dual

This note formalises the mean-field control (MFC) problem of the draft *Generating time series
with mean-field signature control* ([sig-moment-matching.pdf](sig-moment-matching.pdf)), in its
notation. A control steers a driving Brownian particle so that the **expected signature** of a
target process matches a prescribed vector of moments.

- A Fenchel linearisation reduces the problem to a finite-dimensional concave maximisation over a
  tensor $\boldsymbol\lambda$.
- Each evaluation of that problem is a *classical* path-dependent control problem, solved in closed
  form by the Boué–Dupuis / Gibbs principle.
- The optimal control is a feedback, obtained by the Clark–Ocone formula.
- The same problem is solved numerically by the signature-Riccati / Monte-Carlo machinery of the repo
  ([signature/esig_mfc](../signature/esig_mfc), spec [esig_mfc_spec.md](../spec/esig_mfc_spec.md)).

Companion notes:
- [Expected_Signature_Matching_EFM_extension.md](Expected_Signature_Matching_EFM_extension.md): EFM
  signatures (draft §2.2);
- [riccati_signature.md](riccati_signature.md): the signature Riccati equation and the control problem
  $\sup_\alpha\mathbb E[\langle\boldsymbol q,\widehat{\mathbb X}_T\rangle-\tfrac12\int\alpha^2]$;
- [riccati_monte_carlo.md](riccati_monte_carlo.md): the Monte-Carlo signature-feedback policies of
  [signature/sig_control.py](../signature/sig_control.py).

---

## 1. Setting and notation

**Dynamics.** On a filtered probability space carrying a $d$-dimensional Brownian motion $W$ (law
$\mathbb P$ of the reference measure),

$$
X_t=\int_0^t\alpha_s\,ds+W_t,\qquad t\in[0,T],
$$

with $\alpha$ progressively measurable and $\mathbb E\int_0^T\|\alpha_t\|^2dt<\infty$. The **target
process** $Y$ is a functional of the path of $X$:
- in the plain case $Y=X$ (draft §2.1);
- in the EFM case $Y_t=\int_{-\infty}^te^{-\mu(t-s)}dX_s$ (draft §2.2);
- in the volatility model $Y=(\log S,\int\sigma^2)$ (draft §2.3).

**Signature.** $\widehat Y_t=(t,Y_t)$ is the time-augmented path and
$\widehat{\mathbb Y}_t:=\mathrm{Sig}_{0,t}(s\mapsto(s,Y_s))$ its (Stratonovich) signature. The matched
functional is

$$
F(X):=\widehat{\mathbb Y}_T\in T^N,\qquad m^\alpha:=\mathbb E[F(X^\alpha)].
$$

Coordinates are indexed by words $v$ in the alphabet $\{0,1,\dots,d\}$: letter $0$ is time, and
letter $i$ is the $i$-th component of $Y$.

> **Letters in the code.** The code numbers letters from `1`. Draft letter $0$ (time) is code letter
> `1`, and draft letter $i$ is code letter `i+1` (`state_letter=2` in `sig_control`). In the plain
> one-dimensional case, $\mathbf 1^{\otimes k}$ in this note (draft letters) is the code word `2…2`.

**Truncated tensors.** Let $\mathcal W_N$ be the non-empty words of length at most $N$.
$T^N:=\mathbb R^{\mathcal W_N}$ carries the Euclidean pairing
$\langle\boldsymbol\lambda,\boldsymbol x\rangle=\sum_{v}\boldsymbol\lambda^v\boldsymbol x^v$. The empty word
is excluded: its coordinate is identically $1$.

**Target and weights.** $y\in T^N$ is the target, typically $y=\mathbb E^\mu[\widehat{\mathbb Y}_T]$ for a
path law $\mu$, or an empirical estimate of it. $D_\kappa=\operatorname{diag}(\kappa_v)$, with
$\kappa_v>0$, holds the word weights. In the code, $\kappa_v=\kappa\,\omega_v$ for a profile $\omega$
(`word_weights`) and a scalar level $\kappa$ that is continued upwards.

---

## 2. The MFC problem

$$
\boxed{\;
V=\inf_{\alpha}\ J(\alpha),\qquad
J(\alpha)=\mathbb E\Big[\tfrac12\int_0^T\|\alpha_t\|^2\,dt\Big]+\big\langle m^\alpha-y,\,D_\kappa(m^\alpha-y)\big\rangle .
\;}
$$

- The problem is **mean-field**: the terminal cost is a nonlinear (quadratic) function of the *law*
  of $X$, through the moments $m^\alpha$. It is not an expectation of a path functional, so dynamic
  programming on $X$ alone does not apply.
- It is a **soft** moment-matching problem. As $\kappa\to\infty$ it approaches the minimum-energy
  (equivalently minimum-entropy, §4) control that reproduces $y$ exactly.
- On pure-time words $v=0^k$, $\widehat{\mathbb Y}^v_T=T^k/k!$ for every $\alpha$. Those terms are
  constant.

> **Former convention.** Earlier versions of the code and of this note used the penalty
> $\frac{\kappa'}2\sum_v\omega_v(m^v-\mathcal E^v)^2$ and a dual variable $\boldsymbol p$, the weighted
> residual $\Lambda(m-\mathcal E)$ with $\Lambda=\operatorname{diag}(\omega)$. They are related by
> $$y=\mathcal E,\qquad D_\kappa=\tfrac{\kappa'}2\operatorname{diag}(\omega),\qquad\boldsymbol\lambda=-\kappa'\boldsymbol p .$$
> The old terminal tensor of the auxiliary problem was $-\kappa'\boldsymbol p$, which is exactly
> $\boldsymbol\lambda$. The old leading constraints $\boldsymbol p^v\ge\varepsilon'$ become
> $\boldsymbol\lambda^v\le-\varepsilon$, with $\varepsilon=\kappa'\varepsilon'$.

---

## 3. Linearisation by Fenchel duality

For $z\in\mathbb R$ and $\kappa>0$, $\kappa z^2=\sup_{\lambda\in\mathbb R}\big(\lambda z-\lambda^2/(4\kappa)\big)$,
attained at $\lambda=2\kappa z$. Componentwise, with $z=y-m$:

$$
\langle m-y,D_\kappa(m-y)\rangle=\sup_{\boldsymbol\lambda\in T^N}\Big(\langle\boldsymbol\lambda,y-m\rangle-\tfrac14\langle\boldsymbol\lambda,D_\kappa^{-1}\boldsymbol\lambda\rangle\Big),
\qquad\boldsymbol\lambda=2D_\kappa(y-m).
$$

$\langle\boldsymbol\lambda,m^\alpha\rangle=\mathbb E\langle\boldsymbol\lambda,F(X^\alpha)\rangle$ is linear in the law of
$X$. Written over laws $Q$ of the driving path, with the energy replaced by the relative entropy
(§4), this gives the draft's Lagrangian

$$
\mathcal L(Q,\boldsymbol\lambda)=H(Q\,|\,\mathbb P)-\langle\boldsymbol\lambda,m^Q\rangle+\langle\boldsymbol\lambda,y\rangle-\tfrac14\langle\boldsymbol\lambda,D_\kappa^{-1}\boldsymbol\lambda\rangle,
\qquad V=\inf_Q\sup_{\boldsymbol\lambda}\mathcal L .
$$

### 3.1 Exchanging sup and inf: weak duality

Since $\inf\sup\ge\sup\inf$,

$$
V\ \ge\ \sup_{\boldsymbol\lambda\in T^N}\tilde J(\boldsymbol\lambda),\qquad
\tilde J(\boldsymbol\lambda):=\inf_Q\mathcal L(Q,\boldsymbol\lambda)
=-Z(\boldsymbol\lambda)+\langle\boldsymbol\lambda,y\rangle-\tfrac14\langle\boldsymbol\lambda,D_\kappa^{-1}\boldsymbol\lambda\rangle,
$$

where the inner infimum is the **auxiliary classical control problem** of §4:

$$
\inf_\alpha\ \mathbb E\Big[\tfrac12\int_0^T\|\alpha_t\|^2dt-\langle\boldsymbol\lambda,F(X^\alpha)\rangle\Big]=-Z(\boldsymbol\lambda).
$$

It has no mean-field term, and its terminal reward is a linear functional of the signature. Strong
duality is not automatic. §5.3 proves it by verification when the dual maximum is attained in the
interior of the domain.

---

## 4. The auxiliary problem: Gibbs principle and feedback

### 4.1 Value

By the Boué–Dupuis formula,
$\log\mathbb E[e^{G(W)}]=\sup_\alpha\mathbb E\big[G(W+\int\alpha)-\tfrac12\int\|\alpha\|^2\big]$, applied to
$G=\langle\boldsymbol\lambda,F\rangle$:

$$
\boxed{\;\inf_\alpha\mathbb E\Big[\tfrac12\int\|\alpha\|^2-\langle\boldsymbol\lambda,F(X^\alpha)\rangle\Big]=-Z(\boldsymbol\lambda),\qquad
Z(\boldsymbol\lambda):=\log\mathbb E^{\mathbb P}\big[e^{\langle\boldsymbol\lambda,F(X)\rangle}\big].\;}
$$

$Z$ is the **log-partition function** (draft notation; it contains the logarithm). The formula is
classical for bounded $G$. It extends to $G$ bounded above, which is a condition on $\boldsymbol\lambda$:
for $\boldsymbol\lambda$ in the class $\mathcal B$ of the Laplace paper, $G$ is bounded above pathwise (§6.2).

### 4.2 Optimal law

By the Gibbs variational principle,

$$
-Z(\boldsymbol\lambda)=\min_{Q\ll\mathbb P}\Big\{H(Q\,|\,\mathbb P)-\mathbb E_Q\langle\boldsymbol\lambda,F\rangle\Big\},\qquad
\frac{dQ_{\boldsymbol\lambda}}{d\mathbb P}=e^{\langle\boldsymbol\lambda,F(X)\rangle-Z(\boldsymbol\lambda)} .
$$

The relative entropy of the law of $X^\alpha$ is at most its energy, $\tfrac12\mathbb E\int\|\alpha\|^2$,
with equality for the Föllmer drift. So **the optimally controlled driving path has law
$Q_{\boldsymbol\lambda}$**, the Gibbs tilt of the reference measure with the signature as sufficient
statistic.

### 4.3 Optimal feedback (draft Lemma 1.4)

Let $h_t=\mathbb E[e^{\langle\boldsymbol\lambda,F\rangle}\mid\mathcal F_t]$. The Clark–Ocone formula gives
$dh_t=\mathbb E[D_te^{\langle\boldsymbol\lambda,F\rangle}\mid\mathcal F_t]\,dW_t$, and the optimal drift is
$\alpha^*_t=d\langle\log h,W\rangle_t/dt$:

$$
\boxed{\;\alpha^*_t=\frac{\mathbb E\big[e^{\langle\boldsymbol\lambda,F\rangle}\langle\boldsymbol\lambda,D_tF\rangle\mid\mathcal F_t\big]}{\mathbb E\big[e^{\langle\boldsymbol\lambda,F\rangle}\mid\mathcal F_t\big]}\;}
$$

where $D_t$ is the Malliavin derivative ($d$ components). In the plain case $Y=X$ (one dimension),
$D_t\widehat{\mathbb X}_T=\widehat{\mathbb X}_t\otimes\mathbf 1\otimes\widehat{\mathbb X}_{t,T}$ (draft letter $1$). Chen's
identity $\widehat{\mathbb X}_T=\widehat{\mathbb X}_t\otimes\widehat{\mathbb X}_{t,T}$, together with the independence of
$\widehat{\mathbb W}_{t,T}$ from $\mathcal F_t$, makes the feedback **signature-Markovian**:

$$
\log h_t=\log\mathbb E\Big[e^{\langle\boldsymbol\lambda,\,\widehat{\mathbb X}_t\otimes\widehat{\mathbb W}_{t,T}\rangle}\Big]\Big|_{\widehat{\mathbb X}_t},
\qquad
\alpha^*_t=\frac{\mathbb E\big[e^{\langle\boldsymbol\lambda,\widehat{\mathbb X}_t\otimes\widehat{\mathbb W}_{t,T}\rangle}
\langle\boldsymbol\lambda,\widehat{\mathbb X}_t\otimes\mathbf 1\otimes\widehat{\mathbb W}_{t,T}\rangle\big]}{h_t}.
$$

Equivalently, $\log h$ solves the signature Riccati equation with terminal condition $\boldsymbol\lambda$,
and $\alpha^*$ is its shift in the state letter ([riccati_signature.md](riccati_signature.md) §2.6).

### 4.4 Mapping to the code

[sig_control.py](../signature/sig_control.py) implements the maximisation
$\sup_\alpha\mathbb E[\langle\boldsymbol q,\widehat{\mathbb X}_T\rangle-\tfrac12\int\alpha^2]$, with
$\psi_t=\log\mathbb E[\exp\langle\boldsymbol q,\cdot\rangle]$ and $\alpha_t=+\partial\psi_t$. Its Riccati
generator $\psi|_{0}+\tfrac12\psi|_{11}+\tfrac12(\psi|_1)^{ш2}$ (draft letters) has the same $\tfrac12$
energy constant as here. Hence **no sign change**:

| here | code |
|------|------|
| dual tensor $\boldsymbol\lambda$ | terminal tensor `q` $=\boldsymbol\lambda$ (`esig_mfc.control_tensor`) |
| $Z(\boldsymbol\lambda)$ | $\psi_0$ (value returned at $t=0$) |
| optimal drift $\alpha^*_t$ | returned control $\alpha_t$ |

---

## 5. The dual problem

### 5.1 Dual function

$$
\boxed{\;\tilde J(\boldsymbol\lambda)=-Z(\boldsymbol\lambda)+\langle\boldsymbol\lambda,y\rangle-\tfrac14\langle\boldsymbol\lambda,D_\kappa^{-1}\boldsymbol\lambda\rangle,
\qquad\boldsymbol\lambda\in\mathcal D:=\{Z<\infty\}.\;}
$$

This is a finite-dimensional problem. Its only random input is the **reference** signature $F(X)$
under $\mathbb P$, whose law is fixed.

### 5.2 Gradient, Hessian, optimality condition

Let $m(\boldsymbol\lambda):=\mathbb E_{Q_{\boldsymbol\lambda}}[F]$ be the tilted mean and
$C(\boldsymbol\lambda):=\mathrm{Cov}_{Q_{\boldsymbol\lambda}}(F)$. On the interior of $\mathcal D$:

$$
\nabla\tilde J(\boldsymbol\lambda)=y-m(\boldsymbol\lambda)-\tfrac12D_\kappa^{-1}\boldsymbol\lambda,\qquad
\nabla^2\tilde J(\boldsymbol\lambda)=-\tfrac12D_\kappa^{-1}-C(\boldsymbol\lambda)\ \preceq\ -\tfrac12D_\kappa^{-1}.
$$

- $\tilde J$ is strongly concave, so the maximiser $\boldsymbol\lambda^*$ is unique if it exists.
- **Optimality condition:** the dual variable is twice the weighted moment residual under the optimal law,
  $$\boldsymbol\lambda^*=2D_\kappa\big(y-m(\boldsymbol\lambda^*)\big).$$
  This matches the Fenchel optimiser of §3 and the first-order condition of the MFC problem: the optimal
  control is that of the *classical* problem whose terminal reward is the linearisation
  $\langle 2D_\kappa(y-m^*),F\rangle$ of the mean-field penalty.

### 5.3 Strong duality by verification (draft Thm 1.5)

Suppose $\boldsymbol\lambda^*\in\mathrm{int}\,\mathcal D$ satisfies $\nabla\tilde J(\boldsymbol\lambda^*)=0$. Let
$Q^*:=Q_{\boldsymbol\lambda^*}$, $\alpha^*$ its drift, and $m^*:=m(\boldsymbol\lambda^*)$. By §4.2,
$-Z(\boldsymbol\lambda^*)=H(Q^*|\mathbb P)-\langle\boldsymbol\lambda^*,m^*\rangle$, hence

$$
\tilde J(\boldsymbol\lambda^*)=H(Q^*|\mathbb P)+\langle\boldsymbol\lambda^*,y-m^*\rangle-\tfrac14\langle\boldsymbol\lambda^*,D_\kappa^{-1}\boldsymbol\lambda^*\rangle
=\underbrace{H(Q^*|\mathbb P)}_{=\frac12\mathbb E\int\|\alpha^*\|^2}+\langle m^*-y,D_\kappa(m^*-y)\rangle .
$$

The right-hand side is the primal cost of $\alpha^*$, so $V\le\tilde J(\boldsymbol\lambda^*)\le V$:
**strong duality holds, and the optimal control of the auxiliary problem at $\boldsymbol\lambda^*$ solves the
MFC problem.** The optimal value also reads $V=H(Q^*|\mathbb P)+\tfrac14\langle\boldsymbol\lambda^*,D_\kappa^{-1}\boldsymbol\lambda^*\rangle$.

The primal is equivalent to the convex problem
$\inf_Q\{H(Q|\mathbb P)+\langle m^Q-y,D_\kappa(m^Q-y)\rangle\}$, a penalised **I-projection**
(maximum-entropy) problem with signature moments. $\tilde J$ is its Fenchel–Rockafellar dual, which
explains the exponential-family structure.

---

## 6. Well-posedness: the domain of $Z$ (plain case)

The dual function is finite on $\mathcal D=\{\boldsymbol\lambda: Z(\boldsymbol\lambda)<\infty\}$, which is convex (by
Hölder) and contains $0$. This section is for the plain one-dimensional case $Y=X$. It gives
explicit sufficient conditions for $\boldsymbol\lambda\in\mathcal D$, and a matching necessary condition.

**Notation** (as in the Laplace paper,
[references/Sig_Riccati-Laplace.pdf](../references/Sig_Riccati-Laplace.pdf)):
- $|v|_1$ is the number of state letters in a word $v$, and $|v|_0$ the number of time letters;
  $\deg_1$ and $\deg_0$ are the maxima over the support of a tensor.
- $\mathbf 1^{\otimes k}$ is the word of $k$ state letters: $\widehat{\mathbb X}^{\mathbf 1^{\otimes k}}_T=X_T^k/k!$.
- $\boldsymbol r\mathbf 0$ appends the time letter to every word of $\boldsymbol r$:
  $\langle\boldsymbol r\mathbf 0,\widehat{\mathbb X}_T\rangle=\int_0^T\langle\boldsymbol r,\widehat{\mathbb X}_s\rangle\,ds$.

### 6.1 Low state degree: Gaussian computations

- **Words with at most one state letter.** $\langle\boldsymbol\lambda,\widehat{\mathbb W}_T\rangle$ is Gaussian, so
  $Z<\infty$ for every coefficient.
- **Words with two state letters** lie in the second chaos. Then $Z<\infty$ if and only if a
  quadratic-form condition holds. For instance $\mathbb E[e^{\lambda W_T^2/2}]<\infty\iff1-\lambda T>0$,
  and then $Z=-\tfrac12\log(1-\lambda T)$.

### 6.2 Longer words: the class $\mathcal B$

For words with three or more state letters, Gaussian arguments are not available. Section 4.1 of the
Laplace paper introduces a class $\mathcal B$ of tensors whose signature functional is **bounded from
above pathwise**.

**Definition (Laplace paper, Def. 4.2, real coefficients).** $\boldsymbol\ell\in\mathcal B$ if there exist
$a,b\ge0$, $\gamma\in\mathbb R$, $n,m\in\mathbb N^*$ and tensors $\boldsymbol q,\boldsymbol r,\boldsymbol s$ of finite
degree with

$$
\deg_1(\boldsymbol q)<2n,\quad\deg_0(\boldsymbol q)=0,\qquad\deg_1(\boldsymbol r)<2m,\qquad\deg_1(\boldsymbol s)<2m\wedge2n,
$$

such that

$$
\boldsymbol\ell=-a\big(\mathbf 1^{\otimes 2n}+\boldsymbol q\big)-b\big(\mathbf 1^{\otimes 2m}+\boldsymbol r\big)\mathbf 0+ab\,\boldsymbol s+\gamma\,\varnothing .
$$

Reading the definition term by term:
- the first term is a polynomial in $X_T$ with negative even leading coefficient;
- the second is a time integral of a functional dominated by $-X_s^{2m}$;
- the mixed term $\boldsymbol s$ is allowed only when *both* leading terms are present, and only below
  their state degree.

**Proposition (Laplace paper, Prop. 4.3).** If $\boldsymbol\ell\in\mathcal B$, there is $C_T<\infty$ such that
$\langle\boldsymbol\ell,\widehat{\mathbb X}_{s,t}\rangle\le C_T$ for **every** continuous semimartingale $X$
and all $0\le s\le t\le T$.

**Application.** The exponent in $Z$ is $\langle\boldsymbol\lambda,\cdot\rangle$ itself, so set
$\mathcal D_{\mathcal B}:=\{\boldsymbol\lambda\in T^N:\ \boldsymbol\lambda+c\,\varnothing\in\mathcal B\text{ for some }c\}$.
For $\boldsymbol\lambda\in\mathcal D_{\mathcal B}$:

1. **Finiteness.** $Z(\boldsymbol\lambda)\le C_T$, so $\mathcal D_{\mathcal B}\subset\mathcal D$.
2. **Auxiliary problem bounded pathwise.** $\langle\boldsymbol\lambda,\widehat{\mathbb X}^\alpha_T\rangle\le C_T$ for
   every control, which is the integrability the Boué–Dupuis formula needs.
3. **Bounded importance weights.** $dQ_{\boldsymbol\lambda}/d\mathbb P\le e^{C_T-Z(\boldsymbol\lambda)}$. All
   signature moments under $Q_{\boldsymbol\lambda}$ are therefore finite, and the self-normalised
   estimators of §7 have bounded weights.
4. **Stability.** $Z(\boldsymbol\lambda+\boldsymbol\lambda')\le C_T+Z(\boldsymbol\lambda')$, so
   $\mathcal D_{\mathcal B}+\mathcal D\subset\mathcal D$. The Gaussian directions of §6.1 can be added on top
   of a $\mathcal B$-part.
5. **Cone.** $\mathcal D_{\mathcal B}$ is a cone. For fixed $(n,m)$ and support it is convex, given by sign
   conditions plus a support condition.

### 6.3 What this means for the target words

The **leading words** are $\mathbf 1^{\otimes2n}$ (length $2n$) and $\mathbf 1^{\otimes2m}\mathbf 0$ (length
$2m+1$). They must belong to $\mathcal W_N$, and

$$
\boldsymbol\lambda^{\mathbf 1^{\otimes 2n}}=-a\le0,\qquad\boldsymbol\lambda^{\mathbf 1^{\otimes 2m}\mathbf 0}=-b\le0 .
$$

The code imposes $\boldsymbol\lambda^{\rm lead}\le-\varepsilon$. Every other word in the support must be
dominated:

| leading terms present | allowed non-leading words |
|---|---|
| $a>0,\ b=0$ | pure state words $\mathbf 1^{\otimes k}$, $k<2n$ |
| $a=0,\ b>0$ | words $w\mathbf 0$ ending with the time letter, $\lvert w\rvert_1<2m$ |
| $a>0,\ b>0$ | the two families above, plus **any** word with $\lvert v\rvert_1<2m\wedge2n$ |

Words with $|v|_1\le1$ can always be added (item 4). The code takes $n=m=\lfloor N/2\rfloor$ with $N$
odd. It forces to $0$ the words with too many state letters and leaves everything else free
(`make_b_cone`).

**Consequences for the target.** At the optimum $\boldsymbol\lambda^*=2D_\kappa(y-m^*)$. A negative leading
coefficient means $m^*>y$ on the leading moments: the optimally controlled law *overshoots* the target
on $\mathbb E[X_T^{2n}]$ and $\mathbb E\int_0^TX_s^{2m}ds$. The Gibbs tilt then acts as a confining
potential $e^{-aX_T^{2n}/(2n)!-b\int X_s^{2m}ds/(2m)!}$. A target **inside the cone** has lighter top
moments than the reference: the leading residuals $\mathbb E_{\mathbb P}[F]-y$ at $\boldsymbol\lambda=0$ are
positive.

### 6.4 A matching necessary condition

Test the auxiliary problem with a constant drift $\alpha\equiv c$ and ignore the noise:
$\widehat{\mathbb X}^v_T=T^{|v|}c^{|v|_1}/|v|!$, and

$$
\langle\boldsymbol\lambda,\widehat{\mathbb X}_T\rangle=\sum_kc^k\,a_k,\qquad a_k:=\sum_{|v|_1=k}\boldsymbol\lambda^v\frac{T^{|v|}}{|v|!}.
$$

The energy is only $\tfrac12c^2T$. Let $k^*:=\max\{k:a_k\ne0\}$. If $k^*\ge3$ and either $k^*$ is odd
or $a_{k^*}>0$, then $Z=+\infty$ by letting $c\to\pm\infty$ (heuristically, since the noise adds only
lower-order terms). For $\boldsymbol\lambda\in\mathcal D_{\mathcal B}$ the leading part has $k^*$ even and
$a_{k^*}<0$, consistent with this test.

### 6.5 Consequences for the dual problem

- **Restricting the dual.** For a closed convex cone $K\subset\overline{\mathcal D_{\mathcal B}}$,
  $V\ge\sup_{K}\tilde J$ is still a valid lower bound. It is an equality iff the constrained
  maximiser satisfies $\nabla\tilde J(\boldsymbol\lambda^*)=0$. The optimiser is a **projected** ascent
  onto $K$.
- **Targets outside the cone.** If the target forces $\boldsymbol\lambda^*$ to be positive on a leading word
  (heavier top moments than allowed), the leading constraint becomes active at $-\varepsilon$, and only
  the lower state degrees are matched.
- **Multi-dimensional $Y$.** No analogue of $\mathcal B$ is used for $d\ge2$. The code then takes all
  words free (`make_free_cone`) and relies on the ESS safeguard and on the closed-loop divergence
  check (spec §10).

**Monte-Carlo warning.** A finite sample always gives a finite $\widehat Z$. The algorithm *runs*
even when $\boldsymbol\lambda\notin\mathcal D$, but then the estimates are dominated by a few paths.
Monitor the effective sample size.

---

## 7. Algorithm: projected Newton on $\tilde J$

**Precompute once** a sample $\{F^{(i)}\}_{i=1}^M$ of reference signatures (`iisignature` on the
reference paths, empty word prepended). It is reused at every iteration, which makes $\tilde J$ a
deterministic smooth concave function (sample-average approximation).

**Estimators** (log-sum-exp stabilised, self-normalised). With $\ell_i=\langle\boldsymbol\lambda,F^{(i)}\rangle$
and $w_i=\mathrm{softmax}(\ell)_i$:

$$
\widehat Z(\boldsymbol\lambda)=\log\tfrac1M\textstyle\sum_ie^{\ell_i},\qquad
\widehat m(\boldsymbol\lambda)=\sum_iw_iF^{(i)},\qquad
\widehat C(\boldsymbol\lambda)=\sum_iw_i(F^{(i)}-\widehat m)^{\otimes2}.
$$

With a random initial point (prepended start, EFM state, initial volatility), $\widehat Z$ is the mean
over the starts of the per-start log-partitions (`DualProblem(groups=...)`).

**Iterations.**
- **Scaled gradient.** The step $2D_\kappa\nabla\tilde J$ is a damped fixed point on the optimality
  condition:
  $$\boldsymbol\lambda_{k+1}=(1-\eta)\,\boldsymbol\lambda_k+\eta\cdot2D_\kappa\big(y-\widehat m(\boldsymbol\lambda_k)\big).$$
- **Newton.** $\boldsymbol\lambda_{k+1}=\boldsymbol\lambda_k+(\tfrac12D_\kappa^{-1}+\widehat C)^{-1}\nabla\tilde J$, projected onto
  $K$ and safeguarded by a line search and an ESS floor.
- **Continuation.** Increase $\kappa$ (with $\kappa_v=\kappa\omega_v$), warm-started from the previous
  optimum.
- **Diagnostics.**
  - The effective sample size $1/\sum_iw_i^2$.
  - The projected-gradient norm in moment units, $\|(\boldsymbol\lambda-\Pi_K(\boldsymbol\lambda+2D_\kappa\nabla\tilde J))/(2\kappa)\|_\infty$.
  - The duality gap with the modified primal of spec §2.4.

---

## 8. Generating optimal trajectories at $\boldsymbol\lambda^*$

1. **Closed-loop rollout.** Run the feedback of §4.3 with terminal tensor $\boldsymbol\lambda^*$ on *fresh*
   Brownian increments.
   - In the plain case this is `sc.simulate` with `sc.monte_carlo_policy` at terminal tensor $\boldsymbol\lambda^*$
     (`esig_mfc.optimal_policy`, `esig_mfc.rollout`).
   - In the EFM case `rollout(mu=...)` discounts the state and the control.
   - The volatility model uses `vol_model.vol_rollout`.
2. **Resampling.** $Q^*$ is a tilt of the reference measure on *path space*. Multinomial resampling of the
   reference paths with weights $w_i(\boldsymbol\lambda^*)$ therefore gives exact samples of the optimal
   path law, up to MC error (`esig_mfc.resample`).

**Validation.**
- On the generated paths, $\frac1n\sum F\approx y-\tfrac12D_\kappa^{-1}\boldsymbol\lambda^*$. At finite $\kappa$ the
  residual is $-\tfrac12D_\kappa^{-1}\boldsymbol\lambda^*$, not zero.
- The energy matches the entropy $H(Q^*|\mathbb P)$.
- The policy value at $t=0$ matches $Z(\boldsymbol\lambda^*)$.
- The empirical primal cost matches $\tilde J(\boldsymbol\lambda^*)$ (§5.3).

---

## 9. Target processes $Y\ne X$ (draft §2)

The dual problem (§5) and its solver do not depend on how $F$ is built: only the reference sample
changes. Two things depend on the example: the feedback (§4.3), through the Malliavin derivative
$D_tF$, and the cone.

**EFM signatures (draft §2.2).** $Y_t=\int_{-\infty}^te^{-\mu(t-s)}dX_s$ with rates
$\boldsymbol\mu=(\mu_0,\mu_1)$. The matched object is
$\mathcal D^{\boldsymbol\mu}_TA\otimes\widehat{\mathbb Y}^{\boldsymbol\mu}_{0,T}$, from a stationary initial state $A$.
See [Expected_Signature_Matching_EFM_extension.md](Expected_Signature_Matching_EFM_extension.md) and
spec §9. The cone of §6 still applies, because the EFM signature of the time-augmented path keeps the
structure of the leading words.

**Volatility model (draft §2.3).** $X=(X^1,X^2)$, with $\sigma_t=\sigma_0e^{\nu X^2_t}$ and
$Y=(Y^1,Y^2)=(\log S,\int\sigma^2)$:

$$
dY^1=-\tfrac12\sigma_t^2dt+\sigma_t(\rho\,dX^1_t+\bar\rho\,dX^2_t),\qquad dY^2=\sigma_t^2dt,\qquad\bar\rho=\sqrt{1-\rho^2}.
$$

This is the draft's $\sigma_t=\exp(\nu X^2_t)$ with a **random initial level**:
$\sigma_0=e^{\nu X^2_0}$ is $\mathcal F_0$-measurable. The feedback needs $\sigma_t$, i.e. the level of $X^2$,
which the signature of $Y$ does not carry. Paths are written with $X_0=0$ and the factor $\sigma_0$. On
data, $\sigma_0$ is the observed volatility at the start of each window. The control cannot change the
law of $\sigma_0$, so $Z$ is the mean over starts of the log-partition at fixed $\sigma_0$, as for any
random start (§7). Prop. 2.2 of the draft (draft letters) gives

$$
D^1_t\widehat{\mathbb Y}_T=\widehat{\mathbb Y}_t\otimes(\rho\sigma_t\mathbf 1)\otimes\widehat{\mathbb Y}_{t,T},\qquad
D^2_t\widehat{\mathbb Y}_T=\widehat{\mathbb Y}_t\otimes(\bar\rho\sigma_t\mathbf 1)\otimes\widehat{\mathbb Y}_{t,T}
+\nu\,\widehat{\mathbb Y}_t\otimes\big(-\tfrac12\Psi^2_1+2\Psi^2_2+\Psi^1_1\big)(\widehat{\mathbb Y}_{t,T}).
$$

Here $\Psi^j_i:\mathbb X\mapsto\sum\mathbb X^{v_0jv_1}\,v_0iv_1$ is the switching operator (Def. 2.1).
The first term is the jump in the price noise. The second comes from $D^2_t\sigma_u=\nu\sigma_u$ for
$u>t$, which perturbs every later increment:
- the noise part of $dY^1$ gives $\nu\sigma(\rho dX^1+\bar\rho dX^2)=\nu(dY^1+\tfrac12dY^2)$;
- its drift gives $-\tfrac12\cdot2\nu\sigma^2du=-\nu\,dY^2$;
- $dY^2$ gives $2\nu\,dY^2$.

So $\delta(dY^1)=\nu(dY^1-\tfrac12dY^2)$ and $\delta(dY^2)=2\nu\,dY^2$. Summed over the positions of each
letter, these are $\Psi^1_1-\tfrac12\Psi^2_1$ and $2\Psi^2_2$ (tested exactly on the discrete map,
spec §10, test 27).

**Leverage and the sign of $\nu$.** The model's spot–vol correlation
$d\langle Y^1,\log\sigma\rangle/\sqrt{d\langle Y^1\rangle\,d\langle\log\sigma\rangle}=\operatorname{sign}(\nu)\,\bar\rho$ is a
quadratic covariation, which the drift $\alpha$ cannot change. The negative leverage of equity data
therefore requires $\nu<0$ (with $\nu>0$ it is $\ge0$).

**Numerical feedback.** Given $\mathcal F_t$, the future increment is a linear image of a standard path.
With $s_u=e^{\nu(X^2_u-X^2_t)}$, $U^1=\int s\,dB'$ ($B'=\rho X^1+\bar\rho X^2$) and $U^2=\int s^2du$:

$$
(t,Y^1,Y^2)_{t,\cdot}=M\operatorname{diag}(1,\sigma_t,\sigma_t^2)\,(u,U^1,U^2)_{0,\cdot},\qquad M=\begin{pmatrix}1&0&0\\0&1&-\tfrac12\\0&0&1\end{pmatrix},
$$

so $\widehat{\mathbb Y}_{t,T}=M^{\otimes}\,\mathrm{dil}_{\sigma_t}\,\mathrm{Sig}(U)_{0,T-t}$. The law of $U$ does not
depend on $\sigma_t$, so one Monte-Carlo sample of $\mathrm{Sig}(U)$ along the grid serves every state.
The linear maps are moved onto $\boldsymbol\lambda$ by their adjoints (`vol_model.vol_policy`, spec §10).

---

## 10. Open points

- Strong duality and existence of $\boldsymbol\lambda^*$ beyond the interior case of §5.3. For example: is
  $\tilde J$ steep at $\partial\mathcal D$, so that the maximiser is automatically interior?
- Targets outside the $\mathcal B$-cone (§6.3–6.5): close the gap between $\mathcal D_{\mathcal B}$ and
  $\mathcal D$, or find a reformulation that keeps the closed-form auxiliary problem.
- An analogue of $\mathcal B$ for multi-dimensional $Y$, and in particular for the volatility model. With
  $\sigma=\sigma_0e^{\nu X^2}$, $\mathbb E[e^{c\,Y^2_T}]=\infty$ for every $c>0$, so $Z$ is finite only on
  the sample.
- Exact $Z$ and $\nabla Z$ via the signature Riccati equation instead of MC.
- The bias–variance trade-off between the grid, $M$ and the truncation level $N$.
