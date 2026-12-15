---
description: Optimality conditions, infeasibility detection, dual-slack recovery, and check frequency in cuPDLPx.
---

# Termination criteria

cuPDLPx checks optimality using relative primal and dual residuals and the
primal–dual gap. These quantities are evaluated on the unscaled LP, after
presolve if enabled. The formulas below use the default $\ell_2$ norm.
Selecting $\ell_\infty$ replaces the norms in both residual numerators
and denominators.

## Optimality conditions

The optimality test requires all three quantities to satisfy the following
bounds<sup>[\[1\]](#ref-cupdlpx)</sup>. Here $x$ denotes the primal variables,
$y$ the dual multipliers, $r$ the dual slacks, and $p$ the
[support function](index.md#dual-problem). The vector $b$ collects the finite
constraint bounds, counting each equality bound once.

- **Primal feasibility**

    $$
    \frac{
    \left\lVert Ax-\operatorname{proj}_{[\ell_c,u_c]}(Ax)\right\rVert_2
    }{
    1+\lVert b\rVert_2
    }
    <\varepsilon_{\mathrm{feas}}.
    $$

- **Dual feasibility**

    $$
    \frac{\left\lVert c-A^\top y-r\right\rVert_2}
    {1+\lVert c\rVert_2}
    <\varepsilon_{\mathrm{feas}}.
    $$

- **Relative objective gap**

    $$
    \frac{
    \left|c^\top x+p(-y;\ell_c,u_c)+p(-r;\ell_v,u_v)\right|
    }{
    1+\left|c^\top x+c_0\right|
    +\left|-p(-y;\ell_c,u_c)-p(-r;\ell_v,u_v)+c_0\right|
    }
    <\varepsilon_{\mathrm{opt}}.
    $$

Variable-bound feasibility and the dual-slack sign conditions are satisfied
by the primal projection and Moreau recovery, respectively. Both tolerances
default to `1e-4`.

## Dual-slack recovery

At each termination check, cuPDLPx recovers the dual-slack vector $r$
using the Moreau identity:

$$
\widehat r^{\,k+1}
=\tau^{-1}\left(\widehat x^{k+1}-x^{k}\right)+(c-A^\top y^k).
$$

The recovered vector is used to evaluate dual feasibility and the
primal–dual gap at the PDHG iterate $\widehat x^{k+1}$. The returned dual
slacks are computed separately from $c-A^\top y$, with each component
restricted to the sign permitted by its variable bounds.

## Unscaling

The iterations and dual-slack recovery use the
[scaled LP](preconditioning.md), with $\widetilde A=D_1AD_2$ and
$\widetilde c=\theta_cD_2c$. The variables map to the unscaled LP as

$$
x=\theta_b^{-1}D_2\widetilde x,
\qquad
y=\theta_c^{-1}D_1\widetilde y,
\qquad
r=\theta_c^{-1}D_2^{-1}\widetilde r.
$$

Residuals are unscaled before taking norms:

$$
\begin{aligned}
Ax-\operatorname{proj}_{[\ell_c,u_c]}(Ax)
&=\theta_b^{-1}D_1^{-1}
\Bigl(\widetilde A\widetilde x
-\operatorname{proj}_{[\widetilde\ell_c,\widetilde u_c]}
(\widetilde A\widetilde x)\Bigr),\\[0.4em]
c-A^\top y-r
&=\theta_c^{-1}D_2^{-1}
\bigl(\widetilde c-\widetilde A^\top\widetilde y-\widetilde r\bigr).
\end{aligned}
$$

The objective values are recovered from
$c^\top x=(\theta_b\theta_c)^{-1}\,\widetilde c^{\,\top}\widetilde x$ and its
dual counterpart. The denominators $1+\lVert b\rVert_2$ and
$1+\lVert c\rVert_2$ use the unscaled data. When presolve is enabled,
[postsolve](presolve.md#postsolve) then recovers the original model's
solution vectors.

## Infeasibility detection

When an LP is primal or dual infeasible, PDHG iterates diverge along the
infimal displacement vector, whose primal and dual components yield Farkas
infeasibility certificates<sup>[\[2\]](#ref-applegate-infeas),[\[3\]](#ref-lu-yang)</sup>.
cuPDLPx detects infeasibility directly from the iterates without a separate
phase-one solve.

### Candidate directions

At each termination check, cuPDLPx forms three candidate directions from the
scaled iterates, where $z=(x^{n,k},y^{n,k})$,
$\widehat z=(\widehat x^{n,k+1},\widehat y^{n,k+1})$ is the PDHG iterate, and
$z^0=(x^{n,0},y^{n,0})$ is the epoch anchor:

- the single-step difference $\widehat z - z$,
- the PDHG iterate $\widehat z$, and
- the epoch displacement $\widehat z - z^0$.

The primal component of each candidate is projected onto the variable-bound
recession cone ($d_j\ge 0$ when $\ell_{v,j}>-\infty$, $d_j\le 0$ when
$u_{v,j}<\infty$, so $d_j=0$ when both bounds are finite) to test for dual
infeasibility. The dual component is projected onto $\mathcal Y$ (the
[dual sign cone](index.md#dual-problem)) to test for primal infeasibility.

### Ray certificates

The certificates are checked on the **rescaled** LP
$(\widetilde A,\widetilde c,\widetilde\ell_c,\widetilde u_c,\widetilde\ell_v,\widetilde u_v)$
after preconditioning. Let $\varepsilon_{\mathrm{infeas}}$ be
[`eps_infeasible_relative`](../reference/parameters.md#infeasibility-detection)
(default `1e-8`) and $\delta$ be
[`infeasible_ray_objective_margin`](../reference/parameters.md#infeasibility-detection)
(default `1e-8`).

- **Dual infeasibility (primal ray $\widetilde d$).** Define the row violation

    $$
    v_i(\widetilde A\widetilde d)
    =\mathbf 1_{\{\widetilde\ell_{c,i}>-\infty\}}\max\bigl(-(\widetilde A\widetilde d)_i,0\bigr)
    +\mathbf 1_{\{\widetilde u_{c,i}<\infty\}}\max\bigl((\widetilde A\widetilde d)_i,0\bigr).
    $$

    The ray certifies dual infeasibility when

    $$
    -\widetilde c^{\,\top}\widetilde d > 0,
    \qquad
    -\widetilde c^{\,\top}\widetilde d \ge \delta\,|\widetilde c|^{\top}|\widetilde d|,
    \qquad
    \frac{\max_i v_i(\widetilde A\widetilde d)}{\max_i (|\widetilde A|\,|\widetilde d|)_i}
    \le \varepsilon_{\mathrm{infeas}}.
    $$

- **Primal infeasibility (dual ray $\widetilde y$, with $\widetilde r=-\widetilde A^\top\widetilde y$).**
    Define the dual-slack sign violation against $\mathcal R$:

    $$
    w_j(\widetilde r)
    =\mathbf 1_{\{\widetilde\ell_{v,j}=-\infty\}}\max(\widetilde r_j,0)
    +\mathbf 1_{\{\widetilde u_{v,j}=\infty\}}\max(-\widetilde r_j,0),
    $$

    and the dual-ray objective and its absolute-term sum over finite bounds:

    $$
    \begin{aligned}
    \Omega(\widetilde y)
    &=\sum_{i:\,\widetilde\ell_{c,i}>-\infty}\widetilde\ell_{c,i}\widetilde y_i^+
    -\sum_{i:\,\widetilde u_{c,i}<\infty}\widetilde u_{c,i}\widetilde y_i^-
    +\sum_{j:\,\widetilde\ell_{v,j}>-\infty}\widetilde\ell_{v,j}\widetilde r_j^+
    -\sum_{j:\,\widetilde u_{v,j}<\infty}\widetilde u_{v,j}\widetilde r_j^-,\\
    \Omega_{\mathrm{abs}}(\widetilde y)
    &=\sum_{i:\,\widetilde\ell_{c,i}>-\infty}\lvert\widetilde\ell_{c,i}\widetilde y_i^+\rvert
    +\sum_{i:\,\widetilde u_{c,i}<\infty}\lvert\widetilde u_{c,i}\widetilde y_i^-\rvert
    +\sum_{j:\,\widetilde\ell_{v,j}>-\infty}\lvert\widetilde\ell_{v,j}\widetilde r_j^+\rvert
    +\sum_{j:\,\widetilde u_{v,j}<\infty}\lvert\widetilde u_{v,j}\widetilde r_j^-\rvert,
    \end{aligned}
    $$

    where $t^+=\max(t,0)$ and $t^-=\max(-t,0)$ componentwise. The ray certifies
    primal infeasibility when

    $$
    \Omega(\widetilde y) > 0,
    \qquad
    \Omega(\widetilde y) \ge \delta\,\Omega_{\mathrm{abs}}(\widetilde y),
    \qquad
    \frac{\max_j w_j(-\widetilde A^\top\widetilde y)}{\max_j (|\widetilde A^\top|\,|\widetilde y|)_j}
    \le \varepsilon_{\mathrm{infeas}}.
    $$

The ratio in the last condition of each test is the **certificate error**.
A zero denominator yields certificate error $0$ when the numerator is $0$
and $+\infty$ otherwise. For a fixed candidate, multiplying
the objective by a positive constant leaves the certificate test unchanged.
Row and column equilibration reduces the risk that a large row or column
masks a violation elsewhere. This can still happen because the maximum
violation and the maximum ray activity can occur at different indices.

The objective margin $\delta$ reduces the risk of a false sign test due to
numerical cancellation. Setting $\delta=0$ reduces the objective check to a
strict sign test.

### Candidate selection and reported statistics

On each side, cuPDLPx selects the candidate that passes its objective margin
with the smallest certificate error (or the first candidate if none passes).
At each check, optimality is tested before primal infeasibility, which is
tested before dual infeasibility. Disabling
[`infeasibility_detection`](../reference/parameters.md#infeasibility-detection)
or setting `eps_infeasible_relative` to `0` skips candidate evaluation and
avoids storing $|\widetilde A|$ and $|\widetilde A^\top|$ on the GPU.

For the selected candidate, the solver undoes the scaling, divides the ray
by its $\ell_\infty$ norm, and reports the resulting maximum violation and
objective (`MaxPrimalRayInfeas`, `PrimalRayLinObj`,
`MaxDualRayInfeas`, and `DualRayObj` in Python; `max_primal_ray_infeasibility`,
`primal_ray_linear_objective`, `max_dual_ray_infeasibility`, and
`dual_ray_objective` in C). For maximization problems, the reported ray
objectives are negated to match the original objective sense.

## Check frequency

cuPDLPx checks optimality, infeasibility, and restart criteria every `200`
iterations by default. Time and iteration limits are checked at the same
interval, so the iteration count can exceed its limit by less than one
check interval.

An iterate returned after a time or iteration limit may not satisfy the
optimality conditions. See [Results and status](../getting-started/results.md)
for interpretation and [CUDA Graphs](../implementation/cuda-graphs.md)
for execution between checks.

## Parameters

See [Accuracy and termination](../reference/parameters.md#accuracy-and-termination)
for optimality tolerances and norms,
[Infeasibility detection](../reference/parameters.md#infeasibility-detection)
for ray-certificate settings, and
[Limits and logging](../reference/parameters.md#limits-and-logging) for the
check interval.

## References

<span id="ref-cupdlpx">\[1\]</span> Haihao Lu, Zedong Peng, and Jinwen Yang.
[*cuPDLPx: A Further Enhanced GPU-Based First-Order Solver for Linear
Programming*](https://arxiv.org/abs/2507.14051), 2025.

<span id="ref-applegate-infeas">\[2\]</span> David Applegate, Mateo Díaz,
Haihao Lu, and Miles Lubin.
[*Infeasibility Detection with Primal-Dual Hybrid Gradient for Large-Scale
Linear Programming*](https://doi.org/10.1137/22M1510467).
*SIAM Journal on Optimization*, 34(1), 2024.

<span id="ref-lu-yang">\[3\]</span> Haihao Lu and Jinwen Yang.
[*Restarted Halpern PDHG for Linear Programming*](https://arxiv.org/abs/2407.16144),
2024.
