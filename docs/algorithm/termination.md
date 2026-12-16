---
description: Optimality conditions, infeasibility detection, dual-slack recovery, and check frequency in cuPDLPx.
---

# Termination criteria

cuPDLPx checks optimality using relative primal and dual residuals and the
primal–dual gap. These quantities are evaluated on the unscaled LP, after
presolve if enabled. The optimality tests use the $\ell_2$ norm by default.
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

## Infeasibility detection

On an infeasible LP, PDHG iterates can diverge along a direction that
certifies infeasibility<sup>[\[2\]](#ref-applegate-infeas),[\[3\]](#ref-lu-yang)</sup>.
At each termination check, cuPDLPx tests three candidate rays on the
[preconditioned LP](preconditioning.md)<sup>[\[1\], §3.8](#ref-cupdlpx)</sup>.

### Candidate rays

Let $z=(x^{n,k},y^{n,k})$ be the current iterate, $\widehat z$ its
[PDHG update](base-algorithm.md#pdhg), and $z^0=(x^{n,0},y^{n,0})$ the
anchor of the current epoch. The three candidates are

- $\widehat z-z$, the fixed-point difference,
- $\widehat z$, the PDHG iterate, and
- $\widehat z-z^0$, the displacement from the epoch anchor.

### Ray certificates

The primal and dual infeasibility tests are based on Farkas’ lemma.
For each candidate $(x,y)$, cuPDLPx projects the ray components onto
their sign constraints.

$\bar x=\operatorname{proj}_{\mathcal X^\infty}(x),$
$\bar y=\operatorname{proj}_{\mathcal Y}(y),$
$\bar r=\operatorname{proj}_{\mathcal R}(-A^\top\bar y).$
{: .ray-projections }

Here $\mathcal X^\infty$ and $\mathcal S^\infty$ are the recession cones
of the [variable and constraint sets](index.md#primal-problem), and
$\mathcal Y$ and $\mathcal R$ are the [dual and dual-slack domains](index.md#dual-problem).

<div class="ray-criteria" markdown>

**Primal infeasibility.** cuPDLPx stops if any dual ray $(\bar y,\bar r)$
has a strictly positive objective and satisfies both inequalities.

$$
\begin{gathered}
\frac{\lVert A^\top\bar y+\bar r\rVert_\infty}
     {\lVert |A|^\top|\bar y|\rVert_\infty}
\le\varepsilon_{\mathrm{infeas}},\\[1em]
\frac{-p(-\bar y;\ell_c,u_c)-p(-\bar r;\ell_v,u_v)}
     {p(-\bar y;-|\ell_c|,|u_c|)+p(-\bar r;-|\ell_v|,|u_v|)}
\ge\delta_{\mathrm{infeas}}.
\end{gathered}
$$

**Dual infeasibility.** cuPDLPx stops if any primal ray $\bar x$ has a
strictly negative objective and satisfies both inequalities.

$$
\begin{gathered}
\frac{\lVert A\bar x-\operatorname{proj}_{\mathcal S^\infty}(A\bar x)\rVert_\infty}
     {\lVert |A|\,|\bar x|\rVert_\infty}
\le\varepsilon_{\mathrm{infeas}},\\[1em]
\frac{-c^\top\bar x}{|c|^\top|\bar x|}
\ge\delta_{\mathrm{infeas}}.
\end{gathered}
$$

</div>

The first inequality limits the relative constraint violation. A zero
denominator requires zero violation. The second guards against cancellation
by comparing the objective magnitude with the sum of its absolute terms.
Absolute values are taken entrywise, and terms with infinite bounds are omitted.

Both tolerances default to `1e-8`. Set
[`infeasibility_detection`](../reference/parameters.md#infeasibility-detection)
to `false` to disable these checks.

For each side, cuPDLPx selects the ray with the smallest relative violation
among those that pass the objective test. If none passes, it selects the
first candidate. The
[reported statistics](../getting-started/results.md#infeasibility-certificates)
use the unscaled ray normalized to unit $\ell_\infty$ norm.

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
