---
title: Home
description: cuPDLPx is an open-source, GPU-accelerated first-order solver for large-scale linear programming.
hide:
  - navigation
  - toc
---

<div class="cupdlpx-home" markdown>

<section class="cupdlpx-home__hero" markdown>

# cuPDLPx

An open&#8209;source first&#8209;order solver for large&#8209;scale linear programs on NVIDIA and AMD GPUs.

<div class="cupdlpx-home__problem" markdown>

$$
\begin{aligned}
\operatorname*{minimize}_{x\in\mathbb R^n}\quad
  & c^\top x \\[0.6em]
\text{subject to}\quad
  & \ell_c \le Ax \le u_c \\[0.3em]
  & \ell_v \le x \le u_v
\end{aligned}
$$

<svg class="cupdlpx-home__region" viewBox="0 0 240 208" fill="none" role="img"
     aria-label="The objective line touches the feasible region at the optimal vertex x*. The arrow points in the direction of decreasing objective value, −c.">
  <defs>
    <linearGradient id="region-fill" x1="0%" y1="100%" x2="100%" y2="0%">
      <stop stop-color="currentColor" stop-opacity=".04"/>
      <stop offset="1" stop-color="currentColor" stop-opacity=".22"/>
    </linearGradient>
  </defs>
  <path d="M10 180H195 M188 175L195 180 188 185 M26 196V9 M21 16L26 9 31 16"
        stroke="var(--cupdlpx-ink-muted)" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" opacity=".75"/>
  <polygon points="26,180 26,90 71,45 161,90 116,180" fill="url(#region-fill)"
           stroke="currentColor" stroke-width="1.8" stroke-opacity=".85"/>
  <g transform="translate(161 90)" color="var(--cupdlpx-objective)" fill="currentColor">
    <path d="M-64 -64 50 50" stroke="currentColor" stroke-dasharray="6 6"
          stroke-width="1.9" stroke-linecap="round" opacity=".8"/>
    <path d="M-23 -29 5 -57" stroke="currentColor" stroke-width="2.3" stroke-linecap="round"/>
    <path d="M12 -64 -1 -59 5 -57 7 -51Z"/>
    <circle r="12" opacity=".13"/>
    <circle r="6" stroke="var(--md-default-bg-color)" stroke-width="2"/>
    <text x="11" y="-7" font-family="KaTeX_Math, serif" font-style="italic" font-size="21">x<tspan dy="-7" font-size="14">∗</tspan></text>
    <text x="-37" y="-50" font-family="KaTeX_Main, serif" font-size="20">−<tspan font-family="KaTeX_Math, serif" font-style="italic">c</tspan></text>
  </g>
</svg>

</div>

<div class="cupdlpx-home__install" markdown>

=== "Python (pip)"

    ```bash
    pip install cupdlpx
    ```

=== "Conda"

    ```bash
    conda install -c conda-forge cupdlpx
    ```

=== "Julia"

    ```julia
    import Pkg; Pkg.add("CuPDLPx")
    ```

</div>

<div class="cupdlpx-home__actions">
  <a class="md-button md-button--primary" href="getting-started/index.html">Get started</a>
  <a class="md-button" href="algorithm/index.html">Algorithm overview</a>
</div>

</section>

<section class="cupdlpx-home__features" markdown>

## Features

-   [:lucide-cpu: GPU acceleration](implementation/gpu-backends.md)

    Uses fused kernels and graph replay on CUDA and ROCm.

-   [:lucide-waypoints: Restarted Halpern PDHG](algorithm/base-algorithm.md)

    Uses sparse matrix–vector products and projections at each step.

-   [:lucide-square-terminal: Interfaces](getting-started/index.md#interfaces)

    Provides Python, Julia (JuMP), C, and command-line interfaces.

-   [:lucide-history: Warm starts](guides/python.md#warm-start)

    Accepts primal or dual values from a previous solve.

-   [:lucide-shield-alert: Infeasibility detection](algorithm/termination.md#infeasibility-detection)

    Provides robust detection of primal and dual infeasibility.

-   [:lucide-crosshair: Feasibility polishing](algorithm/feasibility-polishing.md)

    Offers an optional final pass to reduce primal and dual residuals.

</section>

</div>
