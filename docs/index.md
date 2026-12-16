---
title: Home
description: cuPDLPx is an open-source, GPU-accelerated first-order solver for large-scale linear programming.
hide:
  - navigation
  - toc
---

<div class="cupdlpx-home" markdown>

<section class="cupdlpx-home__hero" markdown>

# cuPDLPx: Solve linear programs at GPU scale.

An open&#8209;source, GPU&#8209;accelerated first&#8209;order solver for large&#8209;scale linear&nbsp;programming.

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

$$
\begin{aligned}
\operatorname*{minimize}_{x\in\mathbb R^n}\quad
  & c^\top x \\[0.6em]
\text{subject to}\quad
  & \ell_c \le Ax \le u_c \\[0.45em]
  & \ell_v \le x \le u_v
\end{aligned}
$$

</section>

<section class="cupdlpx-home__features" markdown>

## Features

-   [:lucide-cpu: GPU acceleration](implementation/gpu-backends.md)

    Uses fused kernels and graph replay on NVIDIA (CUDA) and AMD (ROCm) GPUs.

-   [:lucide-waypoints: Restarted Halpern PDHG](algorithm/base-algorithm.md)

    Uses sparse matrix–vector products and projections at each step.

-   [:lucide-square-terminal: Interfaces](getting-started/index.md#interfaces)

    Provides Python, Julia (JuMP), C, and command-line interfaces.

-   [:lucide-history: Warm starts](guides/python.md#warm-start)

    Accepts primal or dual values from a previous solve.

-   [:lucide-shield-alert: Infeasibility detection](algorithm/termination.md#infeasibility-detection)

    Provides robust detection of primal and dual infeasibility.

-   [:lucide-trending-up: Active-set step size boost](algorithm/step-size.md#active-set-step-size-boost)

    Uses active-set information to enable larger PDHG steps near convergence.

</section>

</div>
