---
title: Home
description: cuPDLPx is an open-source, GPU-accelerated first-order solver for large-scale linear programming.
hide:
  - navigation
  - toc
---

<div class="cupdlpx-home" markdown>

<section class="cupdlpx-home__hero" markdown>

<div class="cupdlpx-home__hero-inner" markdown>

# cuPDLPx: Solve linear programs at GPU scale.

<span class="cupdlpx-home__tagline">An open&#8209;source, GPU&#8209;accelerated first&#8209;order solver for large&#8209;scale linear&nbsp;programming.</span><br>
Supports NVIDIA GPUs via CUDA and AMD GPUs via ROCm.

<div class="cupdlpx-home__actions">
  <a class="md-button md-button--primary" href="getting-started/index.html">Get started</a>
  <a class="md-button" href="algorithm/index.html">Algorithm overview</a>
</div>

<div class="cupdlpx-home__install" markdown>

**Python 3.11+** · Linux (x86_64 or aarch64) · NVIDIA CUDA 13

```bash
pip install cupdlpx
```

[CUDA 12](guides/python.md#cuda-12) ·
[AMD ROCm](guides/python.md#build-from-source) ·
[conda-forge](guides/python.md#conda-forge) ·
[Julia](guides/julia.md) · [C library](guides/c-api.md) ·
[CLI](guides/command-line.md)

</div>

</div>

</section>

<section class="cupdlpx-home__highlights" markdown>

<div class="cupdlpx-home__grid" markdown>

<div class="cupdlpx-home__card" markdown>

### Restarted Halpern PDHG

Reflected Halpern updates, fixed-point-error adaptive restarts, PID-controlled
primal weights, and active-set step size boosting.

[Algorithm overview](algorithm/index.md)

</div>

<div class="cupdlpx-home__card" markdown>

### Built for modern GPUs

cuPDLPx keeps sparse matrices and iterates on the GPU. Fused kernels reduce
memory traffic, and CUDA or HIP Graphs reduce launch overhead.

[Implementation](implementation/index.md)

</div>

<div class="cupdlpx-home__card" markdown>

### Python, Julia, C, and the CLI

All four interfaces support PSLP presolve, ray-based infeasibility detection,
and optional feasibility polishing.

[Get started](getting-started/index.md)

</div>

<div class="cupdlpx-home__card" markdown>

### Research and citation

Apache 2.0 licensed, backed by our computational and theoretical papers on
restarted Halpern PDHG for linear programming.

[Papers & citation](citation.md) · [GitHub](https://github.com/MIT-Lu-Lab/cuPDLPx)

</div>

</div>

</section>

</div>
