---
description: GPU selection, tolerance tuning, scaling warnings, memory usage, and Python backend troubleshooting for cuPDLPx.
---

# Troubleshooting and tuning

Practical tips for selecting GPUs, tuning accuracy, diagnosing numerical
warnings, and managing GPU memory and Python CUDA backends.

## Select a GPU

cuPDLPx uses device `0` among the GPUs visible to the process. Use the standard
environment variables to target a specific device:

=== "NVIDIA (CUDA)"

    ```bash
    CUDA_VISIBLE_DEVICES=1 ./build/cupdlpx problem.mps.gz results
    ```

    In Python, set `CUDA_VISIBLE_DEVICES` before starting Python or before
    `import cupdlpx`, because backend selection inspects GPU `0` at import
    time:

    ```bash
    CUDA_VISIBLE_DEVICES=1 python solve.py
    ```

=== "AMD (ROCm)"

    ```bash
    HIP_VISIBLE_DEVICES=1 ./build/cupdlpx problem.mps.gz results
    ```

    `ROCR_VISIBLE_DEVICES` is also respected by the ROCm runtime.

## Accuracy, norms, and polishing

The defaults (`1e-4` relative tolerances under the $\ell_2$ norm) balance speed
and solution quality for large-scale LPs.

- For **higher accuracy**, reduce `OptimalityTol` and `FeasibilityTol`
  (`eps_optimal_relative` / `eps_feasible_relative`, `--eps_opt` /
  `--eps_feas`) to `1e-6` or `1e-8`.
- To focus on the **largest single violation**, set `OptimalityNorm`
  (`optimality_norm`, `--opt_norm`) to `linf` (`NORM_TYPE_L_INF` in C).
  The [feasibility test](../algorithm/termination.md#optimality-conditions)
  still normalizes the largest absolute violation before comparing it with
  `FeasibilityTol`.
- For **tighter feasibility after the solve**, enable
  [feasibility polishing](../algorithm/feasibility-polishing.md)
  (`FeasibilityPolishing=True`, `feasibility_polishing=true`, `-f`). Check the
  final objective gap afterward, because polishing can widen the gap while
  leaving the status as `OPTIMAL`.

See [Parameters](../reference/parameters.md#accuracy-and-termination) for all
tolerance settings.

## Warm starts ignored

Warm starts require presolve to be disabled (`Presolve=False` in Python,
`params.presolve = false` in C). If presolve is left enabled, cuPDLPx prints a
warning and ignores the provided starting vectors rather than raising an error.
See [Presolve and postsolve](../algorithm/presolve.md#postsolve).

## Badly scaled models and warnings

During preprocessing, cuPDLPx writes a warning to `stderr` if:

- any constraint matrix entry has $|a_{ij}| \ge 10^{15}$, or
- any objective coefficient has $|c_j| \ge 10^{20}$.

Preprocessing also drops constraint matrix entries with $|a_{ij}| \le$
`matrix_zero_tol` (default `1e-9`) and replaces bounds at or beyond
$\pm$`infinite_bound` (default `1e20`) with $\pm\infty$.

If a model triggers scaling warnings or converges slowly:

1. Reformulate or rescale variable and constraint units to avoid extreme
   coefficients.
2. Keep presolve and the default
   [preconditioning](../algorithm/preconditioning.md) stages enabled.
3. Adjust `matrix_zero_tol` or `infinite_bound` only if the problem genuinely
   contains meaningful coefficients below `1e-9` or finite bounds at or above
   `1e20`.

## GPU memory usage

Device memory consumption is larger than a single copy of $A$:

- cuPDLPx stores both $A$ and $A^\top$ in CSR format for fast non-transposed
  [SpMV](../implementation/sparse-matrix-vector-products.md).
- On CUDA 13.3+, `cusparseSpMVOp` can request a larger temporary buffer than
  `cusparseSpMV`.
- When [infeasibility detection](../algorithm/termination.md#infeasibility-detection)
  is enabled (the default), cuPDLPx also stores $|A|$ and $|A^\top|$ value
  arrays and the work buffers for the sparse products that test the ray
  candidates.

If a large instance runs out of GPU memory:

- **Keep presolve enabled** so PSLP reduces the matrix before GPU transfer.
- **Disable infeasibility detection** (`InfeasibilityDetection=False`,
  `infeasibility_detection=false`, or `--no_infeasibility_detection`) when the
  model is known to be feasible and bounded.

## Python CUDA backend conflicts

If `import cupdlpx` raises `ImportError: No usable cuPDLPx GPU backend`,
check the driver, GPU, and cuSPARSE versions in the error message.

- **Older NVIDIA driver or GPU.** The default PyPI wheel targets CUDA 13
  (driver R580+ and compute capability 7.5+). The CUDA 12 backend requires
  a driver supporting CUDA 12.4+ (R550+) and compute capability 5.0+.

    ```bash
    python -m pip install "cupdlpx[cu12]"
    ```

- **cuSPARSE already loaded.** On Linux, the default CUDA 13 wheel conflicts
  with `libcusparse` from CUDA 12 if PyTorch or another package has already
  loaded it. Without the CUDA 12 backend, `import cupdlpx` fails. If the
  loaded cuSPARSE version is **12.3.0 or newer**, install `cupdlpx[cu12]`
  using the command above. cuPDLPx then selects `cu12` automatically. For
  older versions, update the package that loads cuSPARSE and restart Python,
  or run cuPDLPx in a separate environment.
- **Manual selection.** Set `CUPDLPX_BACKEND=cu12`, `CUPDLPX_BACKEND=cu13`,
  or `CUPDLPX_BACKEND=source` (for a source build) before importing cuPDLPx.
  The loader still checks the compatibility of any cuSPARSE library already
  loaded in the process.
