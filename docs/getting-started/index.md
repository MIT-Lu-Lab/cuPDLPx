---
description: Choose a Python, Julia, command-line, or C interface for cuPDLPx.
---

# Get started

cuPDLPx provides Python, Julia, command-line, and C interfaces. Choose an
interface for installation instructions and examples.

## Hardware requirements

cuPDLPx requires a supported GPU and a compatible driver.
[Prebuilt Python wheels](../guides/python.md#installation) and
[conda packages](../guides/python.md#conda-forge) install the CUDA runtime
automatically. You only need a separate toolkit when building from source.

| GPU | Toolkit for source builds |
| --- | --- |
| NVIDIA GPU | CUDA 12.4+ |
| AMD GPU | ROCm 7.2+ |

## Interfaces

| Interface | Best for |
| --- | --- |
| [Python](../guides/python.md) | Applications using NumPy or SciPy data |
| [Julia](../guides/julia.md) | JuMP and MathOptInterface workflows |
| [Command line](../guides/command-line.md) | Solving MPS files from a shell |
| [C](../guides/c-api.md) | Embedding cuPDLPx in native applications |
