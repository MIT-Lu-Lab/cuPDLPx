---
description: Requirements and installation for using cuPDLPx from Julia through CuPDLPx.jl.
---

# Julia interface

CuPDLPx.jl provides a Julia wrapper for cuPDLPx and an interface to JuMP.

## Software requirements

The Julia interface requires Julia 1.10+.

See [hardware requirements](../getting-started/index.md#hardware-requirements)
for supported GPUs and required CUDA or ROCm versions.

## Installation

Install CuPDLPx.jl from the Julia package manager:

```julia
import Pkg
Pkg.add("CuPDLPx")
```

The package installs the cuPDLPx binaries automatically; a separate source
build is not normally required.

## Quickstart

This example solves the same LP as the [Python quickstart](python.md#quickstart)
using JuMP:

```julia
using JuMP, CuPDLPx

model = Model(CuPDLPx.Optimizer)
set_attribute(model, "time_sec_limit", 60.0)
set_attribute(model, "eps_optimal_relative", 1e-6)
set_attribute(model, "eps_feasible_relative", 1e-6)

@variable(model, x1 >= 0)
@variable(model, x2 >= 0)
@objective(model, Min, x1 + x2)
@constraint(model, x1 + 2x2 == 5)
@constraint(model, x2 <= 2)
@constraint(model, 3x1 + 2x2 <= 8)

optimize!(model)

if termination_status(model) == OPTIMAL
    println("objective: ", objective_value(model))
    println("x: ", value.([x1, x2]))
else
    println("solver stopped with ", termination_status(model))
end
```

CuPDLPx.jl uses the standard JuMP and MathOptInterface APIs for model
construction, parameters, and results. See the [CuPDLPx.jl
documentation](https://jump.dev/JuMP.jl/stable/packages/CuPDLPx/){ target="_blank" rel="noopener noreferrer" }
and the [parameter reference](../reference/parameters.md).
