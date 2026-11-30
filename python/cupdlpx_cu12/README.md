# cupdlpx-cu12

CUDA 12 backend for [cuPDLPx](https://github.com/MIT-Lu-Lab/cuPDLPx), a
GPU-accelerated first-order solver for large-scale linear programming.

This package is not meant to be used on its own. Install it through the `cu12`
extra of `cupdlpx`:

```bash
python -m pip install "cupdlpx[cu12]"
```

`import cupdlpx` uses this backend when the default CUDA 13 build cannot run:
for NVIDIA drivers that support CUDA 12.4 to 12.x, and for GPUs with compute
capability 5.0 to 7.2. Set `CUPDLPX_BACKEND=cu12` to use it explicitly.

See the [Python guide](https://mit-lu-lab.github.io/cuPDLPx/guides/python.html)
for installation details and the solver API.
