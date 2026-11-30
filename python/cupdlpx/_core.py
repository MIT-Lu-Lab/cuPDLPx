# Copyright 2025 Haihao Lu
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import ctypes
import glob
import importlib
import os
import subprocess
import sys
from importlib import metadata

_BACKEND_PACKAGES = ("cupdlpx", "cupdlpx_cu12")
_FORCED_PACKAGE = {"cu13": "cupdlpx", "source": "cupdlpx", "cu12": "cupdlpx_cu12"}
_NVIDIA_LIB_DIRS = {
    "13": ("nvidia/cu13/lib",),
    "12": ("nvidia/nvjitlink/lib", "nvidia/cuda_runtime/lib", "nvidia/cublas/lib", "nvidia/cusparse/lib"),
}
_NVIDIA_LIB_ORDER = ("libnvJitLink", "libcudart", "libcublasLt", "libcublas", "libcusparse")
_MIN_DRIVER_CUDA = {12: 12040, 13: 13000}
_MIN_COMPUTE_CAPABILITY = {12: (5, 0), 13: (7, 5)}
_MIN_CUSPARSE = {12: 12300, 13: 12600}
_NVML_ERROR_NO_PERMISSION = 4
_DEVICE0_QUERY = """
import ctypes
import os

lib = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
device, major, minor = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
if (
    lib.cuInit(0) == 0
    and lib.cuDeviceGet(ctypes.byref(device), 0) == 0
    and lib.cuDeviceGetAttribute(ctypes.byref(major), 75, device) == 0
    and lib.cuDeviceGetAttribute(ctypes.byref(minor), 76, device) == 0
):
    print(major.value, minor.value)
"""


def _driver_cuda_version():
    names = ("nvcuda.dll",) if os.name == "nt" else ("libcuda.so.1", "libcuda.so")
    for name in names:
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue
        version = ctypes.c_int(0)
        if lib.cuDriverGetVersion(ctypes.byref(version)) == 0:
            return version.value
    return None


def _nvml_capabilities():
    names = ("nvml.dll",) if os.name == "nt" else ("libnvidia-ml.so.1", "libnvidia-ml.so")
    for name in names:
        try:
            lib = ctypes.CDLL(name)
            if lib.nvmlInit_v2() != 0:
                return []
        except (OSError, AttributeError):
            continue
        try:
            count = ctypes.c_uint(0)
            if lib.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0:
                return []
            capabilities = []
            for index in range(count.value):
                handle = ctypes.c_void_p()
                status = lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle))
                if status == _NVML_ERROR_NO_PERMISSION:
                    continue
                major, minor = ctypes.c_int(0), ctypes.c_int(0)
                if (
                    status != 0
                    or lib.nvmlDeviceGetCudaComputeCapability(handle, ctypes.byref(major), ctypes.byref(minor)) != 0
                ):
                    capabilities.append(None)
                else:
                    capabilities.append((major.value, minor.value))
            return capabilities
        except AttributeError:
            return []
        finally:
            lib.nvmlShutdown()
    return []


def _driver_device0_capability():
    if not os.path.basename(sys.executable or "").lower().startswith("python"):
        return None
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-c", _DEVICE0_QUERY], capture_output=True, text=True, timeout=60, check=False
        )
        major, minor = (int(value) for value in result.stdout.split())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return major, minor


def _device0_capability():
    capabilities = _nvml_capabilities()
    if not capabilities:
        return None
    if None not in capabilities and len(set(capabilities)) == 1:
        return capabilities[0]
    return _driver_device0_capability()


def _loaded_cusparse():
    if not sys.platform.startswith("linux"):
        return []
    try:
        with open("/proc/self/maps") as maps:
            fields = [line.split(None, 5) for line in maps if "libcusparse.so" in line]
    except OSError:
        return []
    loaded = []
    for path in sorted({field[5].strip() for field in fields if len(field) == 6}):
        try:
            lib = ctypes.CDLL(path)
            version = 0
            for scale, prop in ((1000, 0), (100, 1), (1, 2)):
                value = ctypes.c_int(0)
                if lib.cusparseGetProperty(prop, ctypes.byref(value)) != 0:
                    raise OSError(path)
                version += scale * value.value
        except (OSError, AttributeError):
            continue
        if version // 1000 == 12:
            loaded.append((path, version))
    return loaded


def _format_cusparse(version):
    return f"{version // 1000}.{version % 1000 // 100}.{version % 100}"


def _format_cuda(version):
    return f"{version // 1000}.{version % 1000 // 10}"


def _cuda_major(info):
    if info is None or not info.CUDA_VERSION:
        return None
    return int(info.CUDA_VERSION.split(".")[0])


def _cusparse_cuda_major(version):
    return 12 if version < _MIN_CUSPARSE[13] else 13


def _unsuitable(package, info, driver, capability, loaded_cusparse, forced):
    major = _cuda_major(info)
    for path, version in loaded_cusparse if major in _MIN_CUSPARSE else ():
        loaded_major = _cusparse_cuda_major(version)
        if loaded_major != major:
            return (
                f"{package} uses CUDA {major}, but cuSPARSE {_format_cusparse(version)} from CUDA {loaded_major} "
                f"is already loaded from {path}"
            )
        if version < _MIN_CUSPARSE[major]:
            return (
                f"{package} needs cuSPARSE {_format_cusparse(_MIN_CUSPARSE[major])} or newer, but cuSPARSE "
                f"{_format_cusparse(version)} is already loaded from {path}"
            )
    if forced:
        return None
    minimum_driver = _MIN_DRIVER_CUDA.get(major, major * 1000 if major else 0)
    if driver and minimum_driver and driver < minimum_driver:
        return (
            f"{package} needs a driver supporting CUDA {_format_cuda(minimum_driver)} or newer, but the driver "
            f"supports CUDA {_format_cuda(driver)}"
        )
    minimum = _MIN_COMPUTE_CAPABILITY.get(major)
    if capability and minimum and capability < minimum:
        return (
            f"{package} needs a GPU with compute capability {minimum[0]}.{minimum[1]} or newer, "
            f"but GPU 0 has {capability[0]}.{capability[1]}"
        )
    return None


def _build_info(package):
    try:
        return importlib.import_module(f"{package}._build_info")
    except ImportError:
        return None


def _preload_nvidia_libs(package, pip_cuda, skip):
    if os.name == "nt" or pip_cuda not in _NVIDIA_LIB_DIRS:
        return
    module = sys.modules.get(package) or importlib.import_module(package)
    roots = [os.path.dirname(os.path.dirname(os.path.abspath(module.__file__)))] + [p for p in sys.path if p]
    for root in roots:
        dirs = [os.path.join(root, d) for d in _NVIDIA_LIB_DIRS[pip_cuda]]
        if not all(os.path.isdir(d) for d in dirs):
            continue
        libs = [lib for d in dirs for lib in glob.glob(os.path.join(d, "lib*.so.*"))]
        for prefix in _NVIDIA_LIB_ORDER:
            if prefix in skip:
                continue
            for lib in sorted(libs):
                if os.path.basename(lib).startswith(prefix + ".so."):
                    try:
                        ctypes.CDLL(lib, mode=ctypes.RTLD_LOCAL)
                    except OSError:
                        pass
        return


def _package_version():
    try:
        return metadata.version("cupdlpx")
    except metadata.PackageNotFoundError:
        return None


def _load_backend():
    forced = os.environ.get("CUPDLPX_BACKEND")
    if forced and forced not in _FORCED_PACKAGE:
        raise ImportError(f"CUPDLPX_BACKEND must be one of {sorted(_FORCED_PACKAGE)}, got {forced!r}")
    driver = _driver_cuda_version()
    capability = _device0_capability()
    version = _package_version()

    reasons = []
    for package in _BACKEND_PACKAGES:
        if forced and _FORCED_PACKAGE[forced] != package:
            continue
        info = _build_info(package)
        if info is None and package != "cupdlpx":
            continue
        if package != "cupdlpx" and version and info.VERSION and info.VERSION != version:
            reasons.append(f"{package} {info.VERSION} does not match cupdlpx {version}")
            continue
        loaded_cusparse = _loaded_cusparse()
        reason = _unsuitable(package, info, driver, capability, loaded_cusparse, bool(forced))
        if reason:
            reasons.append(reason)
            continue
        if info is not None and info.PIP_CUDA:
            _preload_nvidia_libs(package, info.PIP_CUDA, ("libcusparse",) if loaded_cusparse else ())
        try:
            module = importlib.import_module(f"{package}._cupdlpx_core")
        except ImportError as error:
            reasons.append(f"{package}: {error}")
            continue
        if package == "cupdlpx_cu12":
            name = "cu12"
        elif info is not None and info.PIP_CUDA:
            name = f"cu{info.PIP_CUDA}"
        else:
            name = "source"
        return module, name, info

    detail = "; ".join(reasons) if reasons else "no backend is installed"
    raise ImportError(
        "No usable cuPDLPx GPU backend (" + detail + "). cupdlpx needs a driver supporting CUDA 13.0 and a GPU "
        "with compute capability 7.5 or newer; install cupdlpx[cu12] for drivers supporting CUDA 12.4 or newer "
        "and GPUs with compute capability 5.0 or newer."
    )


_core, backend, build_info = _load_backend()
solve_once = _core.solve_once
get_default_params = _core.get_default_params
validate_params = _core.validate_params
read_mps = _core.read_mps
