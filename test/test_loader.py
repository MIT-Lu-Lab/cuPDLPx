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

import sys
from types import SimpleNamespace

import pytest

from cupdlpx import _core

CU13 = SimpleNamespace(VERSION="0.4.1", CUDA_VERSION="13.5.0", CUSPARSE_VERSION=12904, PIP_CUDA="13")
CU13_SOURCE = SimpleNamespace(VERSION="0.4.1", CUDA_VERSION="13.1.0", CUSPARSE_VERSION=12701, PIP_CUDA="")
CU12 = SimpleNamespace(VERSION="0.4.1", CUDA_VERSION="12.9.1", CUSPARSE_VERSION=12510, PIP_CUDA="12")
HIP = SimpleNamespace(VERSION="0.4.1", CUDA_VERSION="", CUSPARSE_VERSION=0, PIP_CUDA="")
CUSPARSE_12_2 = ("/cuda-12.3/libcusparse.so.12", 12201)
CUSPARSE_12_9 = ("/cuda-12.9/libcusparse.so.12", 12510)
CUSPARSE_13_0 = ("/cuda-13.0/libcusparse.so.12", 12603)
CUSPARSE_13_5 = ("/cuda-13.5/libcusparse.so.12", 12904)


@pytest.mark.parametrize(
    "capabilities, driver_result, expected, driver_called",
    [
        ([], (7, 0), None, False),
        ([(8, 0)], (7, 0), (8, 0), False),
        ([(7, 0), (7, 0)], (8, 0), (7, 0), False),
        ([(7, 0), (8, 0)], (8, 0), (8, 0), True),
        ([(8, 0), None], (7, 0), (7, 0), True),
        ([(7, 0), (8, 0)], None, None, True),
    ],
)
def test_device0_capability(monkeypatch, capabilities, driver_result, expected, driver_called):
    calls = []
    monkeypatch.setattr(_core, "_nvml_capabilities", lambda: capabilities)
    monkeypatch.setattr(_core, "_driver_device0_capability", lambda: calls.append(1) or driver_result)
    assert _core._device0_capability() == expected
    assert bool(calls) == driver_called


def test_suitable_backend():
    assert _core._unsuitable("cupdlpx", CU13, 13020, (9, 0), [CUSPARSE_13_5], False) is None
    assert _core._unsuitable("cupdlpx", CU13, None, None, [], False) is None
    assert _core._unsuitable("cupdlpx_cu12", CU12, 12040, (9, 0), [CUSPARSE_12_9], False) is None


def test_older_cuda13_cusparse_allowed_for_cuda13():
    assert _core._unsuitable("cupdlpx", CU13, 13020, (9, 0), [CUSPARSE_13_0], False) is None
    assert _core._unsuitable("cupdlpx", CU13_SOURCE, 13020, (9, 0), [CUSPARSE_13_0], False) is None


def test_cuda12_cusparse_rejects_cuda13():
    reason = _core._unsuitable("cupdlpx", CU13, 13020, (9, 0), [CUSPARSE_12_9], True)
    assert "uses CUDA 13" in reason and "12.5.10 from CUDA 12" in reason and CUSPARSE_12_9[0] in reason


def test_cuda13_cusparse_rejects_cuda12():
    reason = _core._unsuitable("cupdlpx_cu12", CU12, 13020, (9, 0), [CUSPARSE_13_0], True)
    assert "uses CUDA 12" in reason and "12.6.3 from CUDA 13" in reason


def test_cusparse_without_spmv_preprocess_rejects_cuda12():
    reason = _core._unsuitable("cupdlpx_cu12", CU12, 12040, (9, 0), [CUSPARSE_12_2], True)
    assert "cuSPARSE 12.3.0 or newer" in reason and "12.2.1" in reason


def test_build_without_cuda_skips_cusparse_check():
    assert _core._unsuitable("cupdlpx", HIP, None, None, [CUSPARSE_12_2], False) is None


def test_old_driver_rejects_cuda13():
    reason = _core._unsuitable("cupdlpx", CU13, 12040, None, [], False)
    assert "CUDA 13.0 or newer" in reason and "supports CUDA 12.4" in reason
    assert _core._unsuitable("cupdlpx", CU13, 12040, None, [], True) is None


def test_driver_older_than_cuda_12_4_rejects_cuda12():
    reason = _core._unsuitable("cupdlpx_cu12", CU12, 12020, None, [], False)
    assert "CUDA 12.4 or newer" in reason and "supports CUDA 12.2" in reason
    assert _core._unsuitable("cupdlpx_cu12", CU12, 12040, None, [], False) is None
    assert _core._unsuitable("cupdlpx_cu12", CU12, 12020, None, [], True) is None


def test_old_gpu_rejects_cuda13():
    assert "compute capability 7.5" in _core._unsuitable("cupdlpx", CU13, 13020, (7, 0), [], False)
    assert _core._unsuitable("cupdlpx", CU13, 13020, (7, 0), [], True) is None
    assert _core._unsuitable("cupdlpx_cu12", CU12, 13020, (7, 0), [], False) is None


def test_format_versions():
    assert _core._format_cusparse(12801) == "12.8.1"
    assert _core._format_cusparse(12510) == "12.5.10"
    assert _core._format_cuda(13020) == "13.2"


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or _core._cuda_major(_core.build_info) is None,
    reason="needs a CUDA build on Linux",
)
def test_loaded_cusparse_matches_current_backend():
    loaded = _core._loaded_cusparse()
    assert loaded
    assert _core._unsuitable("cupdlpx", _core.build_info, None, None, loaded, True) is None


def _fake_backends(monkeypatch, loaded_sequence, failing=()):
    infos = {"cupdlpx": CU13, "cupdlpx_cu12": CU12}
    loaded = iter(loaded_sequence)
    imported = []

    def import_module(name):
        imported.append(name)
        if name.split(".")[0] in failing:
            raise ImportError(f"cannot load {name}")
        return SimpleNamespace(name=name)

    monkeypatch.delenv("CUPDLPX_BACKEND", raising=False)
    monkeypatch.setattr(_core, "_build_info", infos.get)
    monkeypatch.setattr(_core, "_package_version", lambda: "0.4.1")
    monkeypatch.setattr(_core, "_driver_cuda_version", lambda: 13020)
    monkeypatch.setattr(_core, "_device0_capability", lambda: (8, 0))
    monkeypatch.setattr(_core, "_loaded_cusparse", lambda: next(loaded))
    monkeypatch.setattr(_core, "_preload_nvidia_libs", lambda *args: None)
    monkeypatch.setattr(_core, "importlib", SimpleNamespace(import_module=import_module))
    return imported


def test_load_backend_falls_back_to_cuda12_after_cuda12_cusparse(monkeypatch):
    imported = _fake_backends(monkeypatch, [[CUSPARSE_12_9], [CUSPARSE_12_9]])
    module, name, info = _core._load_backend()
    assert name == "cu12" and imported == ["cupdlpx_cu12._cupdlpx_core"]


def test_load_backend_rescans_cusparse_after_failed_import(monkeypatch):
    _fake_backends(monkeypatch, [[], [CUSPARSE_13_5]], failing=("cupdlpx",))
    with pytest.raises(ImportError, match=r"cannot load cupdlpx\._cupdlpx_core.*uses CUDA 12.*from CUDA 13"):
        _core._load_backend()


def test_load_backend_reports_old_gpu(monkeypatch):
    _fake_backends(monkeypatch, [[], []])
    monkeypatch.setattr(_core, "_BACKEND_PACKAGES", ("cupdlpx",))
    monkeypatch.setattr(_core, "_device0_capability", lambda: (7, 0))
    with pytest.raises(ImportError, match=r"compute capability 7\.5.*cupdlpx\[cu12\]"):
        _core._load_backend()


def test_load_backend_rejects_unknown_forced_backend(monkeypatch):
    monkeypatch.setenv("CUPDLPX_BACKEND", "cu11")
    with pytest.raises(ImportError, match="CUPDLPX_BACKEND"):
        _core._load_backend()


def test_load_backend_returns_current_backend():
    module, name, info = _core._load_backend()
    assert module is _core._core
    assert name == _core.backend
