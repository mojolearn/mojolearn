# SPDX-License-Identifier: Apache-2.0
"""One ROCm runtime per process: the adapter's load step (mojolearn_capi/_runtime.py `_rocm_single_runtime`, run once
at import before an AMD column's Mojo runtime and core library are opened).

Ported (audit of lane lost-mechanisms, 2026-12-09, item P5) from the old bindings/linux/test_rocm_runtime.py
(e8b04101e1^), whose subject (bindings/mojolearn/_rocm_runtime.py) moved into the adapter's _runtime.py. /proc/self/maps,
the RTLD_NOLOAD answer and ctypes.CDLL are replaced, so this runs on any box and loads no ROCm library. The old probe
tests (`_backend._probe_box`, `GpuPluginError`) went with the old loader: the library choice is
adapters/select/mojolearn_select.c, whose probes read the kernel driver's topology files and load no HIP library.
"""
import os
from unittest import mock

import pytest

from mojolearn_capi import _runtime as rt  # noqa: E402

TORCH_LIB = "/venv/lib/python3.12/site-packages/torch/lib"
HIP = TORCH_LIB + "/libamdhip64.so"
HSA = TORCH_LIB + "/libhsa-runtime64.so"


def maps(*paths):
    return "".join("7f0000000000-7f0000001000 r-xp 00000000 08:01 %d                %s\n" % (i + 1, p)
                   for i, p in enumerate(paths))


@pytest.fixture
def loads(monkeypatch):
    """Every ctypes.CDLL call of the step: (name, mode); nothing is loaded."""
    seen = []
    monkeypatch.setattr(rt.ctypes, "CDLL", lambda name, *a, **k: seen.append((name, k.get("mode"))))
    monkeypatch.delenv(rt._ROCM_ENV_SWITCH, raising=False)
    return seen


def test_loaded_copies_reads_maps():
    with mock.patch("builtins.open", mock.mock_open(read_data=maps(HIP, HSA, "/usr/lib/libc.so.6", HIP))), \
            mock.patch.object(os.path, "realpath", side_effect=lambda p: p):
        got = rt._rocm_loaded_copies()
    assert got == {"libamdhip64": [HIP], "libhsa-runtime64": [HSA]}


def test_hashed_wheel_names_count():
    hashed = "/x/torch.libs/libamdhip64-1a2b3c4d.so.7"
    with mock.patch("builtins.open", mock.mock_open(read_data=maps(hashed))), \
            mock.patch.object(os.path, "realpath", side_effect=lambda p: p):
        assert rt._rocm_loaded_copies()["libamdhip64"] == [hashed]


def test_nothing_loaded_preloads_the_names_the_runtime_opens(loads):
    empty = {"libamdhip64": [], "libhsa-runtime64": []}
    with mock.patch.object(rt, "_rocm_loaded_copies", return_value=empty):
        rt._rocm_single_runtime()
    assert [name for name, _mode in loads] == list(rt._ROCM_RUNTIME_NAMES)


def test_a_loaded_copy_the_runtime_reuses_is_fine(loads):
    have = {"libamdhip64": [HIP], "libhsa-runtime64": [HSA]}
    with mock.patch.object(rt, "_rocm_loaded_copies", return_value=have):
        rt._rocm_single_runtime()  # RTLD_NOLOAD answers (the stub returns): the bare name reaches the loaded copy
    assert [name for name, _mode in loads] == list(rt._ROCM_RUNTIME_NAMES)
    assert all(mode is not None and mode & os.RTLD_NOLOAD for _name, mode in loads)  # looked, never loaded


def test_a_loaded_copy_the_runtime_would_duplicate_is_refused(monkeypatch):
    def cdll(name, *a, **k):
        if k.get("mode", 0) & os.RTLD_NOLOAD:
            raise OSError("not loaded under that name")
        raise AssertionError("loaded " + name)
    monkeypatch.setattr(rt.ctypes, "CDLL", cdll)
    monkeypatch.delenv(rt._ROCM_ENV_SWITCH, raising=False)
    have = {"libamdhip64": [HIP], "libhsa-runtime64": [HSA]}
    with mock.patch.object(rt, "_rocm_loaded_copies", return_value=have), \
            mock.patch.object(rt, "_rocm_locate", return_value="/opt/rocm-7.2.3/lib/libamdhip64.so.7.2"):
        with pytest.raises(rt.RocmRuntimeConflict) as info:
            rt._rocm_single_runtime()
    msg = str(info.value)
    assert HIP in msg
    assert "LD_LIBRARY_PATH=" + TORCH_LIB in msg
    assert "import mojolearn before torch" in msg


def test_switch_off_does_nothing(loads, monkeypatch):
    monkeypatch.setenv(rt._ROCM_ENV_SWITCH, "0")
    with mock.patch.object(rt, "_rocm_loaded_copies", side_effect=AssertionError("read")):
        rt._rocm_single_runtime()
    assert loads == []
