# SPDX-License-Identifier: Apache-2.0
"""A DEVICE ARRAY THE CALLER OWNS at the Python boundary (lane forms-c; capi/mojolearn_core.h MOJOLEARN_LAYOUT_DEVICE,
`mojolearn_device_array`): the runtime describes a framework array that lives on a device by its DLPack layout
(`_runtime._device_array`), lends it in a run's array block with MOJOLEARN_LAYOUT_DEVICE (`_block_arrays`), and picks
the device route of run_torch only for arrays on a device (`_runtime._on_device`). Only a device framework's OWN class
is asked its device (`_runtime._device_framework`: PyTorch / CuPy / JAX / TensorFlow by exact type identity, or a class
a framework adapter registers, as mojolearn.adapters.max registers max.driver.Buffer); any other object's DLPack hooks
never run (audit owed-py). The 22 descriptor words are read from a NumPy array's own DLPack export
(`_runtime._dlpack_lent`), and the route through a stand-in class REGISTERED as a framework's own, as an adapter
registers its class (no GPU is needed); the run itself on a CUDA / ROCm device is checked on the box
(tools/check_native_adapters.py run_torch with a GPU tensor).

PARALLEL PLAN: every test is independent; `pytest -n <cores>` splits them.
"""
import ctypes

import pytest

np = pytest.importorskip("numpy")

from mojolearn_capi import _runtime as rt  # noqa: E402


class _OnDevice:
    """A NumPy array presented as if it lived on CUDA device `ordinal` (its DLPack capsule is NumPy's own). `asked`
    counts the calls of its `__dlpack_device__`."""
    asked = 0

    def __init__(self, arr, kind=2, ordinal=0):
        self.arr, self.kind, self.ordinal = arr, kind, ordinal

    def __dlpack_device__(self):
        type(self).asked += 1
        return (self.kind, self.ordinal)

    def __dlpack__(self, stream=None):
        return self.arr.__dlpack__()


@pytest.fixture
def registered():
    """`_OnDevice` registered as the own array class of a framework named "standin" (the registry a framework adapter
    fills: `_runtime._DEVICE_CLASSES`), removed after the test."""
    rt._DEVICE_CLASSES[_OnDevice] = "standin"
    try:
        yield
    finally:
        rt._DEVICE_CLASSES.pop(_OnDevice, None)


def test_host_arrays_take_the_host_path():
    a = np.ones((2, 3), dtype=np.float32)
    assert rt._device_array(a) is None
    assert not rt._on_device(a)
    assert not rt._on_device([1.0, 2.0])


def test_an_unregistered_dlpack_exporter_is_never_asked():
    # audit owed-py: a caller's object that is no device framework's own class takes the host route; its
    # `__dlpack_device__` and `__dlpack__` never run
    _OnDevice.asked = 0
    a = _OnDevice(np.ones(2, dtype=np.float32))
    assert rt._device_framework(_OnDevice) is None
    assert rt._device_array(a) is None
    assert not rt._on_device(a)
    assert rt._device_of(a) is None
    assert _OnDevice.asked == 0


def test_descriptor_words_of_a_device_array():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    lent = rt._dlpack_lent(a, a, 2, 1)
    d = lent.desc
    assert len(d) == rt._W["DEVICE_ARRAY_WORDS"] == 22
    assert d[0] == a.__array_interface__["data"][0]
    assert (d[1], d[2], d[3], d[4], d[5]) == (0, 2, 2, 1, 0)  # float32, rank 2, CUDA, ordinal 1, stream 0
    assert (d[6], d[7], d[14], d[15]) == (3, 4, 16, 4)  # extents, byte strides
    assert lent.rank == 2 and lent.shape == (3, 4) and lent.dtype == 0


def test_rocm_metal_and_unknown_devices_keep_their_vendor_for_the_core():
    a = np.zeros(5, dtype=np.int64)
    assert rt._dlpack_lent(a, a, 10, 0).desc[3] == 3  # kDLROCM -> MOJOLEARN_VENDOR_HIP
    assert rt._dlpack_lent(a, a, 8, 0).desc[3] == 1  # kDLMetal -> MOJOLEARN_VENDOR_METAL (core refuses)
    assert rt._dlpack_lent(a, a, 9, 0).desc[3] == 1009  # any other: the core refuses "an unknown device"
    assert rt._dlpack_lent(a, a, 2, 0).desc[1] == 3  # int64


def test_strided_view_and_unknown_dtype():
    a = np.arange(20, dtype=np.float64).reshape(4, 5)[:, ::2]
    lent = rt._dlpack_lent(a, a, 2, 0)
    assert lent.desc[1] == 1 and (lent.desc[14], lent.desc[15]) == (40, 16)
    z = np.zeros(3, dtype=np.int16)
    assert rt._dlpack_lent(z, z, 2, 0).desc[1] == 255  # refused by the core in words


def test_a_registered_class_takes_the_device_route(registered):
    a = np.ones((2, 2), dtype=np.float32)
    lent = rt._device_array(_OnDevice(a, kind=2, ordinal=1))
    assert lent is not None and lent.desc[3] == 2 and lent.desc[4] == 1
    assert rt._on_device(_OnDevice(a))
    assert rt._device_array(_OnDevice(a, kind=1)) is None  # kDLCPU: the host path


def test_block_marks_a_device_array():
    a = np.ones((2, 2), dtype=np.float32)
    lent = rt._dlpack_lent(a, a, 2, 0)
    spec = ("tensors", 0, ("F32",), False, True)
    n, keys, addrs, ranks, shapes, dtypes, keep = rt._block_arrays((spec,), ((lent,),))
    assert n == 1 and keys is None
    assert dtypes[0] == 0 | rt._W["LAYOUT_DEVICE"] and ranks[0] == 2
    assert ctypes.cast(addrs, ctypes.POINTER(ctypes.c_void_p))[0] == ctypes.addressof(lent.desc)


def test_a_device_array_of_a_framework_with_no_hooks_is_refused_by_name(registered):
    a = _OnDevice(np.ones(2, dtype=np.float32))
    with pytest.raises(TypeError, match="a device array of standin cannot be run here"):
        rt._torch_run(None, lambda block: None, (a,))
