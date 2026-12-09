# SPDX-License-Identifier: Apache-2.0
"""`mojolearn.Array` at the Python boundary (audit parity-tests E, chunk 2, 2026-12-09): the public-class half of the
old package's bindings/mojolearn/tests/test_numpy_free_core.py (last at e8b04101e1^). Its `_buffer`, `_serialize`
(npy / npz codec) and `_array` internals are gone (the core's archive reader and writer have their native checks:
src/checks/native_tests/archive_*.mojo); what remains public is the Array a call returns without NumPy, which no
current test exercised beyond `tolist` (python_capi/tests/test_runtime.py test_without_numpy).

Ported: NumPy views an Array without a copy and writes through it; an empty Array of every dtype converts; from_buffer
is a view over the caller's memory and refuses a non-contiguous one with "contiguous"; from_list, reshape (a view,
-1), ravel, tobytes, the reductions (argmax: the first maximum), astype, copy (new memory), float16, indexing and the
out-of-range IndexError. Expected values are the old test's literals; NumPy only builds inputs and views results.

Names called (python_capi/mojolearn_capi/_runtime.py class Array: from_buffer, from_list, copy, astype, reshape,
ravel, min, max, sum, argmax, address, __array_interface__, dtype, ndim, size, __len__, __getitem__, tolist,
tobytes; exported as mojolearn_capi.Array by __init__.py).

PARALLEL PLAN: independent tests, no shared state: `pytest -n <cores>`.
"""
import struct

import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")
Array = ml.Array


def test_empty_arrays_convert_and_numpy_writes_through():
    nonempty = Array.from_list([0, 0], "<i8")
    exported = np.asarray(nonempty)
    assert exported.__array_interface__["data"][0] == nonempty.address
    exported[0] = 7
    assert nonempty[0] == 7
    for dtype in ("<i8", "<i4", "<f4", "<f8", "<f2"):
        for shape in ((0,), (0, 3), (2, 0)):
            value = Array.from_buffer(np.zeros(shape, dtype=dtype))
            assert value.__array_interface__["data"][0] != 0
            got = np.asarray(value)
            assert got.shape == shape and got.dtype == np.dtype(dtype)
            assert got.size == 0 and got.tobytes() == b""


def test_array_interface_is_zero_copy():
    a = Array.from_list([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], "<f4")
    v = np.asarray(a)
    assert v.dtype == np.float32 and v.shape == (3, 2)
    assert v.__array_interface__["data"][0] == a.__array_interface__["data"][0]
    v[1, 1] = 7.5
    assert a[1, 1] == 7.5, "a write through the NumPy view lands in the Array"
    assert a.tolist() == [[0.0, 0.0], [0.0, 7.5], [0.0, 0.0]]
    addr0 = a.address
    for _ in range(3):
        _ = a.astype("<f8")
        _ = a.reshape((6,))
    assert a.address == addr0


def test_from_buffer_is_a_view_over_numpy():
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    a = Array.from_buffer(x)
    assert a.shape == (3, 4) and a.dtype == "<f4"
    assert a.address == x.ctypes.data
    x[2, 3] = -1.0
    assert a[2, 3] == -1.0
    with pytest.raises(ValueError, match="contiguous"):
        Array.from_buffer(x[:, ::2])


def test_array_surface():
    a = Array.from_list([[1, 2, 3], [4, 5, 6]], "<i4")
    assert a.ndim == 2 and a.size == 6 and a.shape == (2, 3)
    assert len(a) == 2
    assert a[1, 2] == 6 and a[-1, -1] == 6
    assert a.reshape((3, 2)).tolist() == [[1, 2], [3, 4], [5, 6]]
    assert a.reshape(-1).tolist() == [1, 2, 3, 4, 5, 6] and a.ravel().shape == (6,)
    assert a.reshape((3, -1)).__array_interface__["data"][0] == a.__array_interface__["data"][0]
    assert a.tobytes() == struct.pack("<6i", 1, 2, 3, 4, 5, 6)
    assert a.min() == 1 and a.max() == 6 and a.sum() == 21 and a.argmax() == 5
    c = a.copy()
    assert c.tobytes() == a.tobytes() and c.address != a.address
    assert a.astype("<f8").tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    assert a.astype("float32").dtype == "<f4"
    f = Array.from_list([1.0, -2.0, 0.5], "<f2")
    assert f.tolist() == [1.0, -2.0, 0.5] and f.tobytes() == struct.pack("<3e", 1.0, -2.0, 0.5)
    assert np.asarray(f).dtype == np.float16 and np.asarray(f).tolist() == [1.0, -2.0, 0.5]
    assert Array.from_list([1.0, 3.0, 3.0, 2.0], "<f4").argmax() == 1  # the first maximum wins
    with pytest.raises(IndexError):
        Array.from_list([1, 2, 3], "<i4")[5]
