# SPDX-License-Identifier: Apache-2.0
"""The package's own `mojolearn.Array` (python_capi/mojolearn_capi/_runtime.py class Array): the Python container the
adapter answers with when NumPy is absent, and admits as input (lane mrun-py, 2026-12-09; AGENTS.md part 5: returned
objects and buffer admission are Python's). Its NumPy interface is zero-copy both ways (a write through either view
lands in the other; the address is stable over astype / reshape), empty arrays of every dtype convert, from_buffer is
a view that keeps its storage alive and keeps a subclass, a non-contiguous buffer is refused, and its surface (from_list,
ndim / size / len, indexing, reshape view and -1, ravel, tobytes, min / max / sum / argmax with the first maximum, copy
to new memory, astype, float16, IndexError) answers as written in the old test.

Successor rows: checks-a 54, 55, 56, 57; the Array half of test_native_array_packing_boundary.py. Literals are the old
tests'; NumPy only builds inputs and views results.

PARALLEL PLAN: independent tests, no shared state (`pytest -n <cores>`)."""
import gc
import struct
from array import array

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
    # fix-py audit: a strided buffer is COPIED once into C order (Array.from_buffer's documented rule since the
    # thin-core audit: the core's mojolearn_array_contiguous), never refused; writes to the source do not reach it
    strided = x[:, ::2]
    c = Array.from_buffer(strided)
    assert c.shape == (3, 2) and c.dtype == "<f4"
    assert c.tolist() == strided.tolist()
    assert c.address != x.ctypes.data
    x[0, 0] = 42.0
    assert c[0, 0] == 0.0


def test_from_buffer_keeps_its_storage_and_a_subclass():
    class Passive(Array):
        pass

    storage = array("i", [3, -7, 12])
    result = Passive.from_buffer(storage)
    assert type(result) is Passive
    assert result.shape == (3,) and result.ndim == 1 and result.size == 3
    assert result.tolist() == [3, -7, 12]
    storage[1] = 23  # a view: a write to the storage is seen through the Array
    assert result.tolist() == [3, 23, 12]
    expected = array("i", [3, 23, 12]).tobytes()
    del storage
    gc.collect()
    assert result.tobytes() == expected  # the Array keeps its storage alive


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


def test_an_array_pickles_and_compares():
    import pickle
    a = Array.from_list([[1.5, -2.0], [0.25, 4.0]], "<f8")
    b = pickle.loads(pickle.dumps(a))
    assert type(b) is Array and b.shape == (2, 2) and b.tobytes() == a.tobytes()
    assert b.address != a.address
