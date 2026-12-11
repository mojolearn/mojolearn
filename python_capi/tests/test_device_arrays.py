# SPDX-License-Identifier: Apache-2.0
"""DLPACK AT THE PYTHON BOUNDARY (lane interchange, 2026-12-10; was lane forms-c's device-array test; capi/mojolearn_core.h
"DLPACK AND THE ARROW C DATA INTERFACE"). Only what is Python's:
  * only an admitted library's OWN class (`_runtime._device_framework`: PyTorch / CuPy / JAX / TensorFlow by exact type
    identity, or a class a framework adapter registers) is asked for its DLPack export; a caller's object's hooks never
    run;
  * the export is described by the CORE (mojolearn_dlpack_describe): a host tensor is the strided descriptor of its own
    memory (no copy), a CUDA / ROCm tensor the device-array words, a Metal / unknown device and an unknown major version
    refused in the core's words; the capsule is never consumed (its own destructor calls the deleter);
  * a device array goes in a run's block with LAYOUT_DEVICE; a framework with no output hooks is refused by name;
  * SAME TYPE OUT: a call whose first array argument is an admitted library's array answers that library's arrays
    (`_same_type`, its from_dlpack); this package's Array exports DLPack and the Arrow PyCapsule interface;
  * with PyTorch installed: a host tensor X / y gives the same prediction bytes as the NumPy arrays, answered as a tensor.
What the core reads (the words, the bits) is in the native check core/checks native_tests/interchange_check.mojo.

PARALLEL PLAN: every test is independent; `pytest -n <cores>` splits them.
"""
import ctypes
import sys

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402
from mojolearn_capi import _runtime as rt  # noqa: E402


class _OnDevice:
    """A stand-in for a framework's array: its DLPack export is `capsule()` (NumPy's own, or a made tensor), its
    device `(kind, ordinal)`. `asked` counts the calls of its `__dlpack_device__`."""
    asked = 0

    def __init__(self, arr, kind=1, ordinal=0, capsule=None):
        self.arr, self.kind, self.ordinal, self.capsule = arr, kind, ordinal, capsule

    def __dlpack_device__(self):
        type(self).asked += 1
        return (self.kind, self.ordinal)

    def __dlpack__(self, stream=None, max_version=None):
        return self.capsule() if self.capsule is not None else self.arr.__dlpack__()


@pytest.fixture
def registered():
    """`_OnDevice` registered as the own array class of a framework named "standin" (the registry a framework adapter
    fills: `_runtime._DEVICE_CLASSES`), with a from_dlpack that tags its answer; removed after the test."""
    rt._DEVICE_CLASSES[_OnDevice] = "standin"
    rt._FROM_DLPACK["standin"] = lambda a: ("standin", a)
    try:
        yield
    finally:
        rt._DEVICE_CLASSES.pop(_OnDevice, None)
        rt._FROM_DLPACK.pop("standin", None)


class _DLTensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32),
                ("ndim", ctypes.c_int32), ("code", ctypes.c_uint8), ("bits", ctypes.c_uint8),
                ("lanes", ctypes.c_uint16), ("shape", ctypes.c_void_p), ("strides", ctypes.c_void_p),
                ("byte_offset", ctypes.c_uint64)]


class _Managed(ctypes.Structure):
    _fields_ = [("tensor", _DLTensor), ("manager_ctx", ctypes.c_void_p), ("deleter", ctypes.c_void_p)]


class _Versioned(ctypes.Structure):
    _fields_ = [("major", ctypes.c_uint32), ("minor", ctypes.c_uint32), ("manager_ctx", ctypes.c_void_p),
                ("deleter", ctypes.c_void_p), ("flags", ctypes.c_uint64), ("tensor", _DLTensor)]


def _tensor(arr, device_type, device_id=0, code=2, bits=32):
    """A DLManagedTensor over `arr`'s memory said to live on `device_type` (no deleter), and what keeps it alive."""
    shape = (ctypes.c_int64 * arr.ndim)(*arr.shape)
    m = _Managed(_DLTensor(arr.__array_interface__["data"][0], device_type, device_id, arr.ndim, code, bits, 1,
                           ctypes.addressof(shape), None, 0), None, None)
    return m, (shape, arr)


def _describe(address, flags=0):
    desc = (ctypes.c_int64 * 22)()
    info = (ctypes.c_int64 * 4)()
    rc = rt._dlpack_describe_c(address, flags, desc, info)
    return rc, desc, info


def test_host_arrays_take_the_host_path():
    a = np.ones((2, 3), dtype=np.float32)
    assert rt._device_array(a) is None
    assert not rt._on_device(a)
    assert not rt._on_device([1.0, 2.0])


def test_an_unregistered_dlpack_exporter_is_never_asked():
    # audit owed-py: a caller's object that is no device framework's own class takes the host route, where it is
    # refused in words; its `__dlpack_device__` and `__dlpack__` never run
    _OnDevice.asked = 0
    a = _OnDevice(np.ones(2, dtype=np.float32))
    assert rt._device_framework(_OnDevice) is None
    assert rt._device_array(a) is None
    assert not rt._on_device(a)
    with pytest.raises(TypeError):
        rt._array_in(a, "X")
    assert _OnDevice.asked == 0


def test_a_registered_host_tensor_is_its_own_memory_described_by_the_core(registered):
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    found = rt._array_in(_OnDevice(a), "X")
    d = rt._descriptor(found)
    assert found.dtype == rt.LAYOUT_STRIDED and not found.copied
    assert d.data == a.__array_interface__["data"][0]  # by pointer: no copy
    assert (d.dtype, d.rank, tuple(d.extents[:2]), tuple(d.strides[:2])) == (0, 2, (3, 4), (16, 4))


def test_device_words_from_the_core():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    m, keep = _tensor(a, 2, device_id=1)
    rc, d, info = _describe(ctypes.addressof(m))
    assert rc == 0
    assert d[0] == a.__array_interface__["data"][0]
    assert (d[1], d[2], d[3], d[4], d[5]) == (0, 2, 2, 1, 0)  # float32, rank 2, CUDA, ordinal 1, stream 0
    assert (d[6], d[7], d[14], d[15]) == (3, 4, 16, 4)  # extents, byte strides (NULL strides: C order)
    assert info[0] == rt.LAYOUT_DEVICE | 0 and info[1] == 1 and info[2] == 2
    m, keep = _tensor(a, 10)
    assert _describe(ctypes.addressof(m))[1][3] == 3  # kDLROCM -> MOJOLEARN_VENDOR_HIP


@pytest.mark.parametrize("device_type, words", [(8, "Metal"), (9, "device type 9")])
def test_metal_and_unknown_devices_are_refused_by_the_core(device_type, words):
    m, keep = _tensor(np.zeros(4, dtype=np.float32), device_type)
    rc, _d, _info = _describe(ctypes.addressof(m))
    assert rc != 0 and words in rt._text_of_error("describe", rc).text


def test_an_unknown_major_version_and_a_read_only_tensor():
    a = np.zeros(4, dtype=np.float64)
    m, keep = _tensor(a, 1, code=2, bits=64)
    v = _Versioned(2, 0, None, None, 0, m.tensor)
    rc, _d, _info = _describe(ctypes.addressof(v), rt._DLPACK_VERSIONED)
    assert rc != 0 and "version 2.0" in rt._text_of_error("describe", rc).text
    v = _Versioned(1, 0, None, None, 1, m.tensor)  # DLPACK_FLAG_BITMASK_READ_ONLY
    rc, d, info = _describe(ctypes.addressof(v), rt._DLPACK_VERSIONED)
    assert rc == 0 and info[0] == rt.LAYOUT_STRIDED and info[1] == 0 and d[1] == 1


def test_block_marks_a_device_array(registered):
    a = np.ones((2, 2), dtype=np.float32)
    m, keep = _tensor(a, 2)
    capsule = lambda: rt._CAPSULE_NEW(ctypes.addressof(m), b"dltensor", None)  # noqa: E731 (no deleter)
    lent = rt._device_array(_OnDevice(a, kind=2, capsule=capsule))
    assert lent is not None and lent.desc[3] == 2
    spec = ("tensors", 0, ("F32",), False, True)
    n, keys, addrs, ranks, shapes, dtypes, held = rt._block_arrays((spec,), ((lent,),))
    assert n == 1 and keys is None
    assert dtypes[0] == 0 | rt._W["LAYOUT_DEVICE"] and ranks[0] == 2
    assert ctypes.cast(addrs, ctypes.POINTER(ctypes.c_void_p))[0] == ctypes.addressof(lent.desc)


def test_a_device_array_of_a_framework_with_no_hooks_is_refused_by_name(registered):
    a = np.ones(2, dtype=np.float32)
    m, keep = _tensor(a, 2)
    capsule = lambda: rt._CAPSULE_NEW(ctypes.addressof(m), b"dltensor", None)  # noqa: E731
    with pytest.raises(TypeError, match="a device array of standin cannot be run here"):
        rt._torch_run(None, lambda block: None, (_OnDevice(a, kind=2, capsule=capsule),))


def test_a_device_array_given_to_an_estimator_is_refused_by_the_core(registered):
    a = np.ones((4, 3), dtype=np.float32)
    m, keep = _tensor(a, 2)
    capsule = lambda: rt._CAPSULE_NEW(ctypes.addressof(m), b"dltensor", None)  # noqa: E731
    with pytest.raises(TypeError, match="device array"):
        ml.Ridge().fit(_OnDevice(a, kind=2, capsule=capsule), np.ones(4, dtype=np.float32))


def test_a_device_array_of_a_library_with_a_host_form_is_served_through_its_copy(registered):
    # audit interchange (a request the old package served is served): a device array of a library whose host form is
    # registered (`_HOST_FORMS`: JAX, TensorFlow, MAX) is read through the ONE host copy that library makes, with the
    # NumPy arrays' prediction bytes; the core never sees the device words
    a = np.arange(12, dtype=np.float32).reshape(4, 3) / np.float32(4)
    y = np.array([1.0, 0.0, 2.0, 3.0], dtype=np.float32)
    m, keep = _tensor(a, 2)
    capsule = lambda: rt._CAPSULE_NEW(ctypes.addressof(m), b"dltensor", None)  # noqa: E731
    copies = []
    rt._HOST_FORMS["standin"] = lambda obj: copies.append(obj) or obj.arr.copy()
    try:
        x = _OnDevice(a, kind=2, capsule=capsule)
        found = rt._array_in(x, "X")
        assert found.copied and found.dtype == rt.LAYOUT_STRIDED and len(copies) == 1
        got = ml.Ridge().fit(x, y).predict(a)
        assert np.asarray(got).tobytes() == np.asarray(ml.Ridge().fit(a, y).predict(a)).tobytes()
    finally:
        rt._HOST_FORMS.pop("standin", None)


def test_a_dlpack_input_is_written_in_place_only_where_its_library_lets_it_be(registered):
    # audit interchange: a JAX / TensorFlow / unknown library's array was a copy before (never written by a copy=False
    # scaler); a PyTorch host tensor's memory was writable (`.numpy()`'s view) and stays so
    a = np.ones((2, 2), dtype=np.float32)
    found = rt._array_in(_OnDevice(a), "X")
    assert not rt._writable(found.keep[1])


def test_an_answer_with_no_dlpack_form_stays_as_it_was(registered):
    # audit interchange: string classes (a classifier's str labels) and objects are no DLPack type: answered as before
    labels = np.array(["a", "b"])
    out = rt._same_type((labels, np.ones(2, dtype=np.float32)), "standin")
    assert out[0] is labels and out[1][0] == "standin"


def test_the_first_array_arguments_library_decides_the_answer(registered):
    x = np.ones((2, 2), dtype=np.float32)
    assert rt._answer_library(_OnDevice(x)) == "standin"
    assert rt._answer_library(x) is None and rt._answer_library([1.0]) is None and rt._answer_library(None) is None
    assert rt._first_array((None, x, 3)) is x and rt._first_array({"a": None, "b": x}) is x
    out = rt._same_type((x, 3.0, [x]), "standin")
    assert out[0] == ("standin", x) and out[1] == 3.0 and out[2] == [("standin", x)]


def test_an_array_exports_dlpack_without_a_copy():
    a = rt.Array(bytearray(np.arange(6, dtype=np.float32).tobytes()), "<f4", (2, 3))
    assert a.__dlpack_device__() == (1, 0)
    view = np.from_dlpack(a)
    assert view.shape == (2, 3) and view.dtype == np.float32
    assert view.__array_interface__["data"][0] == a.address  # the Array's own memory
    assert view.tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    with pytest.raises(BufferError):
        a.__dlpack__(copy=True)


def test_an_array_exports_the_arrow_pycapsule_interface():
    pa = pytest.importorskip("pyarrow")
    a = rt.Array(bytearray(np.arange(4, dtype=np.float64).tobytes()), "<f8", (4,))
    got = pa.array(a)
    assert got.type == pa.float64() and got.to_pylist() == [0.0, 1.0, 2.0, 3.0]
    m = rt.Array(bytearray(np.arange(6, dtype=np.int32).tobytes()), "<i4", (3, 2))
    rows = pa.array(m)
    assert rows.type == pa.list_(pa.int32(), 2) and rows.to_pylist() == [[0, 1], [2, 3], [4, 5]]


def test_a_pytorch_host_tensor_gives_the_numpy_bytes_and_a_tensor_back():
    torch = pytest.importorskip("torch")
    x = np.arange(24, dtype=np.float32).reshape(8, 3) / np.float32(8)
    y = (x @ np.array([1.0, -2.0, 0.5], dtype=np.float32)).astype(np.float32)
    want = ml.Ridge().fit(x, y).predict(x)
    xt, yt = torch.from_numpy(x).requires_grad_(False), torch.from_numpy(y)
    got = ml.Ridge().fit(xt, yt).predict(xt)
    assert isinstance(got, torch.Tensor)
    assert got.numpy().tobytes() == np.asarray(want).tobytes()
    g = torch.from_numpy(x.copy()).requires_grad_(True)  # a tensor that requires grad: its detached view is read
    assert ml.Ridge().fit(g, yt).predict(g).numpy().tobytes() == np.asarray(want).tobytes()


def test_pytorch_and_cupy_device_arrays_are_served_through_their_own_host_copy():
    # lane adopt-py (a GPU refusal is a defect): a PyTorch CUDA / ROCm tensor and a CuPy array are served as JAX's,
    # TensorFlow's and MAX's are: ONE host copy their own library makes (PyTorch `.detach().cpu()`, `cupy.asnumpy`),
    # one core call, the answer in the caller's library; the prediction bytes are the NumPy input's
    assert "torch" in rt._HOST_FORMS and "cupy" in rt._HOST_FORMS
    assert "torch" in rt._HOST_FORM_SAME_LIBRARY and "cupy" not in rt._HOST_FORM_SAME_LIBRARY
    x = np.arange(24, dtype=np.float32).reshape(8, 3) / np.float32(8)
    y = (x @ np.array([1.0, -2.0, 0.5], dtype=np.float32)).astype(np.float32)
    want = np.asarray(ml.Ridge().fit(x, y).predict(x)).tobytes()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        xt, yt = torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda()
        got = ml.Ridge().fit(xt, yt).predict(xt)
        assert isinstance(got, torch.Tensor) and got.cpu().numpy().tobytes() == want
        assert got.device == xt.device  # (audit adopt-py: the answer on the input's device, moved there by torch)
    cupy = sys.modules.get("cupy")
    if cupy is not None:
        xc, yc = cupy.asarray(x), cupy.asarray(y)
        got = ml.Ridge().fit(xc, yc).predict(xc)
        assert isinstance(got, cupy.ndarray) and cupy.asnumpy(got).tobytes() == want
        assert got.device == xc.device  # (audit adopt-py: on the input's device)
