# SPDX-License-Identifier: Apache-2.0
#
# Engineering notes (lane old-python-core, 2026-12-08: the old package's mojolearn.adapters.max,
# bindings/mojolearn/adapters/max.py, last held at 78147d0095, moved onto the generated package unchanged in
# behaviour). A format converter: it computes nothing, crosses Python once in (`to_array`) and once out
# (`to_buffer`), converts no element type and copies nothing except MAX's own device-to-host `Buffer.to(CPU())`.
# The MAX entries it calls (max.driver.Buffer, .dtype, .is_host, .is_contiguous, .to, .from_dlpack; max.driver.CPU;
# max.dtype.DType; the Tensor's driver_tensor) are checked once at import and refused by name when renamed.
# Cost per call: a few attribute reads and one `in` test against a frozen set made at import.
"""Pass MAX buffers to Mojolearn and hand the results back to MAX.

``mojolearn.adapters.max`` converts between ``max.driver.Buffer`` and the arrays Mojolearn's estimators take and
return. It computes nothing: each call reads one buffer's description and hands over the same memory.

- :func:`to_array` takes a MAX ``Buffer`` (or a MAX ``Tensor``) and returns a NumPy array over the same memory,
  which every Mojolearn call accepts. A host buffer is not copied. A buffer on a GPU is first brought to host memory
  by MAX's own ``Buffer.to(CPU())``: one copy, made by MAX.
- :func:`to_buffer` takes a Mojolearn result (a ``mojolearn.Array`` or a NumPy array) and returns a host
  ``max.driver.Buffer`` over the same memory, without a copy. Move it to a GPU with MAX's ``Buffer.to(device)``.
- :func:`run` runs an imported program (``mojolearn.import_model``) on MAX buffers that are on the GPU Mojolearn runs
  on, without a copy: the inputs are read on the device and the outputs are MAX buffers MAX allocates there.

Both accept contiguous float32, float64, float16, int8, int32, int64, uint8, uint16 and uint32 data. Any other
element type, and a strided or column-major layout, is refused with a message that says what is accepted; nothing is
converted.

Importing ``mojolearn`` never imports MAX. This module needs MAX and NumPy (``pip install max numpy``).
"""
import sys as _sys

from ._optional import absent as _absent

__all__ = ["to_array", "to_buffer"]

_MAX_ENTRIES = ("Buffer", "CPU")
_BUFFER_MEMBERS = ("from_dlpack", "to", "dtype", "is_host", "is_contiguous")
_DTYPE_NAMES = ("float32", "float64", "float16", "int8", "int32", "int64", "uint8", "uint16", "uint32")
_TYPESTRS = frozenset(("<f4", "<f8", "<f2", "|i1", "<i4", "<i8", "|u1", "<u2", "<u4"))
_ACCEPTED = "float32, float64, float16, int8, int32, int64, uint8, uint16 or uint32"


def _import_max():
    try:
        import max.driver
        import max.dtype
    except ImportError as exc:
        # absent: MAX itself is not there (or `max` is blocked as None in sys.modules); a MAX that imports while
        # max.driver or max.dtype does not is a broken MAX, whose own error is kept
        blocked = "max" in _sys.modules and _sys.modules["max"] is None
        if not (_absent(exc, "max") or blocked):
            raise
        raise ImportError("mojolearn.adapters.max needs MAX. Install it with: pip install max", name="max") from exc
    missing = [name for name in _MAX_ENTRIES if not hasattr(max.driver, name)]
    missing += ["Buffer." + name for name in _BUFFER_MEMBERS
                if "Buffer" not in missing and not hasattr(max.driver.Buffer, name)]
    missing += ["DType." + name for name in _DTYPE_NAMES if not hasattr(max.dtype.DType, name)]
    if missing:
        raise ImportError("mojolearn.adapters.max needs max.driver.Buffer, max.driver.CPU and max.dtype.DType as "
                          "MAX 26.7 documents them; this MAX has no " + ", ".join(missing), name="max")
    return max.driver, max.dtype.DType


_driver, _DType = _import_max()
try:
    import numpy as _np
except ImportError as _exc:
    from ._optional import refuse_missing as _refuse_missing
    _refuse_missing(_exc, "numpy", feature=__name__, package="NumPy", extra="numpy")

from .._runtime import Array as _Array  # noqa: E402  (after the refusals above, so a missing MAX is named first)
from .. import _runtime  # noqa: E402  (lane forms-c: MAX's device-array hooks)

_Buffer = _driver.Buffer
_CPU = _driver.CPU
_DTYPES = frozenset(getattr(_DType, name) for name in _DTYPE_NAMES)  # once at import, over the type names
_tensor_class = False  # the MAX Tensor class, resolved on the first input that is not a Buffer (None: absent)


# lane forms-c (capi/mojolearn_core.h MOJOLEARN_LAYOUT_DEVICE): MAX buffers on an accelerator are lent to an imported
# program's run as the caller's DEVICE ARRAYS (the runtime reads their DLPack layout; the core reads and writes them
# device to device). MAX allocates the outputs on the first buffer's device and finishes its queue before the run.
def _max_empty(first, shape, dtype):
    return _Buffer(_DType.int32 if dtype == "int32" else _DType.float32, shape, device=first.device)


def _max_synchronize(first):
    synchronize = getattr(first.device, "synchronize", None)
    if synchronize is not None:
        synchronize()


_runtime._DEVICE_FRAMEWORKS["max"] = (_max_empty, _max_synchronize)
# audit owed-py: MAX's own Buffer class, by exact type, is the one class whose DLPack methods the runtime's device route
# calls for MAX (`_runtime._device_framework`); any other object's hooks never run
_runtime._DEVICE_CLASSES[_Buffer] = "max"
# lane interchange: with this module imported, a MAX Buffer (and a realized MAX Tensor, through its driver buffer) is
# taken by EVERY estimator method and function as it is, through its DLPack export described by the core (a host buffer
# by pointer; a buffer on a GPU refused in words outside a program's run: never copied to the host), and a call whose
# first array is a MAX Buffer answers MAX Buffers (`Buffer.from_dlpack` over the core's output: no copy)
_runtime._FROM_DLPACK["max"] = _Buffer.from_dlpack  # (the Tensor class is registered at the end of this module)
__all__.append("run")


def run(program, *buffers):
    """Run an imported program on MAX buffers, on their accelerator, without a copy.

    Parameters
    ----------
    program : mojolearn ImportedProgram
        A program from ``mojolearn.import_model``.
    *buffers : max.driver.Buffer
        One buffer per declared input, in input order and with its shape, all on the GPU Mojolearn runs on (its
        first visible GPU. Host buffers are passed to the program's ``run`` through :func:`to_array`.

    Returns
    -------
    max.driver.Buffer or tuple of max.driver.Buffer
        The outputs, allocated by MAX on the inputs' device.

    Examples
    --------
    >>> from mojolearn.adapters import max as ml_max
    >>> y = ml_max.run(program, x_gpu)
    """
    if not buffers or not all(_runtime._on_device(b) for b in buffers):
        raise TypeError("mojolearn.adapters.max.run takes MAX buffers on an accelerator; pass host data to the "
                        "program's run through mojolearn.adapters.max.to_array")
    return program.run_torch(*buffers)  # the device route of run_torch: MAX's hooks above allocate the outputs


def _max_tensor_class():
    global _tensor_class
    if _tensor_class is False:
        try:
            from max.tensor import Tensor  # nightly
        except ImportError:
            try:
                from max.experimental.tensor import Tensor  # MAX 26.7
            except ImportError:
                Tensor = None
        _tensor_class = Tensor
    return _tensor_class


# lane interchange: a realized, unsharded MAX Tensor is read through its driver buffer (MAX's own accessor; MAX raises for
# an unrealized or sharded tensor), by exact type, as a Buffer is
if _max_tensor_class() is not None:
    _runtime._DEVICE_CLASSES[_max_tensor_class()] = "max"
    _runtime._DLPACK_SOURCES[_max_tensor_class()] = lambda tensor: tensor.driver_tensor


def to_array(buffer):
    """Return a MAX buffer's data as an array Mojolearn's calls accept.

    Parameters
    ----------
    buffer : max.driver.Buffer or MAX Tensor
        Contiguous data of an accepted element type (float32, float64, float16, int8, int32, int64, uint8, uint16
        or uint32). A realized, unsharded MAX ``Tensor`` is read through its buffer.

    Returns
    -------
    numpy.ndarray
        A view of the buffer's memory when the buffer is in host memory (no copy). For a buffer on a GPU, a view of
        the host copy MAX makes with ``Buffer.to(CPU())``.

    Examples
    --------
    >>> from mojolearn.adapters import max as ml_max
    >>> x = ml_max.to_array(x_buffer)
    """
    if not isinstance(buffer, _Buffer):
        tensor = _max_tensor_class()
        if tensor is None or not isinstance(buffer, tensor):
            raise TypeError("mojolearn.adapters.max.to_array takes a max.driver.Buffer or a MAX Tensor; got "
                            + type(buffer).__name__)
        buffer = buffer.driver_tensor  # MAX's own accessor; MAX raises for an unrealized or sharded tensor
    if buffer.dtype not in _DTYPES:
        raise TypeError(f"mojolearn.adapters.max.to_array accepts {_ACCEPTED} buffers; got {buffer.dtype}. "
                        "Nothing is converted: give MAX's buffer an accepted type first")
    if not buffer.is_contiguous:
        raise ValueError("mojolearn.adapters.max.to_array accepts contiguous buffers only; this one is a strided "
                         "view. Nothing is copied: make it contiguous with MAX first (Buffer.contiguous())")
    if not buffer.is_host:
        buffer = buffer.to(_CPU())  # the one copy, MAX's own: device memory to host memory
    return _np.from_dlpack(buffer)


def to_buffer(result):
    """Return a Mojolearn result as a MAX buffer over the same memory.

    Parameters
    ----------
    result : mojolearn.Array or numpy.ndarray
        A C-contiguous, writable array of an accepted element type, such as an estimator's prediction.

    Returns
    -------
    max.driver.Buffer
        A host buffer viewing ``result``'s memory (no copy). It keeps ``result`` alive.

    Examples
    --------
    >>> from mojolearn.adapters import max as ml_max
    >>> predictions = ml_max.to_buffer(model.predict(x))
    """
    if type(result) is not _Array and type(result) is not _np.ndarray:
        raise TypeError("mojolearn.adapters.max.to_buffer takes a mojolearn.Array or a numpy.ndarray; got "
                        + type(result).__name__)
    view = _np.asarray(result)  # a view: Array exports __array_interface__, an ndarray is returned as it is
    if view.dtype.str not in _TYPESTRS:
        raise TypeError(f"mojolearn.adapters.max.to_buffer accepts {_ACCEPTED} arrays; got {view.dtype}. "
                        "Nothing is converted")
    if not view.flags.c_contiguous:
        raise ValueError("mojolearn.adapters.max.to_buffer accepts C-contiguous arrays only; this one is "
                         "column-major or strided. Nothing is copied: pass a C-order copy if you want one")
    if not view.flags.writeable:
        raise ValueError("mojolearn.adapters.max.to_buffer accepts writable arrays only: MAX would copy a "
                         "read-only one. Pass a copy if you want one")
    return _Buffer.from_dlpack(view)  # borrows the memory (no copy for a writable ndarray)
