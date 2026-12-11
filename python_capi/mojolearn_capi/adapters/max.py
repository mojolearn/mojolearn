# SPDX-License-Identifier: Apache-2.0
#
# Engineering notes (lane old-python-core, 2026-12-08: the old package's mojolearn.adapters.max,
# bindings/mojolearn/adapters/max.py, last held at 78147d0095, moved onto the generated package unchanged in
# behaviour). Lane interchange (2026-12-10): its array conversion (to_array, to_buffer) is deleted: arrays cross
# through DLPack, read by the core. What stays is MAX's registration (its Buffer and Tensor classes by exact type, its
# from_dlpack for answers) and the whole-program front end `run` (MAX allocates a program's device outputs). The MAX
# entries it calls (max.driver.Buffer and its from_dlpack; max.dtype.DType's float32 / int32; the Tensor's
# driver_tensor) are checked once at import and refused by name when renamed.
"""Use MAX buffers with Mojolearn.

Importing ``mojolearn.adapters.max`` lets every Mojolearn estimator and function take a ``max.driver.Buffer`` (or a
realized MAX ``Tensor``) as it is, without a copy, and answer MAX buffers when its first array argument is one.

- A buffer in host memory is read where it lies. A buffer on a GPU is accepted by :func:`run` and by an imported
  program's ``run``; an estimator reads host memory, so move such a buffer with MAX's ``Buffer.to(CPU())`` first.
- :func:`run` runs an imported program (``mojolearn.import_model``) on MAX buffers that are on the GPU Mojolearn runs
  on, without a copy: the inputs are read on the device and the outputs are MAX buffers MAX allocates there.

Importing ``mojolearn`` never imports MAX. This module needs MAX (``pip install max``).
"""
import sys as _sys

from ._optional import absent as _absent

__all__ = []

_MAX_ENTRIES = ("Buffer",)
_BUFFER_MEMBERS = ("from_dlpack", "__dlpack__", "__dlpack_device__")
_DTYPE_NAMES = ("float32", "int32")  # (the program run's output dtypes, `_max_empty`)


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
        raise ImportError("mojolearn.adapters.max needs max.driver.Buffer (with DLPack) and max.dtype.DType as "
                          "MAX 26.7 documents them; this MAX has no " + ", ".join(missing), name="max")
    return max.driver, max.dtype.DType


_driver, _DType = _import_max()

from .. import _runtime  # noqa: E402  (after the refusal above, so a missing MAX is named first)

_Buffer = _driver.Buffer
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
        first visible GPU. Host buffers are passed to the program's ``run`` as they are.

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
                        "program's run as they are (program.run(buffer))")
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


# (Deleted, lane interchange: `to_array`, a MAX Buffer / Tensor as a NumPy view (a GPU buffer copied to the host by
# MAX first). Every method and function takes the Buffer / Tensor itself through DLPack; a GPU buffer is refused in
# words outside a program's run (copy it with MAX's Buffer.to(CPU()) when a host copy is wanted). Recoverable at this
# commit's parent.)


# (Deleted, lane interchange: `to_buffer`, a NumPy array / Array as a MAX Buffer. A call whose first array is a MAX
# Buffer answers MAX Buffers (`_runtime._FROM_DLPACK["max"]`); any other answer goes to MAX with MAX's own
# `Buffer.from_dlpack(answer)` (a NumPy array and an Array both export DLPack). Recoverable at this commit's parent.)
