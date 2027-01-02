# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
#
# Engineering notes (lane old-python-core, 2026-12-08: the old package's mojolearn.adapters.max,
# bindings/mojolearn/adapters/max.py, last held at 78147d0095, moved onto the generated package unchanged in
# behaviour). Lane interchange (2026-12-10): arrays cross through DLPack, read by the core. What stays is MAX's
# registration (its Buffer and Tensor classes by exact type, its from_dlpack for answers, its host copy of a GPU buffer
# `_host_buffer`), the whole-program front end `run` (lane w683: the core allocates the outputs) and (audit interchange)
# the public `to_array` / `to_buffer` as thin forwards onto DLPack. The MAX entries it calls (max.driver.Buffer, its
# from_dlpack and to; max.driver.CPU; the Tensor's driver_tensor) are checked once
# at import and refused by name when renamed.
"""Use MAX buffers with Mojolearn.

Importing ``mojolearn.adapters.max`` lets every Mojolearn estimator and function take a ``max.driver.Buffer`` (or a
realized MAX ``Tensor``) as it is, and answer MAX buffers when its first array argument is one.

- A buffer in host memory is read where it lies, without a copy. A buffer on a GPU given to an estimator or a
  function is first copied to host memory by MAX itself (``Buffer.to(CPU())``): one copy, made by MAX.
- :func:`run` runs an imported program (``mojolearn.import_model``) on MAX buffers that are on the GPU Mojolearn runs
  on, without a trip through host memory: each input is copied once on the device into the program's input buffer,
  and each output is made once on that device and returned as a MAX buffer over it, without a copy.
- :func:`to_array` and :func:`to_buffer` convert explicitly: a MAX buffer to a NumPy array over the same memory (a
  GPU buffer copied to the host by MAX first), and a Mojolearn result to a host MAX buffer over the same memory.

Importing ``mojolearn`` never imports MAX. This module needs MAX (``pip install max``); :func:`to_array` needs NumPy.
"""
import sys as _sys

from ._optional import absent as _absent

__all__ = []

_MAX_ENTRIES = ("Buffer", "CPU")  # (audit interchange: CPU again, for a GPU buffer's host copy, `_host_buffer`)
_BUFFER_MEMBERS = ("from_dlpack", "__dlpack__", "__dlpack_device__", "to")
# (lane w683: `_DTYPE_NAMES` and max.dtype.DType deleted with `_max_empty`, their one reader: MAX allocates no output)


def _import_max():
    try:
        import max.driver
    except ImportError as exc:
        # absent: MAX itself is not there (or `max` is blocked as None in sys.modules); a MAX that imports while
        # max.driver does not is a broken MAX, whose own error is kept
        blocked = "max" in _sys.modules and _sys.modules["max"] is None
        if not (_absent(exc, "max") or blocked):
            raise
        raise ImportError("mojolearn.adapters.max needs MAX. Install it with: pip install max", name="max") from exc
    missing = [name for name in _MAX_ENTRIES if not hasattr(max.driver, name)]
    missing += ["Buffer." + name for name in _BUFFER_MEMBERS
                if "Buffer" not in missing and not hasattr(max.driver.Buffer, name)]
    if missing:
        raise ImportError("mojolearn.adapters.max needs max.driver.Buffer (with DLPack) and max.driver.CPU as MAX 26.7 "
                          "documents them; this MAX has no " + ", ".join(missing), name="max")
    return max.driver


_driver = _import_max()

from .. import _runtime  # noqa: E402  (after the refusal above, so a missing MAX is named first)

_Buffer = _driver.Buffer
_CPU = _driver.CPU
_tensor_class = False  # the MAX Tensor class, resolved on the first input that is not a Buffer (None: absent)


# lane forms-c (capi/mojolearn_core.h MOJOLEARN_LAYOUT_DEVICE): MAX buffers on an accelerator are lent to an imported
# program's run as the caller's DEVICE ARRAYS (the runtime reads their DLPack layout; the core reads them device to
# device). MAX finishes its queue before the run. Lane w683 (ABI 17): the core allocates the outputs on the inputs'
# device and hands each out as a DLPack tensor, which MAX's own Buffer.from_dlpack wraps (`_FROM_DLPACK["max"]` below);
# `_max_empty` (MAX allocating the outputs) is deleted.
def _max_synchronize(first):
    # lane w687 (ABI 17): the runtime asks a framework for the stream handle it wrote the inputs on (the core waits on
    # it); MAX's Python API gives no stream handle a C caller can wait on, so MAX keeps its device synchronize here and
    # the run is given 0 ("the caller synchronized")
    synchronize = getattr(first.device, "synchronize", None)
    if synchronize is not None:
        synchronize()
    return 0


_runtime._DEVICE_FRAMEWORKS["max"] = _max_synchronize
# lane w701a: a MAX buffer on the GPU is written where it lies by a function that fills a tensor (mojolearn.nn.init)
_runtime._DEVICE_WRITES["max"] = _max_synchronize
# audit owed-py: MAX's own Buffer class, by exact type, is the one class whose DLPack methods the runtime's device route
# calls for MAX (`_runtime._device_framework`); any other object's hooks never run
_runtime._DEVICE_CLASSES[_Buffer] = "max"
# lane interchange: with this module imported, a MAX Buffer (and a realized MAX Tensor, through its driver buffer) is
# taken by EVERY estimator method and function as it is, through its DLPack export described by the core (a host buffer
# by pointer; a buffer on a GPU where it lies, or brought home once by the core where the operation reads host arrays:
# lane w1452, was the host copy MAX makes, `_host_buffer`), and a call whose first array is a MAX Buffer answers MAX
# Buffers (`Buffer.from_dlpack` over the core's output: no copy), on the input's device
_runtime._FROM_DLPACK["max"] = _Buffer.from_dlpack  # (the Tensor class is registered at the end of this module)
_runtime._TO_DEVICE["max"] = lambda buffer, like: buffer.to(like.device)
__all__.append("run")


def _host_buffer(buffer):
    """`buffer` (a Buffer, or a registered Tensor: its driver buffer) in host memory: itself when it is there, else
    the one host copy MAX makes (`Buffer.to(CPU())`). One MAX call; nothing converted."""
    source = _runtime._DLPACK_SOURCES.get(type(buffer))
    if source is not None:
        buffer = source(buffer)  # MAX's own accessor; MAX raises for an unrealized or sharded tensor
    if int(buffer.__dlpack_device__()[0]) in _runtime._DL_HOST:
        return buffer
    return buffer.to(_CPU())  # the one copy, MAX's own: device memory to host memory


_runtime._HOST_FORMS["max"] = _host_buffer


def run(program, *buffers):
    """Run an imported program on MAX buffers, on their accelerator, without a trip through host memory.

    Each input is copied once on the device into the program's input buffer, and each output is made once on the
    device and returned as a MAX buffer over that memory.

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
        The outputs, on the inputs' device.

    Examples
    --------
    >>> from mojolearn.adapters import max as ml_max
    >>> y = ml_max.run(program, x_gpu)
    """
    if not buffers or not all(_runtime._on_device(b) for b in buffers):
        raise TypeError("mojolearn.adapters.max.run takes MAX buffers on an accelerator; pass host data to the "
                        "program's run as they are (program.run(buffer))")
    return program.run_torch(*buffers)  # the device route of run_torch: the core's outputs, wrapped by Buffer.from_dlpack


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


# audit interchange: `to_array` and `to_buffer` are PUBLIC names of this module (docs-site user_guide
# framework_adapters.md); the lane deleted them. They are kept as thin forwards onto the DLPack path: one MAX or NumPy
# call each, no element converted (their old dtype / contiguity refusals went with the conversion: DLPack carries the
# layout, and every Mojolearn call takes the buffer itself).
__all__ += ["to_array", "to_buffer"]


def to_array(buffer):
    """Return a MAX buffer's data as a NumPy array.

    Every Mojolearn call also takes the buffer itself; use this when NumPy's array is wanted.

    Parameters
    ----------
    buffer : max.driver.Buffer or MAX Tensor
        A buffer, or a realized, unsharded MAX ``Tensor`` (read through its buffer).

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
    tensor = _max_tensor_class()
    if not isinstance(buffer, _Buffer) and (tensor is None or not isinstance(buffer, tensor)):
        raise TypeError("mojolearn.adapters.max.to_array takes a max.driver.Buffer or a MAX Tensor; got "
                        + type(buffer).__name__)
    try:
        import numpy
    except ImportError as exc:
        from ._optional import refuse_missing
        refuse_missing(exc, "numpy", feature=__name__ + ".to_array", package="NumPy", extra="numpy")
    return numpy.from_dlpack(_host_buffer(buffer))


def to_buffer(result):
    """Return a Mojolearn result as a MAX buffer over the same memory.

    A call whose first array argument is a MAX buffer already answers MAX buffers; use this for any other result.

    Parameters
    ----------
    result : mojolearn.Array or numpy.ndarray
        An array, such as an estimator's prediction.

    Returns
    -------
    max.driver.Buffer
        A host buffer viewing ``result``'s memory (no copy). It keeps ``result`` alive.

    Examples
    --------
    >>> from mojolearn.adapters import max as ml_max
    >>> predictions = ml_max.to_buffer(model.predict(x))
    """
    return _Buffer.from_dlpack(result)  # MAX's own DLPack import (an Array and a NumPy array both export DLPack)
