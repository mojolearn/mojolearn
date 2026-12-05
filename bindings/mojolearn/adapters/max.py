# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Pass MAX buffers to Mojolearn and hand the results back to MAX.

``mojolearn.adapters.max`` converts between ``max.driver.Buffer`` and the
arrays Mojolearn's estimators take and return. It computes nothing: each
call reads one buffer's description and hands over the same memory.

- :func:`to_array` takes a MAX ``Buffer`` (or a MAX ``Tensor``) and returns
  a NumPy array over the same memory, which every Mojolearn call accepts.
  A host buffer is not copied. A buffer on a GPU is first brought to host
  memory by MAX's own ``Buffer.to(CPU())``: one copy, made by MAX.
- :func:`to_buffer` takes a Mojolearn result (a ``mojolearn.Array`` or a
  NumPy array) and returns a host ``max.driver.Buffer`` over the same
  memory, without a copy. Move it to a GPU with MAX's ``Buffer.to(device)``.

Both accept contiguous float32, float64, float16, int8, int32, int64,
uint8, uint16 and uint32 data. Any other element type, and a strided or
column-major layout, is refused with a message that says what is accepted;
nothing is converted.

A typical session::

    import mojolearn
    from mojolearn.adapters import max as ml_max

    x = ml_max.to_array(x_buffer)
    y = ml_max.to_array(y_buffer)
    model = mojolearn.LinearRegression().fit(x, y)
    predictions = ml_max.to_buffer(model.predict(x))

A buffer returned by :func:`to_buffer` keeps the result it views alive.

Importing ``mojolearn`` never imports MAX. This module needs MAX and
refuses with an install hint when it is missing (``pip install max``).

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.
"""
# TOMBSTONE: mojolearn_train (removed API: the MAX operations mojolearn_train / mojolearn_train_resume, the package
# mojolearn_ops.mojoc, the C ABI library libmojolearn_adapter.so and this module's custom_extensions /
# native_library_path / parameters) deleted 2026-11-30 by lane torch-op-retire-1 (Andrew, 2026-11-30); code
# recoverable at 7cdd03cf00.
# Restore: git apply experiments/removed/max_ops_mojolearn_train.patch (docs/TOMBSTONES.md
# "mojolearn_train").
# The module is now a format converter (lane max-converter-1, Andrew 2026-11-30: "a thin converter like the other
# adapters"); the MAX operations stay retired.
# Kept from adapters/max_ops/__init__.mojo and adapters/native/operation.mojo (deleted with the MAX operations; the
# record is permanent, AGENTS.md "Deleting an experiment"):
# TOMBSTONE: torch.ops.mojolearn.operation, the MAX ops mojolearn_matmul / mojolearn_relu / mojolearn_operation0..3 and the
# native mojolearn_adapter_operation* entries over run_operation (removed API: whole-model only) deleted 2026-10-24 by
# 761a927d6 and the commits after it on lane/adapters-whole-model-20261024; code recoverable at 761a927d6^ (= b022e2ea5).
# Restore: no patch (removed API, not an experiment define); check the files out of b022e2ea5 (docs/TOMBSTONES.md,
# "Framework adapter per-operation surfaces").
#
# Engineering notes (lane max-converter-1, 2026-11-30).
#
# WHAT THIS IS. A front-end in the sense of AGENTS.md "Framework adapters are the same API in another format": it
# computes nothing, so it has no identity lanes, verifier rows or fault arms (the estimators' lanes are the identity
# evidence). It crosses Python once in (`to_array`) and once out (`to_buffer`); that crossing is the UNPACK/PACK of
# the format (Andrew, 2026-11-30). No arithmetic, no loop over values and no dtype conversion of data: an element
# type or layout that would need one is refused. Its qualification is the installed-wheel smoke phase `max` of
# tools/adapter_wheel_smoke.py (tools/check_max_adapter.py), skipped by name where MAX is not installed.
#
# WHAT THE ADMISSION ACCEPTS. The public admission (bindings/admitted_input_unpack.mojo `classical_weight_refusal`
# lists it) reads NumPy arrays, buffer-protocol objects, lists, pandas Series and Torch tensors; it refuses a foreign
# object that only offers `__dlpack__` before calling it (bindings/mojolearn/tests/
# test_resident_foreign_materialize_native.py `test_foreign_hooks_are_refused_before_they_run`). A MAX Buffer is such
# an object, so `to_array` returns a NumPy view (numpy.from_dlpack over MAX's DLPack export) and no new admission path
# is added in Mojo. A mojolearn.Array exports `__array_interface__` but not `__dlpack__` (bindings/mojolearn/_array.py),
# so `to_buffer` hands MAX `numpy.asarray(result)`, a view (no copy), which `Buffer.from_dlpack` borrows.
#
# THE MAX CALLS, each confirmed on the MAX docs (stable = MAX 26.7, the toolchain pin pixi.toml `max = "==26.7.0"`;
# nightly read 2026-11-30) and in the installed MAX 26.5 sources (.pixi/envs/test/.../max/driver/buffer.py):
#   max.driver.Buffer, .dtype, .is_host, .is_contiguous, .to(device), .from_dlpack(array, *, copy=None)
#       https://max.modular.com/stable/api/python/generated/max.driver.Buffer.md (same names on nightly
#       https://max.modular.com/api/python/generated/max.driver.Buffer.md). from_dlpack: "This usually does not
#       result in a copy"; for a NumPy input with copy=None it copies only a read-only array (buffer.py
#       `_from_dlpack`), which `to_buffer` refuses instead, so it never copies here.
#   max.driver.CPU   https://max.modular.com/stable/api/python/generated/max.driver.CPU.md (nightly: same)
#   max.dtype.DType members float32 ... uint32   https://max.modular.com/stable/api/python/generated/max.dtype.DType.md
#   the MAX Tensor: max.experimental.tensor.Tensor on 26.7, max.tensor.Tensor on nightly, property
#       `driver_tensor: Buffer` on both ("A pointer to the underlying memory. Raises if the tensor is unrealized or
#       sharded") https://max.modular.com/stable/api/python/generated/max.experimental.tensor.Tensor.md
#   Buffer.__dlpack__ (read by numpy.from_dlpack): the DLPackArray protocol
#       https://max.modular.com/stable/api/python/generated/max.driver.DLPackArray.md; MAX's own Buffer.to_numpy is
#       numpy.from_dlpack(buffer) (buffer.py `_to_numpy`), which also copies a read-only view, so the host route
#       calls numpy.from_dlpack itself and returns the read-only view uncopied (the admission only reads inputs).
# A renamed or missing entry is refused at import by name (`_MAX_ENTRIES`), never replaced by a fallback.
#
# COST. Each call: a few attribute reads and one `in` test against a frozen set resolved at import; the Tensor class
# is resolved once, on the first input that is not a Buffer. No per-element work.

from .._optional_numpy import require_numpy as _require_numpy

__all__ = ["to_array", "to_buffer"]

#: the MAX entries this module calls, checked once at import: a MAX release that renames one is refused by name
_MAX_ENTRIES = ("Buffer", "CPU")
_BUFFER_MEMBERS = ("from_dlpack", "to", "dtype", "is_host", "is_contiguous")
#: the element types both directions accept: Mojolearn's Array types that NumPy and MAX share (bindings/mojolearn/
#: _array.py `_CODE`; bfloat16 has no NumPy type and travels as uint16, bool and complex are not Array types)
_DTYPE_NAMES = ("float32", "float64", "float16", "int8", "int32", "int64", "uint8", "uint16", "uint32")
_TYPESTRS = frozenset(("<f4", "<f8", "<f2", "|i1", "<i4", "<i8", "|u1", "<u2", "<u4"))
_ACCEPTED = "float32, float64, float16, int8, int32, int64, uint8, uint16 or uint32"


def _import_max():
    try:
        import max.driver
        import max.dtype
    except ImportError as exc:
        import sys
        from .._optional import absent as _absent
        # absent: MAX itself is not there. `import max.driver` names the top package when MAX is not installed, and
        # names the submodule ("No module named 'max.driver'; 'max' is not a package") when `max` is held as None in
        # sys.modules (blocked; L40S smoke of round 11). A `max` that imports while max.driver or max.dtype does not is
        # a broken MAX: its own error is kept, never the install hint (round 11's fix accepted any missing max.driver
        # as absent and so replaced that error, test_the_max_converter_keeps_a_broken_max_error, L40S smoke of round
        # 12; lane smoke4-recipes-1, 2026-12-01).
        blocked = "max" in sys.modules and sys.modules["max"] is None
        if not (_absent(exc, "max") or blocked):
            raise
        raise ImportError('mojolearn.adapters.max needs MAX. Install it with: pip install max',
                          name="max") from exc
    missing = [name for name in _MAX_ENTRIES if not hasattr(max.driver, name)]
    missing += ["Buffer." + name for name in _BUFFER_MEMBERS
                if "Buffer" not in missing and not hasattr(max.driver.Buffer, name)]
    missing += ["DType." + name for name in _DTYPE_NAMES if not hasattr(max.dtype.DType, name)]
    if missing:
        raise ImportError("mojolearn.adapters.max needs max.driver.Buffer, max.driver.CPU and max.dtype.DType as "
                          "MAX 26.7 documents them; this MAX has no " + ", ".join(missing), name="max")
    return max.driver, max.dtype.DType


_driver, _DType = _import_max()
_np = _require_numpy("mojolearn.adapters.max")

from .._array import Array as _Array  # noqa: E402  (after the refusal above, so a missing MAX is named first)

_Buffer = _driver.Buffer
_CPU = _driver.CPU
_DTYPES = frozenset(getattr(_DType, name) for name in _DTYPE_NAMES)  # glue: once at import, over the type names
#: the MAX Tensor class, resolved on the first input that is not a Buffer (False: not resolved yet; None: absent)
_tensor_class = False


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


def to_array(buffer):
    """Return a MAX buffer's data as an array Mojolearn's calls accept.

    Parameters
    ----------
    buffer : max.driver.Buffer or MAX Tensor
        Contiguous data of an accepted element type (float32, float64,
        float16, int8, int32, int64, uint8, uint16 or uint32). A realized,
        unsharded MAX ``Tensor`` is read through its buffer.

    Returns
    -------
    numpy.ndarray
        A view of the buffer's memory when the buffer is in host memory (no
        copy; read-only when MAX exports it so). For a buffer on a GPU, a
        view of the host copy MAX makes with ``Buffer.to(CPU())``.

    Raises
    ------
    TypeError
        For an object that is not a MAX Buffer or Tensor, or for an element
        type that is not accepted.
    ValueError
        For a strided buffer (a non-contiguous slice).

    Examples
    --------
    >>> from mojolearn.adapters import max as ml_max
    >>> x = ml_max.to_array(x_buffer)
    >>> model = mojolearn.LinearRegression().fit(x, ml_max.to_array(y_buffer))
    """
    if not isinstance(buffer, _Buffer):  # a subclass (MAX's DevicePinnedBuffer, buffer.py) is a Buffer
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
        A C-contiguous, writable array of an accepted element type
        (float32, float64, float16, int8, int32, int64, uint8, uint16 or
        uint32), such as an estimator's prediction.

    Returns
    -------
    max.driver.Buffer
        A host buffer viewing ``result``'s memory (no copy). It keeps
        ``result`` alive. Move it to a GPU with MAX's ``Buffer.to(device)``.

    Raises
    ------
    TypeError
        For an object that is not a ``mojolearn.Array`` or NumPy array, or
        for an element type that is not accepted.
    ValueError
        For a column-major, strided or read-only array.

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
    return _Buffer.from_dlpack(view)  # borrows the memory (MAX docs: usually no copy; none for a writable ndarray)
