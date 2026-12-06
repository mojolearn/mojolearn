# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Read single-file and sharded safetensors checkpoints into owned arrays.

F32, I32 and I64 preserve their stored bytes. F16 and BF16 widen exactly to
float32; `bf16="bits"` retains uint16 bits and returns a `BF16Weight` for a
matrix. Other storage types are refused by name. Files are mapped lazily and
may be closed explicitly or used with a context manager.
"""

from .. import lowbit as _lowbit
from .._array import Array as _Array
from .._native_host_owner import _binding

_NATIVE = _binding()._module

__all__ = ["SafetensorsFile", "Checkpoint", "TensorInfo", "DTYPES", "INDEX_NAME", "SINGLE_NAME"]

#: safetensors dtype name -> (Array typestr, memoryview cast code, itemsize); INDEX_NAME, SINGLE_NAME: a sharded
#: checkpoint's index file and a single file. GENERATED from core/schema/imports/weight_formats.json
#: (tools/ops/gen_import_formats.py; lane FORMATS): the core reads the same rows, no hand-written copy here.
from .._import_formats import (  # noqa: E402
    SAFETENSORS_DTYPES as DTYPES, SAFETENSORS_INDEX_NAME as INDEX_NAME, SAFETENSORS_SINGLE_NAME as SINGLE_NAME,
)


class TensorInfo:
    """One header entry: `name`, `dtype` (the safetensors spelling), `shape`
    (a tuple), `begin`/`end` (offsets into the data section) and `file`."""

    __slots__ = ("name", "dtype", "shape", "begin", "end", "file")

    def __init__(self, name, dtype, shape, begin, end, file):
        return _NATIVE.tensor_info_init(self, (name, dtype, shape, begin, end, file))

    @property
    def nbytes(self):
        return _NATIVE.tensor_info_size(self, True)

    @property
    def size(self):
        return _NATIVE.tensor_info_size(self, False)

    def __repr__(self):
        return _NATIVE.checkpoint_repr(self, 0)


def widen_f16(bits, *, device=None):
    """Widen float16 values to float32, exactly.

    A normal value keeps its mantissa and is rebiased, a subnormal becomes a
    normal float32, zero keeps its sign, and infinities and NaNs keep their
    sign and payload, so every device returns the same bits.

    Parameters
    ----------
    bits : Array or ndarray of float16 or uint16
        The half-precision values, or their bit patterns, of any rank.
    device : {None, "cpu", "gpu"}, default None
        Where the widening runs. None uses this installation's device.

    Returns
    -------
    Array of float32 with the shape of `bits`.

    Examples
    --------
    ::

        import numpy as np
        from mojolearn.models.safetensors import widen_f16
        wide = widen_f16(np.array([1.0, -2.5], dtype=np.float16), device="cpu")
    """
    # The construction is gemm/contract.mojo::f16_bits_to_f32, run by the
    # linalg binding's `from_f16` (a device kernel on a GPU install, the
    # linalg host binding on a CPU-only one or for device="cpu"); the
    # per-element Python loop is gone (pyglue-text-io, Oct 3).
    return _NATIVE.checkpoint_widen_f16(bits, device)


class SafetensorsFile:
    """One `.safetensors` file. `names()`, `info(name)`, `read(name)`; a
    context manager that closes the map. The map is opened on the first
    read and released by `close()`."""

    def __init__(self, path):
        return _NATIVE.safetensors_init(self, path, _NATIVE_CONTEXT)

    # ------------------------------------------------------------- listing
    def names(self):
        return _NATIVE.safetensors_names(self)

    def info(self, name):
        return _NATIVE.safetensors_info(self, name)

    def __contains__(self, name):
        return _NATIVE.safetensors_contains(self, name)

    # ------------------------------------------------------------- reading
    def _map(self):
        return _NATIVE.safetensors_map(self)

    def read(self, name, *, bf16="widen"):
        """The tensor `name` as an owned `Array` (see the module header for
        what each dtype becomes). `bf16` is "widen" (float32) or "bits" (the
        uint16 bits; a 2-D tensor as a `lowbit.BF16Weight`)."""
        return _NATIVE.safetensors_read(self, name, bf16, _NATIVE_CONTEXT)

    def close(self):
        return _NATIVE.safetensors_close(self)

    def __enter__(self):
        return _NATIVE.checkpoint_enter(self)

    def __exit__(self, *exc):
        return _NATIVE.safetensors_close(self)


    def __repr__(self):
        return _NATIVE.checkpoint_repr(self, 1)


class Checkpoint:
    """A single `model.safetensors`, an explicit `.safetensors` path, or a
    directory holding `model.safetensors.index.json` and its shards. Shards
    are opened on first use and closed by `close()`."""

    def __init__(self, files, weight_map, root):
        return _NATIVE.checkpoint_init(self, files, weight_map, root)

    @classmethod
    def open(cls, path):
        return _NATIVE.checkpoint_open(cls, path, _NATIVE_CONTEXT)

    def _file(self, path):
        return _NATIVE.checkpoint_file(self, path, _NATIVE_CONTEXT)

    def _index(self):
        return _NATIVE.checkpoint_index(self, _NATIVE_CONTEXT)

    def names(self):
        return _NATIVE.checkpoint_access(self, 0, None, _NATIVE_CONTEXT)

    def info(self, name):
        return _NATIVE.checkpoint_access(self, 1, name, _NATIVE_CONTEXT)

    def __contains__(self, name):
        return _NATIVE.checkpoint_access(self, 2, name, _NATIVE_CONTEXT)

    def read(self, name, *, bf16="widen"):
        return _NATIVE.checkpoint_read(self, name, bf16, _NATIVE_CONTEXT)

    def close(self):
        return _NATIVE.checkpoint_close(self)

    def __enter__(self):
        return _NATIVE.checkpoint_enter(self)

    def __exit__(self, *exc):
        return _NATIVE.checkpoint_close(self)

    def __repr__(self):
        return _NATIVE.checkpoint_repr(self, 2)


from .. import _linalg_impl as _checkpoint_linalg

# Native file/mmap owners release their resources with normal reference lifetime;
# no Python __del__ callback is needed when native load owns temporary readers.
_NATIVE_CONTEXT = {"array_class": _Array, "bf16_class": _lowbit.BF16Weight,
                   "info_class": TensorInfo, "file_class": SafetensorsFile,
                   "checkpoint_class": Checkpoint,
                   "linalg_context": _checkpoint_linalg._NATIVE_CONTEXT}
_NATIVE.checkpoint_connect(_NATIVE_CONTEXT)
