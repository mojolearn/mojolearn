# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Train a mojolearn model from a MAX graph.

mojolearn ships a MAX custom-operation package with two whole-training
operations that call the compiled mojolearn library: ``mojolearn_train`` fits
a mojolearn Sequential model in one call, and ``mojolearn_train_resume``
continues a fit from its saved state. Give the graph the package with
:func:`custom_extensions` and each operation its parameters with
:func:`parameters`.

Requires MAX: ``pip install "mojolearn[max]"`` (on Linux,
``pip install mojolearn "mojolearn-core[max]"``).

Examples
--------
>>> from max.dtype import DType
>>> from max.graph import DeviceRef, Graph, TensorType, ops
>>> from mojolearn.adapters import max as mojolearn_max
>>> gpu = DeviceRef.GPU(0)
>>> x_t = TensorType(DType.float32, [8, 1], device=gpu)
>>> p_t = TensorType(DType.float32, [2], device=gpu)
>>> outs = [p_t, p_t, p_t, TensorType(DType.int32, [24], device=gpu),
...         TensorType(DType.float32, [1], device=gpu)]
>>> params = mojolearn_max.parameters(model="1,1,1,1,1,1,0",
...                                   options="0,0,0,0,0,1,2,1,0,1,0,0,0",
...                                   scalars="0.125,0,0,1e-8,0,0,0,1,1,0")
>>> with Graph("fit", input_types=[x_t, x_t, p_t],
...            custom_extensions=mojolearn_max.custom_extensions()) as g:
...     fitted = ops.custom("mojolearn_train", gpu, [v.tensor for v in g.inputs],
...                         out_types=outs, parameters=params)
...     g.output(*[t.tensor for t in fitted])
"""
# Whole-model only (Andrew, 2026-10-24): the package registers mojolearn_train and
# mojolearn_train_resume and nothing else. The per-operation ops (mojolearn_matmul, mojolearn_relu,
# mojolearn_operation0..3) were removed (docs/TOMBSTONES.md) and must not come back.
import importlib.metadata as _metadata

from . import _shipped

__all__ = ["custom_extensions", "native_library_path", "parameters"]


def _import_max():
    # An absent MAX refuses by name (mojolearn/_optional.py); an installed MAX that fails to import keeps its
    # own error instead of being reported as missing.
    try:
        import max
    except ImportError as exc:
        from .._optional import refuse_missing as _refuse_missing
        _refuse_missing(exc, "max", feature="mojolearn.adapters.max", package="MAX", extra="max",
                        hint="(Linux: pip install mojolearn \"mojolearn-core[max]\")")
    return max


_max = _import_max()


def _installed_max():
    try:
        return _metadata.version("max")
    except _metadata.PackageNotFoundError:
        return getattr(_max, "__version__", None)


def _check():
    record = _shipped.manifest()
    want = (record.get("max") or {}).get("version")
    have = _installed_max()
    if have != want:
        raise ImportError(
            f"mojolearn.adapters.max cannot load: the operations were built for MAX {want} and MAX {have} "
            f"is installed; install {record.get('requirements', {}).get('max', 'max==' + str(want))}")
    _shipped.path("max")
    _shipped.path("native")


_check()


def custom_extensions():
    """The MAX custom-operation package, for ``Graph(..., custom_extensions=...)``.

    Returns
    -------
    list of pathlib.Path
        The installed ``mojolearn_ops.mojoc``.
    """
    return _shipped._NATIVE("custom_extensions", (), _shipped._CONTEXT)


def native_library_path():
    """The path of the compiled mojolearn adapter library the operations call.

    Returns
    -------
    str
        The installed ``libmojolearn_adapter.so``.
    """
    return _shipped._NATIVE("path", ("native",), _shipped._CONTEXT)


def parameters(**extra):
    """The ``parameters`` of a mojolearn custom operation.

    Parameters
    ----------
    **extra
        The operation's own parameters: ``model``, ``options`` and
        ``scalars`` of ``mojolearn_train`` or ``mojolearn_train_resume``.

    Returns
    -------
    dict
        ``{"library": <the native library path>, **extra}``.
    """
    return _shipped._NATIVE("parameters", (extra,), _shipped._CONTEXT)
