# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Import-time connection of the geostat family's compiled entry (lane nf-kriging, 2026-12-01).

`CALL(op, args, CONTEXT)` is the one native call of every public geostat operation (bindings/geostat_door.mojo
`x_geostat_c`, registered as `x_geostat_call` by the family's host binding `_mojolearn_geostat_host`). The operation
words below are the GEO_OP_* constants of that file. Python here retains the entry and the admission context once,
at the first import of the geostat module; nothing runs per call. An installation without the binary keeps the
package importable: the entry then raises the reason when called.

The GPU image (`_mojolearn_geostat`) is connected here too, once, into the context as `geostat_gpu_image` (None on
a CPU-only installation, the reason as text when a GPU installation cannot load it).
"""
from . import _backend

VARIO = 0
STANDARD_BINS = 1
MODEL_FIT = 2
MODEL_EVAL = 3
KRIGE_INIT = 4
KRIGE_EXEC = 5
VENDOR_USED = 6


def _connect():
    # glue: once, at the first import of the geostat module
    from types import BuiltinFunctionType
    from ._native_classical_bridge import _state_context
    from ._native_labels_bridge import label_context
    context = _state_context()
    context.update(label_context())
    try:
        module = _backend.load_host_module("_mojolearn_geostat_host")  # import-time: the family's host binding
        entry = module.x_geostat_call
        if not isinstance(entry, BuiltinFunctionType):
            raise ImportError("mojolearn: _mojolearn_geostat_host requires the compiled x_geostat_call entry")
    except ImportError as error:
        message = f"mojolearn: the geostat functions need the compiled host binding: {error}"

        def entry(*args):
            raise ModuleNotFoundError(message, name=getattr(error, "name", None))
    context["geostat_gpu_image"] = _gpu_image()
    return entry, context


def _gpu_image():
    # glue: once, at the first import of the geostat module: the GPU image of the selected tier, or None (CPU-only)
    if _backend._CPU_ONLY is not None:
        return None
    from . import _native_family_bridge
    _native_family_bridge.connect_bindings("_mojolearn_geostat")
    connections = _native_family_bridge.shared_context()["family_binding_connections"]
    record = connections["_mojolearn_geostat"][_backend.default_mode()]
    if len(record) == 1:
        return str(record[0])
    return record[0]


CALL, CONTEXT = _connect()
