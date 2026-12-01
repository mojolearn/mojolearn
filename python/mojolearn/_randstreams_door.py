# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Import-time connection of the random-streams family's compiled entry (lane nf-randstreams, 2026-12-01).

`CALL(op, args, CONTEXT)` is the one native call of every public method of `randstreams.py`
(bindings/randstreams_door.mojo `x_randstreams_c`, registered as `randstreams_call` by the family's host binding
`_mojolearn_x_randstreams_host`). The operation words below are the RS_OP_* constants of that file. Python here
retains the entry and the admission context once, at the first import; nothing runs per call. An installation
without the binary keeps the package importable: the entry then raises the reason when called.

The GPU image `_mojolearn_x_randstreams` is connected here too, once, into the context as `randstreams_gpu_image`
(None on a CPU-only installation, the reason as text when a GPU installation cannot load it).
"""
from . import _backend

STREAM_INIT = 0
DRAW = 1
INTEGERS = 2
PERMUTATION = 3
STATE = 4
LOAD_STATE = 5
QMC_INIT = 6
QMC_RANDOM = 7
QMC_BASE2 = 8
QMC_RESET = 9
QMC_FORWARD = 10

#: draw kinds (randstreams/fill.mojo RS_*) and sequence kinds (randstreams/qmc.mojo QMC_*)
UNIFORM = 1
NORMAL = 2
EXPONENTIAL = 3
GAMMA = 4
SOBOL = 1
HALTON = 2


def _connect():
    # glue: once, at the first import of the random-streams module
    from types import BuiltinFunctionType
    from ._native_classical_bridge import _state_context
    from ._native_labels_bridge import label_context
    context = _state_context()
    context.update(label_context())
    try:
        module = _backend.load_host_module("_mojolearn_x_randstreams_host")  # import-time: the family's host binding
        entry = module.randstreams_call
        if not isinstance(entry, BuiltinFunctionType):
            raise ImportError("mojolearn: _mojolearn_x_randstreams_host requires the compiled randstreams_call entry")
    except ImportError as error:
        message = f"mojolearn: the random streams need the compiled host binding: {error}"

        def entry(*args):
            raise ModuleNotFoundError(message, name=getattr(error, "name", None))
    context["randstreams_gpu_image"] = _gpu_image()
    return entry, context


def _gpu_image():
    # glue: once, at the first import: the GPU image of the selected tier, or None (CPU-only)
    if _backend._CPU_ONLY is not None:
        return None
    from . import _native_family_bridge
    _native_family_bridge.connect_bindings("_mojolearn_x_randstreams")
    connections = _native_family_bridge.shared_context()["family_binding_connections"]
    record = connections["_mojolearn_x_randstreams"][_backend.default_mode()]
    if len(record) == 1:
        return str(record[0])
    return record[0]


CALL, CONTEXT = _connect()
