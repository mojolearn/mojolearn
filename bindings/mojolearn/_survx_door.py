# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Import-time connection of the survx family's compiled entry (lane nf-survx, 2026-12-01).

`CALL(op, args, CONTEXT)` is the one native call of every public survx operation
(bindings/survx_family_door.mojo `x_survx_c`, registered as `x_survx_call` by the family's host binding
`_mojolearn_x_survx_host`). The operation words below are the SURVX_OP_* constants of that file. Python here
retains the entry and the admission context once, at the first import of the survx module; nothing runs per call.
An installation without the binary keeps the package importable: the entry then raises the reason when called.

The GPU images are connected here too, once (lane cov-nf-b, GPU-gap round, 2026-12-01): `survx_gpu_image`, the
family's own GPU binding `_mojolearn_x_survx` (its typed table `x_survx_native_api_v1` runs the reads and the fit
fits on the device), and `survival_gpu_image`, the survival family's GPU binding `_mojolearn_x_survival` (the Cox
steps of the Fine-Gray and cause-specific fits, through the survival Cox door compiled into the survx host
binding). Each is None on a CPU-only installation, or the reason as text when a GPU installation cannot load it
(the doors then refuse in words for a GPU call; bindings/survx_run_door.mojo, bindings/survival_unpack.mojo).
"""
from . import _backend

AJ_FIT = 0
AJ_AT = 1
FG_FIT = 2
FG_PREDICT = 3
CS_FIT = 4
CS_PREDICT = 5
AFT_FIT = 6
AFT_PREDICT = 7
VENDOR_USED = 8


def _connect():
    # glue: once, at the first import of the survx module
    from types import BuiltinFunctionType
    from ._native_classical_bridge import _state_context
    from ._native_labels_bridge import label_context
    context = _state_context()
    context.update(label_context())
    try:
        module = _backend.load_host_module("_mojolearn_x_survx_host")  # import-time: the family's host binding
        entry = module.x_survx_call
        if not isinstance(entry, BuiltinFunctionType):
            raise ImportError("mojolearn: _mojolearn_x_survx_host requires the compiled x_survx_call entry")
    except ImportError as error:
        message = f"mojolearn: the survx estimators need the compiled host binding: {error}"

        def entry(*args):
            raise ModuleNotFoundError(message, name=getattr(error, "name", None))
    context["survx_gpu_image"] = _gpu_image("_mojolearn_x_survx")
    context["survival_gpu_image"] = _gpu_image("_mojolearn_x_survival")
    return entry, context


def _gpu_image(name):
    # glue: once, at the first import of the survx module: the GPU image of the selected tier, or None (CPU-only);
    # bindings/mojolearn/_survival_door.py `_gpu_image` for the survival family
    if _backend._CPU_ONLY is not None:
        return None
    from . import _native_family_bridge
    _native_family_bridge.connect_bindings(name)
    connections = _native_family_bridge.shared_context()["family_binding_connections"]
    record = connections[name][_backend.default_mode()]
    if len(record) == 1:
        return str(record[0])
    return record[0]


CALL, CONTEXT = _connect()
