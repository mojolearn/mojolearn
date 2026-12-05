# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Import-time connection of the survival family's compiled entry (lane survival-2, 2026-11-29).

`CALL(op, args, CONTEXT)` is the one native call of every public survival operation
(bindings/survival_family_door.mojo `x_survival_c`, registered as `x_survival_call` by the family's host binding
`_mojolearn_x_survival_host`). The operation words below are the SURV_OP_* constants of that file. Python here
retains the entry and the admission context once, at the first import of a survival module; nothing runs per call.
An installation without the binary keeps the package importable: the entry then raises the reason when called.

The GPU image of the Cox model and the metrics (`_mojolearn_x_survival`, lane survival-3) is connected here too, once,
into the context as `survival_gpu_image` (None on a CPU-only installation, the reason as text when a GPU installation
cannot load it): the door runs a Cox or metric call whose admitted device is the GPU through its typed table `x_survival_native_api_v1`.
"""
from . import _backend

KM_FIT = 0
KM_AT = 1
LOGRANK = 2
LOGRANK_TWO = 3
COX_FIT = 4
COX_PREDICT = 5
CONCORDANCE = 6
CONCORDANCE_IPCW = 7
CUMULATIVE_DYNAMIC_AUC = 8
BRIER = 9
INTEGRATED_BRIER = 10


def _connect():
    # glue: once, at the first import of a survival module
    from types import BuiltinFunctionType
    from ._native_classical_bridge import _state_context
    from ._native_labels_bridge import label_context
    context = _state_context()
    context.update(label_context())
    try:
        module = _backend.load_host_module("_mojolearn_x_survival_host")  # import-time: the family's host binding
        entry = module.x_survival_call
        if not isinstance(entry, BuiltinFunctionType):
            raise ImportError("mojolearn: _mojolearn_x_survival_host requires the compiled x_survival_call entry")
    except ImportError as error:
        message = f"mojolearn: the survival functions need the compiled host binding: {error}"

        def entry(*args):
            raise ModuleNotFoundError(message, name=getattr(error, "name", None))
    context["survival_gpu_image"] = _gpu_image()
    return entry, context


def _gpu_image():
    # glue: once, at the first import of a survival module: the GPU image of the selected tier, or None (CPU-only)
    if _backend._CPU_ONLY is not None:
        return None
    from . import _native_family_bridge
    _native_family_bridge.connect_bindings("_mojolearn_x_survival")
    connections = _native_family_bridge.shared_context()["family_binding_connections"]
    record = connections["_mojolearn_x_survival"][_backend.default_mode()]
    if len(record) == 1:
        return str(record[0])
    return record[0]


CALL, CONTEXT = _connect()
