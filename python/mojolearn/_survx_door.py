# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Import-time connection of the survx family's compiled entry (lane nf-survx, 2026-12-01).

`CALL(op, args, CONTEXT)` is the one native call of every public survx operation
(bindings/survx_family_door.mojo `x_survx_c`, registered as `x_survx_call` by the family's host binding
`_mojolearn_x_survx_host`). The operation words below are the SURVX_OP_* constants of that file. Python here
retains the entry and the admission context once, at the first import of the survx module; nothing runs per call.
An installation without the binary keeps the package importable: the entry then raises the reason when called.
The survx context never holds `survival_gpu_image`: the survival Cox door that the Fine-Gray and cause-specific
fits call inside this binding runs its host column.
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


def _connect():
    # glue: once, at the first import of the survx module
    from types import BuiltinFunctionType
    from ._native_classical_bridge import _state_context
    from ._native_labels_bridge import label_context
    context = _state_context()
    context.update(label_context())
    context["survival_gpu_image"] = None  # the survival Cox door inside this binding runs its host column
    try:
        module = _backend.load_host_module("_mojolearn_x_survx_host")  # import-time: the family's host binding
        entry = module.x_survx_call
        if not isinstance(entry, BuiltinFunctionType):
            raise ImportError("mojolearn: _mojolearn_x_survx_host requires the compiled x_survx_call entry")
    except ImportError as error:
        message = f"mojolearn: the survx estimators need the compiled host binding: {error}"

        def entry(*args):
            raise ModuleNotFoundError(message, name=getattr(error, "name", None))
    return entry, context


CALL, CONTEXT = _connect()
