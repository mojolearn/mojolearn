# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Import-time connection of the causal family's compiled entry (lane nf-causal, 2026-12-01).

`CALL(op, args, CONTEXT)` is the one native call of every public causal operation
(bindings/causal_family_door.mojo `x_causal_c`, registered as `x_causal_call` by the family's host binding
`_mojolearn_x_causal_host`). The operation words below are the CAUSAL_OP_* constants of that file. Python here
retains the entry and the admission context once, at the first import of the causal module; nothing runs per call.
An installation without the binary keeps the package importable: the entry then raises the reason when called.
"""
from . import _backend

PROPENSITY_FIT = 0
PROPENSITY_PREDICT = 1
TRIM = 2
OVERLAP = 3
IPW_FIT = 4
INTERVAL = 5
DR_FIT = 6
DR_EFFECT = 7
MATCH = 8
META_FIT = 9
META_EFFECT = 10
UPLIFT_CURVE = 11
UPLIFT_SCORE = 12


def _connect():
    # glue: once, at the first import of the causal module
    from types import BuiltinFunctionType
    from ._native_classical_bridge import _state_context
    from ._native_labels_bridge import label_context
    context = _state_context()
    context.update(label_context())
    try:
        module = _backend.load_host_module("_mojolearn_x_causal_host")  # import-time: the family's host binding
        entry = module.x_causal_call
        if not isinstance(entry, BuiltinFunctionType):
            raise ImportError("mojolearn: _mojolearn_x_causal_host requires the compiled x_causal_call entry")
    except ImportError as error:
        message = f"mojolearn: the causal estimators need the compiled host binding: {error}"

        def entry(*args):
            raise ModuleNotFoundError(message, name=getattr(error, "name", None))
    return entry, context


CALL, CONTEXT = _connect()
