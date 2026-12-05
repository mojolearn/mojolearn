# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Import-time connection of the mixed-models family's compiled entry (lane nf-mixed, 2026-12-01).

`CALL(op, args, CONTEXT)` is the one native call of every public operation of `mixedmodels.py`
(bindings/mixedmodels_family_door.mojo `x_mixedmodels_c`, registered as `x_mixedmodels_call` by the family's host
binding `_mojolearn_x_mixedmodels_host`). The operation words below are the MM_OP_* constants of that file. Python
here retains the entry and the admission context once, at the first import of the module; nothing runs per call.
An installation without the binary keeps the package importable: the entry then raises the reason when called.
GPU-gap round (lane cov-nf-b, 2026-12-01): the family also has a device image, `_mojolearn_x_mixedmodels`; it is
connected here too (`_native_family_bridge.connect_bindings`, as astro's module does), so the GEE door picks the
image of each call itself (device or host, bindings/mixedmodels_gee_door.mojo) from this context.
"""
from . import _backend

GEE_FIT = 0
LMM_FIT = 1
GLMM_FIT = 2
CONF_INT = 3
PREDICT = 4


def _connect():
    # glue: once, at the first import of the mixed-models module
    from types import BuiltinFunctionType
    from . import _native_family_bridge
    from ._native_labels_bridge import label_context
    _native_family_bridge.connect_bindings("_mojolearn_x_mixedmodels")  # import-time: the device image beside the host
    context = _native_family_bridge.shared_context()
    context.update(label_context())
    try:
        module = _backend.load_host_module("_mojolearn_x_mixedmodels_host")  # import-time: the family's host binding
        entry = module.x_mixedmodels_call
        if not isinstance(entry, BuiltinFunctionType):
            raise ImportError("mojolearn: _mojolearn_x_mixedmodels_host requires the compiled x_mixedmodels_call entry")
    except ImportError as error:
        message = f"mojolearn: the mixed models need the compiled host binding: {error}"

        def entry(*args):
            raise ModuleNotFoundError(message, name=getattr(error, "name", None))
    return entry, context


CALL, CONTEXT = _connect()
