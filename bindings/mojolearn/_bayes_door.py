# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Import-time connection of the Bayesian sampling family's compiled entry (lane nf-mcmc, 2026-12-01).

`CALL(op, args, CONTEXT)` is the one native call of every public operation of `mojolearn.bayes`
(bindings/bayes_family_door.mojo `x_bayes_c`, registered as `x_bayes_call` by the family's host binding
`_mojolearn_x_bayes_host`). The operation words below are the BAYES_OP_* constants of that file. Python here retains
the entry and the admission context once, at the first import of `mojolearn.bayes`; nothing runs per call. An
installation without the binary keeps the package importable: the entry then raises the reason when called.

The GPU image of the samplers (`_mojolearn_x_bayes`) is connected here too, once, into the context as
`bayes_gpu_image` (None on a CPU-only installation, the reason as text when a GPU installation cannot load it).
"""
from . import _backend

RUN = 0
GET_SAMPLES = 1
GET_EXTRA = 2
RHAT = 3
ESS = 4
MCSE = 5
SUMMARY = 6


def _connect():
    # glue: once, at the first import of mojolearn.bayes
    from types import BuiltinFunctionType
    from ._native_classical_bridge import _state_context
    from ._native_labels_bridge import label_context
    context = _state_context()
    context.update(label_context())
    try:
        module = _backend.load_host_module("_mojolearn_x_bayes_host")  # import-time: the family's host binding
        entry = module.x_bayes_call
        if not isinstance(entry, BuiltinFunctionType):
            raise ImportError("mojolearn: _mojolearn_x_bayes_host requires the compiled x_bayes_call entry")
    except ImportError as error:
        message = f"mojolearn: mojolearn.bayes needs the compiled host binding: {error}"

        def entry(*args):
            raise ModuleNotFoundError(message, name=getattr(error, "name", None))
    context["bayes_gpu_image"] = _gpu_image()
    return entry, context


def _gpu_image():
    # glue: once, at the first import: the GPU image of the selected tier, or None (CPU-only)
    if _backend._CPU_ONLY is not None:
        return None
    from . import _native_family_bridge
    _native_family_bridge.connect_bindings("_mojolearn_x_bayes")
    connections = _native_family_bridge.shared_context()["family_binding_connections"]
    record = connections["_mojolearn_x_bayes"][_backend.default_mode()]
    if len(record) == 1:
        return str(record[0])
    return record[0]


CALL, CONTEXT = _connect()
