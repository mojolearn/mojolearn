# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Import-time connection of the sequential-models family's compiled entry (lane nf-particle-hmm, 2026-12-01).

`CALL(op, args, CONTEXT)` is the one native call of every public operation of the family
(bindings/seqmc_family_door.mojo `x_seqmc_c`, registered as `x_seqmc_call` by the family's host binding
`_mojolearn_x_seqmc_host`). The operation words below are the SEQ_OP_* constants of that file. Python here retains
the entry and the admission context once, at the first import of a family module; nothing runs per call. An
installation without the binary keeps the package importable: the entry then raises the reason when called.

The GPU image (`_mojolearn_x_seqmc`) is connected here too, once, into the context as `seqmc_gpu_image` (None on a
CPU-only installation, the reason as text when a GPU installation cannot load it).
"""
from . import _backend

HMM_FIT = 0
HMM_INFER = 1
PF_FILTER = 2
GET_PARAMS = 3
SET_PARAMS = 4
VENDOR_USED = 5


def _connect():
    # glue: once, at the first import of a family module
    from types import BuiltinFunctionType
    from ._native_classical_bridge import _state_context
    from ._native_labels_bridge import label_context
    context = _state_context()
    context.update(label_context())
    try:
        module = _backend.load_host_module("_mojolearn_x_seqmc_host")  # import-time: the family's host binding
        entry = module.x_seqmc_call
        if not isinstance(entry, BuiltinFunctionType):
            raise ImportError("mojolearn: _mojolearn_x_seqmc_host requires the compiled x_seqmc_call entry")
    except ImportError as error:
        message = f"mojolearn: the sequential models need the compiled host binding: {error}"

        def entry(*args):
            raise ModuleNotFoundError(message, name=getattr(error, "name", None))
    context["seqmc_gpu_image"] = _gpu_image()
    return entry, context


def _gpu_image():
    # glue: once, at the first import of a family module: the GPU image of the selected tier, or None (CPU-only)
    if _backend._CPU_ONLY is not None:
        return None
    from . import _native_family_bridge
    _native_family_bridge.connect_bindings("_mojolearn_x_seqmc")
    connections = _native_family_bridge.shared_context()["family_binding_connections"]
    record = connections["_mojolearn_x_seqmc"][_backend.default_mode()]
    if len(record) == 1:
        return str(record[0])
    return record[0]


CALL, CONTEXT = _connect()
