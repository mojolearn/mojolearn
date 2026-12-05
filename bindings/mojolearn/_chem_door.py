# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Import-time connection of the chem family's compiled entry (lane nf-chem, 2026-12-01).

`CALL(op, args, CONTEXT)` is the one native call of every public chem function (bindings/chem_family_door.mojo
`chem_c`, registered as `chem_call` by the family's host binding `_mojolearn_chem_host`). The operation words below
are the CHEM_OP_* constants of that file. Python here retains the entry and the admission context once, at the first
import of the chem module; nothing runs per call. An installation without the binary keeps the package importable:
the entry then raises the reason when called.

The GPU image of the fingerprints and descriptors (`_mojolearn_chem`) is connected here too, once, into the context
as `chem_gpu_image` (None on a CPU-only installation, the reason as text when a GPU installation cannot load it).
"""
from . import _backend

READ_SMILES = 0
MORGAN = 1
PATHS = 2
DESCRIPTORS = 3
BUTINA = 4
MAXMIN = 5
DESCRIPTOR_NAMES = 6


def _connect():
    # glue: once, at the first import of the chem module
    from types import BuiltinFunctionType
    from ._native_classical_bridge import _state_context
    from ._native_labels_bridge import label_context
    context = _state_context()
    context.update(label_context())
    try:
        module = _backend.load_host_module("_mojolearn_chem_host")  # import-time: the family's host binding
        entry = module.chem_call
        if not isinstance(entry, BuiltinFunctionType):
            raise ImportError("mojolearn: _mojolearn_chem_host requires the compiled chem_call entry")
    except ImportError as error:
        message = f"mojolearn: the chem functions need the compiled host binding: {error}"

        def entry(*args):
            raise ModuleNotFoundError(message, name=getattr(error, "name", None))
    context["chem_gpu_image"] = _gpu_image()
    return entry, context


def _gpu_image():
    # glue: once, at the first import of the chem module: the GPU image of the selected tier, or None (CPU-only)
    if _backend._CPU_ONLY is not None:
        return None
    from . import _native_family_bridge
    _native_family_bridge.connect_bindings("_mojolearn_chem")
    connections = _native_family_bridge.shared_context()["family_binding_connections"]
    record = connections["_mojolearn_chem"][_backend.default_mode()]
    if len(record) == 1:
        return str(record[0])
    return record[0]


CALL, CONTEXT = _connect()
