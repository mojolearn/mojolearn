# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Import-time connection of the conformal family's compiled entry (lane nf-conformal, 2026-12-01).

`CALL(op, args, CONTEXT)` is the one native call of every public conformal operation
(bindings/conformal_family_door.mojo `x_conformal_c`, registered as `x_conformal_call` by the family's host binding
`_mojolearn_x_conformal_host`). The operation words below are the CONF_OP_* constants of that file. Python here
retains the entry and the admission context once, at the first import of a conformal module; nothing runs per call.
An installation without the binary keeps the package importable: the entry then raises the reason when called.
The GPU image of the family (`_mojolearn_x_conformal`, conformal/device.mojo) is connected here too, once, into the
context as `conformal_gpu_image` (None on a CPU-only installation, the reason as text when a GPU installation cannot
load it); the doors hand a call admitted to the GPU to it (bindings/conformal_column_door.mojo).
"""
from . import _backend

SPLIT_INTERVAL = 0
SPLIT_SET = 1
REG_COVERAGE = 2
REG_WIDTH = 3
CLASS_COVERAGE = 4
CLASS_WIDTH = 5
SCR_FIT = 6
SCR_CONFORMALIZE = 7
SCR_PREDICT_INTERVAL = 8
SCR_PREDICT = 9
SCC_FIT = 10
SCC_CONFORMALIZE = 11
SCC_PREDICT_SET = 12
SCC_PREDICT = 13
FOLDS = 14
CROSS_INTERVAL = 15
CCR_FIT_CONFORMALIZE = 16
CCR_PREDICT_INTERVAL = 17
CCR_PREDICT = 18
CQR_INTERVAL = 19
CQR_FIT = 20
CQR_CONFORMALIZE = 21
CQR_PREDICT_INTERVAL = 22
CQR_PREDICT = 23
ACI_INTERVAL = 24


def _connect():
    # glue: once, at the first import of a conformal module
    from types import BuiltinFunctionType
    from ._native_classical_bridge import _state_context
    from ._native_labels_bridge import label_context
    context = _state_context()
    context.update(label_context())
    # the classifier label class a wrapped classifier's classes_ is (bindings/conformal_estimator_door.mojo
    # `class_codes_of` copies it as a plain list through bindings/label_admission_native_pack.mojo), with the class
    # metadata that copy checks; lane verify-fix, 2026-12-04
    from . import _native_family_bridge
    shared = _native_family_bridge.shared_context()
    context.update(classifier_labels_class=shared["classifier_labels_class"],
                   classifier_labels_namespace=shared["classifier_labels_namespace"],
                   classifier_labels_mro=shared["classifier_labels_mro"])
    try:
        module = _backend.load_host_module("_mojolearn_x_conformal_host")  # import-time: the family's host binding
        entry = module.x_conformal_call
        if not isinstance(entry, BuiltinFunctionType):
            raise ImportError("mojolearn: _mojolearn_x_conformal_host requires the compiled x_conformal_call entry")
    except ImportError as error:
        message = f"mojolearn: the conformal functions need the compiled host binding: {error}"

        def entry(*args):
            raise ModuleNotFoundError(message, name=getattr(error, "name", None))
    context["conformal_gpu_image"] = _gpu_image()
    return entry, context


def _gpu_image():
    # glue: once, at the first import: the GPU image of the selected tier, or None (CPU-only)
    if _backend._CPU_ONLY is not None:
        return None
    from . import _native_family_bridge
    _native_family_bridge.connect_bindings("_mojolearn_x_conformal")
    connections = _native_family_bridge.shared_context()["family_binding_connections"]
    record = connections["_mojolearn_x_conformal"][_backend.default_mode()]
    if len(record) == 1:
        return str(record[0])
    return record[0]


CALL, CONTEXT = _connect()
