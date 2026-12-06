# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Import-time connection of the causal family's compiled entry (lane nf-causal, 2026-12-01).

`CALL(op, args, CONTEXT)` is the one native call of every public causal operation
(bindings/causal_family_door.mojo `x_causal_c`, registered as `x_causal_call` by the family's host binding
`_mojolearn_x_causal_host`). The operation words below are the CAUSAL_OP_* constants of that file. Python here
retains the entry and the admission context once, at the first import of the causal module; nothing runs per call.
An installation without the binary keeps the package importable: the entry then raises the reason when called.

The GPU image of the family (`_mojolearn_x_causal`, causal/device.mojo; lane cov-nf-c-gpu-causal, 2026-12-01) is
connected here too, once, into the context as `causal_gpu_image` (None on a CPU-only installation, the reason as text
when a GPU installation cannot load it), as `mojolearn.bayes` connects its samplers' image.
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
VENDOR_USED = 13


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
    context["causal_gpu_image"] = _gpu_image()
    return entry, context


def _gpu_image():
    # glue: once, at the first import: the GPU image of the selected tier, or None (CPU-only)
    if _backend._CPU_ONLY is not None:
        return None
    from . import _native_family_bridge
    _native_family_bridge.connect_bindings("_mojolearn_x_causal")
    connections = _native_family_bridge.shared_context()["family_binding_connections"]
    record = connections["_mojolearn_x_causal"][_backend.default_mode()]
    if len(record) == 1:
        return str(record[0])
    return record[0]


CALL, CONTEXT = _connect()


def _connect_members():
    # glue: once, in the estimator hub's pass after every constructor is connected (lane cov-nf-c-gpu-causal,
    # 2026-12-01): the causal fits are the linear family's native MEMBERS (bindings/causal_members_unpack.mojo reads
    # these keys; the door never calls Python). Three unfitted templates and the hub's plan table.
    if "causal_logit_template" in CONTEXT:
        return
    from ._families import _estimator_hub
    from .linear_model import LogisticRegression, LinearRegression, Ridge
    _entry, hub = _estimator_hub()
    CONTEXT["causal_msel_estimators"] = hub["family_msel_estimators"]
    CONTEXT["causal_logit_template"] = LogisticRegression()
    CONTEXT["causal_linear_template"] = LinearRegression()
    CONTEXT["causal_ridge_template"] = Ridge()


from ._families import after_constructors as _after_constructors  # noqa: E402
_after_constructors(_connect_members)
del _after_constructors
