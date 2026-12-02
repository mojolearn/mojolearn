# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The KX unit of NonlinearMixedEffects on the GPU (release family nlme; lane nlme-light-1, nlme/unit_abi.mojo):
the extended width MKX (ALAG1 / F1, error='combined1') FO / FOCE / FOCEI and SAEM fits, predict and simulate, its own
compile unit.

No Python entry computes anything: the module init publishes the unit's one native entry
(nlme/unit_kx_device.mojo, under this build's vendor word), which the door binding `_mojolearn_nlme`
(nlme/route_device.mojo) calls once per such call with the GIL released. The read-back probes are the loader's
(`nlme_ext_vendor`, `nlme_ext_numeric_mode`). python/mojolearn/_pmx_estimator.py loads this binding at import, before
the door.

MODULE STATE: the unit's one-entry table and its publisher word (named SharedSlots, published once, never
replaced); its kernels launch on the family's DeviceContext slot (nlme/device_backend.mojo `_NLME_CTX_SLOT`, one
named SharedSlot for the process). Nothing else.

IDENTICAL only (bindings/build_nlme_ext.sh refuses any other tier).
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from nlme.unit_kx_device import nlme_unit_kx_device_publish


def nlme_ext_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER, as the `NUMERIC_*` code: 1 IDENTICAL."""
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def nlme_ext_vendor_binding() raises -> PythonObject:
    return PythonObject(String(COMPILED_VENDOR))


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_nlme_ext.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_nlme_ext() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_nlme_ext")
        m.def_function[nlme_ext_numeric_mode_binding]("nlme_ext_numeric_mode")
        m.def_function[nlme_ext_vendor_binding]("nlme_ext_vendor")
        nlme_unit_kx_device_publish()
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_nlme_ext: ", e))
