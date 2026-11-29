# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary of the pharmacometrics expansion lane (`mojolearn.pharmacometrics`: `simulate_random_effects`,
`vpc`, `npde`), GPU image. Its own binding so that nothing another family loads compiles these kernels and an edit
here re-records only the pharmacometrics lanes.

THE OPERATIONS ARE ONE TYPED TABLE: `pmx_native_api_v1` publishes "mojolearn.pmx.v1" (pmx/native_device.mojo:
addresses, integer words and Float64 scalars; layout in pmx/native_words.mojo), which the public door
(bindings/linalg_ops_pmx_door.mojo) connects once per process and calls with the GIL released. No Python entry
computes anything. The host twin is bindings/_mojolearn_x_pmx_host.mojo (the CPU column, the same export names).

MODULE STATE: the operations table (`PMX_NATIVE_TABLE`, a SharedSlot written once, identically, by whichever
image creates it first: the device image's slot name differs from the host image's) and the process DeviceContext
slot "MojolearnPmxContextV1" (pmx/device.mojo; created once, never replaced). Nothing else.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from pmx.native_device import PMX_NATIVE_TABLE


def x_pmx_native_api_v1_binding() raises -> PythonObject:
    var table = PMX_NATIVE_TABLE.get_or_create_ptr()
    return neural_descriptor_capsule(table[].name, table[].entries)


def x_pmx_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER as the `NUMERIC_*` code: 0 FAST, 1 IDENTICAL."""
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def x_pmx_vendor_binding() raises -> PythonObject:
    """'metal', 'cuda', 'hip' or 'none', from `checks/vendor.mojo`."""
    return PythonObject(String(COMPILED_VENDOR))


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_x_pmx.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_x_pmx() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_pmx")
        m.def_function[x_pmx_native_api_v1_binding]("pmx_native_api_v1")
        m.def_function[x_pmx_numeric_mode_binding]("x_pmx_numeric_mode")
        m.def_function[x_pmx_vendor_binding]("x_pmx_vendor")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_pmx: ", e))
