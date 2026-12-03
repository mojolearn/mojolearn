# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary of the mixed-models family on the device (GPU-gap round, lane cov-nf-b, 2026-12-01):
`mojolearn.mixedmodels` (GEE on the device column; the linear and generalized mixed models through the same entry).

Its own binding and its own door, so an edit of the family touches no other family's image and no other family's
call path. It registers the family's entry `x_mixedmodels_call` (bindings/mixedmodels_family_door.mojo, the
same file the host binding compiles) and publishes one typed operations table, `mixedmodels_native_api_v1`
("mojolearn.mixedmodels.v1", mixedmodels/native.mojo), which the GEE door runs with the GIL released, plus the
read-back probes the loader asks every binding for. Module state: the table slot (`MIXEDMODELS_NATIVE_TABLE`, one
per numeric tier, never written after creation) and the process DeviceContext slot (mixedmodels/gee_device.mojo
`MMW_CTX_SLOT`), both SharedSlots by name, so a second load of this image in one process reuses them.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from mixedmodels.native import MIXEDMODELS_NATIVE_TABLE
from bindings.mixedmodels_family_door import x_mixedmodels_c


def x_mixedmodels_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER as the `NUMERIC_*` code: 0 FAST, 1 IDENTICAL."""
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def x_mixedmodels_vendor_binding() raises -> PythonObject:
    """'metal', 'cuda', 'hip' or 'none', from `checks/vendor.mojo`."""
    return PythonObject(String(COMPILED_VENDOR))


def x_mixedmodels_native_api_v1_binding() raises -> PythonObject:
    var table = MIXEDMODELS_NATIVE_TABLE.get_or_create_ptr()
    return neural_descriptor_capsule(table[].name, table[].entries)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_mixedmodels.mojo (the per-binding
# build, written by tools/merged_bindings.py entry, at build time) and in the merged roots tools/merged_bindings.py writes from
# bindings/merged_groups.json.
def build__mojolearn_x_mixedmodels() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_mixedmodels")
        m.def_py_c_function(x_mixedmodels_c, "x_mixedmodels_call")
        m.def_function[x_mixedmodels_vendor_binding]("x_mixedmodels_vendor")
        m.def_function[x_mixedmodels_numeric_mode_binding]("x_mixedmodels_numeric_mode")
        m.def_function[x_mixedmodels_native_api_v1_binding]("mixedmodels_native_api_v1")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_mixedmodels: ", e))
