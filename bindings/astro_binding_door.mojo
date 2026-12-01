# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# REGISTRATION (lane nf-orbit): the integrator renames this file (astro_binding_door.mojo) to
# bindings/_mojolearn_x_astro.mojo (the lane may create only bindings/astro_* files; astro/REGISTRATION.md).
"""CPython boundary of the astro family (lane nf-orbit, 2026-12-01): `mojolearn.astro` (attitude, frames, geodesy,
Kepler elements and the orbit and trajectory propagators) on the device.

Its own binding and its own door, so an edit of the family touches no other family's image and no other family's
call path. It registers the public functions' door `x_astro_call` (bindings/astro_door.mojo: UNPACK, the call,
PACK) and publishes one typed operations table, `astro_native_api_v1` ("mojolearn.astro.v1", astro/native.mojo),
which the door runs with the GIL released, plus the read-back probes the loader asks every binding for. Module
state: the table slot (`ASTRO_NATIVE_TABLE`, one per numeric tier, never written after creation) and the process
DeviceContext slot (astro/device.mojo `ASTRO_CTX_SLOT`), both SharedSlots by name, so a second load of this image
in one process reuses them.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from astro.native import ASTRO_NATIVE_TABLE
from bindings.astro_door import x_astro_c


def x_astro_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER as the `NUMERIC_*` code: 0 FAST, 1 IDENTICAL."""
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def x_astro_vendor_binding() raises -> PythonObject:
    """'metal', 'cuda', 'hip' or 'none', from `checks/vendor.mojo`."""
    return PythonObject(String(COMPILED_VENDOR))


def x_astro_native_api_v1_binding() raises -> PythonObject:
    var table = ASTRO_NATIVE_TABLE.get_or_create_ptr()
    return neural_descriptor_capsule(table[].name, table[].entries)


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_x_astro.mojo (the per-binding build,
# written by tools/merged_bindings.py entries) and in the merged roots tools/merged_bindings.py writes from
# bindings/merged_groups.json.
def build__mojolearn_x_astro() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_astro")
        m.def_py_c_function(x_astro_c, "x_astro_call")
        m.def_function[x_astro_vendor_binding]("x_astro_vendor")
        m.def_function[x_astro_numeric_mode_binding]("x_astro_numeric_mode")
        m.def_function[x_astro_native_api_v1_binding]("astro_native_api_v1")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_astro: ", e))
