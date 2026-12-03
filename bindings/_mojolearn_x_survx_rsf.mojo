# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary of the random survival forest (survx family) (lane nf-portfolio-rsf, 2026-12-01): `mojolearn.survx.RandomSurvivalForest` on
the device. REGISTRATION: the integrator renames this file (bindings/survx_rsf_binding_door.mojo: a lane creates only bindings/survx_rsf_*, and a binding file must be a boundary name) to bindings/_mojolearn_x_survx_rsf.mojo (the per-binding
build reads bindings/_mojolearn_<name>.mojo; survx/REGISTRATION_RSF.md).

Its own binding and its own door, so an edit of the family touches no other family's image and no other family's
call path. It registers the public functions' door `x_survx_rsf_call` (bindings/survx_rsf_door.mojo: UNPACK, the image
of the call, PACK) and publishes one typed operations table, `survx_rsf_native_api_v1` ("mojolearn.survx_rsf.v1",
survx/rsf_native.mojo), which the door runs with the GIL released, plus the read-back probes the loader asks every
binding for. Module state: the table slot (`RSF_NATIVE_TABLE`, one per numeric tier, never written after
creation), the process DeviceContext slot (survx/rsf_device.mojo `RSF_CTX_SLOT`) and the resident model store
(survx/rsf_device.mojo `_RSF_RESIDENT`, lane care-2-trees: freed through `x_survx_rsf_release`), all SharedSlots by
name, so a second load of this image in one process reuses them.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from survx.rsf_native import RSF_NATIVE_TABLE
from survx.rsf_device import rsf_resident_release
from bindings.survx_rsf_door import x_survx_rsf_c


def x_survx_rsf_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER as the `NUMERIC_*` code: 0 FAST, 1 IDENTICAL."""
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def x_survx_rsf_vendor_binding() raises -> PythonObject:
    """'metal', 'cuda', 'hip' or 'none', from `checks/vendor.mojo`."""
    return PythonObject(String(COMPILED_VENDOR))


def x_survx_rsf_native_api_v1_binding() raises -> PythonObject:
    var table = RSF_NATIVE_TABLE.get_or_create_ptr()
    return neural_descriptor_capsule(table[].name, table[].entries)


def x_survx_rsf_release_binding(handle: PythonObject) raises -> PythonObject:
    """The resident capsule's free entry (bindings/survx_rsf_door.mojo `_rsf_resident_record`): returns the device
    copy of one fitted model (survx/rsf_device.mojo `rsf_resident_release`). Device image only: its presence is how
    the door knows the image holds the resident store."""
    rsf_resident_release(Int(py=handle))
    return PythonObject(None)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_survx_rsf.mojo (the per-binding
# build; the per-binding build (`tools/merged_bindings.py entry`) writes it) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json.
def build__mojolearn_x_survx_rsf() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_survx_rsf")
        m.def_py_c_function(x_survx_rsf_c, "x_survx_rsf_call")
        m.def_function[x_survx_rsf_vendor_binding]("x_survx_rsf_vendor")
        m.def_function[x_survx_rsf_numeric_mode_binding]("x_survx_rsf_numeric_mode")
        m.def_function[x_survx_rsf_native_api_v1_binding]("survx_rsf_native_api_v1")
        m.def_function[x_survx_rsf_release_binding]("x_survx_rsf_release")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_survx_rsf: ", e))
