# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary of the pharmacometrics numerics, GPU image (lane pk-ode-1, 2026-11-29): `pkpd_native_api_v1`, the
typed table of pkpd/pkpd_api.mojo (pkpd/pkpd_device.mojo: the batched matrix exponential, its affine action and the
subject simulation, one launch each), read by bindings/pkpd_native_door.mojo, plus the vendor and tier read-backs
`python/mojolearn/_backend.py` checks. A separate extension module: no existing binding's closure grows."""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from pkpd.pkpd_device import PKPD_DEVICE_API


def pkpd_native_api_v1_binding() raises -> PythonObject:
    var api = PKPD_DEVICE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_pkpd.mojo (the per-binding build) and in
# the merged roots tools/merged_bindings.py writes from bindings/merged_groups.json.
def build__mojolearn_pkpd() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_pkpd")
        m.def_function[entry_vendor]("pkpd_vendor")
        m.def_function[entry_numeric_mode]("pkpd_numeric_mode")
        m.def_function[pkpd_native_api_v1_binding]("pkpd_native_api_v1")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_pkpd: ", e))
