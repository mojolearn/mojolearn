# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding of the pharmacometrics numerics (lane pk-ode-1, 2026-11-29). HOST ONLY: no DeviceContext, no launch.
The same table `pkpd_native_api_v1` as the GPU image (bindings/_mojolearn_pkpd.mojo), on pkpd/pkpd_host.mojo: the
same unit bodies (pkpd/units.mojo) over contiguous unit ranges across the host cores, so `python/mojolearn/_pmx_numerics.py`
runs unchanged on a CPU-only install through `_backend._HOST_MODULES` (`"_mojolearn_pkpd": "_mojolearn_pkpd_host"`)
and `device="cpu"` reaches it beside a GPU set."""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_host_numeric_mode, entry_host_vendor, entry_host_column, entry_numeric_mode, entry_flag
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from pkpd.pkpd_host import PKPD_HOST_API
from pkpd.pkpd_host_run import PKPD_HOST_SABOTAGE
from bindings.admitted_input_unpack import register_admitted_buffer_pin, AdmittedBufferPin
from bindings.admitted_buffer_pin_owner_unpack import admitted_buffer_pin_pins
from bindings.native_owner_registry_unpack import register_native_owner_type
from bindings.pkpd_family_door import x_pkpd_c


def pkpd_native_api_v1_binding() raises -> PythonObject:
    var api = PKPD_HOST_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def build__mojolearn_pkpd_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_pkpd_host")
        # The family's entry (lane audit-build): every pharmacometrics numerics call, its door in this binary only.
        # The borrowed-buffer pin type its admission allocates: attached when the classical host registered it
        # first, added here otherwise (bindings/admitted_input_unpack.mojo, once per process either way).
        register_admitted_buffer_pin(m)
        m.def_py_c_function(x_pkpd_c, "x_pkpd_call")
        m.def_function[entry_host_numeric_mode]("pkpd_host_numeric_mode")
        m.def_function[entry_host_vendor]("pkpd_host_vendor")
        m.def_function[entry_host_column]("pkpd_host_column")
        m.def_function[entry_flag[PKPD_HOST_SABOTAGE]]("pkpd_host_sabotage")
        m.def_function[entry_host_vendor]("pkpd_vendor")
        m.def_function[entry_numeric_mode]("pkpd_numeric_mode")
        m.def_function[pkpd_native_api_v1_binding]("pkpd_native_api_v1")
        # The pin's owner inspection needs the finalized type (bindings/admitted_buffer_pin_owner_unpack.mojo); once per import.
        var published = m.finalize()
        register_native_owner_type[AdmittedBufferPin[]](published, admitted_buffer_pin_pins)
        return published
    except e:
        abort(String("failed to create _mojolearn_pkpd_host: ", e))
