# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding of the drug-development family (lane nf-pharmadev, 2026-12-01). HOST ONLY: no DeviceContext, no
launch. The same table `pharmadev_native_api_v1` as the GPU image (bindings/_mojolearn_pharmadev.mojo), on
pharmadev/pharmadev_host.mojo: the same unit bodies (pharmadev/units.mojo) over contiguous unit ranges across the host
cores, so `python/mojolearn/pharmadev.py` runs unchanged on a CPU-only install through `_backend._HOST_MODULES`
(`"_mojolearn_pharmadev": "_mojolearn_pharmadev_host"`) and `device="cpu"` reaches it beside a GPU set. The family's
entry `x_pharmadev_call` is registered here only (bioequivalence runs in this binary's door on the host)."""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_host_numeric_mode, entry_host_vendor, entry_host_column, entry_numeric_mode, entry_flag
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from pharmadev.pharmadev_host import PHARMADEV_HOST_API
from pharmadev.pharmadev_host_run import PD_HOST_SABOTAGE
from bindings.admitted_input_unpack import register_admitted_buffer_pin, AdmittedBufferPin
from bindings.admitted_buffer_pin_owner_unpack import admitted_buffer_pin_pins
from bindings.native_owner_registry_unpack import register_native_owner_type
from bindings.pharmadev_family_door import x_pharmadev_c


def pharmadev_native_api_v1_binding() raises -> PythonObject:
    var api = PHARMADEV_HOST_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def build__mojolearn_pharmadev_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_pharmadev_host")
        # The family's entry: every drug-development call, its door in this binary only. The borrowed-buffer pin
        # type its admission allocates: attached when the classical host registered it first, added here otherwise
        # (bindings/admitted_input_unpack.mojo, once per process either way).
        register_admitted_buffer_pin(m)
        m.def_py_c_function(x_pharmadev_c, "x_pharmadev_call")
        m.def_function[entry_host_numeric_mode]("pharmadev_host_numeric_mode")
        m.def_function[entry_host_vendor]("pharmadev_host_vendor")
        m.def_function[entry_host_column]("pharmadev_host_column")
        m.def_function[entry_flag[PD_HOST_SABOTAGE]]("pharmadev_host_sabotage")
        m.def_function[entry_host_vendor]("pharmadev_vendor")
        m.def_function[entry_numeric_mode]("pharmadev_numeric_mode")
        m.def_function[pharmadev_native_api_v1_binding]("pharmadev_native_api_v1")
        # The pin's owner inspection needs the finalized type (bindings/admitted_buffer_pin_owner_unpack.mojo); once
        # per import.
        var published = m.finalize()
        register_native_owner_type[AdmittedBufferPin[]](published, admitted_buffer_pin_pins)
        return published
    except e:
        abort(String("failed to create _mojolearn_pharmadev_host: ", e))
