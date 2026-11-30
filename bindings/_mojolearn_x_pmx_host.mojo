# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for `_mojolearn_x_pmx` (the pharmacometrics expansion lane). HOST ONLY: the same table
("mojolearn.pmx.v1", pmx/native_host.mojo) over pmx/host.mojo's runs, with the GPU binding's export names.

MODULE STATE: the host operations table (`PMX_HOST_NATIVE_TABLE`, its own SharedSlot name, written once). Nothing
else; the host column holds no device context.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE
from pmx.native_host import PMX_HOST_NATIVE_TABLE
from pmx.host import PMX_HOST_SABOTAGE
from bindings.admitted_input_unpack import register_admitted_buffer_pin, AdmittedBufferPin
from bindings.admitted_buffer_pin_owner_unpack import admitted_buffer_pin_pins
from bindings.native_owner_registry_unpack import register_native_owner_type
from bindings.pmx_family_door import x_pmx_c


def x_pmx_native_api_v1_binding() raises -> PythonObject:
    var table = PMX_HOST_NATIVE_TABLE.get_or_create_ptr()
    return neural_descriptor_capsule(table[].name, table[].entries)


def x_pmx_host_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def x_pmx_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def x_pmx_host_column_binding() raises -> PythonObject:
    comptime assert TARGET_COLUMN == COLUMN_CPU, "x_pmx host: pass -D MOJOLEARN_COLUMN_CPU"
    return PythonObject(column_name(TARGET_COLUMN))


def x_pmx_host_sabotage_binding() raises -> PythonObject:
    return PythonObject(PMX_HOST_SABOTAGE)


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_x_pmx_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_x_pmx_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_pmx_host")
        # The diagnostics' entry (lane audit-build): vpc and npde, their door in this binary only. The borrowed-buffer
        # pin type its admission allocates: attached when the classical host registered it first, added here otherwise.
        register_admitted_buffer_pin(m)
        m.def_py_c_function(x_pmx_c, "x_pmx_call")
        m.def_function[x_pmx_host_numeric_mode_binding]("x_pmx_host_numeric_mode")
        m.def_function[x_pmx_host_vendor_binding]("x_pmx_host_vendor")
        m.def_function[x_pmx_host_column_binding]("x_pmx_host_column")
        m.def_function[x_pmx_host_sabotage_binding]("x_pmx_host_sabotage")
        m.def_function[x_pmx_native_api_v1_binding]("pmx_native_api_v1")
        m.def_function[x_pmx_host_numeric_mode_binding]("x_pmx_numeric_mode")
        m.def_function[x_pmx_host_vendor_binding]("x_pmx_vendor")
        # The pin's owner inspection needs the finalized type (bindings/admitted_buffer_pin_owner_unpack.mojo); once per import.
        var published = m.finalize()
        register_native_owner_type[AdmittedBufferPin[]](published, admitted_buffer_pin_pins)
        return published
    except e:
        abort(String("failed to create _mojolearn_x_pmx_host: ", e))
