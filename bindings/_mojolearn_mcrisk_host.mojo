# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding of the Monte Carlo pricing and risk family (lane nf-montecarlo, 2026-12-01). HOST ONLY: no
DeviceContext, no launch. The same table `mcrisk_native_api_v1` as the GPU image (bindings/_mojolearn_mcrisk.mojo), on
mcrisk/host.mojo: the same unit bodies over contiguous unit ranges across the host cores, so
`python/mojolearn/mcrisk.py` runs unchanged on a CPU-only install through `_backend._HOST_MODULES`
(`"_mojolearn_mcrisk": "_mojolearn_mcrisk_host"`) and `device="cpu"` reaches it beside a GPU set. It also registers
the family's entry `x_mcrisk_call` (bindings/mcrisk_family_door.mojo), the one native call of every public
function."""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from mcrisk.host import MCRISK_HOST_API
from mcrisk.host_run import MCRISK_HOST_SABOTAGE
from bindings.admitted_input_unpack import register_admitted_buffer_pin, AdmittedBufferPin
from bindings.admitted_buffer_pin_owner_unpack import admitted_buffer_pin_pins
from bindings.native_owner_registry_unpack import register_native_owner_type
from bindings.mcrisk_family_door import x_mcrisk_c


def mcrisk_host_numeric_mode_binding() raises -> PythonObject:
    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL, (
        "mcrisk host: this binding compiles the IDENTICAL tier only;"
        " bindings/build_host_family.sh passes -D MOJOLEARN_NUMERIC_IDENTICAL=1"
    )
    return PythonObject(GLOBAL_NUMERIC_MODE)


def mcrisk_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def mcrisk_host_column_binding() raises -> PythonObject:
    """`column_name(TARGET_COLUMN)`: "cpu", or this does not build."""
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "mcrisk host: this binding compiles the CPU column only; pass -D MOJOLEARN_COLUMN_CPU"
        " (bindings/build_mcrisk_host.sh does)"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def mcrisk_host_sabotage_binding() raises -> PythonObject:
    """Whether this binary flips the lowest bit of every operation's first output word on purpose
    (-D MOJOLEARN_HOST_SABOTAGE=1, the gate's negative control)."""
    return PythonObject(MCRISK_HOST_SABOTAGE)


def mcrisk_vendor_binding() raises -> PythonObject:
    """"cpu": this binary computes on the host."""
    return PythonObject(String("cpu"))


def mcrisk_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


def mcrisk_native_api_v1_binding() raises -> PythonObject:
    var api = MCRISK_HOST_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def build__mojolearn_mcrisk_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_mcrisk_host")
        # The family's entry: every Monte Carlo pricing and risk call, its door in this binary only. The
        # borrowed-buffer pin type its admission allocates: attached when the classical host registered it first,
        # added here otherwise (bindings/admitted_input_unpack.mojo, once per process either way).
        register_admitted_buffer_pin(m)
        m.def_py_c_function(x_mcrisk_c, "x_mcrisk_call")
        m.def_function[mcrisk_host_numeric_mode_binding]("mcrisk_host_numeric_mode")
        m.def_function[mcrisk_host_vendor_binding]("mcrisk_host_vendor")
        m.def_function[mcrisk_host_column_binding]("mcrisk_host_column")
        m.def_function[mcrisk_host_sabotage_binding]("mcrisk_host_sabotage")
        m.def_function[mcrisk_vendor_binding]("mcrisk_vendor")
        m.def_function[mcrisk_numeric_mode_binding]("mcrisk_numeric_mode")
        m.def_function[mcrisk_native_api_v1_binding]("mcrisk_native_api_v1")
        # The pin's owner inspection needs the finalized type; once per import.
        var published = m.finalize()
        register_native_owner_type[AdmittedBufferPin[]](published, admitted_buffer_pin_pins)
        return published
    except e:
        abort(String("failed to create _mojolearn_mcrisk_host: ", e))
