# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# REGISTRATION (lane nf-orbit): the integrator renames this file (astro_binding_host_door.mojo) to
# bindings/_mojolearn_x_astro_host.mojo (the lane may create only bindings/astro_* files; astro/REGISTRATION.md).
# bindings/build_host_family.sh x_astro builds it.
"""CPU binding of the astro family (lane nf-orbit, 2026-12-01): `mojolearn.astro` on the host column.

HOST ONLY: no DeviceContext, no kernel. THE EXPORTED NAMES ARE THE GPU BINDING'S (the door `x_astro_call`,
bindings/astro_door.mojo, the same file the GPU binding compiles; `astro_native_api_v1`, the same table
"mojolearn.astro.v1" over astro/host/native.mojo; `x_astro_vendor` answering "cpu", `x_astro_numeric_mode`), so the
door runs unchanged on a CPU-only install through `_backend._HOST_MODULES` (`"_mojolearn_x_astro":
"_mojolearn_x_astro_host"`) and with `device="cpu"` beside a GPU set. The read-back probes `x_astro_host_*` are the
host loader's (`_backend.load_host_module`). Module state: the host table slot (`ASTRO_NATIVE_TABLE`, its own name,
never written after creation).
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from astro.host.native import ASTRO_NATIVE_TABLE
from astro.host.host import ASTRO_HOST_SABOTAGE
from bindings.astro_door import x_astro_c


def x_astro_host_numeric_mode_binding() raises -> PythonObject:
    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL, (
        "x_astro host: this binding builds the IDENTICAL column only;"
        " bindings/build_host_family.sh passes -D MOJOLEARN_NUMERIC_IDENTICAL=1"
    )
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def x_astro_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def x_astro_host_column_binding() raises -> PythonObject:
    comptime assert TARGET_COLUMN == COLUMN_CPU, "x_astro host: pass -D MOJOLEARN_COLUMN_CPU"
    return PythonObject(column_name(TARGET_COLUMN))


def x_astro_host_sabotage_binding() raises -> PythonObject:
    """Whether this binary was built with -D MOJOLEARN_HOST_SABOTAGE=1 (the gate's negative control)."""
    return PythonObject(ASTRO_HOST_SABOTAGE)


def x_astro_native_api_v1_binding() raises -> PythonObject:
    var table = ASTRO_NATIVE_TABLE.get_or_create_ptr()
    return neural_descriptor_capsule(table[].name, table[].entries)


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_x_astro_host.mojo (the per-binding
# build) and in the merged roots tools/merged_bindings.py writes from bindings/merged_groups.json.
def build__mojolearn_x_astro_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_astro_host")
        m.def_py_c_function(x_astro_c, "x_astro_call")
        m.def_function[x_astro_host_numeric_mode_binding]("x_astro_host_numeric_mode")
        m.def_function[x_astro_host_vendor_binding]("x_astro_host_vendor")
        m.def_function[x_astro_host_column_binding]("x_astro_host_column")
        m.def_function[x_astro_host_sabotage_binding]("x_astro_host_sabotage")
        m.def_function[x_astro_host_numeric_mode_binding]("x_astro_numeric_mode")
        m.def_function[x_astro_host_vendor_binding]("x_astro_vendor")
        m.def_function[x_astro_native_api_v1_binding]("astro_native_api_v1")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_astro_host: ", e))
