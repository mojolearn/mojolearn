# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding of the portfolio family (lane nf-portfolio-rsf, 2026-12-01): `mojolearn.portfolio` on the host column.
REGISTRATION: the integrator renames this file (bindings/portfolio_binding_host_door.mojo) to bindings/_mojolearn_x_portfolio_host.mojo (bindings/
build_host_family.sh reads bindings/_mojolearn_<family>_host.mojo; portfolio/REGISTRATION.md).

HOST ONLY: no DeviceContext, no kernel. THE EXPORTED NAMES ARE THE GPU BINDING'S (the door `x_portfolio_call`,
bindings/portfolio_door.mojo, the same file the GPU binding compiles; `portfolio_native_api_v1`, the same table
"mojolearn.portfolio.v1" over portfolio/host/native.mojo; `x_portfolio_vendor` answering "cpu", `x_portfolio_numeric_mode`),
so the door runs unchanged on a CPU-only install through `_backend._HOST_MODULES`
(`"_mojolearn_x_portfolio": "_mojolearn_x_portfolio_host"`), with `device="cpu"` beside a GPU set. The read-back probes `x_portfolio_host_*` are the host loader's
(`_backend.load_host_module`). Module state: the host table slot (`PORTFOLIO_NATIVE_TABLE`, its own name, never
written after creation).
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from portfolio.host.native import PORTFOLIO_NATIVE_TABLE
from portfolio.host.host import PORTFOLIO_HOST_SABOTAGE
from bindings.portfolio_door import x_portfolio_c


def x_portfolio_host_numeric_mode_binding() raises -> PythonObject:
    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL, (
        "x_portfolio host: this binding builds the IDENTICAL column only;"
        " bindings/build_host_family.sh passes -D MOJOLEARN_NUMERIC_IDENTICAL=1"
    )
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def x_portfolio_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def x_portfolio_host_column_binding() raises -> PythonObject:
    comptime assert TARGET_COLUMN == COLUMN_CPU, "x_portfolio host: pass -D MOJOLEARN_COLUMN_CPU"
    return PythonObject(column_name(TARGET_COLUMN))


def x_portfolio_host_sabotage_binding() raises -> PythonObject:
    """Whether this binary was built with -D MOJOLEARN_HOST_SABOTAGE=1 (the gate's negative control)."""
    return PythonObject(PORTFOLIO_HOST_SABOTAGE)


def x_portfolio_native_api_v1_binding() raises -> PythonObject:
    var table = PORTFOLIO_NATIVE_TABLE.get_or_create_ptr()
    return neural_descriptor_capsule(table[].name, table[].entries)


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_x_portfolio_host.mojo (the
# per-binding build) and in the merged roots tools/merged_bindings.py writes from bindings/merged_groups.json.
def build__mojolearn_x_portfolio_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_portfolio_host")
        m.def_py_c_function(x_portfolio_c, "x_portfolio_call")
        m.def_function[x_portfolio_host_numeric_mode_binding]("x_portfolio_host_numeric_mode")
        m.def_function[x_portfolio_host_vendor_binding]("x_portfolio_host_vendor")
        m.def_function[x_portfolio_host_column_binding]("x_portfolio_host_column")
        m.def_function[x_portfolio_host_sabotage_binding]("x_portfolio_host_sabotage")
        m.def_function[x_portfolio_host_numeric_mode_binding]("x_portfolio_numeric_mode")
        m.def_function[x_portfolio_host_vendor_binding]("x_portfolio_vendor")
        m.def_function[x_portfolio_native_api_v1_binding]("portfolio_native_api_v1")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_portfolio_host: ", e))
