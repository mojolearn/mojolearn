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
from bindings.py_entry_common import entry_host_numeric_mode, entry_host_vendor, entry_host_column, entry_flag
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from portfolio.host.native import PORTFOLIO_NATIVE_TABLE
from portfolio.host.host import PORTFOLIO_HOST_SABOTAGE
from bindings.portfolio_door import x_portfolio_c


def x_portfolio_native_api_v1_binding() raises -> PythonObject:
    var table = PORTFOLIO_NATIVE_TABLE.get_or_create_ptr()
    return neural_descriptor_capsule(table[].name, table[].entries)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_portfolio_host.mojo (the
# per-binding build) and in the merged roots tools/merged_bindings.py writes from bindings/merged_groups.json.
def build__mojolearn_x_portfolio_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_portfolio_host")
        m.def_py_c_function(x_portfolio_c, "x_portfolio_call")
        m.def_function[entry_host_numeric_mode]("x_portfolio_host_numeric_mode")
        m.def_function[entry_host_vendor]("x_portfolio_host_vendor")
        m.def_function[entry_host_column]("x_portfolio_host_column")
        m.def_function[entry_flag[PORTFOLIO_HOST_SABOTAGE]]("x_portfolio_host_sabotage")
        m.def_function[entry_host_numeric_mode]("x_portfolio_numeric_mode")
        m.def_function[entry_host_vendor]("x_portfolio_vendor")
        m.def_function[x_portfolio_native_api_v1_binding]("portfolio_native_api_v1")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_portfolio_host: ", e))
