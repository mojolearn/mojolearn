# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary of the portfolio family (lane nf-portfolio-rsf, 2026-12-01): `mojolearn.portfolio` (min_variance, mean_variance, max_sharpe, risk_parity) on
the device. REGISTRATION: the integrator renames this file (bindings/portfolio_binding_door.mojo: a lane creates only bindings/portfolio_*, and a binding file must be a boundary name) to bindings/_mojolearn_x_portfolio.mojo (the per-binding
build reads bindings/_mojolearn_<name>.mojo; portfolio/REGISTRATION.md).

Its own binding and its own door, so an edit of the family touches no other family's image and no other family's
call path. It registers the public functions' door `x_portfolio_call` (bindings/portfolio_door.mojo: UNPACK, the image
of the call, PACK) and publishes one typed operations table, `portfolio_native_api_v1` ("mojolearn.portfolio.v1",
portfolio/native.mojo), which the door runs with the GIL released, plus the read-back probes the loader asks every
binding for. Module state: the table slot (`PORTFOLIO_NATIVE_TABLE`, one per numeric tier, never written after
creation) and the process DeviceContext slot (portfolio/device.mojo `PF_CTX_SLOT`), both SharedSlots by name, so a
second load of this image in one process reuses them.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from portfolio.native import PORTFOLIO_NATIVE_TABLE
from bindings.portfolio_door import x_portfolio_c


def x_portfolio_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER as the `NUMERIC_*` code: 0 FAST, 1 IDENTICAL."""
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def x_portfolio_vendor_binding() raises -> PythonObject:
    """'metal', 'cuda', 'hip' or 'none', from `checks/vendor.mojo`."""
    return PythonObject(String(COMPILED_VENDOR))


def x_portfolio_native_api_v1_binding() raises -> PythonObject:
    var table = PORTFOLIO_NATIVE_TABLE.get_or_create_ptr()
    return neural_descriptor_capsule(table[].name, table[].entries)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_portfolio.mojo (the per-binding
# build; the per-binding build (`tools/merged_bindings.py entry`) writes it) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json.
def build__mojolearn_x_portfolio() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_portfolio")
        m.def_py_c_function(x_portfolio_c, "x_portfolio_call")
        m.def_function[x_portfolio_vendor_binding]("x_portfolio_vendor")
        m.def_function[x_portfolio_numeric_mode_binding]("x_portfolio_numeric_mode")
        m.def_function[x_portfolio_native_api_v1_binding]("portfolio_native_api_v1")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_portfolio: ", e))
