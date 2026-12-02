# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GEOSTAT FAMILY'S HOST BINDING `_mojolearn_geostat_host` (lane nf-kriging, 2026-12-01; release family
`geostat`). The module body; the integrator re-exports it from bindings/_mojolearn_geostat_host.mojo
(geostat/REGISTRATION.md), the file name tools/merged_bindings.py and bindings/build_host_family.sh expect.

`x_geostat_call` is the family's one entry (bindings/geostat_door.mojo): every public operation of
python/mojolearn/geostat.py is one call of it. The host column runs here on the host cores.

THE READ-BACKS `_backend.load_host_module` checks: `x_geostat_host_vendor` ("cpu"), `x_geostat_host_numeric_mode`
(1, identical), `x_geostat_host_column` ("cpu", the comptime assert's witness) and `x_geostat_host_sabotage`.
The GPU binding's names (`x_geostat_run`, `x_geostat_numeric_mode`, `x_geostat_vendor`) are exported here too, the
host column behind them, so this image routes the GPU name on a CPU-only installation with the same contract.
No native exposed type is registered here. Module state: none.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
from std.sys.compile import is_defined
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from bindings.geostat_door import x_geostat_c
from geostat.run import run_host

comptime X_GEOSTAT_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


def x_geostat_host_numeric_mode_binding() raises -> PythonObject:
    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL, (
        "geostat host requires MOJOLEARN_NUMERIC_IDENTICAL=1"
    )
    return PythonObject(GLOBAL_NUMERIC_MODE)


def x_geostat_host_vendor_binding() raises -> PythonObject:
    return PythonObject("cpu")


def x_geostat_host_column_binding() raises -> PythonObject:
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "geostat host requires MOJOLEARN_COLUMN_CPU (bindings/build_geostat_host.sh passes it)"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def x_geostat_host_sabotage_binding() raises -> PythonObject:
    return PythonObject(X_GEOSTAT_HOST_SABOTAGE)


def x_geostat_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
    """RUN on the host column: the request of `count` Int64 words at address `words`; None, or the error's text."""
    var address = Int(py=words)
    var n = Int(py=count)
    var failure = String("")
    with GILReleased(Python()):
        try:
            run_host(address, n)
        except error:
            failure = String(error)
    if failure != "":
        return PythonObject(failure)
    return PythonObject(None)


def x_geostat_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


def build__mojolearn_geostat_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_geostat_host")
        module.def_py_c_function(x_geostat_c, "x_geostat_call")
        module.def_function[x_geostat_host_numeric_mode_binding]("x_geostat_host_numeric_mode")
        module.def_function[x_geostat_host_vendor_binding]("x_geostat_host_vendor")
        module.def_function[x_geostat_host_column_binding]("x_geostat_host_column")
        module.def_function[x_geostat_host_sabotage_binding]("x_geostat_host_sabotage")
        module.def_function[x_geostat_run_binding]("x_geostat_run")
        module.def_function[x_geostat_numeric_mode_binding]("x_geostat_numeric_mode")
        module.def_function[x_geostat_host_vendor_binding]("x_geostat_vendor")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_geostat_host: ", error))
