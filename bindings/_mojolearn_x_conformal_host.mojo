# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The conformal family's host binding (lane nf-conformal, 2026-12-01): release family `conformal`, expansion lane
`conformal`.

THE INTEGRATOR RENAMES THIS FILE to bindings/_mojolearn_x_conformal_host.mojo (conformal/REGISTRATION.md, item 1):
bindings/build_host_family.sh compiles `bindings/_mojolearn_<family>_host.mojo` and the generated entry imports the
module by that name. The lane could create files only under its own names.

`x_conformal_call` is the family's one entry (bindings/conformal_family_door.mojo): every public conformal operation
is one call of it. A call whose admitted device is the host runs its request here on the host cores (conformal/run.mojo
`run_host`, the CPU column); a call admitted to the GPU hands the same request to the GPU binding
`_mojolearn_x_conformal` (conformal/device.mojo, the same bodies). The GPU binding's names are exported here too, the
host column behind them (`x_conformal_run` runs `run_host`; `x_conformal_numeric_mode`, `x_conformal_vendor`), so
this image routes the GPU name on a CPU-only installation (as `_mojolearn_x_bayes_host` does).

THE READ-BACKS `_backend.load_host_module` checks: `x_conformal_host_numeric_mode` (1, identical),
`x_conformal_host_vendor` ("cpu"), `x_conformal_host_column` ("cpu", the comptime assert's witness) and
`x_conformal_host_sabotage`. No native exposed type is registered here. Module state: none (no global, table, cache
or once-flag in the closure).
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
from std.sys.compile import is_defined
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from bindings.conformal_family_door import x_conformal_c
from conformal.run import run_host

comptime X_CONFORMAL_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


def x_conformal_host_numeric_mode_binding() raises -> PythonObject:
    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL, (
        "conformal host requires MOJOLEARN_NUMERIC_IDENTICAL=1"
    )
    return PythonObject(GLOBAL_NUMERIC_MODE)


def x_conformal_host_vendor_binding() raises -> PythonObject:
    return PythonObject("cpu")


def x_conformal_host_column_binding() raises -> PythonObject:
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "conformal host requires MOJOLEARN_COLUMN_CPU (bindings/build_x_conformal_host.sh passes it)"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def x_conformal_host_sabotage_binding() raises -> PythonObject:
    return PythonObject(X_CONFORMAL_HOST_SABOTAGE)


def x_conformal_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
    """RUN of a request on the host column (the GPU binding's name, routed here on a CPU-only installation)."""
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


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_conformal_host.mojo (the per-binding
# build, written by the per-binding build (`tools/merged_bindings.py entry`)) and in the merged root tools/merged_bindings.py writes
# from bindings/merged_groups.json.
def build__mojolearn_x_conformal_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_x_conformal_host")
        module.def_py_c_function(x_conformal_c, "x_conformal_call")
        module.def_function[x_conformal_host_numeric_mode_binding]("x_conformal_host_numeric_mode")
        module.def_function[x_conformal_host_vendor_binding]("x_conformal_host_vendor")
        module.def_function[x_conformal_host_column_binding]("x_conformal_host_column")
        module.def_function[x_conformal_host_sabotage_binding]("x_conformal_host_sabotage")
        # the GPU binding's names, the host column behind them
        module.def_function[x_conformal_run_binding]("x_conformal_run")
        module.def_function[x_conformal_host_numeric_mode_binding]("x_conformal_numeric_mode")
        module.def_function[x_conformal_host_vendor_binding]("x_conformal_vendor")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_x_conformal_host: ", error))
