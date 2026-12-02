# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Bayesian sampling family's host binding (lane nf-mcmc, 2026-12-01): release family `bayes`, expansion lane
`bayes` (bayes/REGISTRATION.md holds the registry lines).

`x_bayes_call` is the family's one entry (bindings/bayes_family_door.mojo): every public operation of
python/mojolearn/bayes.py is one call of it. The samplers run here too (the CPU column, one host task per chain) and
the convergence diagnostics run only here (float64, host cores).

THE READ-BACKS `_backend.load_host_module` checks: `x_bayes_host_vendor` ("cpu"), `x_bayes_host_numeric_mode`
(1, identical), `x_bayes_host_column` ("cpu", the comptime assert's witness) and `x_bayes_host_sabotage`.
No native exposed type is registered here. Module state: none (no global, table, cache or once-flag in the closure).

The GPU binding `_mojolearn_x_bayes`'s names are exported here too, the host column behind them (`x_bayes_run` runs
bayes/run.mojo `run_host`; `x_bayes_numeric_mode`, `x_bayes_vendor`), so this image routes the GPU name on a
CPU-only installation with the same contract. The family's door runs the host column in process and never calls
this entry itself.

TWO BINARIES, ONE BODY: bayes/samplers.mojo and bayes/models.mojo are compiled into this image and into the GPU
image. Neither holds state (no global, no cache): every call's state is its request words and the buffers the door
owns for the call, so two copies are safe.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from std.sys.compile import is_defined
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from std.python import Python
from std.python._cpython import GILReleased
from bindings.bayes_family_door import x_bayes_c
from bayes.run import run_host

comptime X_BAYES_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


def x_bayes_host_numeric_mode_binding() raises -> PythonObject:
    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL, (
        "bayes host requires MOJOLEARN_NUMERIC_IDENTICAL=1"
    )
    return PythonObject(GLOBAL_NUMERIC_MODE)


def x_bayes_host_vendor_binding() raises -> PythonObject:
    return PythonObject("cpu")


def x_bayes_host_column_binding() raises -> PythonObject:
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "bayes host requires MOJOLEARN_COLUMN_CPU (bindings/build_x_bayes_host.sh passes it)"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def x_bayes_host_sabotage_binding() raises -> PythonObject:
    return PythonObject(X_BAYES_HOST_SABOTAGE)


def x_bayes_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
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


def x_bayes_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_x_bayes_host.mojo (the per-binding
# build) and in the merged root tools/merged_bindings.py writes from bindings/merged_groups.json.
def build__mojolearn_x_bayes_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_x_bayes_host")
        module.def_py_c_function(x_bayes_c, "x_bayes_call")
        module.def_function[x_bayes_host_numeric_mode_binding]("x_bayes_host_numeric_mode")
        module.def_function[x_bayes_host_vendor_binding]("x_bayes_host_vendor")
        module.def_function[x_bayes_host_column_binding]("x_bayes_host_column")
        module.def_function[x_bayes_host_sabotage_binding]("x_bayes_host_sabotage")
        module.def_function[x_bayes_run_binding]("x_bayes_run")
        module.def_function[x_bayes_numeric_mode_binding]("x_bayes_numeric_mode")
        module.def_function[x_bayes_host_vendor_binding]("x_bayes_vendor")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_x_bayes_host: ", error))
