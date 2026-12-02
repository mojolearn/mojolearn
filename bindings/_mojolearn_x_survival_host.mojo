# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The survival family's host binding (lane survival-2, 2026-11-29): release family `survival`
(bindings/release_families.json), expansion lane `survival` (python/mojolearn/_surface_survival.py).

`x_survival_call` is the family's one entry (bindings/survival_family_door.mojo): every public survival operation of
python/mojolearn/_survival*.py is one call of it. Kaplan-Meier and the log-rank tests run here on the host cores in
float64; the Cox model and the survival metrics run here too (the CPU column). Until lane survival-2 these operations
were codes of the preprocessing door in `_mojolearn_runtime_prep_host`, so a survival edit rebuilt and re-recorded the
preprocessing family; this binding compiles the survival family alone.

THE READ-BACKS `_backend.load_host_module` checks: `x_survival_host_vendor` ("cpu"), `x_survival_host_numeric_mode`
(1, identical), `x_survival_host_column` ("cpu", the comptime assert's witness) and `x_survival_host_sabotage`.
No native exposed type is registered here. Module state: none (no global, table, cache or once-flag in the closure).

Lane survival-3: the GPU binding `_mojolearn_x_survival`'s names are exported here too, the host column behind them
(`x_survival_run` runs survival/run.mojo `run_host`; `x_survival_numeric_mode`, `x_survival_vendor`), so this image
routes the GPU name on a CPU-only installation with the same contract. The family's door runs the host column in
process and never calls this entry itself.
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
from bindings.survival_family_door import x_survival_c
from survival.run import run_host

comptime X_SURVIVAL_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


def x_survival_host_numeric_mode_binding() raises -> PythonObject:
    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL, (
        "survival host requires MOJOLEARN_NUMERIC_IDENTICAL=1"
    )
    return PythonObject(GLOBAL_NUMERIC_MODE)


def x_survival_host_vendor_binding() raises -> PythonObject:
    return PythonObject("cpu")


def x_survival_host_column_binding() raises -> PythonObject:
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "survival host requires MOJOLEARN_COLUMN_CPU (bindings/build_x_survival_host.sh passes it)"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def x_survival_host_sabotage_binding() raises -> PythonObject:
    return PythonObject(X_SURVIVAL_HOST_SABOTAGE)


def x_survival_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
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


def x_survival_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_x_survival_host.mojo (the per-binding
# build) and in the merged root tools/merged_bindings.py writes from bindings/merged_groups.json.
def build__mojolearn_x_survival_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_x_survival_host")
        module.def_py_c_function(x_survival_c, "x_survival_call")
        module.def_function[x_survival_host_numeric_mode_binding]("x_survival_host_numeric_mode")
        module.def_function[x_survival_host_vendor_binding]("x_survival_host_vendor")
        module.def_function[x_survival_host_column_binding]("x_survival_host_column")
        module.def_function[x_survival_host_sabotage_binding]("x_survival_host_sabotage")
        module.def_function[x_survival_run_binding]("x_survival_run")
        module.def_function[x_survival_numeric_mode_binding]("x_survival_numeric_mode")
        module.def_function[x_survival_host_vendor_binding]("x_survival_vendor")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_x_survival_host: ", error))
