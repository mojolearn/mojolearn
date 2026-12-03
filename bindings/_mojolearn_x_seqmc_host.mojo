# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The sequential-models family's host binding (lane nf-particle-hmm, 2026-12-01): release family `seqmc`
(seqmc/REGISTRATION.md lists the registry rows the integrator adds).

`x_seqmc_call` is the family's one entry (bindings/seqmc_family_door.mojo): every public operation of
python/mojolearn/_seqmc_*.py is one call of it. The hidden Markov models and the particle filters run here on the
host cores (the CPU column) or, on a GPU installation, through the GPU image `_mojolearn_x_seqmc` that the door
connects at import.

THE READ-BACKS `_backend.load_host_module` checks: `x_seqmc_host_vendor` ("cpu"), `x_seqmc_host_numeric_mode`
(1, identical), `x_seqmc_host_column` ("cpu", the comptime assert's witness) and `x_seqmc_host_sabotage`.
The GPU binding's names are exported here too, the host column behind them (`x_seqmc_run` runs seqmc/run.mojo
`run_host`), so this image routes the GPU name on a CPU-only installation with the same contract. No native exposed
type is registered here. Module state: none.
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
from bindings.seqmc_family_door import x_seqmc_c
from seqmc.run import run_host

comptime X_SEQMC_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


def x_seqmc_host_numeric_mode_binding() raises -> PythonObject:
    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL, (
        "seqmc host requires MOJOLEARN_NUMERIC_IDENTICAL=1"
    )
    return PythonObject(GLOBAL_NUMERIC_MODE)


def x_seqmc_host_vendor_binding() raises -> PythonObject:
    return PythonObject("cpu")


def x_seqmc_host_column_binding() raises -> PythonObject:
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "seqmc host requires MOJOLEARN_COLUMN_CPU (bindings/build_x_seqmc_host.sh passes it)"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def x_seqmc_host_sabotage_binding() raises -> PythonObject:
    return PythonObject(X_SEQMC_HOST_SABOTAGE)


def x_seqmc_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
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


def x_seqmc_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_seqmc_host.mojo (written by
# tools/merged_bindings.py entry, at build time) and in the merged root tools/merged_bindings.py writes from
# bindings/merged_groups.json.
def build__mojolearn_x_seqmc_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_x_seqmc_host")
        module.def_py_c_function(x_seqmc_c, "x_seqmc_call")
        module.def_function[x_seqmc_host_numeric_mode_binding]("x_seqmc_host_numeric_mode")
        module.def_function[x_seqmc_host_vendor_binding]("x_seqmc_host_vendor")
        module.def_function[x_seqmc_host_column_binding]("x_seqmc_host_column")
        module.def_function[x_seqmc_host_sabotage_binding]("x_seqmc_host_sabotage")
        module.def_function[x_seqmc_run_binding]("x_seqmc_run")
        module.def_function[x_seqmc_numeric_mode_binding]("x_seqmc_numeric_mode")
        module.def_function[x_seqmc_host_vendor_binding]("x_seqmc_vendor")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_x_seqmc_host: ", error))
