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

The GPU binding `_mojolearn_x_bayes`'s read-backs are exported here too (`x_bayes_numeric_mode`, `x_bayes_vendor`).
Its RUN is its typed table `x_bayes_native_api_v1` (lane typed-core-L8 wave 5; the host `x_bayes_run` mirror is
deleted): the family's door runs the host column in process (bayes/run.mojo `run_host`, bayes/diagnostics.mojo
`diag_run`) and never called a host entry.

TWO BINARIES, ONE BODY: bayes/samplers.mojo and bayes/models.mojo are compiled into this image and into the GPU
image. Neither holds state (no global, no cache): every call's state is its request words and the buffers the door
owns for the call, so two copies are safe.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_host_numeric_mode, entry_host_vendor, entry_host_column, entry_flag, entry_numeric_mode
from std.sys.compile import is_defined
from bindings.bayes_family_door import x_bayes_c

comptime X_BAYES_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


# TOMBSTONE: the host image's by-name `x_bayes_run` export (no reader: the door runs bayes/run.mojo `run_host`
# in-image with the GIL released, bindings/bayes_mcmc_door.mojo `bayes_run`; the GPU image's name it mirrored is its
# typed table `x_bayes_native_api_v1` now) deleted 2026-12-04 by lane typed-core-L8 wave 5; code recoverable at
# 7c3a48b88f.
# Restore: git show 7c3a48b88f:bindings/_mojolearn_x_bayes_host.mojo


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_bayes_host.mojo (the per-binding
# build) and in the merged root tools/merged_bindings.py writes from bindings/merged_groups.json.
def build__mojolearn_x_bayes_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_x_bayes_host")
        module.def_py_c_function(x_bayes_c, "x_bayes_call")
        module.def_function[entry_host_numeric_mode]("x_bayes_host_numeric_mode")
        module.def_function[entry_host_vendor]("x_bayes_host_vendor")
        module.def_function[entry_host_column]("x_bayes_host_column")
        module.def_function[entry_flag[X_BAYES_HOST_SABOTAGE]]("x_bayes_host_sabotage")
        module.def_function[entry_numeric_mode]("x_bayes_numeric_mode")
        module.def_function[entry_host_vendor]("x_bayes_vendor")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_x_bayes_host: ", error))
