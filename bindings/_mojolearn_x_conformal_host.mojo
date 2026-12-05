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
`_mojolearn_x_conformal` (conformal/device.mojo, the same bodies), through its typed table `x_conformal_native_api_v1`
(lane typed-core-L8 wave 5). The GPU binding's read-backs are exported here too (`x_conformal_numeric_mode`,
`x_conformal_vendor`); the host `x_conformal_run` mirror is deleted (the door never called it).

THE READ-BACKS `_backend.load_host_module` checks: `x_conformal_host_numeric_mode` (1, identical),
`x_conformal_host_vendor` ("cpu"), `x_conformal_host_column` ("cpu", the comptime assert's witness) and
`x_conformal_host_sabotage`. No native exposed type is registered here. Module state: none (no global, table, cache
or once-flag in the closure).
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_host_numeric_mode, entry_host_vendor, entry_host_column, entry_flag
from std.sys.compile import is_defined
from bindings.conformal_family_door import x_conformal_c

comptime X_CONFORMAL_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


# TOMBSTONE: the host image's by-name `x_conformal_run` export (no reader: the door runs conformal/run.mojo
# `run_host` in-image with the GIL released, bindings/conformal_column_door.mojo `conf_run`; the GPU image's name it
# mirrored is its typed table `x_conformal_native_api_v1` now) deleted 2026-12-04 by lane typed-core-L8 wave 5; code
# recoverable at 7c3a48b88f.
# Restore: git show 7c3a48b88f:bindings/_mojolearn_x_conformal_host.mojo


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_conformal_host.mojo (the per-binding
# build, written by the per-binding build (`tools/merged_bindings.py entry`)) and in the merged root tools/merged_bindings.py writes
# from bindings/merged_groups.json.
def build__mojolearn_x_conformal_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_x_conformal_host")
        module.def_py_c_function(x_conformal_c, "x_conformal_call")
        module.def_function[entry_host_numeric_mode]("x_conformal_host_numeric_mode")
        module.def_function[entry_host_vendor]("x_conformal_host_vendor")
        module.def_function[entry_host_column]("x_conformal_host_column")
        module.def_function[entry_flag[X_CONFORMAL_HOST_SABOTAGE]]("x_conformal_host_sabotage")
        # the GPU binding's read-backs, the host column behind them (its RUN is its typed table now)
        module.def_function[entry_host_numeric_mode]("x_conformal_numeric_mode")
        module.def_function[entry_host_vendor]("x_conformal_vendor")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_x_conformal_host: ", error))
