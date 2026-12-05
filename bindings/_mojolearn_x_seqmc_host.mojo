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
The GPU binding's read-backs are exported here too (`x_seqmc_numeric_mode`, `x_seqmc_vendor`); its RUN is its typed
table `x_seqmc_native_api_v1` (lane typed-core-L8 wave 5) and the host `x_seqmc_run` mirror is deleted (the door runs
seqmc/run.mojo `run_host` in-image and never called it). No native exposed
type is registered here. Module state: none.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_host_numeric_mode, entry_host_vendor, entry_host_column, entry_flag, entry_numeric_mode
from std.sys.compile import is_defined
from bindings.seqmc_family_door import x_seqmc_c

comptime X_SEQMC_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


# TOMBSTONE: the host image's by-name `x_seqmc_run` export (no reader: the door runs seqmc/run.mojo `run_host`
# in-image with the GIL released, bindings/seqmc_unpack.mojo `seq_run`; the GPU image's name it mirrored is its typed
# table `x_seqmc_native_api_v1` now) deleted 2026-12-04 by lane typed-core-L8 wave 5; code recoverable at c5e9cee502.
# Restore: git show c5e9cee502:bindings/_mojolearn_x_seqmc_host.mojo


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_seqmc_host.mojo (written by
# tools/merged_bindings.py entry, at build time) and in the merged root tools/merged_bindings.py writes from
# bindings/merged_groups.json.
def build__mojolearn_x_seqmc_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_x_seqmc_host")
        module.def_py_c_function(x_seqmc_c, "x_seqmc_call")
        module.def_function[entry_host_numeric_mode]("x_seqmc_host_numeric_mode")
        module.def_function[entry_host_vendor]("x_seqmc_host_vendor")
        module.def_function[entry_host_column]("x_seqmc_host_column")
        module.def_function[entry_flag[X_SEQMC_HOST_SABOTAGE]]("x_seqmc_host_sabotage")
        module.def_function[entry_numeric_mode]("x_seqmc_numeric_mode")
        module.def_function[entry_host_vendor]("x_seqmc_vendor")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_x_seqmc_host: ", error))
