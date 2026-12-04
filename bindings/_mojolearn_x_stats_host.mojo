# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The statistics family's host binding (lane stats-kit-2, 2026-11-29): release family `stats`
(bindings/release_families.json), expansion lane `stats` (python/mojolearn/_surface_stats.py).

`x_stats_call` is the family's one entry (bindings/stats_family_door.mojo): every public operation of
python/mojolearn/_stats.py is one call of it. The door builds the tests' x_prep programs and runs them on the x_prep
bindings of the context it is handed (the device programs, or the CPU x_prep image), then evaluates the float64
tails and the corrections here on the host cores (core/tails64.mojo, core/padjust64.mojo). Until lane stats-kit-2
these operations were codes of the preprocessing door in `_mojolearn_runtime_prep_host`, so a statistics door edit
rebuilt and re-recorded the preprocessing family; this binding compiles the statistics door alone (the kernels it
runs stay in the x_prep bindings, shared with rank_genes_groups).

THE READ-BACKS `_backend.load_host_module` checks: `x_stats_host_vendor` ("cpu"), `x_stats_host_numeric_mode`
(1, identical), `x_stats_host_column` ("cpu", the comptime assert's witness) and `x_stats_host_sabotage`.
No native exposed type is registered here. Module state: none of its own (THE CLOSURE: the encode door's program
owner `EncProg` and the shared admission helpers, each already compiled into many bindings; lane stats-kit-2's
RESULT lists them).
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_host_numeric_mode, entry_host_vendor, entry_host_column, entry_flag
from std.sys.compile import is_defined
from bindings.stats_family_door import x_stats_c

comptime X_STATS_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_stats_host.mojo (the per-binding
# build) and in the merged root tools/merged_bindings.py writes from bindings/merged_groups.json.
def build__mojolearn_x_stats_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_x_stats_host")
        module.def_py_c_function(x_stats_c, "x_stats_call")
        module.def_function[entry_host_numeric_mode]("x_stats_host_numeric_mode")
        module.def_function[entry_host_vendor]("x_stats_host_vendor")
        module.def_function[entry_host_column]("x_stats_host_column")
        module.def_function[entry_flag[X_STATS_HOST_SABOTAGE]]("x_stats_host_sabotage")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_x_stats_host: ", error))
