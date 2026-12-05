# SPDX-License-Identifier: Apache-2.0
# Host owner of the tree, density, saved-model inference and host archive operations of `classical_native_call`.
# Split out of bindings/_mojolearn_runtime_classical_host.mojo (2026-11-07 host split, docs/build/HOT_GROUPS.md
# section 6) so it compiles as its own merged group: the same compiled functions, registered under the same
# names. bindings/_mojolearn_tokenizer_host.mojo keeps a native refusal under each name, and import setup
# replaces it with this module's entry (bindings/mojolearn/host_surface.py HOST_IMPORT_ALIASES). The Python types
# these entries allocate stay registered by their existing owner, which import setup loads first.
from core.experiment_guards_linear import LINEAR_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_host_numeric_mode, entry_host_vendor, entry_host_column, entry_flag
from std.sys.compile import is_defined
from bindings.classical_trees_door import classical_trees_c

comptime RUNTIME_TREES_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


def build__mojolearn_runtime_trees_host() -> PythonObject:
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_runtime_trees_host")
        module.def_py_c_function(classical_trees_c, "trees_native_call")
        module.def_function[entry_host_numeric_mode]("runtime_trees_host_numeric_mode")
        module.def_function[entry_host_vendor]("runtime_trees_host_vendor")
        module.def_function[entry_host_column]("runtime_trees_host_column")
        module.def_function[entry_flag[RUNTIME_TREES_SABOTAGE]]("runtime_trees_host_sabotage")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_runtime_trees_host: ", error))
