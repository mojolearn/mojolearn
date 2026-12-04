# SPDX-License-Identifier: Apache-2.0
# Logical host owner for model selection. Release builds merge this builder
# with the other host builders; development builds give it an independent
# source/cache boundary. No native exposed type is registered here.
from core.experiment_guards_linear import LINEAR_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_host_numeric_mode, entry_host_vendor, entry_host_column, entry_flag
from bindings.native_process_pool_type_door import register_process_pool_owner
from bindings.runtime_model_selection_entry_pack import (
    runtime_model_selection_c, RUNTIME_MODEL_SELECTION_SABOTAGE,
)


def build__mojolearn_runtime_model_selection_host() -> PythonObject:
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_runtime_model_selection_host")
        # The process pool's record type (bindings/native_process_pool_type_door.mojo).
        register_process_pool_owner(module)
        module.def_py_c_function(runtime_model_selection_c, "model_selection_native_call")
        module.def_function[entry_host_numeric_mode]("runtime_model_selection_host_numeric_mode")
        module.def_function[entry_host_vendor]("runtime_model_selection_host_vendor")
        module.def_function[entry_host_column]("runtime_model_selection_host_column")
        module.def_function[entry_flag[RUNTIME_MODEL_SELECTION_SABOTAGE]]("runtime_model_selection_host_sabotage")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_runtime_model_selection_host: ", error))
