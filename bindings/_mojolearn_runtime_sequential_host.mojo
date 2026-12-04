# SPDX-License-Identifier: Apache-2.0
# Logical host owner for sequential. Release builds merge this builder
# with the other host builders; development builds give it an independent
# source/cache boundary. Native admission snapshots are registered here.
from core.experiment_guards_neural import NEURAL_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_host_numeric_mode, entry_host_vendor, entry_host_column, entry_flag
from std.sys.compile import is_defined
from bindings.sequential_native_pack import sequential_c
from bindings.native_identity_type_unpack import native_identity_type
from bindings.sequential_admission_door import SequentialAdmissions
from bindings.sequential_description_unpack import SequentialDescription
from providers.python.batch_source_pyapi_door import BatchSourceOwner, BS_DOOR_SEQUENTIAL
from autograd.session_lifetime import SESSION_MODE

comptime RUNTIME_SEQUENTIAL_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


def build__mojolearn_runtime_sequential_host() -> PythonObject:
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_runtime_sequential_host")
        native_identity_type(module)
        _ = module.add_type[SequentialAdmissions]("_SequentialAdmissions")
        _ = module.add_type[SequentialDescription]("_SequentialDescription")
        # Sequential.fit(source=) keeps its opened source on the handle (lane w3i11-source-keep;
        # bindings/sequential_execution_pack.mojo sequential_fit_source): this image's own owner type
        _ = module.add_type[BatchSourceOwner[False, SESSION_MODE, BS_DOOR_SEQUENTIAL]]("_BatchSourceOwner")
        module.def_py_c_function(sequential_c, "sequential_native_call")
        module.def_function[entry_host_numeric_mode]("runtime_sequential_host_numeric_mode")
        module.def_function[entry_host_vendor]("runtime_sequential_host_vendor")
        module.def_function[entry_host_column]("runtime_sequential_host_column")
        module.def_function[entry_flag[RUNTIME_SEQUENTIAL_SABOTAGE]]("runtime_sequential_host_sabotage")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_runtime_sequential_host: ", error))
