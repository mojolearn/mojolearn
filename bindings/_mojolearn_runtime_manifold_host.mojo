# SPDX-License-Identifier: Apache-2.0
# Logical host owner for manifold. Release builds merge this builder
# with the other host builders; development builds give it an independent
# source/cache boundary. Private matrix/device types own native lifetimes.
from core.experiment_guards_decomposition import DECOMPOSITION_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_host_numeric_mode, entry_host_vendor, entry_host_column, entry_flag
from bindings.runtime_manifold_entry_pack import (
    runtime_manifold_c, RUNTIME_MANIFOLD_SABOTAGE,
)
from bindings.manifold_storage_native_unpack import ManifoldMatrix
from bindings.manifold_scalar_native_door import ManifoldScalarSnapshot


def build__mojolearn_runtime_manifold_host() -> PythonObject:
    comptime assert DECOMPOSITION_GUARDS_OK, "invalid integrated experiment configuration (decomposition guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_runtime_manifold_host")
        _ = module.add_type[ManifoldMatrix]("_ManifoldMatrix")
        # TOMBSTONE: _ManifoldDevice (the Python-holding pool buffer type) deleted 2026-11-12 by lane entangled-mkit; code recoverable at e561a66d6b.
        _ = module.add_type[ManifoldScalarSnapshot]("_ManifoldScalarSnapshot")
        module.def_py_c_function(runtime_manifold_c, "manifold_native_call")
        module.def_function[entry_host_numeric_mode]("runtime_manifold_host_numeric_mode")
        module.def_function[entry_host_vendor]("runtime_manifold_host_vendor")
        module.def_function[entry_host_column]("runtime_manifold_host_column")
        module.def_function[entry_flag[RUNTIME_MANIFOLD_SABOTAGE]]("runtime_manifold_host_sabotage")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_runtime_manifold_host: ", error))
