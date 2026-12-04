# SPDX-License-Identifier: Apache-2.0
# DBSCAN boundary, UNPACK side: the provider connection (the model's
# `_resident_holder` is gone since lane typed-core-L4 wave 4d: the density
# member state owns the core rows and their resident copy). PACK is
# bindings/dbscan_native_boundary_pack.mojo. (The two were
# bindings/dbscan_native_boundary_door.mojo.)
from std.python import PythonObject
from providers.python.neural_descriptor_pyapi_door import NeuralDescriptorProvider, neural_descriptor_connect_once
from core.dbscan_native_api import DBSCAN_NATIVE_ABI, DBSCAN_NATIVE_COUNT, DBSCAN_CAPABILITIES, DBSCANNativeDriver


struct DBSCANConnection(Movable):
    var provider: PythonObject
    var driver: DBSCANNativeDriver
    var capabilities: Int

    def __init__(out self, binding: PythonObject) raises:
        self.provider = neural_descriptor_connect_once(binding, "dbscan_native_api_v1", String(DBSCAN_NATIVE_ABI), DBSCAN_NATIVE_COUNT)
        self.driver = DBSCANNativeDriver(self.provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry)
        self.capabilities = self.driver.metadata(DBSCAN_CAPABILITIES)


# TOMBSTONE: DBSCANHolder, `dbscan_holder_pins`, `dbscan_holder_empty`, `dbscan_holder_admit` and
# `dbscan_release` (the model's `_resident_holder`, always empty since wave 4c) deleted by lane typed-core-L4
# wave 4d: the density member state owns the core rows and their resident copy.
# Restore: code recoverable at 5315fd0a8f (git show 5315fd0a8f:bindings/dbscan_native_boundary_unpack.mojo).


# TOMBSTONE: DBSCANReferenceOwner (the per-model resident core rows), its pins
# function, `dbscan_run_fit` / `dbscan_run_count` / `dbscan_run_gather`,
# `_dbscan_prepare` and `dbscan_reference_owner` deleted by lane typed-core-L4
# wave 4c (DBSCAN is an adapter over the density member, whose state owns the
# core rows and their resident copy: dbscan/density_member.mojo).
# Restore: code recoverable at 1d40b36423 (git show 1d40b36423:bindings/dbscan_native_boundary_unpack.mojo).
