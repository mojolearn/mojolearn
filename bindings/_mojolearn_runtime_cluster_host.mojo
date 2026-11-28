# SPDX-License-Identifier: Apache-2.0
# Host owner of the CLUSTER release family's `family_*` operations of `classical_native_call`
# (bindings/classical_cluster_door.mojo): DBSCAN and KernelDensity's public lifecycle, k-means, the clustering
# expansion, HDBSCAN, the mixtures and the neighbor family. Split out of bindings/_mojolearn_runtime_family_host.mojo
# (lane family-host-split-1, 2026-11-28; docs/build/HOT_GROUPS.md section 9) so that each host binding compiles
# the owners of ONE release family: the same compiled functions, moved whole. bindings/_mojolearn_tokenizer_host.mojo
# keeps a native refusal under the entry's name, and import setup replaces it with this module's entry
# (python/mojolearn/host_surface.py HOST_IMPORT_ALIASES). The KMeans, KernelDensity, DBSCAN, agglomerative and
# HDBSCAN boundary owner types moved here with the entry that allocates them; each is still registered once.
from core.experiment_guards_linear import LINEAR_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder, lookup_py_type_object
from bindings.py_type_registry import py_type_absent, py_type_attach
from bindings.hdbscan_query_boundary_unpack import HdbscanQueryRecord
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from std.sys.compile import is_defined
from bindings.classical_cluster_door import classical_cluster_c
from bindings.kmeans_owner_boundary_door import KMeansResidentOwner, kmeans_resident_owner_pins
from bindings.kde_native_boundary_unpack import KDEResidentOwner, kde_resident_owner_pins
from bindings.dbscan_native_boundary_unpack import DBSCANReferenceOwner, DBSCANHolder, dbscan_reference_owner_pins, dbscan_holder_pins
from bindings.native_owner_registry_unpack import register_native_owner_type
from bindings.agglo_native_boundary_door import AggloReferenceOwner, AggloHolder, agglo_reference_owner_pins, agglo_holder_pins
from bindings.kde_admission_boundary_unpack import KDEAdmissionOwner

comptime RUNTIME_CLUSTER_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


def runtime_cluster_host_numeric_mode_binding() raises -> PythonObject:
    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL, (
        "runtime cluster host requires MOJOLEARN_NUMERIC_IDENTICAL=1"
    )
    return PythonObject(GLOBAL_NUMERIC_MODE)


def runtime_cluster_host_vendor_binding() raises -> PythonObject:
    return PythonObject("cpu")


def runtime_cluster_host_column_binding() raises -> PythonObject:
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "runtime cluster host requires MOJOLEARN_COLUMN_CPU"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def runtime_cluster_host_sabotage_binding() raises -> PythonObject:
    return PythonObject(RUNTIME_CLUSTER_SABOTAGE)


def register_hdbscan_query_record(mut module: PythonModuleBuilder) raises:
    # Prepared weak-table record only, not an estimator field owner. The same
    # canonical native type is attached when another package alias initializes.
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[HdbscanQueryRecord]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[HdbscanQueryRecord]("_HdbscanQueryRecord")
        return
    py_type_attach(module.module, "_HdbscanQueryRecord", existing)


def register_kmeans_resident_owner(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[KMeansResidentOwner]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[KMeansResidentOwner]("_KMeansResidentOwner")
        return
    # The same initializer can be reached through both package namespaces.
    # Attach the canonical type; never create a second native Python type.
    py_type_attach(module.module, "_KMeansResidentOwner", existing)


def register_KDEResidentOwner(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[KDEResidentOwner]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[KDEResidentOwner]("_KDEResidentOwner")
        return
    py_type_attach(module.module, "_KDEResidentOwner", existing)


def register_KDEAdmissionOwner(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[KDEAdmissionOwner]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[KDEAdmissionOwner]("_KDEAdmissionOwner")
        return
    py_type_attach(module.module, "_KDEAdmissionOwner", existing)


def register_DBSCANReferenceOwner(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[DBSCANReferenceOwner]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[DBSCANReferenceOwner]("_DBSCANReferenceOwner")
        return
    py_type_attach(module.module, "_DBSCANReferenceOwner", existing)


def register_DBSCANHolder(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[DBSCANHolder]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[DBSCANHolder]("_DBSCANHolder")
        return
    py_type_attach(module.module, "_DBSCANHolder", existing)


def register_AggloReferenceOwner(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[AggloReferenceOwner]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[AggloReferenceOwner]("_AggloReferenceOwner")
        return
    py_type_attach(module.module, "_AggloReferenceOwner", existing)


def register_AggloHolder(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[AggloHolder]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[AggloHolder]("_AggloHolder")
        return
    py_type_attach(module.module, "_AggloHolder", existing)


def build__mojolearn_runtime_cluster_host() -> PythonObject:
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_runtime_cluster_host")
        register_kmeans_resident_owner(module)
        register_hdbscan_query_record(module)
        register_KDEResidentOwner(module)
        register_KDEAdmissionOwner(module)
        register_DBSCANReferenceOwner(module)
        register_DBSCANHolder(module)
        register_AggloReferenceOwner(module)
        register_AggloHolder(module)
        module.def_py_c_function(classical_cluster_c, "family_cluster_native_call")
        module.def_function[runtime_cluster_host_numeric_mode_binding]("runtime_cluster_host_numeric_mode")
        module.def_function[runtime_cluster_host_vendor_binding]("runtime_cluster_host_vendor")
        module.def_function[runtime_cluster_host_column_binding]("runtime_cluster_host_column")
        module.def_function[runtime_cluster_host_sabotage_binding]("runtime_cluster_host_sabotage")
        # Owner identities need the finalized type objects (Mojo 1.2 creates
        # them in finalize(); see bindings/native_owner_registry.mojo).
        var published = module.finalize()
        register_native_owner_type[KMeansResidentOwner](published, kmeans_resident_owner_pins)
        register_native_owner_type[KDEResidentOwner](published, kde_resident_owner_pins)
        register_native_owner_type[DBSCANReferenceOwner](published, dbscan_reference_owner_pins)
        register_native_owner_type[DBSCANHolder](published, dbscan_holder_pins)
        register_native_owner_type[AggloReferenceOwner](published, agglo_reference_owner_pins)
        register_native_owner_type[AggloHolder](published, agglo_holder_pins)
        return published
    except error:
        abort(String("failed to create _mojolearn_runtime_cluster_host: ", error))
