# SPDX-License-Identifier: Apache-2.0
# Host owner of the KERNEL release family's `family_*` operations of `classical_native_call`
# (bindings/classical_family_door.mojo, bindings/family_native_door.mojo: kernel methods, the linear SVM queries,
# SVC/SVR/OneClassSVM, Gaussian processes, and the model-selection and manifold context forwards) and the host
# SVM attribute doors. Split out of bindings/_mojolearn_runtime_classical_host.mojo (2026-11-07 host split,
# docs/build/HOT_GROUPS.md section 6) so it compiles as its own merged group: the same compiled functions,
# registered under the same names. bindings/_mojolearn_tokenizer_host.mojo keeps a native refusal under each
# name, and import setup replaces it with this module's entry (python/mojolearn/host_surface.py
# HOST_IMPORT_ALIASES).
# Lane family-host-split-1 (2026-11-28; section 9): this binding held the family owners of five release families.
# The clustering owners and their boundary owner types (KMeans, KernelDensity, DBSCAN, agglomerative, HDBSCAN)
# moved to bindings/_mojolearn_runtime_cluster_host.mojo, the metrics owners to
# bindings/_mojolearn_runtime_metrics_host.mojo, the linalg owners to bindings/_mojolearn_runtime_linalg_host.mojo
# and the parallel drivers with the pooled forest owner type to bindings/_mojolearn_runtime_parallel_host.mojo.
# What stays is the kernel family; its GP and SVR prepared types are registered here.
from core.experiment_guards_linear import LINEAR_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder, lookup_py_type_object
from bindings.py_type_registry import py_type_absent, py_type_attach
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from std.sys.compile import is_defined
from bindings.classical_family_door import classical_family_c
from bindings.host_svr_native_door import host_svr_attribute_c
from bindings.host_svc_native_door import host_svc_attribute_c
from bindings.gp_resident_boundary_unpack import GPPreparedLease
from bindings.svr_native_boundary_unpack import SvrPreparedLease
from bindings.gp_kernel_storage_boundary import GPPackedKernel
from bindings.gp_kernel_cache_boundary_door import GPPreparedKernel
from bindings.gp_state_cache_boundary_unpack import GPPreparedState
from bindings.gp_class_table_boundary_unpack import GPPreparedClassTable

comptime RUNTIME_FAMILY_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


def runtime_family_host_numeric_mode_binding() raises -> PythonObject:
    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL, (
        "runtime family host requires MOJOLEARN_NUMERIC_IDENTICAL=1"
    )
    return PythonObject(GLOBAL_NUMERIC_MODE)


def runtime_family_host_vendor_binding() raises -> PythonObject:
    return PythonObject("cpu")


def runtime_family_host_column_binding() raises -> PythonObject:
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "runtime family host requires MOJOLEARN_COLUMN_CPU"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def runtime_family_host_sabotage_binding() raises -> PythonObject:
    return PythonObject(RUNTIME_FAMILY_SABOTAGE)


def register_SvrPreparedLease(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[SvrPreparedLease]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[SvrPreparedLease]("_SvrPreparedLease")
        return
    py_type_attach(module.module, "_SvrPreparedLease", existing)


def register_GPPreparedLease(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[GPPreparedLease]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[GPPreparedLease]("_GPPreparedLease")
        return
    py_type_attach(module.module, "_GPPreparedLease", existing)


def register_GPPackedKernel(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[GPPackedKernel]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[GPPackedKernel]("_GPPackedKernel")
        return
    py_type_attach(module.module, "_GPPackedKernel", existing)


def register_GPPreparedKernel(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[GPPreparedKernel]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[GPPreparedKernel]("_GPPreparedKernel")
        return
    py_type_attach(module.module, "_GPPreparedKernel", existing)


def register_GPPreparedState(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[GPPreparedState]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[GPPreparedState]("_GPPreparedState")
        return
    py_type_attach(module.module, "_GPPreparedState", existing)


def register_GPPreparedClassTable(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[GPPreparedClassTable]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[GPPreparedClassTable]("_GPPreparedClassTable")
        return
    py_type_attach(module.module, "_GPPreparedClassTable", existing)


def build__mojolearn_runtime_family_host() -> PythonObject:
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_runtime_family_host")
        register_GPPreparedLease(module)
        register_SvrPreparedLease(module)
        register_GPPackedKernel(module)
        register_GPPreparedKernel(module)
        register_GPPreparedState(module)
        register_GPPreparedClassTable(module)
        module.def_py_c_function(classical_family_c, "family_native_call")
        module.def_py_c_function(host_svr_attribute_c, "host_svr_attribute_call")
        module.def_py_c_function(host_svc_attribute_c, "host_svc_attribute_call")
        module.def_function[runtime_family_host_numeric_mode_binding]("runtime_family_host_numeric_mode")
        module.def_function[runtime_family_host_vendor_binding]("runtime_family_host_vendor")
        module.def_function[runtime_family_host_column_binding]("runtime_family_host_column")
        module.def_function[runtime_family_host_sabotage_binding]("runtime_family_host_sabotage")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_runtime_family_host: ", error))
