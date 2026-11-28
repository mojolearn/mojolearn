# SPDX-License-Identifier: Apache-2.0
# The `family_*` operations of the CLUSTER release family as their own
# compiled door (lane family-host-split-1, 2026-11-28; docs/build/HOT_GROUPS.md
# section 9): DBSCAN and KernelDensity's public lifecycle (FR_DENSITY),
# k-means (FR_KMEANS), the clustering expansion (FR_XC, FR_CFA, FR_CFB),
# HDBSCAN (FR_HDBSCAN_PUBLIC), the mixtures (FR_MIX) and the neighbor family
# (FR_XN). They were branches of the one family dispatcher
# (bindings/family_native_door.mojo), compiled into
# `_mojolearn_runtime_family_host` beside the kernel, linalg and metrics
# owners; they moved WHOLE: each branch, the estimator-argument step and the
# cluster refusal are the text that ran there, in the same order.
# bindings/classical_native_pack.mojo forwards them here with the caller's own
# argument tuple (PyObject_Call of the door table's "family_cluster_native_call", no
# Python frame), exactly as it forwards the kernel door's; the family
# admission and the error mapping are the ones bindings/classical_family_door.mojo
# runs. Registered as `family_cluster_native_call` by
# bindings/_mojolearn_runtime_cluster_host.mojo.
from providers.python.estimator_binding_pyapi_door import estimator_arguments
from providers.python.cluster_public_lifecycle_pyapi_pack import cluster_public_operation
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from bindings.classical_error_boundary_pack import classical_python_error
from bindings.py_balanced import py_type
from bindings.admitted_call_door import AdmittedCall
from providers.python.classical_family_admission_pyapi_unpack import classical_family_admit
from bindings.classical_door_routes import classical_family_operation
from bindings.native_operation_names_unpack import operation_lookup, operation_code
from bindings.kmeans_native_pack import kmeans_operation, kmeans_unknown_operation
from bindings.neighbors_native_pack import neighbors_operation
from bindings.cluster_public_native_pack import cluster_operation
from cluster.cluster_door_run import cluster_unknown_operation
from bindings.cluster_fit_public_native_pack import cluster_fit_a_operation
from cluster.cluster_fit_door_run import cluster_fit_a_unknown_operation
from providers.python.hdbscan_public_lifecycle_pyapi_pack import hdbscan_public_operation, hdbscan_unknown_operation
from providers.python.density_public_lifecycle_pyapi_pack import density_public_operation, density_unknown_operation
from bindings.cluster_fit_b_native_unpack import cluster_fit_b_operation, cluster_fit_b_unknown_operation
from bindings.operation_names_xc import XC_OPN_FAMILY_XC_DBSCAN_PREDICT
from bindings.operation_names_cfb import CFB_OPN_FAMILY_XC_DBSCAN_PREDICT
from bindings.mixture_public_native_pack import mixture_operation
from mixture.mixture_door_run import mixture_unknown_operation
from bindings.native_operation_codes import (
    operation_table, OP_ROUTE_FAMILY,
    family_route, family_route_owner, family_route_pre, family_route_cluster, OP_LEAF_NONE,
    FR_PRE_BASE, FR_PRE_X_NEIGHBORS,
    FR_DENSITY, FR_KMEANS, FR_XC, FR_XN, FR_HDBSCAN_PUBLIC, FR_CFA, FR_CFB, FR_MIX)


def family_cluster_operation_routed(model: PythonObject, route: Int, leaf: Int, operation: String,
                                    var args: PythonObject, context: PythonObject) raises -> PythonObject:
    """A cluster-family `family_*` operation by its packed route word and
    leaf code (bindings/native_operation_codes.mojo `family_routes` and
    `leaves`): the estimator-argument step, the cluster refusal, then the
    owner, as the one family dispatcher ran them. A converted owner takes
    `leaf`; an owner that still matches the name (FR_XN) takes `operation`
    (the table's own String for a table name)."""
    # These public frontdoors share one import-connected binding provider.
    # Deeper algorithm dispatch is migrated separately; do not equate this
    # boundary repair with completion of every transitive runtime path.
    var pre = family_route_pre(route)
    if pre == FR_PRE_BASE:
        args = estimator_arguments(model, "_mojolearn", args, context)
    elif pre == FR_PRE_X_NEIGHBORS:
        args = estimator_arguments(model, "_mojolearn_x_neighbors", args, context)
    if family_route_cluster(route):
        if len(args) > 0 and args[0] is None:
            return cluster_public_operation(model, family_route_owner(route), leaf, operation, args, context)
    return _cluster_owner(model, family_route_owner(route), leaf, operation, args, context)


def _cluster_owner(model: PythonObject, owner: Int, leaf: Int, operation: String, args: PythonObject,
                   context: PythonObject) raises -> PythonObject:
    """Owners FR_DENSITY, FR_KMEANS, FR_XC, FR_XN, FR_HDBSCAN_PUBLIC, FR_CFA,
    FR_CFB and FR_MIX, in the order of the former chain; any other owner is
    refused. `leaf` is the operation's leaf code for a converted owner;
    FR_XN matches `operation`."""
    if owner == FR_DENSITY:
        if leaf == OP_LEAF_NONE:
            density_unknown_operation(operation)
        return density_public_operation(model, leaf, args, context)
    if owner == FR_KMEANS:
        if leaf == OP_LEAF_NONE:
            kmeans_unknown_operation(operation)
        return kmeans_operation(model, leaf, args, context)
    if owner == FR_XC:
        if leaf == OP_LEAF_NONE:
            cluster_unknown_operation(operation)
        if leaf == XC_OPN_FAMILY_XC_DBSCAN_PREDICT:
            return cluster_fit_b_operation(model, CFB_OPN_FAMILY_XC_DBSCAN_PREDICT, args, context)
        return cluster_operation(model, leaf, args, context)
    if owner == FR_XN:
        return neighbors_operation(model, operation, args, context)
    if owner == FR_HDBSCAN_PUBLIC:
        if leaf == OP_LEAF_NONE:
            hdbscan_unknown_operation(operation)
        return hdbscan_public_operation(model, leaf, args, context)
    if owner == FR_CFA:
        if leaf == OP_LEAF_NONE:
            cluster_fit_a_unknown_operation(operation)
        return cluster_fit_a_operation(model, leaf, args, context)
    if owner == FR_CFB:
        if leaf == OP_LEAF_NONE:
            cluster_fit_b_unknown_operation(operation)
        return cluster_fit_b_operation(model, leaf, args, context)
    if owner == FR_MIX:
        if leaf == OP_LEAF_NONE:
            mixture_unknown_operation(operation)
        return mixture_operation(model, leaf, args, context)
    raise Error("RuntimeError: unknown family operation " + operation)


def _cluster_coded(model: PythonObject, code: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """A `family_*` operation by its integer code: the route word and the
    name come from the table, as the classical door's coded path read them."""
    var table = operation_table()
    if code < 0 or code >= len(table[].names):
        raise Error("TypeError: unknown native operation code")
    var route = table[].routes[code]
    if route != OP_ROUTE_FAMILY:
        raise Error("TypeError: native operation code is not a family operation")
    _ = classical_family_admit(model)
    return family_cluster_operation_routed(model, table[].family_routes[code], table[].leaves[code],
                                           table[].names[code], args, context)


def classical_cluster_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`family_cluster_native_call(model, operation, args, context)`: the same
    four arguments `classical_native_call` received."""
    try:
        var request = PythonObject(from_borrowed=args_ptr)
        if len(request) != 4:
            raise Error("TypeError: family_cluster_native_call requires model, operation, arguments and context")
        var call = AdmittedCall()
        var b = call.builtins()
        if py_type(request[1]) is b.int and py_type(request[3]) is b.dict:
            var coded = _cluster_coded(request[0], Int(py=request[1]), request[2], request[3])
            return coded.steal_data()
        if py_type(request[1]) is not b.str or py_type(request[3]) is not b.dict:
            raise Error("TypeError: native classical operations require an exact operation string and context dictionary")
        var model = request[0]
        # One dictionary lookup of the caller's own str for a table name
        # (bw2-core); only a name the table does not hold builds its String,
        # for the prefix route and the owner's unknown-operation text.
        var table = operation_lookup()
        var code = operation_code(table, request[1])
        if code >= 0 and table[].table.routes[code] == OP_ROUTE_FAMILY:
            _ = classical_family_admit(model)
            var routed = family_cluster_operation_routed(model, table[].table.family_routes[code],
                                                         table[].table.leaves[code], table[].table.names[code],
                                                         request[2], request[3])
            return routed.steal_data()
        var operation = String(request[1])
        if not classical_family_operation(operation):
            raise Error("RuntimeError: unknown family operation " + operation)
        _ = classical_family_admit(model)
        var family = family_cluster_operation_routed(model, family_route(operation), OP_LEAF_NONE, operation,
                                                     request[2], request[3])
        return family.steal_data()
    except error:
        return classical_python_error(error^, args_ptr)
