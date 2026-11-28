# SPDX-License-Identifier: Apache-2.0
# The compiled owner of the KERNEL families' public methods (lane
# migrate-classical-b): one dispatcher, reached from the classical owner's
# door (`classical_native_call`, bindings/classical_native.mojo) for the
# `family_*` operations of the kernel release family: kernel methods
# (FR_KM), the linear SVM queries and GaussianMixture sample (FR_SVM: one
# owner file), SVC/SVR/OneClassSVM (FR_SVC) and Gaussian processes (FR_GP),
# plus the two context forwards (FR_MSEL, FR_MANI: no source import). Each
# family's file holds its operations; the door maps their `<Class>: ` error
# prefixes and restores a stashed Python exception unchanged.
#
# Lane family-host-split-1 (2026-11-28; docs/build/HOT_GROUPS.md section 9):
# this dispatcher routed twenty-two owners of five release families. The
# owners of the other families moved WHOLE, each branch and its steps
# unchanged, to the door of their own host binding:
#   bindings/classical_cluster_door.mojo   FR_DENSITY, FR_KMEANS, FR_XC, FR_XN,
#                                          FR_HDBSCAN_PUBLIC, FR_CFA, FR_CFB, FR_MIX
#   bindings/classical_metrics_door.mojo   FR_METRIC, FR_MCLS, FR_MEXP
#   bindings/classical_linalg_door.mojo    FR_CHOL, FR_LOW, FR_LINALG_OPS
#   bindings/classical_parallel_door.mojo  FR_PAR_PUBLIC, FR_PAR_RUN
# `classical_native_call` picks the door from the owner word
# (bindings/native_operation_codes.mojo `family_owner_door`), so an owner of
# another door never reaches this file; if one does (a direct call of this
# binding's entry), it is refused as an unknown family operation.
from providers.python.estimator_binding_pyapi_door import estimator_arguments
from std.python import PythonObject
from bindings.py_balanced import py_type, py_get
from bindings.family_common_pack import family_call
from bindings.kernel_methods_native_door import kernel_methods_operation, kernel_methods_unknown_operation
from bindings.svm_mixture_native_door import svm_mixture_operation, svm_mixture_unknown_operation
from bindings.svc_native_pack import svc_operation, svc_unknown_operation
from bindings.gp_native_pack import gp_operation, gp_unknown_operation
from bindings.native_operation_codes import (
    family_route, family_route_owner, family_route_pre, OP_LEAF_NONE,
    FR_PRE_SVM, FR_PRE_X_NEIGHBORS,
    FR_KM, FR_SVM, FR_MSEL, FR_SVC, FR_GP, FR_MANI)


def family_operation(model: PythonObject, operation: String, var args: PythonObject,
                     context: PythonObject) raises -> PythonObject:
    """A `family_*` operation by a name the operation table does not hold
    (the door's str path resolves a table name to its code and calls
    `family_operation_routed`): the prefix chain of `family_route` on the
    name, and no leaf code, so a converted owner refuses it as unknown."""
    return family_operation_routed(model, family_route(operation), OP_LEAF_NONE, operation, args^, context)


def family_operation_routed(model: PythonObject, route: Int, leaf: Int, operation: String,
                            var args: PythonObject, context: PythonObject) raises -> PythonObject:
    """A `family_*` operation by its packed route word and leaf code
    (bindings/native_operation_codes.mojo `family_routes` and `leaves`,
    precomputed per name): one integer switch instead of the former prefix
    chain, same steps in the same order. A converted owner takes `leaf`; an
    owner that still matches the name takes `operation` (the table's own
    String for a table name)."""
    return _family_owner_call(model, route, leaf, operation, args^, context)


def _family_owner_call(model: PythonObject, route: Int, leaf: Int, operation: String, var args: PythonObject,
                       context: PythonObject) raises -> PythonObject:
    """Every owner of this door: the estimator-argument step, then the
    owner. Non-recursive."""
    # These public frontdoors share one import-connected binding provider.
    # Deeper algorithm dispatch is migrated separately; do not equate this
    # boundary repair with completion of every transitive runtime path.
    var pre = family_route_pre(route)
    # LinearSVC / LinearSVR take no binding here: their driver is their
    # device route (bindings/linear_svc_boundary_unpack.mojo `linear_svc_route`).
    # FR_PRE_BASE (k-means) and the cluster refusal are the cluster door's
    # (bindings/classical_cluster_door.mojo); FR_PRE_X_NEIGHBORS here is
    # OneClassSVM's (`family_svc_ocsvm_*`).
    if pre == FR_PRE_SVM:
        args = estimator_arguments(model, "_mojolearn_svm", args, context)
    elif pre == FR_PRE_X_NEIGHBORS:
        args = estimator_arguments(model, "_mojolearn_x_neighbors", args, context)
    var owner = family_route_owner(route)
    if owner < FR_MSEL:
        return _family_owner_first(model, owner, leaf, operation, args, context)
    return _family_owner_second(model, owner, leaf, operation, args, context)


def _family_owner_first(model: PythonObject, owner: Int, leaf: Int, operation: String, args: PythonObject,
                        context: PythonObject) raises -> PythonObject:
    """Owners FR_KM and FR_SVM (and FR_UNKNOWN, refused). `leaf` is the
    operation's leaf code."""
    if owner == FR_KM:
        if leaf == OP_LEAF_NONE:
            kernel_methods_unknown_operation(operation)
        return kernel_methods_operation(model, leaf, args, context)
    if owner == FR_SVM:
        if leaf == OP_LEAF_NONE:
            svm_mixture_unknown_operation(operation)
        return svm_mixture_operation(model, leaf, args, context)
    raise Error("RuntimeError: unknown family operation " + operation)


def _family_owner_second(model: PythonObject, owner: Int, leaf: Int, operation: String, args: PythonObject,
                         context: PythonObject) raises -> PythonObject:
    """Owners FR_MSEL, FR_SVC, FR_GP and FR_MANI. `leaf` is the operation's
    leaf code for a converted owner (FR_SVC, FR_GP); the forwards pass
    `operation`."""
    if owner == FR_MSEL:
        # Preserve the existing generic entry ABI without importing the
        # independently compiled model-selection owner. Import setup retains
        # its verified native entry; Python never chooses an operation route.
        var entry = py_get(context, "family_msel_door")
        if entry is None:
            raise Error("RuntimeError: the model-selection native owner is not connected")
        if py_type(entry) is not context["family_builtin_type"]:
            raise Error("TypeError: model selection requires its compiled native entry")
        return family_call(entry, model, PythonObject(operation), args, context)
    if owner == FR_SVC:
        if leaf == OP_LEAF_NONE:
            svc_unknown_operation(operation)
        return svc_operation(model, leaf, args, context)
    if owner == FR_GP:
        if leaf == OP_LEAF_NONE:
            # Not a name of the table: the unchanged unknown-operation error.
            gp_unknown_operation(operation)
        return gp_operation(model, leaf, args, context)
    if owner == FR_MANI:
        # The shared import-time context retains the independently compiled
        # owner. Forward through its verified C entry without a source import
        # of the manifold implementation or a Python operation router.
        var entry = py_get(context, "family_mani_door")
        if entry is None:
            raise Error("RuntimeError: the manifold native owner is not connected")
        if py_type(entry) is not context["family_builtin_type"]:
            raise Error("TypeError: manifold requires its compiled native entry")
        return family_call(entry, model, PythonObject(operation), args, context)
    raise Error("RuntimeError: unknown family operation " + operation)
