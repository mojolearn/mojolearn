# SPDX-License-Identifier: Apache-2.0
# KernelDensity's public operations (`family_xn_kde_*`): the lifecycle shell of `fit`, `score_samples` and
# `score` (begin, the state admission, the input admission, the estimator's binding, refusal translation, end,
# finish). Lane typed-core-L4 wave 5: the operations themselves are ADAPTERS over the density member, kind 0
# (providers/python/member_density_boundary_door.mojo `kde_public_fit`, `kde_public_scores`; RUN
# dbscan/density_member.mojo `_kde_fit`, `_kde_scores_rows` on core/kde_native_api.mojo `KDENativeDriver`, the
# entries and requests of neighbors/neighbors_kde_run.mojo this file ran). UNPACK helpers are
# bindings/kde_public_native_unpack.mojo. (This file and that one were the single door
# bindings/neighbors_kde_native_door.mojo.)
from providers.python.estimator_binding_pyapi_door import estimator_arguments
from providers.python.neighbors_public_lifecycle_pyapi_door import neighbors_public_begin, neighbors_public_end, neighbors_public_finish, neighbors_public_refusal
from std.python import PythonObject
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_pandas_door import classical_admit_value
from bindings.host_sparse_native_door import host_sparse_format
# TOMBSTONE: _any_contiguous_address use (the labels admission copy's buffer address read) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.
from bindings.kde_public_native_unpack import _kde_admit_state
from providers.python.member_density_boundary_door import kde_public_fit, kde_public_scores


# `_kde_copy`, `_kde_copy_finite`, `_kde_release` moved unchanged to bindings/kde_public_native_unpack.mojo (lane
# typed-core-L4 wave 5, move only), so providers/python/member_density_boundary_door.mojo reads them from a leaf
# and this file may call that door (no import cycle).

# TOMBSTONE: `_kde_fit`, `_kde_scores`, `_kde_handle`, `KDEResidentLookup` (KernelDensity's own fit, its scores
# over the per-model resident fit owner `_resident`, and that owner's lookup) deleted by lane typed-core-L4 wave
# 5: the public methods are adapters over the density member (providers/python/member_density_boundary_door.mojo
# `kde_public_fit` / `kde_public_scores`: the same snapshot `_x` / `_w`, the same prepare / query / resident-query
# requests; the held member state keeps its own resident fit). Recoverable at the parent of the commit that
# removed them. The deleted `_kde_fit` carried this inline marker (kept verbatim):
# TOMBSTONE: the immutable-image second copy of a converted X
# (`elif immutable: x = _kde_copy(x, context)`) deleted 2026-11-21 by lane
# ma-pub-cluster; code recoverable at b8b6a8edda. A converted X (cast,
# strided export, list, sparse) is already a fresh buffer nobody else
# holds; frozen below it is the one owned snapshot the fitted state needs
# (the caller may free or mutate its own X after fit). Every fit now keeps
# exactly ONE copy of X: the finite-copy of a borrowed X, or the conversion.


def _neighbors_kde_operation(model: PythonObject, operation: String, var args: PythonObject,
                            context: PythonObject) raises -> PythonObject:
    classical_connect_numpy(context)
    _kde_admit_state(model, context, operation == "family_xn_kde_fit")
    for i in range(1, len(args)):  # small-loop(public input owners before sparse/native preparation)
        if host_sparse_format(args[i]).byte_length() == 0:
            classical_admit_value(args[i], context)
    args = estimator_arguments(model, "_mojolearn_density", args, context)
    if operation == "family_xn_kde_fit":
        kde_public_fit(model, args, context)
        return model
    if operation == "family_xn_kde_score_samples":
        return kde_public_scores(model, args, False, context)
    if operation == "family_xn_kde_score":
        return kde_public_scores(model, args, True, context)
    raise Error("RuntimeError: unknown neighbors operation " + operation)


def neighbors_kde_operation(model: PythonObject, operation: String, args: PythonObject,
                                context: PythonObject) raises -> PythonObject:
    var call = neighbors_public_begin(model, operation, args, context)
    var result = PythonObject(None)
    try:
        result = _neighbors_kde_operation(model, operation, call.args, context)
    except error:
        var failure = neighbors_public_refusal(error, call, model)
        raise failure^
    finally:
        neighbors_public_end(model, call)
    return neighbors_public_finish(model, operation, result, call, context)
