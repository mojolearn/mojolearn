# SPDX-License-Identifier: Apache-2.0
# KMeans' public methods, one native call each (python/mojolearn/cluster.py:
# `fit`, `predict`, `transform`, `fit_predict`, `fit_transform`, `score`).
# The shell hands over the binding `_bind` resolved for the model's numeric
# mode; the public lifecycle runs around each operation here, and the
# operation itself is the family's ADAPTER over the KMeans member
# (providers/python/member_kmeans_boundary_door.mojo `kmeans_public_fit` /
# `kmeans_public_query`: UNPACK -> member_call -> PACK as views; lane
# typed-core-L4, wave 4, 2026-12-04).
# TOMBSTONE: the door's own KMeans fit / query / score implementation
# (`_kmeans_fit`, `_kmeans_query`, `_kmeans_inference`, `_kmeans_held`,
# `_kmeans_resident`: its requests, label/center allocation and resident
# center owner) deleted 2026-12-04 by lane typed-core-L4 (same kernels, same
# outputs through the member); code recoverable at f2ed0dbf1e.
from std.python import Python, PythonObject
from providers.python.family_public_lifecycle_pyapi_door import family_lifecycle_begin, family_lifecycle_finish
from providers.python.family_public_lifecycle_run import FamilyLifecycle
from bindings.operation_names_kmeans import (
    KMEANS_OPN_FAMILY_KMEANS_FIT, KMEANS_OPN_FAMILY_KMEANS_FIT_PREDICT, KMEANS_OPN_FAMILY_KMEANS_FIT_TRANSFORM,
    KMEANS_OPN_FAMILY_KMEANS_PREDICT, KMEANS_OPN_FAMILY_KMEANS_TRANSFORM, KMEANS_OPN_FAMILY_KMEANS_GETSTATE,
    KMEANS_OPN_FAMILY_KMEANS_SETSTATE, KMEANS_OPN_FAMILY_KMEANS_SCORE)
from providers.python.neighbors_public_lifecycle_pyapi_door import neighbors_public_end, neighbors_public_refusal
from bindings.kmeans_owner_boundary_door import kmeans_owner_getstate, kmeans_owner_setstate
from providers.python.member_kmeans_boundary_door import (
    kmeans_public_fit, kmeans_public_query,
    KMEANS_PUBLIC_FIT, KMEANS_PUBLIC_FIT_PREDICT, KMEANS_PUBLIC_FIT_TRANSFORM,
    KMEANS_PUBLIC_PREDICT, KMEANS_PUBLIC_TRANSFORM, KMEANS_PUBLIC_SCORE,
)


def kmeans_unknown_operation(operation: String) raises:
    """A `family_kmeans_*` name the operation table does not hold (the shells
    pass table names only): the text the name chain raised."""
    raise Error("unknown KMeans operation " + operation)


def _kmeans_lifecycle(operation: Int) -> FamilyLifecycle:
    """The lifecycle of the KMeans public operations (lane bw2-cluster: moved
    from the shared name chain of
    providers/python/family_public_lifecycle_run.mojo, same flags; the pickle
    state runs outside it). A fit's X reaches the owner as the caller passed
    it (array init receives the rows). Perf (lane perf2-cluster): predict and
    transform take the admitted float32 snapshot, so X is admitted and cast
    once per query, not twice. Lane a7d: no scan here; the owner's kernel
    entry returns X's finite status word over its own upload, and a resident
    fold reaches the owner as the DeviceRows for its device-X entries
    (`device_x`)."""
    if operation == KMEANS_OPN_FAMILY_KMEANS_FIT:
        return FamilyLifecycle("fit", replace=False, device_x=True)
    if operation == KMEANS_OPN_FAMILY_KMEANS_FIT_PREDICT:
        return FamilyLifecycle("fit_predict", replace=False, device_x=True)
    if operation == KMEANS_OPN_FAMILY_KMEANS_FIT_TRANSFORM:
        return FamilyLifecycle("fit_transform", replace=False, device_x=True)
    if operation == KMEANS_OPN_FAMILY_KMEANS_PREDICT:
        return FamilyLifecycle("predict", device_x=True)
    if operation == KMEANS_OPN_FAMILY_KMEANS_TRANSFORM:
        return FamilyLifecycle("transform", device_x=True)
    if operation == KMEANS_OPN_FAMILY_KMEANS_SCORE:
        return FamilyLifecycle("score", device_x=True)
    return FamilyLifecycle("")


def _kmeans_operation_route(model: PythonObject, operation: Int, args: PythonObject,
                            context: PythonObject, admitted: Bool = False) raises -> PythonObject:
    """The KMeans public operations: args[0] is the resolved binding.
    `admitted`: the public lifecycle replaced X (args[1]) by its admitted
    float32 snapshot. `operation` is the leaf code of
    bindings/operation_names_kmeans.mojo (lane bw2-cluster)."""
    if operation == KMEANS_OPN_FAMILY_KMEANS_FIT:
        return kmeans_public_fit(model, args, KMEANS_PUBLIC_FIT, context)
    if operation == KMEANS_OPN_FAMILY_KMEANS_FIT_PREDICT:
        return kmeans_public_fit(model, args, KMEANS_PUBLIC_FIT_PREDICT, context)
    if operation == KMEANS_OPN_FAMILY_KMEANS_FIT_TRANSFORM:
        return kmeans_public_fit(model, args, KMEANS_PUBLIC_FIT_TRANSFORM, context)
    if operation == KMEANS_OPN_FAMILY_KMEANS_GETSTATE:
        # A pickle or a deepcopy carries no device handle: it is meaningful
        # only in the process and registry that minted it. The copy uploads
        # its own centroids at its first query.
        return kmeans_owner_getstate(model)
    if operation == KMEANS_OPN_FAMILY_KMEANS_SETSTATE:
        kmeans_owner_setstate(model, args[0])
        return PythonObject(None)
    if operation == KMEANS_OPN_FAMILY_KMEANS_PREDICT:
        return kmeans_public_query(model, args[0], args[1], KMEANS_PUBLIC_PREDICT, PythonObject(None), context,
                                   admitted)
    if operation == KMEANS_OPN_FAMILY_KMEANS_TRANSFORM:
        return kmeans_public_query(model, args[0], args[1], KMEANS_PUBLIC_TRANSFORM, PythonObject(None), context,
                                   admitted)
    if operation == KMEANS_OPN_FAMILY_KMEANS_SCORE:
        # args: (binding, X, sample_weight); KMeans.score's y is not read.
        return kmeans_public_query(model, args[0], args[1], KMEANS_PUBLIC_SCORE, args[2], context, admitted)
    raise Error("unknown KMeans operation code " + String(operation))


def kmeans_operation(model: PythonObject, operation: Int, args: PythonObject,
                     context: PythonObject) raises -> PythonObject:
    """The public operation: the estimators that formerly took the `_mode`
    class-creation wrappers run their whole lifecycle around the owner
    (providers/python/family_public_lifecycle_pyapi.mojo); every other
    operation goes straight to the owner. `operation` is the leaf code of
    bindings/operation_names_kmeans.mojo (lane bw2-cluster: the lifecycle is
    an integer switch; it walked the shared chain of up to 22 String
    compares, then up to seven more here)."""
    var lifecycle = _kmeans_lifecycle(operation)
    if lifecycle.method.byte_length() == 0:
        return _kmeans_operation_route(model, operation, args, context)
    # The lifecycle's operation parameter is not read (its text is the spec's method).
    var call = family_lifecycle_begin(model, "", lifecycle, args, 1, context)
    var result = PythonObject(None)
    try:
        result = _kmeans_operation_route(model, operation, call.args, context, lifecycle.replace)
    except error:
        var failure = neighbors_public_refusal(error, call, model)
        raise failure^
    finally:
        neighbors_public_end(model, call)
    return family_lifecycle_finish(model, lifecycle, result, call, context)
