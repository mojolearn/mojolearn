# SPDX-License-Identifier: Apache-2.0
# PACK part and operator of the x_cluster fit door: the compiled owner of the
# fits of MiniBatchKMeans (fit, partial_fit), BisectingKMeans, MeanShift,
# OPTICS and AffinityPropagation (python/mojolearn/_expansion_cluster.py, with
# the centers' fit_predict and fit_transform), one native call per public
# method, reached from bindings/family_native_door.mojo for every
# `family_cfa_*` operation. Each fit is UNPACK
# (bindings/cluster_fit_public_native_unpack.mojo: the Python method's reads
# and refusals in its order, into one typed stage, and the typed provider
# call), RUN (cluster/cluster_fit_door_run.mojo: the number refusals and the
# request) and the publication here: the attributes the Python set, with the
# same names, dtypes and shapes, each result `array.array` becoming its
# Array's store. Same entries, same operands, same order: the bits do not
# move.
from std.python import Python, PythonObject
from bindings.py_balanced import py_item
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.family_common_unpack import family_isinstance
from bindings.cluster_keys_unpack import cluster_keys
from bindings.hdbscan_fit_boundary_pack import hdbscan_fit
from bindings.operation_names_cfa import (
    CFA_OPN_FAMILY_CFA_MBK_FIT, CFA_OPN_FAMILY_CFA_MBK_PARTIAL_FIT, CFA_OPN_FAMILY_CFA_BISECT_FIT,
    CFA_OPN_FAMILY_CFA_FIT_PREDICT, CFA_OPN_FAMILY_CFA_FIT_TRANSFORM, CFA_OPN_FAMILY_CFA_MEANSHIFT_FIT,
    CFA_OPN_FAMILY_CFA_MEANSHIFT_FIT_PREDICT, CFA_OPN_FAMILY_CFA_OPTICS_FIT, CFA_OPN_FAMILY_CFA_OPTICS_FIT_PREDICT,
    CFA_OPN_FAMILY_CFA_AP_FIT, CFA_OPN_FAMILY_CFA_AP_FIT_PREDICT, CFA_OPN_FAMILY_CFA_HDBSCAN_FIT,
    CFA_OPN_FAMILY_CFA_HARMONY_FIT, CFA_OPN_FAMILY_CFA_HARMONY_FIT_TRANSFORM,
    CFA_OPN_FAMILY_CFA_SOM_FIT, CFA_OPN_FAMILY_CFA_SOM_FIT_PREDICT, CFA_OPN_FAMILY_CFA_FLOWSOM_FIT,
    CFA_OPN_FAMILY_CFA_FLOWSOM_FIT_PREDICT)
from bindings.harmony_native_door import harmony_fit
from bindings.flowsom_native_door import som_fit, flowsom_fit
from std.python._cpython import GILReleased
from bindings.classical_arrays_door import classical_address
from bindings.member_owner_unpack import MemberOwner
from providers.python.member_xcluster_boundary_door import optics_member_admit_x, xcluster_member_pack
from core.member_abi import MemberMatrix, member_new, member_call, member_free, MEMBER_OP_FIT
from cluster.cluster_fit_door_run import cluster_fit_unknown_code
from providers.python.member_xcluster_public_door import (
    bisect_public_fit, meanshift_public_fit, affinity_public_fit, BISECT_PUBLIC_FIT, BISECT_PUBLIC_FIT_PREDICT, BISECT_PUBLIC_FIT_TRANSFORM,
)
from providers.python.member_xcluster_public_door import minibatch_public_fit, minibatch_public_partial_fit
from bindings.cluster_fit_public_native_unpack import _attr


# ---------------------------------------------------------------- MeanShift
# MeanShift.fit and fit_predict are the member adapter (providers/python/member_xcluster_public_door.mojo
# `meanshift_public_fit`, lane typed-core-L4 wave 4e).
# TOMBSTONE: meanshift_fit (the door's own fit: meanshift_fit_stage, meanshift_fit_call, the packed copies) deleted
# by lane typed-core-L4 wave 4e; code recoverable at its parent commit.


# ---------------------------------------------------------------- OPTICS
def optics_fit(model: PythonObject, binding: PythonObject, source: PythonObject,
               context: PythonObject) raises:
    """`OPTICS.fit(X)`, ADAPTER ONLY over the OPTICS member (lane
    typed-core-L4 wave 3; x_cluster/xcluster_member.mojo kind 3, the same
    OPTICS entry `optics_fit_native_api_v1` of the same x_cluster `binding`).
    UNPACK: providers/python/member_xcluster_boundary_door.mojo
    `optics_member_admit_x` (the class's reads and refusals in its order, X
    admitted finite once, the route from the binding the lifecycle resolved);
    RUN: one member FIT on the borrowed X with the GIL released, as the old
    door released it around the entry; PACK: `xcluster_member_pack` (the same
    names, dtypes, shapes and order; one copy per fitted array, as the old
    door's `array.array` results). The member state is this fit's own and is
    freed here: OPTICS has no query, so nothing is held between calls."""
    var owner = MemberOwner()
    var x = optics_member_admit_x(model, binding, source, context, owner)
    var call = member_new(owner.plan)
    try:
        call.x = MemberMatrix(Int(py=classical_address(x)), Int(py=x.shape[0]), Int(py=x.shape[1]))
        try:
            with GILReleased(Python()):
                _ = member_call(owner.plan.member, MEMBER_OP_FIT, call)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = owner
            _ = x
            raise released_error^
        _ = x  # the borrowed X stays alive through the fit above
        # The OPTICS pack reads neither the fields table nor a builtins module
        # (both are for the kinds that read one): no lookup of either here
        # (lane typed-core-L8 wave 4: the fields read was added per fit).
        xcluster_member_pack(model, PythonObject(None), context, PythonObject(None), owner.plan, call.state)
    finally:
        member_free(owner.plan, call)
    _ = x
    _ = owner.published  # the owner's pins keep the images loaded through the calls above


# ---------------------------------------------------------------- BisectingKMeans
# BisectingKMeans.fit, fit_predict and fit_transform are the member adapter
# (providers.python.member_xcluster_public_door.mojo `bisect_public_fit`, lane typed-core-L4 wave 4e).
# TOMBSTONE: bisect_fit (the door's own fit: bisect_fit_stage, bisect_fit_call, the packed copies) deleted
# by lane typed-core-L4 wave 4e; code recoverable at its parent commit.


# ---------------------------------------------------------------- AffinityPropagation
# AffinityPropagation.fit and fit_predict are the member adapter (providers/python/member_xcluster_public_door.mojo
# `affinity_public_fit`, lane typed-core-L4 wave 4e).
# TOMBSTONE: affinity_fit (the door's own fit: affinity_fit_stage, affinity_fit_call, the packed copies) deleted by
# lane typed-core-L4 wave 4e; code recoverable at its parent commit.


# ---------------------------------------------------------------- MiniBatchKMeans
# MiniBatchKMeans.fit, fit_predict, fit_transform and partial_fit are the member adapter
# (providers/python/member_xcluster_public_door.mojo `minibatch_public_fit`, `minibatch_public_partial_fit`, lane
# typed-core-L4 wave 4f).
# TOMBSTONE: minibatch_fit and minibatch_partial_fit (the door's own fit and step: minibatch_fit_stage /
# minibatch_fit_call, minibatch_partial_stage / minibatch_partial_call, the VariantsPackedResult copies, the per-call
# connection of partial_fit, fit_transform's second admission of X) deleted by lane typed-core-L4 wave 4f; code
# recoverable at its parent commit.


def _is_minibatch(model: PythonObject, context: PythonObject) raises -> Bool:
    """The centers estimator of fit_predict / fit_transform: MiniBatchKMeans,
    else BisectingKMeans (both member adapters, different UNPACK). The same
    one test the old `_centers_fit` made per fit."""
    var nk = cluster_keys()
    return family_isinstance(model, py_item(context, nk[].k_family_cfa_minibatch))


# ---------------------------------------------------------------- HDBSCAN
# HDBSCAN.fit is `hdbscan_fit` (bindings/hdbscan_fit_boundary_pack.mojo: UNPACK,
# typed RUN, PACK), called directly by HDBSCAN's lifecycle. The one code
# `family_cfa_hdbscan_fit` below stays for the parallel fit plan
# (bindings/parallel_plan_specs.mojo), which enters here.


# ---------------------------------------------------------------- door
def cluster_fit_a_operation(model: PythonObject, operation: Int, args: PythonObject,
         context: PythonObject) raises -> PythonObject:
    """args[0] is the resolved binding, args[1] X, args[2] sample_weight
    where the method takes one. `operation` is the leaf code of
    bindings/operation_names_cfa.mojo (lane bw2-cluster; it was the name,
    matched by up to thirteen String compares per call)."""
    classical_connect_numpy(context)
    var binding = args[0]
    if operation == CFA_OPN_FAMILY_CFA_MBK_FIT:
        return minibatch_public_fit(model, binding, args[1], args[2], BISECT_PUBLIC_FIT, context)
    if operation == CFA_OPN_FAMILY_CFA_MBK_PARTIAL_FIT:
        return minibatch_public_partial_fit(model, binding, args[1], args[2], context)
    if operation == CFA_OPN_FAMILY_CFA_BISECT_FIT:
        return bisect_public_fit(model, binding, args[1], args[2], BISECT_PUBLIC_FIT, context)
    if operation == CFA_OPN_FAMILY_CFA_FIT_PREDICT:
        # fit_predict and fit_transform pass no sample_weight.
        if not _is_minibatch(model, context):
            return bisect_public_fit(model, binding, args[1], PythonObject(None), BISECT_PUBLIC_FIT_PREDICT, context)
        return minibatch_public_fit(model, binding, args[1], PythonObject(None), BISECT_PUBLIC_FIT_PREDICT, context)
    if operation == CFA_OPN_FAMILY_CFA_FIT_TRANSFORM:
        if not _is_minibatch(model, context):
            return bisect_public_fit(model, binding, args[1], PythonObject(None), BISECT_PUBLIC_FIT_TRANSFORM, context)
        # The fitted rows' distances are written by the fit call (the old door fitted, then ran its transform door).
        return minibatch_public_fit(model, binding, args[1], PythonObject(None), BISECT_PUBLIC_FIT_TRANSFORM, context)
    if operation == CFA_OPN_FAMILY_CFA_MEANSHIFT_FIT:
        return meanshift_public_fit(model, binding, args[1], False, context)
    if operation == CFA_OPN_FAMILY_CFA_MEANSHIFT_FIT_PREDICT:
        return meanshift_public_fit(model, binding, args[1], True, context)
    if operation == CFA_OPN_FAMILY_CFA_OPTICS_FIT:
        optics_fit(model, binding, args[1], context)
        return model
    if operation == CFA_OPN_FAMILY_CFA_OPTICS_FIT_PREDICT:
        optics_fit(model, binding, args[1], context)
        return _attr(model, "labels_")
    if operation == CFA_OPN_FAMILY_CFA_AP_FIT:
        return affinity_public_fit(model, binding, args[1], False, context)
    if operation == CFA_OPN_FAMILY_CFA_AP_FIT_PREDICT:
        return affinity_public_fit(model, binding, args[1], True, context)
    if operation == CFA_OPN_FAMILY_CFA_HDBSCAN_FIT:
        _ = hdbscan_fit(model, binding, args[1], context)
        return model
    if operation == CFA_OPN_FAMILY_CFA_HARMONY_FIT:
        # Harmony.fit(X, batch): args[2] is the batch covariates (lane sc-stats-1)
        harmony_fit(model, binding, args[1], args[2], context)
        return model
    if operation == CFA_OPN_FAMILY_CFA_HARMONY_FIT_TRANSFORM:
        harmony_fit(model, binding, args[1], args[2], context)
        return _attr(model, "embedding_")
    # lane flowsom-1 (2026-11-29): SelfOrganizingMap and FlowSOM, after every older code
    if operation == CFA_OPN_FAMILY_CFA_SOM_FIT:
        som_fit(model, binding, args[1], context)
        return model
    if operation == CFA_OPN_FAMILY_CFA_SOM_FIT_PREDICT:
        som_fit(model, binding, args[1], context)
        return _attr(model, "labels_")
    if operation == CFA_OPN_FAMILY_CFA_FLOWSOM_FIT:
        flowsom_fit(model, binding, args[1], context)
        return model
    if operation == CFA_OPN_FAMILY_CFA_FLOWSOM_FIT_PREDICT:
        flowsom_fit(model, binding, args[1], context)
        return _attr(model, "labels_")
    cluster_fit_unknown_code(operation)
    return PythonObject(None)
