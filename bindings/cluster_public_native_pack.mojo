# SPDX-License-Identifier: Apache-2.0
# PACK part and operator of the x_cluster query door: the x_cluster
# estimators' inference methods, one native call each
# (python/mojolearn/_expansion_cluster.py): `_CentersMixin.predict`,
# `transform` and `score` (MiniBatchKMeans, BisectingKMeans), MeanShift
# `predict`, BisectingKMeans `predict` (the bisection tree descent) and
# AffinityPropagation `predict`. The shell hands over the binding `_bind`
# resolved. UNPACK (bindings/cluster_public_native_unpack.mojo) reads the
# model and X into a typed stage and makes the typed provider call; RUN
# (cluster/cluster_door_run.mojo) classifies the operation and builds the
# request words; this file allocates the output arrays, makes the
# `array.array` results the Arrays' stores (no second copy) and dispatches.
# Same entry, same inputs: the bits do not move. The fits of these classes
# are bindings/cluster_fit_public_native_pack.mojo's.
from std.python import Python, PythonObject
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.operation_names_xc import (
    XC_OPN_FAMILY_XC_PREDICT, XC_OPN_FAMILY_XC_BISECT_PREDICT, XC_OPN_FAMILY_XC_AP_PREDICT,
    XC_OPN_FAMILY_XC_AGGLO_PREDICT, XC_OPN_FAMILY_XC_SOM_PREDICT, XC_OPN_FAMILY_XC_FLOWSOM_PREDICT)
from bindings.flowsom_native_door import som_predict, flowsom_predict
from providers.python.member_hierarchy_boundary_door import agglo_xc_predict
from providers.python.member_xcluster_public_door import (
    bisect_public_query, meanshift_public_predict, affinity_public_predict,
    BISECT_PUBLIC_PREDICT, BISECT_PUBLIC_TRANSFORM, BISECT_PUBLIC_SCORE, CENTERS_PUBLIC_PREDICT,
)
from bindings.operation_names_xc import XC_OPN_FAMILY_XC_VARIANTS_PREDICT, XC_OPN_FAMILY_XC_VARIANTS_TRANSFORM
from cluster.cluster_door_run import cluster_query_variants, cluster_unknown_code


def cluster_operation(model: PythonObject, operation: Int, args: PythonObject,
                      context: PythonObject, x_admitted: Bool = False) raises -> PythonObject:
    """args[0] is the resolved binding, args[1] X. `x_admitted`: args[1] is
    the X the public door already admitted (classical_check_x: 2-D,
    non-empty, finite, C-ordered float32), so the finite scan is not run a
    second time over the same words. `operation` is the leaf code of
    bindings/operation_names_xc.mojo (lane bw2-cluster; it was the name,
    matched by up to eight String compares per call)."""
    classical_connect_numpy(context)
    var binding = args[0]
    if operation == XC_OPN_FAMILY_XC_AGGLO_PREDICT:
        return agglo_xc_predict(model, binding, args[1], context)
    if cluster_query_variants(operation):
        # `_CentersMixin.predict` / `transform` / `score` of MiniBatchKMeans and BisectingKMeans: the member
        # adapter (lane typed-core-L4 wave 4e, MiniBatchKMeans wave 4f). The held state tells the two apart: no
        # class test. BisectingKMeans overrides predict (the tree descent below), so its variants predict is not
        # public.
        # TOMBSTONE: _centers_query, centers_query_stage, centers_resident, centers_resident_call,
        # centers_query_call (the door's per-call centers reads, connection, resident-table lookup and result copy)
        # deleted by lane typed-core-L4 wave 4f; recoverable at its parent commit.
        var query = CENTERS_PUBLIC_PREDICT
        if operation == XC_OPN_FAMILY_XC_VARIANTS_TRANSFORM:
            query = BISECT_PUBLIC_TRANSFORM
        elif operation != XC_OPN_FAMILY_XC_VARIANTS_PREDICT:
            query = BISECT_PUBLIC_SCORE
        return bisect_public_query(model, binding, args[1], query, context, x_admitted)
    if operation == XC_OPN_FAMILY_XC_PREDICT:
        # MeanShift.predict, RUN by the held member state (lane typed-core-L4 wave 4e).
        return meanshift_public_predict(model, binding, args[1], context, x_admitted)
    if operation == XC_OPN_FAMILY_XC_BISECT_PREDICT:
        # The tree descent, RUN by the held member state (lane typed-core-L4 wave 4e).
        # TOMBSTONE: bisect_query_stage / bisect_query_call (the per-call tree reads and copies) deleted.
        return bisect_public_query(model, binding, args[1], BISECT_PUBLIC_PREDICT, context, x_admitted)
    if operation == XC_OPN_FAMILY_XC_AP_PREDICT:
        # AffinityPropagation.predict, RUN by the held member state (lane typed-core-L4 wave 4e).
        return affinity_public_predict(model, binding, args[1], context, x_admitted)
    # lane flowsom-1 (2026-11-29): the SelfOrganizingMap and FlowSOM predicts, after every older code
    if operation == XC_OPN_FAMILY_XC_SOM_PREDICT:
        return som_predict(model, binding, args[1], context)
    if operation == XC_OPN_FAMILY_XC_FLOWSOM_PREDICT:
        return flowsom_predict(model, binding, args[1], context)
    cluster_unknown_code(operation)
    return PythonObject(None)
