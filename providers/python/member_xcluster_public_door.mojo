# SPDX-License-Identifier: Apache-2.0
"""BisectingKMeans as an ADAPTER over the x_cluster member (lane typed-core-L4
wave 4e; x_cluster/xcluster_member.mojo kind 1, the same bisecting fit, tree
descent and centers queries of the same KMeans-variants entry of the
estimator's x_cluster binding). THE VIEW HOLD (bindings/member_held_view_door.mojo):

- fit / fit_predict / fit_transform: UNPACK in the old door's order and words
  (`bisect_fit_stage`: init, bisecting_strategy, algorithm, X admitted finite
  by name, n_clusters against its rows, n_init, max_iter, random_state,
  sample_weight, tol), a NEW member state fitted on the borrowed X with the
  GIL released (fit_transform: the fitted rows' distances in the same call,
  `fit_output` MEMBER_OP_TRANSFORM, where the old door fitted and then ran
  its transform door), PACK AS VIEWS: cluster_centers_, _tree_centers,
  tree_nodes_ and labels_ are views of the state's EXPORT blocks (the old
  door copied each into an `array.array` store), inertia_ and n_features_in_
  in the old door's order.
- predict (the tree descent) / transform / score: the old door's fitted
  check and X admission (`_xc_input`), then the held state (one record read
  and three address compares) and one member call. A model whose
  cluster_centers_, _tree_centers or tree_nodes_ is not the held view (load,
  unpickle, clone, an assigned field) imports them ONCE
  (`xcluster_member_state`, the old door's reads and refusals) and re-points
  the three fields to the new state's views.

The plan (member entry, route) is resolved on the estimator's first fit and
reused from the held owner after it. Bindings: the public lifecycle's
x_cluster binding (`_mojolearn_x_cluster` or its host image).
"""
from std.memory import bitcast
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.classical_arrays_door import classical_address
from bindings.cluster_fit_public_native_unpack import _attr, _int, _float, _eq, _one_of, _seed, _set, _f32, _weights
from bindings.cluster_public_native_unpack import _xc_fitted, _xc_input
from bindings.family_common_pack import family_array
from bindings.family_common_unpack import family_repr
from bindings.kmeans_variants_boundary_door import variants_span
from bindings.member_family_view_pack import member_family_view
from bindings.member_held_owner_unpack import MemberHeldOwner
from bindings.member_held_view_door import MemberHeldView, member_held_view, member_held_view_keep, member_held_route_plan
from bindings.member_owner_unpack import MemberOwner
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_fields, py_get
from cluster.cluster_fit_door_run import (
    cluster_rows_cover, cluster_n_init_positive, meanshift_seed_features, meanshift_bandwidth_refused,
    affinity_damping_refused, affinity_iterations_positive, affinity_similarity_square, affinity_preference_rows,
)
from bindings.affinity_preference_boundary_door import affinity_preference_prepare
from core.affinity_preference_plan import AffinityPreferencePlan
from bindings.py_scalars import builtin_types
from bindings.family_common_unpack import family_isinstance, family_str, FAMILY_I32P
from core.admitted_weights import admitted_fill
from bindings.perf2_shared_fitted_field_pack import native_fitted_get
from bindings.py_balanced import py_type
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call
from bindings.cluster_fit_public_native_unpack import _truthy
from core.kmeans_variants_api import VARIANTS_CAP_RESIDENT
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_TRANSFORM, MEMBER_OP_SCORE, MEMBER_OP_EXPORT,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_I32, MEMBER_SEEDS_LENT, MEMBER_PREF_LENT,
)
from core.member_families import MEMBER_FAMILY_XCLUSTER
from providers.python.member_xcluster_boundary_door import _variants_route_bound, xcluster_member_state

comptime _KIND_BISECT = 1
comptime _KIND_MEANSHIFT = 2
comptime _KIND_AFFINITY = 4
comptime BISECT_PUBLIC_FIT = 0
comptime BISECT_PUBLIC_FIT_PREDICT = 1
comptime BISECT_PUBLIC_FIT_TRANSFORM = 2
comptime BISECT_PUBLIC_PREDICT = 0
comptime BISECT_PUBLIC_TRANSFORM = 1
comptime BISECT_PUBLIC_SCORE = 2


def _xc_public_plan(model: PythonObject, binding: PythonObject, context: PythonObject, kind: Int, centroid: Bool,
    mut pins: PythonObject) raises -> MemberPlan:
    """The member plan of this estimator's x_cluster binding: the held one
    (a refit or an import resolves nothing again), else resolved ONCE here
    (`_variants_route_bound`: the variants entry, mode, vendor and capability
    word; `centroid`: also the centroid-fit entry; then the member entry).
    `pins`: what keeps the images loaded."""
    var prior = member_held_route_plan(model, binding, context)
    if prior.published:
        pins = prior.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins
        return prior.plan.copy()
    var owner = MemberOwner()
    _variants_route_bound(binding, owner, centroid)
    owner.plan.family = MEMBER_FAMILY_XCLUSTER
    owner.plan.kind = kind
    owner.plan.member = member_resolve_family(MEMBER_FAMILY_XCLUSTER, owner.plan.route)
    pins = owner.pins
    return owner.plan.copy()


def _xc_field_address(value: PythonObject) -> Int:
    """The data address of a fitted array field, -1 for anything without
    one: a miss, never a refusal here."""
    if value is None:
        return -1
    try:
        return Int(py=classical_address(value))
    except:
        return -1


def _xc_export(plan: MemberPlan, mut call: MemberCall, block: Int) raises:
    call.block = block
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)


def _bisect_pack_views(model: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    binding: PythonObject, pins: PythonObject, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record
    write) and point cluster_centers_, _tree_centers and tree_nodes_ at views
    of its blocks; `fit`: also labels_, inertia_ and n_features_in_, in
    `bisect_fit`'s order. cluster_centers_ is frozen on an image that keeps
    the centers resident (the old door froze it at its first resident query:
    an in-place write would leave the device copy stale). Returns the owner."""
    var call = MemberCall(plan.route, state)
    var centers_address = 0
    var k = 0
    var d = 0
    var tree_address = 0
    var nodes_address = 0
    var m = 0
    var labels_address = 0
    var n = 0
    var inertia = Float64(0)
    try:
        _xc_export(plan, call, MEMBER_BLOCK_FAMILY)
        centers_address = call.dst.data
        k = call.dst.rows
        d = call.dst.cols
        _xc_export(plan, call, MEMBER_BLOCK_FAMILY + 2)
        tree_address = call.dst.data
        m = call.dst.rows
        _xc_export(plan, call, MEMBER_BLOCK_FAMILY + 3)
        nodes_address = call.dst.data
        if fit:
            _xc_export(plan, call, MEMBER_BLOCK_FAMILY + 1)
            labels_address = call.dst.data
            n = call.dst.cols
            _xc_export(plan, call, MEMBER_BLOCK_SCALARS)
            inertia = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)[0]
    except error:
        member_free(plan, call)
        raise error^
    # THE BLOCK LIST: cluster_centers_ -> FAMILY (transform and score read it), _tree_centers -> FAMILY + 2 and
    # tree_nodes_ -> FAMILY + 3 (predict reads them): views, compared. labels_ -> FAMILY + 1: a view no query
    # reads, not compared. inertia_ and n_features_in_ are copied attributes no query reads.
    var views: List[Int] = [centers_address, tree_address, nodes_address]
    var owner = member_held_view_keep(model, binding, context, pins, plan, state, views^, List[Float64]())
    var frozen = (plan.route.flags & VARIANTS_CAP_RESIDENT) != 0
    _set(model, "cluster_centers_", member_family_view(owner, centers_address, k, d, "<f4", frozen, context))
    _set(model, "_tree_centers", member_family_view(owner, tree_address, m, d, "<f4", False, context))
    _set(model, "tree_nodes_", member_family_view(owner, nodes_address, m, 3, "<i4", False, context))
    if fit:
        _set(model, "labels_", member_family_view(owner, labels_address, n, 0, "<i4", False, context))
        _set(model, "inertia_", PythonObject(inertia))
        _set(model, "n_features_in_", PythonObject(d))
    return owner


def bisect_public_fit(model: PythonObject, binding: PythonObject, source: PythonObject, sample_weight: PythonObject,
    output: Int, context: PythonObject) raises -> PythonObject:
    """`BisectingKMeans.fit(X, sample_weight)` (`output` BISECT_PUBLIC_FIT:
    the model), `fit_predict` (the labels_ view) or `fit_transform` (the
    fitted rows' distances to the leaf centers, written by the fit call).
    UNPACK in `bisect_fit_stage`'s order and words, a NEW member state fitted
    with the GIL released, PACK as views."""
    var init = _attr(model, "init")
    if not _one_of(init, "random", "k-means++"):
        raise Error("NotImplementedError: mojolearn BisectingKMeans: init=" + family_repr(init)
                    + " is not implemented; 'random' or 'k-means++'")
    var strategy = _attr(model, "bisecting_strategy")
    if not _one_of(strategy, "biggest_inertia", "largest_cluster"):
        raise Error("bisecting_strategy must be 'biggest_inertia' or 'largest_cluster', got " + family_repr(strategy))
    var algorithm = _attr(model, "algorithm")
    if not _one_of(algorithm, "lloyd", "elkan"):
        raise Error("algorithm must be 'lloyd' or 'elkan', got " + family_repr(algorithm))
    var x = _f32(source, "X", context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var k = Int(py=_int(_attr(model, "n_clusters")))
    cluster_rows_cover(k, n)
    var n_init = Int(py=_int(_attr(model, "n_init")))
    cluster_n_init_positive(n_init)
    var random_init = _eq(init, PythonObject("random"))
    var max_iter = Int(py=_int(_attr(model, "max_iter")))
    var seed = _seed(_attr(model, "random_state"))
    var largest_cluster = _eq(strategy, PythonObject("largest_cluster"))
    var w = PythonObject(None)
    if sample_weight is not None:
        w = _weights(sample_weight, n, context)
    var tolerance = Float64(py=_float(_attr(model, "tol")))
    var pins = PythonObject(None)
    var plan = _xc_public_plan(model, binding, context, _KIND_BISECT, False, pins)
    var words: List[Float64] = [Float64(_KIND_BISECT), Float64(k), 0.0 if random_init else 1.0, Float64(n_init),
        Float64(max_iter), tolerance, bitcast[DType.float64](Int64(seed)), 1.0 if largest_cluster else 0.0]
    plan.params = words^
    var distances = PythonObject(None)
    if output == BISECT_PUBLIC_FIT_TRANSFORM:
        distances = family_array(Python.tuple(n, k), "<f4", context)
    var weight_span = variants_span(w)
    var call = member_new(plan)
    var py = Python()
    try:
        call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
        if weight_span.count > 0:
            call.weights = MemberMatrix(weight_span.address, n, 1)
        if output == BISECT_PUBLIC_FIT_TRANSFORM:
            call.dst = MemberMatrix(Int(py=classical_address(distances)), n, k)
            call.fit_output = MEMBER_OP_TRANSFORM
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        raise error^
    # The borrowed X and weights stay alive through the fit above.
    _ = x
    _ = w
    _ = _bisect_pack_views(model, context, plan, call.state, binding, pins, True)
    if output == BISECT_PUBLIC_FIT_TRANSFORM:
        return distances
    if output == BISECT_PUBLIC_FIT_PREDICT:
        return _attr(model, "labels_")
    return model


def _bisect_hold(model: PythonObject, binding: PythonObject, context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state while cluster_centers_,
    _tree_centers and tree_nodes_ are still its views; else the fields
    imported ONCE into a new state (`xcluster_member_state`: the old door's
    reads of the three fields, with their refusals), kept, and the three
    fields re-pointed to its views."""
    var fields = py_fields(model)
    var centers = py_get(fields, PythonObject("cluster_centers_"), PythonObject(None))
    var views: List[Int] = [_xc_field_address(centers),
        _xc_field_address(py_get(fields, PythonObject("_tree_centers"), PythonObject(None))),
        _xc_field_address(py_get(fields, PythonObject("tree_nodes_"), PythonObject(None)))]
    var held = member_held_view(model, binding, context, views, List[Float64]())
    if held.published:
        return held^
    var pins = PythonObject(None)
    var plan = _xc_public_plan(model, binding, context, _KIND_BISECT, False, pins)
    # A query reads n_clusters (the centers' rows) only; the other words are NEW's admissible defaults.
    var clusters = Int(py=centers.shape[0]) if centers is not None else 1
    var params: List[Float64] = [Float64(_KIND_BISECT), Float64(clusters), 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    plan.params = params^
    var state = xcluster_member_state(model, fields, context, PythonObject(None), plan)
    var owner = _bisect_pack_views(model, context, plan, state, binding, pins, False)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def bisect_public_query(model: PythonObject, binding: PythonObject, source: PythonObject, query: Int,
    context: PythonObject, admitted: Bool) raises -> PythonObject:
    """`BisectingKMeans.predict` (int32 labels by the tree descent),
    `transform` (float32 distances to the leaf centers) or `score` (minus the
    inertia, a Python float), RUN by the held member state. The old door's
    fitted check and X admission first (`admitted`: X is the public
    lifecycle's admitted float32 snapshot, no second scan)."""
    var mods = NativeModules()
    _ = _xc_fitted(mods, model, "cluster_centers_")
    var x = _xc_input(mods, model, source, context, admitted)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var held = _bisect_hold(model, binding, context)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
    var destination = PythonObject(None)
    var operation = MEMBER_OP_PREDICT
    if query == BISECT_PUBLIC_SCORE:
        operation = MEMBER_OP_SCORE
    elif query == BISECT_PUBLIC_TRANSFORM:
        operation = MEMBER_OP_TRANSFORM
        var fields = py_fields(model)
        var k = Int(py=py_get(fields, PythonObject("cluster_centers_")).shape[0])
        destination = family_array(Python.tuple(n, k), "<f4", context)
        call.dst = MemberMatrix(Int(py=classical_address(destination)), n, k)
    else:
        destination = family_array(Python.tuple(n), "<i4", context)
        call.dst = MemberMatrix(Int(py=classical_address(destination)), n, 1, MEMBER_I32)
    var py = Python()
    with GILReleased(py):
        _ = member_call(held.plan.member, operation, call)
    # In-flight queries pin the held owner (its state, resident centers and pins) and the admitted words.
    _ = held.keeper
    _ = x
    if query == BISECT_PUBLIC_SCORE:
        return PythonObject(call.value)
    return destination


# ---------------------------------------------------------------- MeanShift
def _meanshift_pack_views(model: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    binding: PythonObject, pins: PythonObject, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner and point
    cluster_centers_ at a view of its centers block (frozen on an image that
    keeps the centers resident, as the old door froze it at its first
    resident query); `fit`: also labels_ (a view), bandwidth_, n_iter_ and
    n_features_in_, in `meanshift_fit`'s order. Returns the owner."""
    var call = MemberCall(plan.route, state)
    var centers_address = 0
    var k = 0
    var d = 0
    var labels_address = 0
    var n = 0
    var bandwidth = Float64(0)
    var iterations = 0
    try:
        _xc_export(plan, call, MEMBER_BLOCK_FAMILY)
        centers_address = call.dst.data
        k = call.dst.rows
        d = call.dst.cols
        if fit:
            _xc_export(plan, call, MEMBER_BLOCK_FAMILY + 1)
            labels_address = call.dst.data
            n = call.dst.cols
            _xc_export(plan, call, MEMBER_BLOCK_SCALARS)
            var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
            bandwidth = scalars[0]
            iterations = Int(scalars[1])
    except error:
        member_free(plan, call)
        raise error^
    # THE BLOCK LIST: cluster_centers_ -> FAMILY (predict reads it): a view, compared. labels_ -> FAMILY + 1: a
    # view no query reads, not compared. bandwidth_, n_iter_, n_features_in_: copied attributes.
    var views: List[Int] = [centers_address]
    var owner = member_held_view_keep(model, binding, context, pins, plan, state, views^, List[Float64]())
    var frozen = (plan.route.flags & VARIANTS_CAP_RESIDENT) != 0
    _set(model, "cluster_centers_", member_family_view(owner, centers_address, k, d, "<f4", frozen, context))
    if fit:
        _set(model, "labels_", member_family_view(owner, labels_address, n, 0, "<i4", False, context))
        _set(model, "bandwidth_", PythonObject(bandwidth))
        _set(model, "n_iter_", PythonObject(iterations))
        _set(model, "n_features_in_", PythonObject(d))
    return owner


def meanshift_public_fit(model: PythonObject, binding: PythonObject, source: PythonObject, predict: Bool,
    context: PythonObject) raises -> PythonObject:
    """`MeanShift.fit(X)` (the model) or `fit_predict` (`predict`: the
    labels_ view). UNPACK in `meanshift_fit_stage`'s order and words (X,
    seeds admitted by name with their width check, bandwidth, cluster_all,
    max_iter, bin_seeding, min_bin_freq); the seeds LENT to the fit by
    pointer (MEMBER_SEEDS_LENT: no copy into the words); a NEW member state
    fitted with the GIL released; PACK as views."""
    var x = _f32(source, "X", context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var seeds = PythonObject(None)
    var n_seeds = 0
    var seeds_field = _attr(model, "seeds")
    if seeds_field is not None:
        seeds = _f32(seeds_field, "seeds", context)
        meanshift_seed_features(Int(py=seeds.shape[1]), d)
        n_seeds = Int(py=seeds.shape[0])
    var bw = Float64(0.0)
    var bandwidth = _attr(model, "bandwidth")
    if bandwidth is not None:
        bw = Float64(py=_float(bandwidth))
        if meanshift_bandwidth_refused(bw):
            raise Error("bandwidth needs to be greater than zero or None, got "
                        + String(py=py_call(native_loaded_module("builtins").format, PythonObject(bw),
                                            PythonObject("f"))))
    var cluster_all = _truthy(_attr(model, "cluster_all"))
    var max_iter = Int(py=_int(_attr(model, "max_iter")))
    var bin_seeding = _truthy(_attr(model, "bin_seeding"))
    var min_bin_freq = Int(py=_int(_attr(model, "min_bin_freq")))
    var pins = PythonObject(None)
    var plan = _xc_public_plan(model, binding, context, _KIND_MEANSHIFT, True, pins)
    var words: List[Float64] = [Float64(_KIND_MEANSHIFT), bw, 1.0 if cluster_all else 0.0, Float64(max_iter),
        1.0 if bin_seeding else 0.0, Float64(min_bin_freq)]
    plan.params = words^
    var call = member_new(plan)
    var py = Python()
    try:
        call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
        call.flags = MEMBER_SEEDS_LENT
        if n_seeds > 0:
            call.y = MemberMatrix(Int(py=classical_address(seeds)), n_seeds, d)
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        raise error^
    # The borrowed X and seeds stay alive through the fit above.
    _ = x
    _ = seeds
    _ = _meanshift_pack_views(model, context, plan, call.state, binding, pins, True)
    if predict:
        return _attr(model, "labels_")
    return model


def meanshift_public_predict(model: PythonObject, binding: PythonObject, source: PythonObject, context: PythonObject,
    admitted: Bool) raises -> PythonObject:
    """`MeanShift.predict(X)`: the old door's fitted check and X admission,
    then the held member state (one record read, one address compare; a
    replaced or loaded cluster_centers_ is imported ONCE and re-pointed) and
    one member predict (the resident centers on a GPU image, minted once per
    fitted state)."""
    var mods = NativeModules()
    _ = _xc_fitted(mods, model, "cluster_centers_")
    var x = _xc_input(mods, model, source, context, admitted)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var fields = py_fields(model)
    var views: List[Int] = [_xc_field_address(py_get(fields, PythonObject("cluster_centers_"), PythonObject(None)))]
    var held = member_held_view(model, binding, context, views, List[Float64]())
    if not held.published:
        var pins = PythonObject(None)
        var plan = _xc_public_plan(model, binding, context, _KIND_MEANSHIFT, True, pins)
        # A query reads the centers only; the words are NEW's admissible defaults.
        var params: List[Float64] = [Float64(_KIND_MEANSHIFT), 0.0, 1.0, 1.0, 0.0, 1.0]
        plan.params = params^
        var state = xcluster_member_state(model, fields, context, PythonObject(None), plan)
        held.keeper = _meanshift_pack_views(model, context, plan, state, binding, pins, False)
        held.plan = plan^
        held.state = state
        held.published = True
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
    var destination = family_array(Python.tuple(n), "<i4", context)
    call.dst = MemberMatrix(Int(py=classical_address(destination)), n, 1, MEMBER_I32)
    var py = Python()
    with GILReleased(py):
        _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    _ = held.keeper
    _ = x
    return destination


# ---------------------------------------------------------------- AffinityPropagation
def _affinity_pack_views(model: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    binding: PythonObject, pins: PythonObject, fit: Bool, precomputed: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner and point
    cluster_centers_ (not for a precomputed fit, as `affinity_fit`) at a view
    of its centers block (frozen on an image that keeps the centers
    resident); `fit`: first cluster_centers_indices_, labels_,
    affinity_matrix_, message_diag_ (views), n_iter_ and n_features_in_, in
    `affinity_fit`'s order. Returns the owner."""
    var call = MemberCall(plan.route, state)
    var centers_address = 0
    var k = 0
    var d = 0
    var exemplars_address = 0
    var m = 0
    var labels_address = 0
    var n = 0
    var matrix_address = 0
    var messages_address = 0
    var message_count = 0
    var iterations = 0
    try:
        _xc_export(plan, call, MEMBER_BLOCK_FAMILY)
        centers_address = call.dst.data
        k = call.dst.rows
        d = call.dst.cols
        if fit:
            _xc_export(plan, call, MEMBER_BLOCK_FAMILY + 5)
            exemplars_address = call.dst.data
            m = call.dst.cols
            _xc_export(plan, call, MEMBER_BLOCK_FAMILY + 1)
            labels_address = call.dst.data
            n = call.dst.cols
            _xc_export(plan, call, MEMBER_BLOCK_FAMILY + 6)
            matrix_address = call.dst.data
            _xc_export(plan, call, MEMBER_BLOCK_FAMILY + 7)
            messages_address = call.dst.data
            message_count = call.dst.cols
            _xc_export(plan, call, MEMBER_BLOCK_SCALARS)
            iterations = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)[0])
    except error:
        member_free(plan, call)
        raise error^
    # THE BLOCK LIST: cluster_centers_ -> FAMILY (predict reads it): a view, compared (-1: a precomputed fit
    # publishes none). Every other array is a view no query reads, not compared; n_iter_, n_features_in_ copied.
    var views: List[Int] = [-1 if precomputed else centers_address]
    var owner = member_held_view_keep(model, binding, context, pins, plan, state, views^, List[Float64]())
    if fit:
        _set(model, "cluster_centers_indices_", member_family_view(owner, exemplars_address, m, 0, "<i4", False,
            context))
        _set(model, "labels_", member_family_view(owner, labels_address, n, 0, "<i4", False, context))
        _set(model, "affinity_matrix_", member_family_view(owner, matrix_address, n, n, "<f4", False, context))
        _set(model, "message_diag_", member_family_view(owner, messages_address, message_count, 0, "<f4", False,
            context))
        _set(model, "n_iter_", PythonObject(iterations))
        _set(model, "n_features_in_", PythonObject(n if precomputed else d))
    if not precomputed:
        var frozen = (plan.route.flags & VARIANTS_CAP_RESIDENT) != 0
        _set(model, "cluster_centers_", member_family_view(owner, centers_address, k, d, "<f4", frozen, context))
    return owner


def affinity_public_fit(model: PythonObject, binding: PythonObject, source: PythonObject, predict: Bool,
    context: PythonObject) raises -> PythonObject:
    """`AffinityPropagation.fit(X)` (the model) or `fit_predict` (`predict`:
    the labels_ view). UNPACK in `affinity_fit_stage`'s order and words
    (affinity, damping, the two iteration counts, X, the square similarity
    check, preference with its one-per-sample check, max_iter,
    convergence_iter, random_state, damping again); a per-sample preference
    LENT by pointer (MEMBER_PREF_LENT: no copy into the words); a NEW member
    state fitted with the GIL released; PACK as views."""
    var affinity = _attr(model, "affinity")
    if not _one_of(affinity, "euclidean", "precomputed"):
        raise Error("affinity must be 'euclidean' or 'precomputed', got " + family_repr(affinity))
    var damping_field = _attr(model, "damping")
    if affinity_damping_refused(Float64(py=_float(damping_field))):
        raise Error("damping must be in [0.5, 1), got " + family_str(damping_field))
    affinity_iterations_positive(Int(py=_int(_attr(model, "max_iter"))))
    affinity_iterations_positive(Int(py=_int(_attr(model, "convergence_iter"))))
    var x = _f32(source, "X", context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var precomputed = _eq(affinity, PythonObject("precomputed"))
    affinity_similarity_square(precomputed, n, d)
    var per_sample = AffinityPreferencePlan()
    var mode = 0
    var scalar = Float64(0.0)
    var preference = _attr(model, "preference")
    if preference is not None:
        var b = builtin_types()
        if family_isinstance(preference, Python.tuple(b[].t_int, b[].t_float)):
            mode = 1
            scalar = Float64(py=_float(preference))
        else:
            per_sample = affinity_preference_prepare(preference, context)
            affinity_preference_rows(per_sample.count, n)
            mode = 2
    var max_iter = Int(py=_int(_attr(model, "max_iter")))
    var convergence = Int(py=_int(_attr(model, "convergence_iter")))
    var seed = _seed(_attr(model, "random_state"))
    var damping = Float64(py=_float(damping_field))
    var pins = PythonObject(None)
    var plan = _xc_public_plan(model, binding, context, _KIND_AFFINITY, True, pins)
    var words: List[Float64] = [Float64(_KIND_AFFINITY), damping, Float64(max_iter), Float64(convergence),
        bitcast[DType.float64](Int64(seed)), Float64(mode), scalar]
    if precomputed or mode == 2:
        # The precomputed flag word and a zero data count: the preference words are lent, never copied in.
        words.append(1.0 if precomputed else 0.0)
        words.append(0.0)
    plan.params = words^
    var span = per_sample.span()
    var call = member_new(plan)
    var py = Python()
    try:
        call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
        if mode == 2:
            call.flags = MEMBER_PREF_LENT
            call.y = MemberMatrix(span.address if span.count > 0 else 0, 1 if span.count > 0 else 0, span.count)
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        raise error^
    # The borrowed X and preference words stay alive through the fit above.
    _ = x
    _ = per_sample^
    _ = _affinity_pack_views(model, context, plan, call.state, binding, pins, True, precomputed)
    if predict:
        return _attr(model, "labels_")
    return model


def affinity_public_predict(model: PythonObject, binding: PythonObject, source: PythonObject, context: PythonObject,
    admitted: Bool) raises -> PythonObject:
    """`AffinityPropagation.predict(X)`: the old door's reads in its order
    (labels_ fitted, the current affinity parameter's precomputed refusal,
    X, then the exemplar rows: none found -> every label -1, no entry), then
    the held member state (one record read, one address compare; a replaced
    or loaded cluster_centers_ is imported ONCE and re-pointed) and one
    member predict."""
    var mods = NativeModules()
    var b = builtin_types()
    _ = _xc_fitted(mods, model, "labels_")
    var affinity = native_fitted_get(mods, model, "affinity")
    if py_type(affinity) is b[].t_str and String(affinity) == "precomputed":
        raise Error("Predict method is not supported when affinity='precomputed'.")
    var x = _xc_input(mods, model, source, context, admitted)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var centers = native_fitted_get(mods, model, "cluster_centers_")
    var destination = family_array(Python.tuple(n), "<i4", context)
    if Int(py=centers.shape[0]) == 0:
        admitted_fill[DType.int32](FAMILY_I32P(unsafe_from_address=Int(py=classical_address(destination))), n,
            Int32(-1))
        return destination
    var views: List[Int] = [_xc_field_address(centers)]
    var held = member_held_view(model, binding, context, views, List[Float64]())
    if not held.published:
        var pins = PythonObject(None)
        var plan = _xc_public_plan(model, binding, context, _KIND_AFFINITY, True, pins)
        # A query reads the centers only; the words are NEW's admissible defaults (not precomputed).
        var params: List[Float64] = [Float64(_KIND_AFFINITY), 0.5, 1.0, 1.0, 0.0, 0.0, 0.0]
        plan.params = params^
        var fields = py_fields(model)
        var state = xcluster_member_state(model, fields, context, PythonObject(None), plan)
        held.keeper = _affinity_pack_views(model, context, plan, state, binding, pins, False, False)
        held.plan = plan^
        held.state = state
        held.published = True
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
    call.dst = MemberMatrix(Int(py=classical_address(destination)), n, 1, MEMBER_I32)
    var py = Python()
    with GILReleased(py):
        _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    _ = held.keeper
    _ = x
    _ = centers
    return destination
