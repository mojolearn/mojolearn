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

MiniBatchKMeans (lane typed-core-L4 wave 4f; kind 0) the same way: fit /
fit_predict / fit_transform (`minibatch_public_fit`, the auxiliary words
lent), partial_fit (`minibatch_public_partial_fit`, MEMBER_OP_PARTIAL_FIT,
the stream state kept on the model as before), and the centers queries of
both classes through one hold (`_centers_hold`, no class test).

The plan (member entry, route) is resolved on the estimator's first fit and
reused from the held owner after it. Bindings: the public lifecycle's
x_cluster binding (`_mojolearn_x_cluster` or its host image).
"""
from std.memory import bitcast
from std.python import Python, PythonObject
from bindings.image_identity_pack import image_identity_words_of, image_identity_mode_of
from std.python._cpython import GILReleased
from bindings.classical_arrays_door import classical_address, classical_is_array
from bindings.cluster_fit_public_native_unpack import _attr, _int, _float, _eq, _one_of, _seed, _set, _f32, _weights
from bindings.cluster_public_native_unpack import _xc_fitted, _xc_input
from bindings.family_common_pack import family_array
from bindings.family_common_unpack import family_repr
from bindings.kmeans_variants_boundary_door import variants_span
from bindings.member_family_view_pack import member_family_view
from bindings.member_held_owner_unpack import MemberHeldOwner
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, MEMBER_HELD_NO_ARRAY, member_held_key, member_held_object_keep,
    member_held_view_identify, member_held_object_view, member_held_object_extra,
)
from bindings.member_held_owner_unpack import member_held_type_ready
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
from core.kmeans_variants_api import VARIANTS_CAP_RESIDENT, VARIANTS_CAP_DEVSCAN
from bindings.p3nc_fitted_freeze_unpack import fitted_freeze, fitted_is_freezable, fitted_frozen_slot, fitted_frozen_any
from bindings.admitted_family_door import admit_family
from bindings.kmeans_variants_boundary_door import VariantsAuxiliaryPins
from bindings.cluster_fit_public_native_unpack import _init_array, _attr_or_none
from bindings.family_common_unpack import family_is_str
from bindings.family_common_pack import family_call
from cluster.cluster_fit_door_run import (
    minibatch_auto_n_init, minibatch_partial_batch, minibatch_partial_init_size, minibatch_seed_high,
    minibatch_seed_low,
)
from core.member_abi import MEMBER_OP_PARTIAL_FIT
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_TRANSFORM, MEMBER_OP_SCORE, MEMBER_OP_EXPORT,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_I32, MEMBER_SEEDS_LENT, MEMBER_PREF_LENT,
)
from core.member_families import MEMBER_FAMILY_XCLUSTER
from bindings.member_xcluster_boundary_door import _variants_route_bound, xcluster_member_state, _gmm_plain_state
from bindings.mixture_public_native_unpack import (
    _bgmm_connection, _get, _x_finite, bgmm_fit_stage, BgmmEntryFit, gmm_ext_fit_stage,
)
from bindings.svm_keys_unpack import svm_keys
from mixture.mixture_door_run import MIX_GMM
from bindings.mixture_public_native_unpack import (
    _any_f32, _check_mode, _gmm_connection, gmm_default_refuse_options, gmm_fit_settings, gmm_fit_random_state,
)
from bindings.boundary_read_door import read_bool
from bindings.family_raw_attr_unpack import family_raw_has
# Lane typed-core-L4 wave 5b: GaussianMixture.sample's adapter (`gmm_default_public_sample`).
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from bindings.family_common_unpack import family_is_int
from bindings.py_balanced import py_item
from bindings.neural_descriptor_pyapi_door import neural_descriptor_entry
from bindings.mode_answer_door import fast_answers_compiled_code
from core.mode_answer import MODE_FAMILY_MIXTURE
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU, device_vendor_code
from core.member_families import MEMBER_FAMILY_MIXTURE
from core.cluster_member_words import member_words_append_text
from core.member_abi import MEMBER_F64, MEMBER_IMPORT_DONE, MEMBER_OP_IMPORT
from core.mixture_native_api import (
    MIXTURE_NATIVE_MODE, MIXTURE_NATIVE_CAPABILITIES, MIXTURE_NATIVE_COUNT, MIXTURE_CAP_FIT_PREDICT,
)
from bindings.member_family_view_pack import member_family_view_shape
from bindings.py_balanced import py_setattr
from core.entry_table import EntryRef, entry_ref_word
from core.bgmm_native_api import BGMM_NATIVE_COUNT
from core.member_abi import MEMBER_OP_PREDICT_PROBA, MEMBER_OP_SCORE_SAMPLES
from core.member_abi import MemberRef, MEMBER_OP_CAPABILITIES
from core.member_families import MEMBER_OPERATION_COUNT
from mixture.mixture_member import mixture_member_v2
from mixture.mixture_door_run import mixture_by_type_shape

comptime _KIND_BISECT = 1
comptime _KIND_MEANSHIFT = 2
comptime _KIND_AFFINITY = 4
comptime BISECT_PUBLIC_FIT = 0
comptime BISECT_PUBLIC_FIT_PREDICT = 1
comptime BISECT_PUBLIC_FIT_TRANSFORM = 2
comptime BISECT_PUBLIC_PREDICT = 0
comptime BISECT_PUBLIC_TRANSFORM = 1
comptime BISECT_PUBLIC_SCORE = 2
# `_CentersMixin.predict` (MiniBatchKMeans: the nearest center), lane typed-core-L4 wave 4f.
comptime CENTERS_PUBLIC_PREDICT = 3
comptime _KIND_MINIBATCH = 0
# What `_minibatch_pack_views` publishes: a fit's attributes, a partial step's, or (an import) cluster_centers_ only.
comptime _MB_PACK_FIT = 0
comptime _MB_PACK_PARTIAL = 1
comptime _MB_PACK_IMPORT = 2


def _held_keep_or_free(model: PythonObject, plan_key: PythonObject, context: PythonObject, pins: PythonObject,
    plan: MemberPlan, state: Int, var words: List[Float64]) raises -> PythonObject:
    """`member_held_object_keep` of a NEW `state` (obligation 4 of bindings/member_held_view_door.mojo THE SAFETY
    RULES; wave 7 round 3, lane R3-CLU): the keep's only raise before it allocates the owner is its type refusal
    (the owner type is not loaded): the state is then still the caller's and is freed here, never leaked; any
    later raise is the owner's to free."""
    try:
        return member_held_object_keep(model, plan_key, context, pins, plan, state, words^)
    except error:
        if not member_held_type_ready():
            var call = MemberCall(plan.route, state)
            member_free(plan, call)
        raise error^


def _xc_public_plan(model: PythonObject, binding: PythonObject, context: PythonObject, kind: Int, centroid: Bool,
    mut pins: PythonObject, mixture: Bool = False) raises -> MemberPlan:
    """The member plan of this estimator's x_cluster binding: the held one
    (a refit or an import resolves nothing again), else resolved ONCE here
    (`_variants_route_bound`: the variants entry, mode, vendor and capability
    word; `centroid`: also the centroid-fit entry; `mixture`: also the typed
    BGMM entry -> `route.third`, as `_bgmm_admit`; then the member entry).
    `pins`: what keeps the images loaded."""
    var prior = member_held_route_plan(model, binding, context)
    if prior.published:
        pins = prior.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins
        var moved = MemberPlan()
        swap(moved, prior.plan)  # moved out of the view: no second copy (SHR-B)
        return moved^
    var owner = MemberOwner()
    _variants_route_bound(binding, owner, centroid)
    if mixture:
        var connection = _bgmm_connection(binding)
        owner.plan.route.third = EntryRef(connection.driver.entry,
            entry_ref_word(owner.plan.route.mode, owner.plan.route.vendor, BGMM_NATIVE_COUNT))
        owner.plan.route.has_third = True
        owner.pins = Python.tuple(owner.pins[0], owner.pins[1], connection.provider)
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


def _xc_query_freeze(model: PythonObject, plan: MemberPlan, d: Int, context: PythonObject) raises:
    """THE FIRST RESIDENT CENTERS QUERY (lane FZ, wave 6): before a query the member answers from its resident
    copy of the centers (x_cluster/xcluster_member.mojo `_centers_query`, minted at the first such query on an
    image with VARIANTS_CAP_RESIDENT), the published cluster_centers_ (the held state's view) is made read-only,
    so no in-place write can leave that copy stale. The old door's point and rule (f2ed0dbf1e
    bindings/cluster_public_native_unpack.mojo:145-166 `centers_resident`: `fitted_freeze` of an exact mojolearn
    Array, before the upload, at the first centers query, only for centers as wide as X); never at fit, so a write
    between fit and the first query reaches the copy, as before. Host images: nothing. A later query: one flag
    read."""
    if (plan.route.flags & VARIANTS_CAP_RESIDENT) == 0:
        return
    var centers = py_get(py_fields(model), PythonObject("cluster_centers_"), PythonObject(None))
    if centers is None or Int(py=centers.shape[1]) != d:
        return
    # Only an exact mojolearn Array is freezable (the old `fitted_freeze`); its flag is the native slot read by
    # identity, never `bool()` of a stored object, and a caller's ndarray has no `_readonly` (lane TFIX3-B).
    if not fitted_is_freezable(centers, context) or fitted_frozen_slot(centers):
        return
    _ = fitted_freeze(centers, context)


def _xc_prior_readonly(model: PythonObject, name: String, fit: Bool, context: PythonObject) raises -> Bool:
    """The read-only flag a hold-miss re-point keeps (wave 7 leftovers; lane R2-SAVE's rule, c54203e38c /
    337ed7f0cd): True when `fit` is False and the field `name` it replaces is a mojolearn Array marked read-only
    (an unpickled model whose resident centers query froze cluster_centers_ before the pickle holds a read-only
    Array, which the old queries read as it was on every route). A fit publishes writable views. One field read
    per miss; a hit reads nothing."""
    if fit:
        return False
    var prior = py_get(py_fields(model), PythonObject(name), PythonObject(None))
    return classical_is_array(prior, context) and fitted_frozen_any(prior)  # slot by identity (TFIX3-B)


def _bisect_pack_views(model: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    binding: PythonObject, pins: PythonObject, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record
    write) and point cluster_centers_, _tree_centers and tree_nodes_ at views
    of its blocks; `fit`: also labels_, inertia_ and n_features_in_, in
    `bisect_fit`'s order. cluster_centers_ is published writable; the first
    query that takes the resident copy freezes it (`_xc_query_freeze`, the old
    door's point). Returns the owner."""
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
    # THE OBJECT KEY (wave 6, audit lane A4; bindings/member_held_view_door.mojo): the three compared arrays keyed
    # on their data address AND the identity of the published view.
    var owner = _held_keep_or_free(model, binding, context, pins, plan, state, List[Float64]())
    # writable: frozen by the first resident centers query (`_xc_query_freeze`), as the old door (lane FZ); an
    # import re-point keeps each replaced field's read-only flag (`_xc_prior_readonly`)
    var centers = member_family_view(owner, centers_address, k, d, "<f4",
        _xc_prior_readonly(model, "cluster_centers_", fit, context), context)
    var tree =member_family_view(owner, tree_address, m, d, "<f4",
        _xc_prior_readonly(model, "_tree_centers", fit, context), context)
    var nodes = member_family_view(owner, nodes_address, m, 3, "<i4",
        _xc_prior_readonly(model, "tree_nodes_", fit, context), context)
    _set(model, "cluster_centers_", centers)
    _set(model, "_tree_centers", tree)
    _set(model, "tree_nodes_", nodes)
    # The key: cluster_centers_; the extras: _tree_centers, tree_nodes_ (only the tree descent compares them,
    # `_centers_hold`; wave 6 lane ANB).
    var keys = List[Int](capacity=2)
    member_held_key(keys, centers, centers_address)
    var extras = List[Int](capacity=4)
    member_held_key(extras, tree, tree_address)
    member_held_key(extras, nodes, nodes_address)
    member_held_view_identify(owner, keys, extras)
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
    # max_iter is narrowed after tol is read, as `bisect_fit_stage` did (a non-float tol is refused before an
    # int too large for a machine word; lane TFIX2-NEIGH: wave 4e narrowed it here first)
    var max_iter_field = _int(_attr(model, "max_iter"))
    var seed = _seed(_attr(model, "random_state"))
    var largest_cluster = _eq(strategy, PythonObject("largest_cluster"))
    var w = PythonObject(None)
    if sample_weight is not None:
        w = _weights(sample_weight, n, context)
    var tolerance = Float64(py=_float(_attr(model, "tol")))
    var max_iter = Int(py=max_iter_field)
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
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x
        _ = w
        _ = pins
        _ = distances
        member_free(plan, call)
        raise error^
    # The borrowed X and weights stay alive through the fit above.
    _ = x
    _ = w
    _ = _bisect_pack_views(model, context, plan, call.state, binding, pins, True)
    if output == BISECT_PUBLIC_FIT_TRANSFORM:
        # the fit's transform read the resident copy it minted (`_fit_done`): the old fit_transform's transform
        # query froze cluster_centers_ in this same call
        _xc_query_freeze(model, plan, d, context)
        return distances
    if output == BISECT_PUBLIC_FIT_PREDICT:
        return _attr(model, "labels_")
    return model


def _centers_hold(model: PythonObject, binding: PythonObject, context: PythonObject,
    tree_predict: Bool) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD shared by the centers estimators' queries
    (MiniBatchKMeans predict / transform / score, BisectingKMeans predict /
    transform / score; lane typed-core-L4 wave 4f): the held state while
    cluster_centers_ is still its view (and, for the tree descent, _tree_centers
    and tree_nodes_ its two extra keys: a state without the tree has none, so
    the descent never runs on it; wave 6 lane ANB); else the fields imported ONCE into a new state, kept, and
    re-pointed to its views. The import is the BisectingKMeans tree state
    (kind 1, `xcluster_member_state`: the old door's reads of the three
    fields, with their refusals) when both tree fields are there or the
    query is the tree descent (`tree_predict`: a missing tree is refused
    there, as before, and never answered by a centers-only state); else a
    centers state (kind 0, the old `_CentersMixin` door's one read of
    cluster_centers_), so a BisectingKMeans' transform and score do not need
    the tree, as the old door did not."""
    var fields = py_fields(model)
    var centers = py_get(fields, PythonObject("cluster_centers_"), PythonObject(None))
    # THE OBJECT KEY (wave 6 lane ANB; the form of the ALS fix 554ac55be8): the key is cluster_centers_ alone,
    # (address, identity), the one field transform, score and the centers predict read; a state that holds the
    # tree (a BisectingKMeans fit or tree import) carries _tree_centers and tree_nodes_ as its two EXTRA keys
    # (`_bisect_pack_views`), which only the tree descent compares (`member_held_object_extra`). Before, every
    # query compared all three (a MiniBatchKMeans state as (-1, None)), so a transform could only be answered by
    # a state that imported the tree. A hit: transform / score / the centers predict compare one pair (were three),
    # the tree descent one pair plus the two extras (the same three pairs).
    var keys = List[Int](capacity=2)
    member_held_key(keys, centers, _xc_field_address(centers))
    var hit = member_held_object_view(model, binding, context, keys, List[Float64]())
    if hit.published and not tree_predict:
        return hit^
    # The tree fields are read only by the tree descent's extra compare and by a miss (which state to import):
    # a transform / score / centers predict hit reads cluster_centers_ alone, as the old door did (wave 7 round
    # 1, lane R1-CLU: two field reads and two address reads per call were made before the hit and not used).
    var tree = py_get(fields, PythonObject("_tree_centers"), PythonObject(None))
    var nodes = py_get(fields, PythonObject("tree_nodes_"), PythonObject(None))
    var tree_address = _xc_field_address(tree)
    var nodes_address = _xc_field_address(nodes)
    var has_tree = tree_address >= 0 and nodes_address >= 0
    if hit.published:
        if (member_held_object_extra(hit, 0, tree, tree_address)
                and member_held_object_extra(hit, 1, nodes, nodes_address)):
            return hit^
    var held = MemberHeldView()
    var kind = _KIND_BISECT if (has_tree or tree_predict) else _KIND_MINIBATCH
    var pins = PythonObject(None)
    # A query reads n_clusters (the centers' rows) only; the other words are NEW's admissible defaults.
    var clusters = Int(py=centers.shape[0]) if centers is not None else 1
    var state = 0
    if kind == _KIND_BISECT and not tree_predict:
        # wave 6 lane ANB: transform / score of a model with both tree fields import the tree when it can be
        # read (one state then serves the tree descent too, as before); when the tree cannot be admitted (a
        # non-C tree_nodes_, a _tree_centers that is not 2-D: refused before, where the old transform read only
        # cluster_centers_), a centers state as for a model without the tree. The tree import refused before
        # touching anything; a cluster_centers_ refusal recurs, in the same words, from the centers import.
        var tree_plan = _xc_public_plan(model, binding, context, _KIND_BISECT, False, pins)
        var tree_params: List[Float64] = [Float64(_KIND_BISECT), Float64(clusters), 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
        tree_plan.params = tree_params^
        try:
            state = xcluster_member_state(model, fields, context, PythonObject(None), tree_plan, False)
        except:
            kind = _KIND_MINIBATCH
        if kind == _KIND_BISECT:
            held.keeper = _bisect_pack_views(model, context, tree_plan, state, binding, pins, False)
            held.plan = tree_plan^
            held.state = state
            held.published = True
            return held^
        pins = PythonObject(None)
    var plan = _xc_public_plan(model, binding, context, kind, False, pins)
    if kind == _KIND_BISECT:
        var params: List[Float64] = [Float64(_KIND_BISECT), Float64(clusters), 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
        plan.params = params^
    else:
        var params: List[Float64] = [Float64(_KIND_MINIBATCH), Float64(clusters), 0.0, 1.0, 1.0, 0.0, 0.0, 1.0,
            -1.0, 0.0, 0.0]
        plan.params = params^
    state = xcluster_member_state(model, fields, context, PythonObject(None), plan, False)
    var owner: PythonObject
    if kind == _KIND_BISECT:
        owner = _bisect_pack_views(model, context, plan, state, binding, pins, False)
    else:
        owner = _minibatch_pack_views(model, context, plan, state, binding, pins, _MB_PACK_IMPORT)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def bisect_public_query(model: PythonObject, binding: PythonObject, source: PythonObject, query: Int,
    context: PythonObject, admitted: Bool) raises -> PythonObject:
    """`BisectingKMeans.predict` (int32 labels by the tree descent,
    BISECT_PUBLIC_PREDICT) and the centers queries of both centers estimators
    (`_CentersMixin.predict` of MiniBatchKMeans, `transform`: float32
    distances to the (leaf) centers, `score`: minus the inertia, a Python
    float), RUN by the held member state: no class test, the hold tells the
    states apart. The old door's fitted check and X admission first
    (`admitted`: X is the public lifecycle's admitted float32 snapshot, no
    second scan)."""
    var mods = NativeModules()
    _ = _xc_fitted(mods, model, "cluster_centers_")
    var x = _xc_input(mods, model, source, context, admitted)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var held = _centers_hold(model, binding, context, query == BISECT_PUBLIC_PREDICT)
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
    if operation != MEMBER_OP_PREDICT or held.plan.kind != _KIND_BISECT:
        # a centers query (not the tree descent, which reads no resident copy): the old door's freeze point
        _xc_query_freeze(model, held.plan, d, context)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, operation, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x
        _ = held.keeper
        _ = destination
        raise released_error^
    # In-flight queries pin the held owner (its state, resident centers and pins) and the admitted words.
    _ = held.keeper
    _ = x
    if query == BISECT_PUBLIC_SCORE:
        return PythonObject(call.value)
    return destination


# ---------------------------------------------------------------- MiniBatchKMeans
def _minibatch_pack_views(model: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    binding: PythonObject, pins: PythonObject, mode: Int) raises -> PythonObject:
    """PACK AS VIEWS (lane typed-core-L4 wave 4f): hand `state` to the
    estimator's held owner (one record write) and point cluster_centers_ at a
    view of its centers block (writable; frozen by the first query that takes
    the resident copy, `_xc_query_freeze`, as the old door froze it).
    `_MB_PACK_FIT`: also counts_ and labels_ (views), inertia_, n_steps_,
    n_iter_, fit_loop_ and n_features_in_ in `minibatch_fit`'s order;
    `_MB_PACK_PARTIAL`: counts_, labels_, inertia_, _partial_state, n_steps_
    (the previous + 1) and n_features_in_ in `minibatch_partial_fit`'s order;
    `_MB_PACK_IMPORT`: cluster_centers_ only. Returns the owner."""
    var call = MemberCall(plan.route, state)
    var centers_address = 0
    var k = 0
    var d = 0
    var counts_address = 0
    var m = 0
    var labels_address = 0
    var n = 0
    var inertia = Float64(0)
    var steps = 0
    var iterations = 0
    var step0 = Float64(0)
    var step1 = Float64(0)
    var step2 = Float64(0)
    try:
        _xc_export(plan, call, MEMBER_BLOCK_FAMILY)
        centers_address = call.dst.data
        k = call.dst.rows
        d = call.dst.cols
        if mode != _MB_PACK_IMPORT:
            _xc_export(plan, call, MEMBER_BLOCK_FAMILY + 4)
            counts_address = call.dst.data
            m = call.dst.cols
            _xc_export(plan, call, MEMBER_BLOCK_FAMILY + 1)
            labels_address = call.dst.data
            n = call.dst.cols
            _xc_export(plan, call, MEMBER_BLOCK_SCALARS)
            var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
            inertia = scalars[0]
            steps = Int(scalars[1])
            iterations = Int(scalars[2])
            # The step block (x_cluster/xcluster_member.mojo FAMILY + 45): fit [loop steps, loop ms]; a partial
            # step [stream high word, low word, steps since the last reassignment].
            _xc_export(plan, call, MEMBER_BLOCK_FAMILY + 45)
            var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
            step0 = words[0]
            step1 = words[1]
            if mode == _MB_PACK_PARTIAL:
                step2 = words[2]
    except error:
        member_free(plan, call)
        raise error^
    # THE BLOCK LIST: cluster_centers_ -> FAMILY (predict, transform and score read it): a view, compared (the
    # state has no tree extras, so a tree descent never hits it: `_centers_hold`). counts_ -> FAMILY + 4 and
    # labels_ -> FAMILY + 1: views no query reads, not compared (partial_fit reads counts_ from the field, as the
    # old door did). The scalars and the step words: copied attributes no query reads.
    # THE OBJECT KEY (wave 6, audit lane A4; one pair since wave 6 lane ANB): cluster_centers_ on (address,
    # identity of the published view).
    var owner = _held_keep_or_free(model, binding, context, pins, plan, state, List[Float64]())
    # writable: frozen by the first resident centers query (`_xc_query_freeze`), as the old door (lane FZ); an
    # import re-point keeps the replaced field's read-only flag (`_xc_prior_readonly`)
    var centers = member_family_view(owner, centers_address, k, d, "<f4",
        _xc_prior_readonly(model, "cluster_centers_", mode != _MB_PACK_IMPORT, context), context)
    _set(model, "cluster_centers_", centers)
    # wave 6 lane ANB: cluster_centers_ alone (no tree extras: a tree descent never hits this state; `_centers_hold`).
    var keys = List[Int](capacity=2)
    member_held_key(keys, centers, centers_address)
    member_held_view_identify(owner, keys, List[Int]())
    if mode == _MB_PACK_IMPORT:
        return owner
    _set(model, "counts_", member_family_view(owner, counts_address, m, 0, "<f4", False, context))
    _set(model, "labels_", member_family_view(owner, labels_address, n, 0, "<i4", False, context))
    _set(model, "inertia_", PythonObject(inertia))
    if mode == _MB_PACK_FIT:
        _set(model, "n_steps_", PythonObject(steps))
        _set(model, "n_iter_", PythonObject(iterations))
        # `fit_loop_` (lane ab-loop-mode): (mini-batch steps, step loop milliseconds); not saved in the archive.
        _set(model, "fit_loop_", Python.tuple(PythonObject(Int(step0)), PythonObject(step1)))
    else:
        _set(model, "_partial_state", Python.tuple(Python.tuple(PythonObject(Int(step0)), PythonObject(Int(step1))),
            PythonObject(Int(step2))))
        var before = family_call(native_loaded_module("builtins").getattr, model, PythonObject("n_steps_"),
                             PythonObject(0))
        _set(model, "n_steps_", family_call(native_loaded_module("operator").add, before, PythonObject(1)))
    _set(model, "n_features_in_", PythonObject(d))
    return owner


def minibatch_public_fit(model: PythonObject, binding: PythonObject, source: PythonObject, sample_weight: PythonObject,
    output: Int, context: PythonObject) raises -> PythonObject:
    """`MiniBatchKMeans.fit(X, sample_weight)` (`output` BISECT_PUBLIC_FIT:
    the model), `fit_predict` (the labels_ view) or `fit_transform` (the
    fitted rows' distances to the centers, written by the fit call: no
    second admission of X). UNPACK in `minibatch_fit_stage`'s order and words
    (the plan first: its capabilities decide who refuses a non-finite X, as
    the old door connected first; X, n_clusters, sample_weight, init,
    n_init, max_no_improvement, max_iter, batch_size, init_size,
    random_state, the auxiliary words, tol, reassignment_ratio); the
    auxiliary words (explicit starting centers, then the weights; a single
    part borrowed) LENT to the fit (MEMBER_SEEDS_LENT: no copy into the
    words); a NEW member state fitted with the GIL released; PACK as views."""
    var pins = PythonObject(None)
    var plan = _xc_public_plan(model, binding, context, _KIND_MINIBATCH, False, pins)
    var x: PythonObject
    if (plan.route.flags & VARIANTS_CAP_DEVSCAN) != 0:
        x = admit_family(source, 2, "X", context).array
    else:
        x = _f32(source, "X", context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var k = Int(py=_int(_attr(model, "n_clusters")))
    cluster_rows_cover(k, n)
    var weights = _weights(sample_weight, n, context)
    var has_weights = weights is not None
    var init = _attr(model, "init")
    var init_arr = PythonObject(None)
    var has_init = False
    var init_random = False
    if family_is_str(init):
        if not _one_of(init, "k-means++", "random"):
            raise Error("init must be 'k-means++', 'random' or an array, got " + family_repr(init))
        init_random = _eq(init, PythonObject("random"))
    else:
        init_arr = _init_array(init, k, d, context)
        has_init = True
    var n_init_field = _attr(model, "n_init")
    var n_init: Int
    if _eq(n_init_field, PythonObject("auto")):
        n_init = minibatch_auto_n_init(has_init, init_random)
    else:
        n_init = Int(py=_int(n_init_field))
    cluster_n_init_positive(n_init)
    var mni_field = _attr(model, "max_no_improvement")
    var mni = PythonObject(-1) if mni_field is None else _int(mni_field)
    var max_iter = _int(_attr(model, "max_iter"))
    var batch_size = _int(_attr(model, "batch_size"))
    var init_size_field = _attr(model, "init_size")
    var init_size = PythonObject(0) if init_size_field is None else _int(init_size_field)
    var seed = _seed(_attr(model, "random_state"))
    var parts: List[PythonObject] = [init_arr, weights]
    var auxiliary = VariantsAuxiliaryPins(parts, context)
    var tolerance = Float64(py=_float(_attr(model, "tol")))
    var ratio = Float64(py=_float(_attr(model, "reassignment_ratio")))
    # Word [2]: 2 explicit starting centers (lent in the auxiliary words), 1 'random', 0 'k-means++'.
    var init_word = 2.0 if has_init else (1.0 if init_random else 0.0)
    var words: List[Float64] = [Float64(_KIND_MINIBATCH), Float64(k), init_word, Float64(n_init),
        Float64(Int(py=max_iter)), tolerance, bitcast[DType.float64](Int64(seed)), Float64(Int(py=batch_size)),
        Float64(Int(py=mni)), Float64(Int(py=init_size)), ratio]
    plan.params = words^
    var distances = PythonObject(None)
    if output == BISECT_PUBLIC_FIT_TRANSFORM:
        distances = family_array(Python.tuple(n, k), "<f4", context)
    var weight_span = variants_span(weights)
    var aux = auxiliary.plan.span()
    var call = member_new(plan)
    var py = Python()
    try:
        call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
        if has_weights:
            call.weights = MemberMatrix(weight_span.address, n, 1)
        if aux.count > 0:
            call.y = MemberMatrix(aux.address, 1, aux.count)
        call.flags = MEMBER_SEEDS_LENT
        if output == BISECT_PUBLIC_FIT_TRANSFORM:
            call.dst = MemberMatrix(Int(py=classical_address(distances)), n, k)
            call.fit_output = MEMBER_OP_TRANSFORM
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = pins
        _ = x
        _ = weights
        _ = init_arr
        _ = auxiliary
        _ = distances
        member_free(plan, call)
        raise error^
    # The borrowed X, weights, starting centers and auxiliary words stay alive through the fit above.
    _ = x
    _ = weights
    _ = init_arr
    _ = len(auxiliary.owners)
    _ = _minibatch_pack_views(model, context, plan, call.state, binding, pins, _MB_PACK_FIT)
    if output == BISECT_PUBLIC_FIT_TRANSFORM:
        # the fit's transform read the resident copy it minted (`_fit_done`): the old fit_transform's transform
        # query froze cluster_centers_ in this same call
        _xc_query_freeze(model, plan, d, context)
        return distances
    if output == BISECT_PUBLIC_FIT_PREDICT:
        return _attr(model, "labels_")
    return model


def minibatch_public_partial_fit(model: PythonObject, binding: PythonObject, source: PythonObject,
    sample_weight: PythonObject, context: PythonObject) raises -> PythonObject:
    """`MiniBatchKMeans.partial_fit(X, sample_weight)`: one step on all of
    X; the random stream and the reassignment counter carry over on the
    model. UNPACK is the old door's `minibatch_partial_stage`, read for read
    (the stream state a first step, or the first step after `fit`, starts
    from is written to the model between the reads, where the Python method
    wrote it; the auxiliary words are the first step's starting centers or
    the model's current cluster_centers_ and counts_, then the weights, laid
    out as before). The plan is the held one (the old door connected per
    call); a NEW member state takes the step (MEMBER_OP_PARTIAL_FIT, the
    auxiliary words LENT, nine step words) with the GIL released; PACK as
    views (the old door copied centers, counts and labels into new arrays)."""
    var x = _f32(source, "X", context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var k = Int(py=_int(_attr(model, "n_clusters")))
    var first = _attr_or_none(model, "cluster_centers_") is None
    if not first and not Bool(py=family_call(native_loaded_module("builtins").hasattr, model,
                                         PythonObject("_partial_state"))):
        # a model from fit(): continue from its centers and counts, as sklearn
        var n0 = minibatch_partial_batch(Int(py=_int(_attr(model, "batch_size"))), n)
        _set(model, "_partial_batch", PythonObject(n0))
        _set(model, "_partial_init", Python.tuple(PythonObject(0), PythonObject(0)))
        var seed0 = _seed(_attr(model, "random_state"))
        _set(model, "_partial_state",
             Python.tuple(Python.tuple(PythonObject(minibatch_seed_high(seed0)),
                                       PythonObject(minibatch_seed_low(seed0))), PythonObject(0)))
    if not first:
        var fitted = _attr(model, "n_features_in_")
        if _truthy(family_call(native_loaded_module("operator").ne, PythonObject(d), fitted)):
            raise Error("X has " + String(d) + " features, MiniBatchKMeans was fitted with " + family_str(fitted))
    var parts = List[PythonObject]()
    var mode = PythonObject(0)
    var init_size = PythonObject(0)
    var batch = PythonObject(0)
    var state0 = PythonObject(0)
    var state1 = PythonObject(0)
    var since = PythonObject(0)
    if first:
        cluster_rows_cover(k, n)
        var batch_eff = minibatch_partial_batch(Int(py=_int(_attr(model, "batch_size"))), n)
        var size_field = _attr(model, "init_size")
        var explicit = size_field is not None
        var size = minibatch_partial_init_size(explicit, Int(py=_int(size_field)) if explicit else 0,
                                               batch_eff, k, n)
        var init = _attr(model, "init")
        var code: Int
        if family_is_str(init):
            if not _one_of(init, "k-means++", "random"):
                raise Error("init must be 'k-means++', 'random' or an array, got " + family_repr(init))
            code = 0 if _eq(init, PythonObject("k-means++")) else 1
        else:
            parts.append(_init_array(init, k, d, context))
            code = 2
        var seed = _seed(_attr(model, "random_state"))
        state0 = PythonObject(minibatch_seed_high(seed))
        state1 = PythonObject(minibatch_seed_low(seed))
        since = PythonObject(0)
        mode = PythonObject(code)
        init_size = PythonObject(size)
        batch = PythonObject(batch_eff)
        _set(model, "_partial_batch", batch)
        _set(model, "_partial_init", Python.tuple(mode, init_size))
        _set(model, "n_steps_", PythonObject(0))
    else:
        var pinit = _attr(model, "_partial_init")
        mode = pinit[0]
        init_size = pinit[1]
        batch = _attr(model, "_partial_batch")
        var pstate = _attr(model, "_partial_state")
        var stream = pstate[0]
        since = pstate[1]
        state0 = stream[0]
        state1 = stream[1]
        parts.append(_attr(model, "cluster_centers_"))
        parts.append(_attr(model, "counts_"))
    parts.append(_weights(sample_weight, n, context))
    # Builtin int admission keeps the old order; native narrowing remains after the auxiliary and float reads.
    var init_mode_word = _int(mode)
    var init_size_word = _int(init_size)
    var batch_word = _int(batch)
    var since_word = _int(since)
    var hi_word = _int(state0)
    var lo_word = _int(state1)
    var auxiliary = VariantsAuxiliaryPins(parts, context)
    var ratio = Float64(py=_float(_attr(model, "reassignment_ratio")))
    var step: List[Float64] = [1.0 if first else 0.0, Float64(Int(py=init_mode_word)), Float64(Int(py=init_size_word)),
        Float64(Int(py=batch_word)), Float64(Int(py=since_word)), Float64(Int(py=hi_word)), Float64(Int(py=lo_word)),
        1.0 if sample_weight is not None else 0.0, ratio]
    var pins = PythonObject(None)
    var plan = _xc_public_plan(model, binding, context, _KIND_MINIBATCH, False, pins)
    # A step reads n_clusters (word [1]) only; the other words are NEW's admissible defaults.
    var words: List[Float64] = [Float64(_KIND_MINIBATCH), Float64(k), 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0]
    plan.params = words^
    var aux = auxiliary.plan.span()
    var call = member_new(plan)
    var py = Python()
    try:
        call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
        if aux.count > 0:
            call.y = MemberMatrix(aux.address, 1, aux.count)
        call.params = Int(step.unsafe_ptr())
        call.param_count = len(step)
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_PARTIAL_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x
        _ = auxiliary
        _ = pins
        member_free(plan, call)
        raise error^
    # The borrowed X, auxiliary words, their arrays and the step words stay alive through the step above.
    _ = x
    _ = len(parts)
    _ = len(auxiliary.owners)
    _ = len(step)
    _ = _minibatch_pack_views(model, context, plan, call.state, binding, pins, _MB_PACK_PARTIAL)
    return model


# ---------------------------------------------------------------- MeanShift
def _meanshift_pack_views(model: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    binding: PythonObject, pins: PythonObject, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner and point
    cluster_centers_ at a view of its centers block (writable; frozen by the
    first resident predict, `_xc_query_freeze`, as the old door froze it);
    `fit`: also labels_ (a view), bandwidth_, n_iter_ and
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
    # THE OBJECT KEY (wave 6, audit lane A4): cluster_centers_ on (address, identity of the published view).
    var owner = _held_keep_or_free(model, binding, context, pins, plan, state, List[Float64]())
    # writable: frozen by the first resident predict (`_xc_query_freeze`), as the old door (lane FZ); an import
    # re-point keeps the replaced field's read-only flag (`_xc_prior_readonly`)
    var centers = member_family_view(owner, centers_address, k, d, "<f4",
        _xc_prior_readonly(model, "cluster_centers_", fit, context), context)
    _set(model, "cluster_centers_", centers)
    var keys = List[Int](capacity=2)
    member_held_key(keys, centers, centers_address)
    member_held_view_identify(owner, keys, List[Int]())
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
    # Both integers narrowed after both are read, as `meanshift_fit_stage` did (lane TFIX2-NEIGH)
    var max_iter_field = _int(_attr(model, "max_iter"))
    var bin_seeding = _truthy(_attr(model, "bin_seeding"))
    var min_bin_freq_field = _int(_attr(model, "min_bin_freq"))
    var max_iter = Int(py=max_iter_field)
    var min_bin_freq = Int(py=min_bin_freq_field)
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
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x
        _ = seeds
        _ = pins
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
    var centers = py_get(fields, PythonObject("cluster_centers_"), PythonObject(None))
    var keys = List[Int](capacity=2)
    member_held_key(keys, centers, _xc_field_address(centers))
    var held = member_held_object_view(model, binding, context, keys, List[Float64]())
    if not held.published:
        var pins = PythonObject(None)
        var plan = _xc_public_plan(model, binding, context, _KIND_MEANSHIFT, True, pins)
        # A query reads the centers only; the words are NEW's admissible defaults.
        var params: List[Float64] = [Float64(_KIND_MEANSHIFT), 0.0, 1.0, 1.0, 0.0, 1.0]
        plan.params = params^
        var state = xcluster_member_state(model, fields, context, PythonObject(None), plan, False)
        held.keeper = _meanshift_pack_views(model, context, plan, state, binding, pins, False)
        held.plan = plan^
        held.state = state
        held.published = True
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
    var destination = family_array(Python.tuple(n), "<i4", context)
    call.dst = MemberMatrix(Int(py=classical_address(destination)), n, 1, MEMBER_I32)
    _xc_query_freeze(model, held.plan, d, context)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x
        _ = held.keeper
        _ = destination
        raise released_error^
    _ = held.keeper
    _ = x
    return destination


# ---------------------------------------------------------------- AffinityPropagation
def _affinity_pack_views(model: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    binding: PythonObject, pins: PythonObject, fit: Bool, precomputed: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner and point
    cluster_centers_ (not for a precomputed fit, as `affinity_fit`) at a view
    of its centers block (writable; frozen by the first resident predict,
    `_xc_query_freeze`, as the old door froze it); `fit`: first cluster_centers_indices_, labels_,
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
    # THE BLOCK LIST: cluster_centers_ -> FAMILY (predict reads it): a view, compared. A precomputed fit
    # publishes none: its view word is MEMBER_HELD_NO_ARRAY, never a data address and never the -1 that
    # `_xc_field_address` answers for an absent or unreadable field, so no field can hit that state (a
    # predict after `affinity` was set back imports what the field holds, or refuses as the import does).
    # Every other array is a view no query reads, not compared; n_iter_, n_features_in_ copied.
    # THE OBJECT KEY (wave 6, audit lane A4): cluster_centers_ on (address, identity of the published view),
    # identified after its publication below; a precomputed fit keeps (MEMBER_HELD_NO_ARRAY, None).
    var owner = _held_keep_or_free(model, binding, context, pins, plan, state, List[Float64]())
    if fit:
        _set(model, "cluster_centers_indices_", member_family_view(owner, exemplars_address, m, 0, "<i4", False,
            context))
        _set(model, "labels_", member_family_view(owner, labels_address, n, 0, "<i4", False, context))
        _set(model, "affinity_matrix_", member_family_view(owner, matrix_address, n, n, "<f4", False, context))
        _set(model, "message_diag_", member_family_view(owner, messages_address, message_count, 0, "<f4", False,
            context))
        _set(model, "n_iter_", PythonObject(iterations))
        _set(model, "n_features_in_", PythonObject(n if precomputed else d))
    var centers = PythonObject(None)
    if not precomputed:
        # writable: frozen by the first resident predict (`_xc_query_freeze`), as the old door (lane FZ); an import
        # re-point keeps the replaced field's read-only flag (`_xc_prior_readonly`)
        centers = member_family_view(owner, centers_address, k, d, "<f4",
            _xc_prior_readonly(model, "cluster_centers_", fit, context), context)
        _set(model, "cluster_centers_", centers)
    var keys = List[Int](capacity=2)
    member_held_key(keys, centers, MEMBER_HELD_NO_ARRAY if precomputed else centers_address)
    member_held_view_identify(owner, keys, List[Int]())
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
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x
        _ = pins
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
    var keys = List[Int](capacity=2)
    member_held_key(keys, centers, _xc_field_address(centers))
    var held = member_held_object_view(model, binding, context, keys, List[Float64]())
    if not held.published:
        var pins = PythonObject(None)
        var plan = _xc_public_plan(model, binding, context, _KIND_AFFINITY, True, pins)
        # A query reads the centers only; the words are NEW's admissible defaults (not precomputed).
        var params: List[Float64] = [Float64(_KIND_AFFINITY), 0.5, 1.0, 1.0, 0.0, 0.0, 0.0]
        plan.params = params^
        var fields = py_fields(model)
        var state = xcluster_member_state(model, fields, context, PythonObject(None), plan, False)
        held.keeper = _affinity_pack_views(model, context, plan, state, binding, pins, False, False)
        held.plan = plan^
        held.state = state
        held.published = True
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
    call.dst = MemberMatrix(Int(py=classical_address(destination)), n, 1, MEMBER_I32)
    _xc_query_freeze(model, held.plan, d, context)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x
        _ = centers
        _ = destination
        _ = held.keeper
        raise released_error^
    _ = held.keeper
    _ = x
    _ = centers
    return destination


# ---------------------------------------------------------------- BayesianGaussianMixture
# Lane typed-core-L4 wave 4g: BayesianGaussianMixture as an ADAPTER over the x_cluster member (kind 5, the same
# ENTRY_BGMM fit and ENTRY_BGMM_SCORE queries of the estimator's x_cluster binding, `route.third`).
comptime _KIND_BGMM = 5
comptime _BGMM_BLOCK = MEMBER_BLOCK_FAMILY + 8
comptime _BGMM_SCORE_WORDS = MEMBER_BLOCK_FAMILY + 46
comptime _BGMM_WARM = MEMBER_BLOCK_FAMILY + 47
comptime BGMM_PUBLIC_PREDICT = 0
comptime BGMM_PUBLIC_PREDICT_PROBA = 1
comptime BGMM_PUBLIC_SCORE_SAMPLES = 2
comptime BGMM_PUBLIC_SCORE = 3


def _bgmm_view(owner: PythonObject, plan: MemberPlan, mut call: MemberCall, block: Int, var shape: List[Int],
    context: PythonObject) raises -> PythonObject:
    """A view of the state's EXPORT `block` under `shape` (rank 1 to 3)."""
    _xc_export(plan, call, block)
    return member_family_view_shape(owner, call.dst.data, shape, "<f4", False, context)


def _bgmm_pack_views(model: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    binding: PythonObject, pins: PythonObject, key: PythonObject, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record
    write); `fit`: every attribute `_bgmm_fit` published, the same names,
    shapes, dtypes and order, as views of the state's blocks (the old door
    copied each entry block into an owned Array); else (an import) the four
    blocks the queries read are re-pointed: means_, _full_pchol, _log_consts
    and _score_words. THE BLOCK LIST (compared): means_ (k), _full_pchol,
    _log_consts, _score_words (the words the score entry reads)."""
    var call = MemberCall(plan.route, state)
    var means_address = 0
    var k = 0
    var d = 0
    var pchol_address = 0
    var consts_address = 0
    var words_address = 0
    var words_count = 0
    try:
        _xc_export(plan, call, _BGMM_BLOCK + 1)
        means_address = call.dst.data
        k = call.dst.rows
        d = call.dst.cols
        _xc_export(plan, call, _BGMM_BLOCK + 3)
        pchol_address = call.dst.data
        _xc_export(plan, call, _BGMM_BLOCK + 8)
        consts_address = call.dst.data
        _xc_export(plan, call, _BGMM_SCORE_WORDS)
        words_address = call.dst.data
        words_count = call.dst.cols
    except error:
        member_free(plan, call)
        raise error^
    # THE OBJECT KEY (wave 6, audit lane A4; bindings/member_held_view_door.mojo): the four compared arrays keyed
    # on their data address AND the identity of the published view.
    var owner = _held_keep_or_free(model, binding, context, pins, plan, state, List[Float64]())
    var means = member_family_view(owner, means_address, k, d, "<f4", False, context)
    var pchol = member_family_view_shape(owner, pchol_address, [k, d, d], "<f4", False, context)
    var consts = member_family_view(owner, consts_address, k, 0, "<f4", False, context)
    var words = member_family_view(owner, words_address, words_count, 0, "<f4", False, context)
    var keys = List[Int](capacity=8)
    member_held_key(keys, means, means_address)
    member_held_key(keys, pchol, pchol_address)
    member_held_key(keys, consts, consts_address)
    member_held_key(keys, words, words_address)
    member_held_view_identify(owner, keys, List[Int]())
    if not fit:
        _set(model, "means_", means)
        _set(model, "_full_pchol", pchol)
        _set(model, "_log_consts", consts)
        _set(model, "_score_words", words)
        return owner
    var ct = Int(plan.params[2])
    var process = plan.params[4] != 0.0
    py_setattr(model, "weights_", _bgmm_view(owner, plan, call, _BGMM_BLOCK + 0, [k], context))
    py_setattr(model, "means_", means)
    py_setattr(model, "_full_pchol", pchol)
    py_setattr(model, "covariances_", _bgmm_view(owner, plan, call, _BGMM_BLOCK + 13,
        mixture_by_type_shape(ct, k, d), context))
    py_setattr(model, "precisions_cholesky_", _bgmm_view(owner, plan, call, _BGMM_BLOCK + 14,
        mixture_by_type_shape(ct, k, d), context))
    var wc0 = _bgmm_view(owner, plan, call, _BGMM_BLOCK + 4, [k], context)
    if process:
        py_setattr(model, "weight_concentration_",
            Python.tuple(wc0, _bgmm_view(owner, plan, call, _BGMM_BLOCK + 5, [k], context)))
    else:
        py_setattr(model, "weight_concentration_", wc0)
    py_setattr(model, "mean_precision_", _bgmm_view(owner, plan, call, _BGMM_BLOCK + 6, [k], context))
    if ct == 1:
        _xc_export(plan, call, _BGMM_BLOCK + 7)
        py_setattr(model, "degrees_of_freedom_",
            PythonObject(Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=call.dst.data)[0])))
    else:
        py_setattr(model, "degrees_of_freedom_", _bgmm_view(owner, plan, call, _BGMM_BLOCK + 7, [k], context))
    py_setattr(model, "_log_consts", consts)
    py_setattr(model, "_score_words", words)
    py_setattr(model, "mean_prior_", _bgmm_view(owner, plan, call, _BGMM_BLOCK + 9, [d], context))
    if ct == 2:
        py_setattr(model, "covariance_prior_", _bgmm_view(owner, plan, call, _BGMM_BLOCK + 15, [d], context))
    elif ct == 3:
        _xc_export(plan, call, _BGMM_BLOCK + 15)
        py_setattr(model, "covariance_prior_",
            PythonObject(Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=call.dst.data)[0])))
    else:
        py_setattr(model, "covariance_prior_", _bgmm_view(owner, plan, call, _BGMM_BLOCK + 15, [d, d], context))
    _xc_export(plan, call, MEMBER_BLOCK_SCALARS)
    var s = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    py_setattr(model, "lower_bound_", PythonObject(s[0]))
    py_setattr(model, "n_iter_", PythonObject(Int(s[1])))
    py_setattr(model, "converged_", PythonObject(s[2] != 0.0))
    _xc_export(plan, call, _BGMM_WARM)
    var warm = member_family_view(owner, call.dst.data, call.dst.rows * call.dst.cols, 0, "<f4", False, context)
    py_setattr(model, "_warm", Python.tuple(key, warm))
    py_setattr(model, "weight_concentration_prior_", PythonObject(s[3]))
    py_setattr(model, "mean_precision_prior_", PythonObject(s[4]))
    py_setattr(model, "degrees_of_freedom_prior_", PythonObject(s[5]))
    py_setattr(model, "n_features_in_", PythonObject(d))
    return owner


def bgmm_public_fit(model: PythonObject, binding: PythonObject, source: PythonObject, predict: Bool,
    context: PythonObject) raises -> PythonObject:
    """`BayesianGaussianMixture.fit(X)` (the model) and `fit_predict(X)`
    (the int32 labels, written by the fit call into a fresh array, as the
    old door copied the entry's labels). UNPACK is the old door's
    `bgmm_fit_stage` itself (every read and refusal in its order; the
    priors and warm state laid out once by `_aux`), LENT to a NEW member
    state (MEMBER_SEEDS_LENT: call.y the auxiliary words, call.params the
    eight fit words; no copy, no re-check), fitted with the GIL released,
    PACK as views."""
    var stage = bgmm_fit_stage(model, source, context)
    var pins = PythonObject(None)
    var plan = _xc_public_plan(model, binding, context, _KIND_BGMM, False, pins, True)
    var labels = PythonObject(None)
    if predict:
        labels = family_array(Python.tuple(stage.n), "<i4", context)
    var state = _mixture_lent_fit(plan, stage, labels)
    _ = _bgmm_pack_views(model, context, plan, state, binding, pins, stage.key, True)
    _ = stage^
    if predict:
        return labels
    return model


def _mixture_lent_fit(mut plan: MemberPlan, mut stage: BgmmEntryFit, labels: PythonObject) raises -> Int:
    """NEW + FIT of a kind-5 state on an unpacked fit (`bgmm_fit_stage` or
    `gmm_ext_fit_stage`): the 13 scalar words into `plan.params`, the stage's
    auxiliary words LENT (MEMBER_SEEDS_LENT: call.y, no copy, no re-check)
    with the eight fit words in call.params, the GIL released; `labels` (an
    int32 (n,) Array, or None): the fit's labels written into it. Returns
    the fitted state (the caller hands it to an owner)."""
    var words: List[Float64] = [Float64(_KIND_BGMM), Float64(stage.k), Float64(stage.ct), Float64(stage.init_code),
        1.0 if stage.process else 0.0, stage.prior_weight, stage.prior_mean_precision, stage.prior_freedom,
        stage.reg_covar, stage.tol, Float64(stage.max_iter), Float64(stage.n_init),
        bitcast[DType.float64](Int64(stage.seed))]
    plan.params = words^
    var fit_words: List[Float64] = [1.0 if stage.mean_prior else 0.0, Float64(stage.cov_mode),
        1.0 if stage.warm else 0.0, stage.lower, 1.0 if stage.plain else 0.0, Float64(stage.flag_w),
        Float64(stage.flag_m), Float64(stage.flag_p)]
    var call = member_new(plan)
    var py = Python()
    try:
        call.x = MemberMatrix(Int(py=classical_address(stage.x)), stage.n, stage.d)
        if len(stage.aux) > 0:
            call.y = MemberMatrix(Int(stage.aux.unsafe_ptr()), 1, len(stage.aux))
        call.params = Int(fit_words.unsafe_ptr())
        call.param_count = len(fit_words)
        call.flags = MEMBER_SEEDS_LENT
        if labels is not None:
            call.dst = MemberMatrix(Int(py=classical_address(labels)), stage.n, 1, MEMBER_I32)
            call.fit_output = MEMBER_OP_PREDICT
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        raise error^
    # The borrowed X, the lent auxiliary and fit words and the labels stay alive through the fit above.
    _ = len(fit_words)
    _ = labels
    return call.state


def _bgmm_hold(model: PythonObject, binding: PythonObject, context: PythonObject,
    fields: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD for the BayesianGaussianMixture queries: the
    held state while means_, _full_pchol, _log_consts and _score_words are
    still its views; else those fields imported ONCE (`xcluster_member_state`
    kind 5: means_, _full_pchol, _log_consts and the six scalars, the score
    words laid out by the member as the fit laid them out) into a kept state
    and re-pointed to its views."""
    var means = py_get(fields, PythonObject("means_"), PythonObject(None))
    var pchol = py_get(fields, PythonObject("_full_pchol"), PythonObject(None))
    var consts = py_get(fields, PythonObject("_log_consts"), PythonObject(None))
    var words = py_get(fields, PythonObject("_score_words"), PythonObject(None))
    var keys = List[Int](capacity=8)
    member_held_key(keys, means, _xc_field_address(means))
    member_held_key(keys, pchol, _xc_field_address(pchol))
    member_held_key(keys, consts, _xc_field_address(consts))
    member_held_key(keys, words, _xc_field_address(words))
    var hit = member_held_object_view(model, binding, context, keys, List[Float64]())
    if hit.published:
        return hit^
    var held = MemberHeldView()
    var pins = PythonObject(None)
    var plan = _xc_public_plan(model, binding, context, _KIND_BGMM, False, pins, True)
    # A query reads n_components (the means' rows) only; the other words are NEW's admissible defaults.
    var k = Int(py=py_get(fields, PythonObject("means_")).shape[0])
    var params: List[Float64] = [Float64(_KIND_BGMM), Float64(k), 0.0, 0.0, 0.0, -1.0, -1.0, -1.0, 0.0, 0.0, 1.0,
        1.0, 0.0]
    plan.params = params^
    var state = xcluster_member_state(model, fields, context, PythonObject(None), plan, False)
    var owner = _bgmm_pack_views(model, context, plan, state, binding, pins, PythonObject(None), False)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def bgmm_public_query(model: PythonObject, binding: PythonObject, source: PythonObject, query: Int,
    context: PythonObject, admitted: Bool) raises -> PythonObject:
    """`BayesianGaussianMixture.predict` (int32 labels), `predict_proba`
    (float32 n x k), `score_samples` (float32 n) and `score` (a Python
    float), RUN by the held member state (ENTRY_BGMM_SCORE on the state's
    score words, the flags of the old door). The old door's reads first, in
    its order: the fitted check (means_), X (`admitted`: the public
    lifecycle's admitted snapshot, no second scan), its feature count
    against n_features_in_, then `_score_words`."""
    var fields = py_fields(model)
    var means = py_get(fields, PythonObject("means_"), PythonObject(None))
    if means is None:
        raise Error("RuntimeError: this " + String(py_type(model).__name__) + " is not fitted yet")
    var x = source if admitted else _x_finite(source, "X", context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var fitted = _get(model, "n_features_in_")
    if d != Int(py=fitted):
        raise Error("mojolearn: X has " + String(d) + " features, " + String(py_type(model).__name__)
                    + " was fitted with " + family_str(fitted))
    var k = Int(py=means.shape[0])
    if py_get(fields, PythonObject("_score_words"), PythonObject(None)) is None:
        raise Error("RuntimeError: this " + String(py_type(model).__name__) + " is not fitted yet")
    var held = _bgmm_hold(model, binding, context, fields)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
    var destination = PythonObject(None)
    var operation = MEMBER_OP_SCORE
    if query == BGMM_PUBLIC_PREDICT:
        operation = MEMBER_OP_PREDICT
        destination = family_array(Python.tuple(n), "<i4", context)
        call.dst = MemberMatrix(Int(py=classical_address(destination)), n, 1, MEMBER_I32)
    elif query == BGMM_PUBLIC_PREDICT_PROBA:
        operation = MEMBER_OP_PREDICT_PROBA
        destination = family_array(Python.tuple(n, k), "<f4", context)
        call.dst = MemberMatrix(Int(py=classical_address(destination)), n, k)
    elif query == BGMM_PUBLIC_SCORE_SAMPLES:
        operation = MEMBER_OP_SCORE_SAMPLES
        destination = family_array(Python.tuple(n), "<f4", context)
        call.dst = MemberMatrix(Int(py=classical_address(destination)), n, 1)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, operation, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = held.keeper
        _ = destination
        _ = x
        raise released_error^
    # In-flight queries pin the held owner (its state and pins) and the admitted words.
    _ = held.keeper
    _ = x
    if query == BGMM_PUBLIC_SCORE:
        return PythonObject(call.value)
    return destination


# ---------------------------------------------------------------- GaussianMixture, option parity
# Lane typed-core-L4 wave 4h: a GaussianMixture whose options need the option-parity fit (`_gmm_needs_ext`) is the
# same x_cluster member, kind 5 in plain mode (the same ENTRY_BGMM fit, plain words, and ENTRY_BGMM_SCORE queries of
# the estimator's x_cluster binding). Its fitted state stays under the `_ext` dictionary of the old door (key,
# pchol, consts, score_words, state, in that order); pchol, consts, score_words and state are views of the state's
# blocks, as are weights_, means_, covariances_, precisions_cholesky_ and log_det_chol_.
comptime GMM_EXT_SCORE_SAMPLES = 0
comptime GMM_EXT_PREDICT_PROBA = 1
comptime GMM_EXT_PREDICT = 2


def _gmm_ext_pack_views(model: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    binding: PythonObject, pins: PythonObject, key: PythonObject, ext: PythonObject, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record
    write); `fit`: every attribute the old `_gmm_ext_fit` published, the
    same names, shapes, dtypes and order (n_features_in_, weights_, means_,
    covariances_, precisions_cholesky_, log_det_chol_, n_iter_, converged_,
    lower_bound_, then `_ext` = {key, pchol, consts, score_words, state}),
    as views of the state's blocks (the old door copied each entry block
    into an owned Array and laid out the score and warm words in two more);
    else (an import of `ext`) means_ is re-pointed and `_ext` is replaced by
    a copy of `ext` whose pchol, consts and score_words are the new views.
    THE BLOCK LIST (compared): means_, pchol, consts, score_words."""
    var call = MemberCall(plan.route, state)
    var means_address = 0
    var k = 0
    var d = 0
    var pchol_address = 0
    var consts_address = 0
    var words_address = 0
    var words_count = 0
    try:
        _xc_export(plan, call, _BGMM_BLOCK + 1)
        means_address = call.dst.data
        k = call.dst.rows
        d = call.dst.cols
        _xc_export(plan, call, _BGMM_BLOCK + 3)
        pchol_address = call.dst.data
        _xc_export(plan, call, _BGMM_BLOCK + 8)
        consts_address = call.dst.data
        _xc_export(plan, call, _BGMM_SCORE_WORDS)
        words_address = call.dst.data
        words_count = call.dst.cols
    except error:
        member_free(plan, call)
        raise error^
    # THE OBJECT KEY (wave 6, audit lane A4; bindings/member_held_view_door.mojo): the four compared arrays keyed
    # on their data address AND the identity of the published view.
    var owner = _held_keep_or_free(model, binding, context, pins, plan, state, List[Float64]())
    var means = member_family_view(owner, means_address, k, d, "<f4", False, context)
    var pchol = member_family_view_shape(owner, pchol_address, [k, d, d], "<f4", False, context)
    var consts = member_family_view(owner, consts_address, k, 0, "<f4", False, context)
    var words = member_family_view(owner, words_address, words_count, 0, "<f4", False, context)
    var keys = List[Int](capacity=8)
    member_held_key(keys, means, means_address)
    member_held_key(keys, pchol, pchol_address)
    member_held_key(keys, consts, consts_address)
    member_held_key(keys, words, words_address)
    member_held_view_identify(owner, keys, List[Int]())
    var nk = svm_keys()
    if not fit:
        _set(model, "means_", means)
        # A copy of the imported dictionary (its key, warm state and any other entry kept), the three blocks re-pointed.
        var table = py_call(builtin_types()[].t_dict, ext)
        table[nk[].k_pchol] = pchol
        table[nk[].k_consts] = consts
        table[nk[].k_score_words] = words
        _set(model, "_ext", table)
        return owner
    var ct = Int(plan.params[2])
    py_setattr(model, "n_features_in_", PythonObject(d))
    py_setattr(model, "weights_", _bgmm_view(owner, plan, call, _BGMM_BLOCK + 0, [k], context))
    py_setattr(model, "means_", means)
    py_setattr(model, "covariances_", _bgmm_view(owner, plan, call, _BGMM_BLOCK + 13,
        mixture_by_type_shape(ct, k, d), context))
    py_setattr(model, "precisions_cholesky_", _bgmm_view(owner, plan, call, _BGMM_BLOCK + 14,
        mixture_by_type_shape(ct, k, d), context))
    py_setattr(model, "log_det_chol_", _bgmm_view(owner, plan, call, _BGMM_BLOCK + 12, [k], context))
    _xc_export(plan, call, MEMBER_BLOCK_SCALARS)
    var s = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    py_setattr(model, "n_iter_", PythonObject(Int(s[1])))
    py_setattr(model, "converged_", PythonObject(s[2] != 0.0))
    py_setattr(model, "lower_bound_", PythonObject(s[0]))
    var table = Python.dict()
    table[nk[].k_key] = key
    table[nk[].k_pchol] = pchol
    table[nk[].k_consts] = consts
    table[nk[].k_score_words] = words
    _xc_export(plan, call, _BGMM_WARM)
    table[nk[].k_state] = member_family_view(owner, call.dst.data, call.dst.rows * call.dst.cols, 0, "<f4", False,
        context)
    py_setattr(model, "_ext", table)
    return owner


def gmm_ext_public_fit(model: PythonObject, binding: PythonObject, source: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """`GaussianMixture.fit(X)` on the option-parity fit; returns the
    float32 X it read. UNPACK is the old door's `gmm_ext_fit_stage` itself
    (every read and refusal in its order; the warm state or the starts laid
    out once by `_aux`), LENT to a NEW kind-5 state in plain mode, fitted
    with the GIL released, PACK as views. The plan (member entry, the BGMM
    entry in route.third) is the held one after the estimator's first fit
    (the old door looked up the BGMM descriptor on every fit)."""
    var stage = gmm_ext_fit_stage(model, source, context)
    var pins = PythonObject(None)
    var plan = _xc_public_plan(model, binding, context, _KIND_BGMM, False, pins, True)
    var state = _mixture_lent_fit(plan, stage, PythonObject(None))
    _ = _gmm_ext_pack_views(model, context, plan, state, binding, pins, stage.key, PythonObject(None), True)
    var x = stage.x
    _ = stage^
    return x


def _gmm_ext_hold(model: PythonObject, binding: PythonObject, context: PythonObject, fields: PythonObject,
    ext: PythonObject, k: Int) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD for the option-parity queries: the held state
    while means_ and `_ext`'s pchol, consts and score_words are still its
    views; else imported ONCE (`_gmm_plain_state`: means_, pchol, consts and
    the three fitted scalars, the score words laid out by the member as the
    fit laid them out) into a kept state, and re-pointed to its views."""
    var nk = svm_keys()
    var means = py_get(fields, PythonObject("means_"), PythonObject(None))
    var pchol = py_get(ext, nk[].k_pchol, PythonObject(None))
    var consts = py_get(ext, nk[].k_consts, PythonObject(None))
    var words = py_get(ext, nk[].k_score_words, PythonObject(None))
    var keys = List[Int](capacity=8)
    member_held_key(keys, means, _xc_field_address(means))
    member_held_key(keys, pchol, _xc_field_address(pchol))
    member_held_key(keys, consts, _xc_field_address(consts))
    member_held_key(keys, words, _xc_field_address(words))
    var hit = member_held_object_view(model, binding, context, keys, List[Float64]())
    if hit.published:
        return hit^
    var held = MemberHeldView()
    var pins = PythonObject(None)
    var plan = _xc_public_plan(model, binding, context, _KIND_BGMM, False, pins, True)
    # A query reads n_components (the means' rows) only; the other words are NEW's admissible defaults.
    var params: List[Float64] = [Float64(_KIND_BGMM), Float64(k), 0.0, 0.0, 0.0, -1.0, -1.0, -1.0, 0.0, 0.0, 1.0,
        1.0, 0.0]
    plan.params = params^
    var state = _gmm_plain_state(model, context, plan, True)
    var owner = _gmm_ext_pack_views(model, context, plan, state, binding, pins, PythonObject(None), ext, False)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def _gmm_ext_run(model: PythonObject, binding: PythonObject, x: PythonObject, operation: Int,
    context: PythonObject, mut value: Float64) raises -> PythonObject:
    """One option-parity query on a checked float32 X, RUN by the held
    member state (ENTRY_BGMM_SCORE on the state's score words). The old
    `_gmm_ext_score`'s reads first, in its order: `_ext`, X's feature count
    against n_features_in_ (its message), means_, then `_ext`'s
    score_words. The old door ran the entry with flags 1 | 2 for every
    query and kept one block; the member runs each query's own flags (the
    same blocks; the unused exp and fold are not computed)."""
    var ext = _get(model, "_ext")
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var fitted = _get(model, "n_features_in_")
    if Bool(py=family_call(native_loaded_module("operator").ne, PythonObject(d), fitted)):
        raise Error(MIX_GMM + "X has " + String(d) + " features, the fit had " + family_str(fitted))
    var means = _get(model, "means_")
    var k = Int(py=means.shape[0])
    var nk = svm_keys()
    if py_get(ext, nk[].k_score_words, PythonObject(None)) is None:
        raise Error("RuntimeError: this GaussianMixture is not fitted yet")
    var fields = py_fields(model)
    var held = _gmm_ext_hold(model, binding, context, fields, ext, k)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
    var destination = PythonObject(None)
    if operation == MEMBER_OP_PREDICT:
        destination = family_array(Python.tuple(n), "<i4", context)
        call.dst = MemberMatrix(Int(py=classical_address(destination)), n, 1, MEMBER_I32)
    elif operation == MEMBER_OP_PREDICT_PROBA:
        destination = family_array(Python.tuple(n, k), "<f4", context)
        call.dst = MemberMatrix(Int(py=classical_address(destination)), n, k)
    elif operation == MEMBER_OP_SCORE_SAMPLES:
        destination = family_array(Python.tuple(n), "<f4", context)
        call.dst = MemberMatrix(Int(py=classical_address(destination)), n, 1)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, operation, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = held.keeper
        _ = destination
        raise released_error^
    # In-flight queries pin the held owner (its state and pins) and the admitted words.
    _ = held.keeper
    _ = x
    value = call.value
    return destination


def gmm_ext_public_query(model: PythonObject, binding: PythonObject, x: PythonObject, which: Int,
    context: PythonObject) raises -> PythonObject:
    """score_samples (GMM_EXT_SCORE_SAMPLES, float32 n), predict_proba
    (GMM_EXT_PREDICT_PROBA, float32 n x k) or predict (GMM_EXT_PREDICT,
    int32 n) of an option-parity fit, on the checked float32 X."""
    var value = 0.0
    var operation = MEMBER_OP_PREDICT
    if which == GMM_EXT_SCORE_SAMPLES:
        operation = MEMBER_OP_SCORE_SAMPLES
    elif which == GMM_EXT_PREDICT_PROBA:
        operation = MEMBER_OP_PREDICT_PROBA
    return _gmm_ext_run(model, binding, x, operation, context, value)


def gmm_ext_public_score(model: PythonObject, binding: PythonObject, x: PythonObject,
    context: PythonObject) raises -> Float64:
    """The mean log-likelihood of an option-parity fit on the checked
    float32 X (the binding's float-float fold of the rows over n)."""
    var value = 0.0
    _ = _gmm_ext_run(model, binding, x, MEMBER_OP_SCORE, context, value)
    return value


# ---------------------------------------------------------------- GaussianMixture, default
# Lane typed-core-L4 wave 4h: the default GaussianMixture fit (covariance_type='full', n_init=1, no warm start or
# starts) is an ADAPTER over the mixture member (mixture/mixture_member.mojo kind 0: the same `gmm_fit` and scoring
# entries of the estimator's mixture binding, GmmDriver). weights_, means_, covariances_, precisions_cholesky_ and
# log_det_chol_ are views of the state's blocks; the queries run on the held state (the old door's per-model operand
# record, `_GMM_OPERANDS_SLOT`, is gone with them).
# = mixture/mixture_member.mojo MIXTURE_SCORE_WORDS (a score call's family-local word: the three entry words).
comptime _GMM_SCORE_WORDS = MEMBER_BLOCK_FAMILY + 5
comptime GMM_DEFAULT_SCORE_SAMPLES = 0
comptime GMM_DEFAULT_PREDICT_PROBA = 1
comptime GMM_DEFAULT_PREDICT = 2


def _gmm_default_plan(model: PythonObject, binding: PythonObject, context: PythonObject,
    mut pins: PythonObject) raises -> MemberPlan:
    """The member plan of this estimator's mixture binding: the held one (a
    refit or an import resolves nothing again), else resolved ONCE here, as
    the meta-estimator's UNPACK resolves it
    (providers/python/member_mixture_boundary_door.mojo `mixture_member_admit`:
    the typed provider, its mode, the binding's vendor, the capability word;
    no resident store: the public calls read X on the host, as before)."""
    var prior = member_held_route_plan(model, binding, context)
    if prior.published and prior.plan.family == MEMBER_FAMILY_MIXTURE:
        pins = prior.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins
        var moved = MemberPlan()
        swap(moved, prior.plan)  # moved out of the view: no second copy (SHR-B)
        return moved^
    var connection = _gmm_connection(binding)
    var mode = connection.driver.metadata(MIXTURE_NATIVE_MODE)
    # Lane IDR (wave 6): `mixture_vendor` from the binding's identity record when it published one; else by name.
    var vendor_text = String()
    var image_mode = 0
    if not image_identity_words_of(binding, "mixture", vendor_text, image_mode):
        vendor_text = String(py_call(binding.mixture_vendor))
    var vendor = device_vendor_code(vendor_text)
    if vendor < 0:
        raise Error("ImportError: mojolearn: the mixture binding names no vendor")
    var owner = MemberOwner()
    owner.plan.route = DeviceRoute(DEVICE_CPU if vendor == 0 else DEVICE_GPU)
    owner.plan.route.mode = mode
    owner.plan.route.vendor = vendor
    owner.plan.route.entry = EntryRef(connection.driver.entry, entry_ref_word(mode, vendor, MIXTURE_NATIVE_COUNT))
    owner.plan.route.flags = connection.driver.metadata(MIXTURE_NATIVE_CAPABILITIES)
    owner.plan.family = MEMBER_FAMILY_MIXTURE
    owner.plan.kind = 0
    # The member entry is this door's own compiled `mixture_member_v2`, not the process table's (lane PYFIX-E,
    # 2026-12-05). The table for (mode, vendor 0) is published only by the fitting host image
    # `_mojolearn_mixture_host` (27e59a3845 removed the inference image's second publication, which aborted the
    # process), so a saved GaussianMixture loaded onto `_mojolearn_mixture_infer_host` alone found no member and
    # every score refused. The member is image-agnostic: it runs the work through `route.entry` (the binding's own
    # `mixture_native_api_v1` entry, set above) and keeps its states in the process-wide store
    # (`MojolearnMixtureMemberStoreV2`), which every compiled copy shares; the capability probe is the one
    # `member_resolve_family` made.
    owner.plan.member = MemberRef(EntryRef(mixture_member_v2, entry_ref_word(mode, vendor, MEMBER_OPERATION_COUNT)), 0)
    var probe = MemberCall(owner.plan.route)
    owner.plan.member.capabilities = member_call(owner.plan.member, MEMBER_OP_CAPABILITIES, probe)
    pins = Python.tuple(binding, connection.provider)
    return owner.plan.copy()


def _gmm_default_pack_views(model: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    binding: PythonObject, pins: PythonObject, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record
    write); `fit`: what the old `_gmm_default_fit` published, the same
    names, shapes, dtypes and order (n_features_in_, weights_, means_,
    covariances_, precisions_cholesky_, log_det_chol_, n_iter_, converged_,
    lower_bound_), the five arrays views of the state's blocks (the old door
    allocated them and the entry wrote into them: no copy either way); else
    (an import) the five arrays are re-pointed. THE BLOCK LIST (compared):
    weights_, means_, covariances_, precisions_cholesky_, log_det_chol_."""
    var call = MemberCall(plan.route, state)
    var addresses = List[Int](length=5, fill=0)
    var k = 0
    var d = 0
    try:
        for i in range(5):  # driver-loop: the five fitted blocks
            _xc_export(plan, call, MEMBER_BLOCK_FAMILY + i)
            addresses[i] = call.dst.data
            if i == 1:
                k = call.dst.rows
                d = call.dst.cols
    except error:
        member_free(plan, call)
        raise error^
    # THE OBJECT KEY (wave 6, audit lane A4; bindings/member_held_view_door.mojo): the five arrays keyed on their
    # data address AND the identity of the published view, in the block order.
    var owner = _held_keep_or_free(model, binding, context, pins, plan, state, List[Float64]())
    var weights = member_family_view(owner, addresses[0], k, 0, "<f4", False, context)
    var means = member_family_view(owner, addresses[1], k, d, "<f4", False, context)
    var covariances = member_family_view_shape(owner, addresses[2], [k, d, d], "<f4", False, context)
    var precisions = member_family_view_shape(owner, addresses[3], [k, d, d], "<f4", False, context)
    var log_det = member_family_view(owner, addresses[4], k, 0, "<f4", False, context)
    var keys = List[Int](capacity=10)
    member_held_key(keys, weights, addresses[0])
    member_held_key(keys, means, addresses[1])
    member_held_key(keys, covariances, addresses[2])
    member_held_key(keys, precisions, addresses[3])
    member_held_key(keys, log_det, addresses[4])
    member_held_view_identify(owner, keys, List[Int]())
    if not fit:
        _set(model, "weights_", weights)
        _set(model, "means_", means)
        _set(model, "covariances_", covariances)
        _set(model, "precisions_cholesky_", precisions)
        _set(model, "log_det_chol_", log_det)
        return owner
    _xc_export(plan, call, MEMBER_BLOCK_SCALARS)
    var s = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    py_setattr(model, "n_features_in_", PythonObject(d))
    py_setattr(model, "weights_", weights)
    py_setattr(model, "means_", means)
    py_setattr(model, "covariances_", covariances)
    py_setattr(model, "precisions_cholesky_", precisions)
    py_setattr(model, "log_det_chol_", log_det)
    py_setattr(model, "n_iter_", PythonObject(Int(s[0])))
    py_setattr(model, "converged_", PythonObject(Int(s[1]) != 0))
    py_setattr(model, "lower_bound_", PythonObject(s[2]))
    return owner


def gmm_default_public_fit(model: PythonObject, binding: PythonObject, source: PythonObject,
    context: PythonObject, fit_predict: Bool) raises -> PythonObject:
    """The default fit; returns (the float32 X it read, labels). UNPACK in
    the old `_gmm_default_fit`'s order (`_ext` cleared, the refused options,
    X admitted, the settings, the mode check, random_state), NEW + FIT of a
    member state on the borrowed X with the GIL released, PACK as views.
    `fit_predict` and an image with MIXTURE_CAP_FIT_PREDICT (the GPU
    binding): the fit writes predict(X) into `labels` (int32 (n,)) in the
    same crossing; else `labels` is None and the caller predicts as before."""
    py_setattr(model, "_ext", PythonObject(None))
    gmm_default_refuse_options(model)
    var x = admit_family(source, 2, "X", context).array
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var settings = gmm_fit_settings(model)
    _check_mode(binding, model, context)
    var pins = PythonObject(None)
    var plan = _gmm_default_plan(model, binding, context, pins)
    var labels = PythonObject(None)
    if fit_predict and (plan.route.flags & MIXTURE_CAP_FIT_PREDICT) != 0:
        labels = family_array(Python.tuple(n), "<i4", context)
    var random_state = gmm_fit_random_state(model)
    # init_params: 0 'kmeans', 1 'random', else -1 and the name's bytes: the entry decodes it by name and refuses
    # it in its words, as the old door handed it the name.
    var init_word = 0.0 if settings.init_name == "kmeans" else (1.0 if settings.init_name == "random" else -1.0)
    var words: List[Float64] = [Float64(settings.k), Float64(settings.max_iter), settings.tol, settings.reg_covar,
        bitcast[DType.float64](Int64(random_state)), init_word]
    if init_word < 0.0:
        words.append(Float64(settings.init_name.byte_length()))
        member_words_append_text(words, settings.init_name)
    plan.params = words^
    var call = member_new(plan)
    var py = Python()
    try:
        call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
        if labels is not None:
            call.dst = MemberMatrix(Int(py=classical_address(labels)), n, 1, MEMBER_I32)
            call.fit_output = MEMBER_OP_PREDICT
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x
        _ = pins
        _ = labels
        member_free(plan, call)
        raise error^
    # The borrowed X and the labels stay alive through the fit above.
    _ = x
    _ = labels
    _ = _gmm_default_pack_views(model, context, plan, call.state, binding, pins, True)
    return Python.tuple(x, labels)


def _gmm_default_state(model: PythonObject, context: PythonObject, plan: MemberPlan) raises -> Int:
    """UNPACK of an import: a new member state from the five fitted arrays
    (each as float32, the old door's reads: its operands were cast copies
    where a field was not float32) and the three fitted scalars."""
    var names: List[String] = ["weights_", "means_", "covariances_", "precisions_cholesky_", "log_det_chol_"]
    var arrays = List[PythonObject]()
    for i in range(5):  # driver-loop: five fitted arrays
        arrays.append(_any_f32(_get(model, names[i]), names[i], context))
    var k = Int(py=arrays[0].size)
    var scalars: List[Float64] = [Float64(py=_get(model, "n_iter_")),
        1.0 if read_bool(_get(model, "converged_")) else 0.0, Float64(py=_get(model, "lower_bound_"))]
    var call = member_new(plan)
    try:
        # The means first: they set the feature count.
        var order: List[Int] = [1, 0, 2, 3, 4]
        for j in range(5):  # driver-loop: five fitted blocks
            var i = order[j]
            var rows = 1 if (i == 0 or i == 4) else k
            call.block = MEMBER_BLOCK_FAMILY + i
            call.x = MemberMatrix(Int(py=classical_address(arrays[i])), rows, Int(py=arrays[i].size) // rows)
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 3, MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error^
    _ = len(arrays)
    _ = len(scalars)
    return call.state


def _gmm_default_hold(model: PythonObject, binding: PythonObject, context: PythonObject,
    fields: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD for the default queries: the held state while
    the five fitted arrays are still its views; else (load, unpickle, clone,
    an assigned array) the mode check and the five arrays and three scalars
    imported ONCE into a kept state, the arrays re-pointed to its views."""
    var weights = py_get(fields, PythonObject("weights_"), PythonObject(None))
    var means = py_get(fields, PythonObject("means_"), PythonObject(None))
    var covariances = py_get(fields, PythonObject("covariances_"), PythonObject(None))
    var precisions = py_get(fields, PythonObject("precisions_cholesky_"), PythonObject(None))
    var log_det = py_get(fields, PythonObject("log_det_chol_"), PythonObject(None))
    var keys = List[Int](capacity=10)
    member_held_key(keys, weights, _xc_field_address(weights))
    member_held_key(keys, means, _xc_field_address(means))
    member_held_key(keys, covariances, _xc_field_address(covariances))
    member_held_key(keys, precisions, _xc_field_address(precisions))
    member_held_key(keys, log_det, _xc_field_address(log_det))
    return _gmm_default_hold_of(model, binding, context, keys, False)


def _gmm_default_hold_of(model: PythonObject, binding: PythonObject, context: PythonObject, keys: List[Int],
    mode_checked: Bool) raises -> MemberHeldView:
    """`_gmm_default_hold` over the five arrays' addresses its caller read (split unchanged out of it, lane
    typed-core-L4 wave 5b, so `gmm_default_public_sample` reads each field once, as the old sample door did).
    `mode_checked`: the caller made the binding's mode check this call (the sample door's own), so a miss does
    not make it again."""
    var hit = member_held_object_view(model, binding, context, keys, List[Float64]())
    if hit.published:
        return hit^
    if not mode_checked:
        _check_mode(binding, model, context)
    var held = MemberHeldView()
    var pins = PythonObject(None)
    var plan = _gmm_default_plan(model, binding, context, pins)
    # A query reads n_components (the weights' length) only; the other words are NEW's admissible defaults.
    var k = Int(py=_get(model, "weights_").shape[0])
    var params: List[Float64] = [Float64(k), 1.0, 0.0, 0.0, 0.0, 0.0]
    plan.params = params^
    var state = _gmm_default_state(model, context, plan)
    var owner = _gmm_default_pack_views(model, context, plan, state, binding, pins, False)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def _gmm_default_run(model: PythonObject, binding: PythonObject, x: PythonObject, operation: Int, what: String,
    context: PythonObject, words: Int) raises -> PythonObject:
    """One default query on an admitted float32 X, RUN by the held member
    state. The old `_gmm_score_call`'s reads first, in its order: the
    fitted check (weights_), X's feature count against n_features_in_ (its
    message), then the held state. `words` (MEMBER_OP_SCORE): the address
    of three float64 words (score, bic, aic)."""
    if not family_raw_has(model, "weights_"):
        raise Error(MIX_GMM + "call fit before " + what)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var fitted = _get(model, "n_features_in_")
    if Bool(py=family_call(native_loaded_module("operator").ne, PythonObject(d), fitted)):
        raise Error(MIX_GMM + "X has " + String(d) + " features, the fit had " + family_str(fitted))
    var held = _gmm_default_hold(model, binding, context, py_fields(model))
    var k = Int(held.plan.params[0])
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
    var destination = PythonObject(None)
    if operation == MEMBER_OP_PREDICT:
        destination = family_array(Python.tuple(n), "<i4", context)
        call.dst = MemberMatrix(Int(py=classical_address(destination)), n, 1, MEMBER_I32)
    elif operation == MEMBER_OP_PREDICT_PROBA:
        destination = family_array(Python.tuple(n, k), "<f4", context)
        call.dst = MemberMatrix(Int(py=classical_address(destination)), n, k)
    elif operation == MEMBER_OP_SCORE_SAMPLES:
        destination = family_array(Python.tuple(n), "<f4", context)
        call.dst = MemberMatrix(Int(py=classical_address(destination)), n, 1)
    else:
        call.block = _GMM_SCORE_WORDS
        call.dst = MemberMatrix(words, 1, 3, MEMBER_F64)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, operation, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = held.keeper
        _ = destination
        raise released_error^
    # In-flight queries pin the held owner (its state and pins) and the admitted X.
    _ = held.keeper
    _ = x
    return destination


def gmm_default_public_query(model: PythonObject, binding: PythonObject, x: PythonObject, which: Int,
    context: PythonObject) raises -> PythonObject:
    """score_samples (GMM_DEFAULT_SCORE_SAMPLES, float32 n), predict_proba
    (GMM_DEFAULT_PREDICT_PROBA, float32 n x k) or predict (GMM_DEFAULT_PREDICT,
    int32 n) of a default fit, on the admitted float32 X."""
    if which == GMM_DEFAULT_SCORE_SAMPLES:
        return _gmm_default_run(model, binding, x, MEMBER_OP_SCORE_SAMPLES, "score_samples", context, 0)
    if which == GMM_DEFAULT_PREDICT_PROBA:
        return _gmm_default_run(model, binding, x, MEMBER_OP_PREDICT_PROBA, "predict_proba", context, 0)
    return _gmm_default_run(model, binding, x, MEMBER_OP_PREDICT, "predict", context, 0)


def gmm_default_public_words(model: PythonObject, binding: PythonObject, x: PythonObject,
    context: PythonObject) raises -> List[Float64]:
    """(score, bic, aic) of a default fit on the admitted float32 X: the
    scoring entry's MIXTURE_NATIVE_SCORE_BIC_AIC words, in a Mojo buffer."""
    var result = List[Float64](length=3, fill=0.0)
    _ = _gmm_default_run(model, binding, x, MEMBER_OP_SCORE, "score", context, Int(result.unsafe_ptr()))
    return result^


# = mixture/mixture_member.mojo MIXTURE_SAMPLE (a predict call's family-local word: draw samples).
comptime _GMM_SAMPLE = MEMBER_BLOCK_FAMILY + 6


def gmm_default_public_sample(model: PythonObject, binding: PythonObject, n_samples: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """`GaussianMixture.sample(n_samples)`: (X, y). The old door's reads and refusals in its order
    (bindings/svm_mixture_native_door.mojo `_gmm_sample`, deleted: an option-parity fit refused, the fitted
    check, n_samples, random_state's range, the fitted fields, the two outputs (never zero-length), the binding's
    compile-time mode, converged_ / n_iter_ / lower_bound_), then THE VIEW HOLD of the default queries over the
    five arrays it read (a miss imports once and re-points them, as `_gmm_default_hold`) and one member call with
    the GIL released: the image's MIXTURE_NATIVE_SAMPLE (the body the deleted Python `gmm_sample` entry ran)."""
    var bt = builtin_types()
    var operator = native_loaded_module("operator")
    if family_raw_get_or(model, "_ext", PythonObject(None)) is not None:
        raise Error("NotImplementedError: mojolearn GaussianMixture: sample() is the default fit's; a fit with "
                    + "the options routed to x_cluster does not sample (x_cluster/NOT_IMPLEMENTED.tsv)")
    if not family_raw_has(model, "weights_"):
        raise Error("mojolearn GaussianMixture: call fit before sample")
    if not family_is_int(n_samples):
        raise Error("TypeError: mojolearn GaussianMixture: n_samples must be an int")
    var seed = family_raw_get(model, "random_state")
    var seed_ok = family_is_int(seed)
    if seed_ok:
        seed_ok = Bool(py=family_call(operator.le, PythonObject(0), seed)) and Bool(
            py=family_call(operator.lt, seed, family_call(operator.lshift, PythonObject(1), PythonObject(64))))
    if not seed_ok:
        raise Error("mojolearn GaussianMixture: sample needs random_state to be an int in "
                    + "[0, 2**64), got " + family_repr(seed) + "; it is the key of every draw (DEVIATION 2791)")
    var n = Int(py=family_call(bt[].t_int, n_samples))
    var weights = family_raw_get(model, "weights_")
    _ = Int(py=weights.shape[0])  # the old door read k here (its refusal of a weights_ without a shape)
    var d = Int(py=family_raw_get(model, "n_features_in_"))
    var means = family_raw_get(model, "means_")
    var covariances = family_raw_get(model, "covariances_")
    var precisions = family_raw_get(model, "precisions_cholesky_")
    var log_det = family_raw_get(model, "log_det_chol_")
    # Never a zero-length buffer: a refused n still addresses real memory.
    var rows = max(n, 1)
    var x = family_array(Python.tuple(rows, d), "<f4", context)
    var y = family_array(Python.tuple(rows), "<i4", context)
    # `_extension`: the binary's own compile-time mode must be the one requested.
    var fields = py_fields(model)
    var nk = svm_keys()
    var want = py_get(fields, nk[].k_numeric_mode, PythonObject(None))
    if want is None or not Bool(py=py_call(bt[].t_bool, want)):
        want = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    # Lane IDR (wave 6): `mixture_numeric_mode` from the binding's identity record when it published one (the
    # record answers the stem only when the image registers the export); else the optional export by name.
    var image_mode = image_identity_mode_of(binding, "mixture")
    var recorded = image_mode >= 0
    var getter = PythonObject(None) if recorded else neural_descriptor_entry(binding, "mixture_numeric_mode", False)
    if recorded or getter is not None:
        var got = image_mode if recorded else Int(py=family_call(bt[].t_int, family_call(getter)))
        var wanted = py_get(py_item(context, nk[].k_family_gmm_mode_codes), want, PythonObject(None))
        if (wanted is None or Int(py=wanted) != got) and not fast_answers_compiled_code(
                want, py_item(context, nk[].k_family_gmm_mode_codes), got, MODE_FAMILY_MIXTURE):
            raise Error("RuntimeError: mojolearn GaussianMixture: numeric_mode=" + family_repr(want) + " was requested "
                        + "but " + String(py_item(py_fields(binding), nk[].k___name__)) + " reports compile-time mode code "
                        + String(got) + "; rebuild it with bash bindings/build_mixture.sh")
    # The old door's reads of the three fitted scalars it handed the entry (their refusals, in its order); the
    # state carries its own words.
    _ = py_call(bt[].t_bool, family_raw_get(model, "converged_"))
    _ = family_raw_get(model, "n_iter_")
    _ = family_raw_get(model, "lower_bound_")
    var keys = List[Int](capacity=10)
    member_held_key(keys, weights, _xc_field_address(weights))
    member_held_key(keys, means, _xc_field_address(means))
    member_held_key(keys, covariances, _xc_field_address(covariances))
    member_held_key(keys, precisions, _xc_field_address(precisions))
    member_held_key(keys, log_det, _xc_field_address(log_det))
    var held = _gmm_default_hold_of(model, binding, context, keys, True)
    var words: List[Float64] = [Float64(n), Float64(Int(py=family_call(operator.and_, seed, PythonObject(0xFFFFFFFF)))),
        Float64(Int(py=family_call(operator.rshift, seed, PythonObject(32))))]
    var call = MemberCall(held.plan.route, held.state)
    call.block = _GMM_SAMPLE
    call.params = Int(words.unsafe_ptr())
    call.param_count = len(words)
    call.dst = MemberMatrix(Int(py=classical_address(x)), rows, d)
    call.y = MemberMatrix(Int(py=classical_address(y)), rows, 1, MEMBER_I32)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x
        _ = y
        _ = held.keeper
        _ = words
        raise released_error^
    # The held owner (its state and pins), the words and both outputs stay alive through the call above.
    _ = held.keeper
    _ = len(words)
    _ = x
    _ = y
    return Python.tuple(x, y)
