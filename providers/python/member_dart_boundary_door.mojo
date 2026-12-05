# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the Dart family (DARTClassifier DARTRegressor),
UNPACK / PACK of gbdt/dart_member.mojo, and the classes' PUBLIC ADAPTER.

  * `dart_member_admit` (UNPACK, once per member): the estimator's DART
    settings with the door's own checks (`dart_words`), its first one-tree
    member validated once (`dart_first_request`: the member's constructor
    checks, read on a fresh member; the template estimator is not mutated)
    and the members' typed configuration (`dart_member_config`); the route (the run
    context of the estimator's device, `trees_route_context`; its x_trees
    image's DART entry, glue entry and key; the rf image's forest entry);
    the parameter words of gbdt/dart_member.mojo.
  * `dart_member_pack` (PACK, a meta caller's member: the caller frees the
    state): the fitted attributes the estimator's own fit writes
    (`dart_pack_blocks`: `init_score_`, `n_classes_`, the `trees_` members
    with their model arrays, `tree_values_`, the coefficients and weights,
    `n_features_in_`; `_KIND` for a classifier), copied ONCE from the
    state's EXPORT views. The caller publishes `classes_`.
  * `dart_member_state` (UNPACK): a member state from a fitted estimator's
    members, leaf values, coefficients, weights and starts.
  * THE PUBLIC ADAPTER (lane typed-core-L3, wave 4, 2026-12-04; the recipe
    ~/mojolearn-evidence/briefs-20261204/pyout-L1-RESULT.md "Lifetime scheme
    v2"): `dart_public_fit`, `dart_public_predict`, `dart_public_codes`,
    `dart_public_decision`, `dart_public_proba`, called by
    bindings/trees_public_boost_door.mojo `boost_operation_of` in place of
    the door's own fit and predict (deleted from
    bindings/trees_public_dart_door.mojo). UNPACK as the door did, one
    `member_call`, PACK as the door did; the fitted state is HELD from fit to
    predict (bindings/member_held_view_door.mojo).

THE BLOCK LIST of the DART family's hold. DART's public fitted arrays are
per-tree Arrays inside Python lists (`trees_[j]`'s five model arrays,
`tree_values_[j]`), not one block each, and the door's validity key was the
IDENTITY of the fitted sequences, never a per-tree walk (`_dart_key`, about
9T Python reads per predict before it). The hold keeps that key:
  keys:  THE OBJECT FORM (bindings/member_held_view_door.mojo "THE OBJECT
         KEY", case (b); wave 5 lane L3d): the identities of `trees_`,
         `tree_values_`, `tree_coefs_` (and of `init_score_` when it is a
         list, K > 1), each with address 0 on both sides (Python lists have
         no data address and the hit reads none); the owner PINS these
         objects (`pins`), so an identity is never reused while held;
  words: K (`n_classes_`), `n_features_in_`, the three sequences' lengths,
         and `init_score_` when it is one float (K == 1).
The per-tree arrays are copies of the state's arenas (one copy at fit, as
the door's fit made from its rounds), exported READ-ONLY (the node arrays by
`_store_model`, the leaf values here, as before), so they never change in
place; they do not pin the owner (no reference cycle through the pinned
sequences). Not noticed, as by the door's key: an item assigned INTO an
existing fitted list.
THE LENT TREES (wave 7b TREE-D D2): once the per-tree arrays exist (the fit's
PACK, or the arrays a miss imported), the held state's predict words read
THEM by address and its arenas are freed (`_dart_keep`, gbdt/dart_member.mojo
DART_FLAG_LEND), so the forest is held once on the host, as by the old door;
the owner pins every lent array itself.

SERIAL BY NATURE: one member's admission or publication (driver loops over
its fitted trees); a caller runs its members in parallel.
"""
from std.memory import unsafe_memcpy, bitcast
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.member_owner_unpack import MemberOwner
from bindings.py_balanced import py_call, py_get, py_item, py_setitem, py_fields, py_contains
from bindings.admitted_input_unpack import admit_c_view, admitted_dtype, admit_f32, admitted_vector
from bindings.classical_arrays_door import classical_address
from bindings.labels_descriptor_boundary_door import labels_scope
from bindings.member_held_view_door import (
    MemberHeldView, member_held_key, member_held_object_keep, member_held_view_identify, member_held_object_view,
    member_held_route_plan, member_held_drop,
)
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.trees_route_boundary_door import trees_route_context
from bindings.trees_public_inputs_door import trees_encode_labels, trees_decode_labels, trees_reshape, trees_address
# Lane family-host-split-1 (2026-11-28): read from the files that define them since bindings/trees_public_boost_door.mojo
# was cut in three; this member door no longer imports the Bagging / AdaBoost door.
from bindings.trees_public_dart_door import (
    dart_words, dart_first_request, dart_pack_blocks, dart_member_shape, _dart_freeze,
)
from bindings.trees_public_boost_common_door import _xt, _xk, _xr, _x_f32, _P
from bindings.trees_public_forest_door import forest_key, _int, _float
from bindings.trees_dart_rounds_run import (
    DartWords, DART_M_WORDS, DART_M_OFF_START, DART_M_OFF_N, DART_M_NODE_START, DART_M_NODES,
    DART_M_LEAF_START, DART_M_LEAF_N, DART_M_VAL_START, DART_M_VAL_N, DART_M_COLS, DART_M_TREES, DART_M_OUTPUTS,
    dart_member_config, dart_starts, dart_round_admit,
)
from xtrees.trees_forest_run import trees_check_features, _y_rows_check
from xtrees.dart_calls import xd_ref
from xtrees.glue_calls import xt_ref
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU
from core.member_families import MEMBER_FAMILY_DART
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_IMPORT_DONE,
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64,
)

comptime _ARENAS = 6
# gbdt/dart_member.mojo `_HEAD`: the parameter words before the member slots.
comptime _HEAD = 27
# gbdt/dart_member.mojo `DART_FLAG_LEND` / `DART_LEND_WORDS` (THE LENT TREES, wave 7b TREE-D D2), restated as `_HEAD`
# is: this door does not import the member module.
comptime _DART_FLAG_LEND = 140737488355328   # 2^47
comptime _DART_LEND_WORDS = 10


def _int_word(value: Int) -> Float64:
    return bitcast[DType.float64](Int64(value))


def _dart_route(xt: PythonObject) raises -> DeviceRoute:
    """The member's route over the estimator's x_trees image: its DART entry,
    its glue entry and its key (what the door's fit and predict resolved from
    the same table: `xd_ref(_xk(xt))`, `_xr(xt)`)."""
    var key = _xk(xt)
    var route = DeviceRoute(DEVICE_CPU if key.vendor == 0 else DEVICE_GPU)
    route.mode = key.mode
    route.vendor = key.vendor
    route.entry = xd_ref(key)
    route.second = xt_ref(key)
    route.has_second = True
    return route^


def _dart_params(fields: PythonObject, kind: Int, words: DartWords, built: PythonObject,
    mut route: DeviceRoute) raises -> List[Float64]:
    """The NEW parameter words of gbdt/dart_member.mojo from the settings
    (`words`, read once) and, with trees, the first member `built`
    (`dart_first_request`, run once): its rf image's forest entry goes into
    `route.third`."""
    var params = List[Float64](capacity=_HEAD + 60)
    params.append(0.0 if kind == 0 else 1.0)
    params.append(Float64(words.n_iters))
    params.append(Float64(words.node_cap))
    params.append(_int_word(words.skip_thr))
    params.append(Float64(words.uniform))
    params.append(Float64(words.xgb))
    params.append(Float64(words.max_drop))
    params.append(words.drop_rate)
    params.append(words.lr)
    params.append(words.lam)
    params.append(words.l1)
    params.append(words.mds)
    params.append(1.0 if words.bag else 0.0)
    params.append(Float64(words.bag_freq))
    params.append(words.bag_frac)
    params.append(_int_word(words.bag_seed))
    params.append(words.col_frac)
    params.append(_int_word(words.col_seed))
    params.append(1.0 if words.col_seed_refusal != "" else 0.0)
    params.append(_int_word(words.seed))
    params.append(_int_word(words.drop_seed))
    if built is not None:
        # The members' configuration, typed (lane bm-trees:
        # bindings/trees_dart_rounds_run.mojo `dart_member_config`), as the
        # door's fit took it; the first member's constructor ran its checks.
        var config = dart_member_config(dart_member_shape(fields), words.seed)
        route.third = forest_key(built[2])
        route.has_third = True
        params.append(Float64(config.criterion))
        params.append(Float64(config.features.form))
        params.append(Float64(config.features.count))
        params.append(config.features.fraction)
        params.append(1.0 if config.bins_image else 0.0)
        var slots = len(config.ints)
        params.append(Float64(slots))
        for k in range(slots):  # driver-loop: over the member configuration's parameter slots (about twenty)
            params.append(_int_word(config.ints[k]))
            params.append(config.floats[k])
            params.append(1.0 if config.bad[k] != 0 else 0.0)
    else:
        for _ in range(5):  # small-loop: the five member configuration words, unused without trees
            params.append(0.0)
        params.append(0.0)
    return params^


def dart_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator (see the module docstring)."""
    var run = trees_route_context(model, context)
    var words = dart_words(fields, run)
    var xt = _xt(fields, run)
    var route = _dart_route(xt)
    var pins = Python.list(xt, run)
    var built = PythonObject(None)
    if words.n_iters > 0:
        # The first member's constructor checks, once (the estimator's fit
        # runs them on its first member the same way).
        built = dart_first_request(fields, words.seed, run)
        _ = py_call(pins.append, built[2])
    var params = _dart_params(fields, kind, words, built, route)
    owner.plan.route = route
    owner.plan.params = params^
    owner.pins = pins
    return True


struct _DartBlocks(Movable):
    """The EXPORT views of a fitted DART state (gbdt/dart_member.mojo blocks
    0..9): addresses the state owns until its next fit, import or free."""
    var arenas: List[Int]
    var members: Int
    var count: Int
    var coefs: Int
    var n_coefs: Int
    var weights: Int
    var n_weights: Int
    var d: Int
    var k: Int
    var kind: Int
    var starts: List[Float64]

    def __init__(out self):
        self.arenas = List[Int]()
        self.members = 0
        self.count = 0
        self.coefs = 0
        self.n_coefs = 0
        self.weights = 0
        self.n_weights = 0
        self.d = 0
        self.k = 0
        self.kind = 0
        self.starts = List[Float64]()


def _dart_blocks(plan: MemberPlan, state: Int) raises -> _DartBlocks:
    """EXPORT each of the ten blocks: a view, no copy (one member call per
    block, once per fit)."""
    var call = MemberCall(plan.route, state)
    var blocks = _DartBlocks()
    for f in range(_ARENAS):  # driver-loop: over the six arenas
        call.block = MEMBER_BLOCK_FAMILY + f
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        blocks.arenas.append(call.dst.data)
    call.block = MEMBER_BLOCK_FAMILY + 6
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    blocks.members = call.dst.data
    blocks.count = call.dst.rows
    call.block = MEMBER_BLOCK_FAMILY + 7
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    blocks.coefs = call.dst.data
    blocks.n_coefs = call.dst.rows * call.dst.cols
    call.block = MEMBER_BLOCK_FAMILY + 8
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    blocks.weights = call.dst.data
    blocks.n_weights = call.dst.rows * call.dst.cols
    call.block = MEMBER_BLOCK_SCALARS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    blocks.d = Int(scalars[0])
    blocks.k = Int(scalars[1])
    blocks.kind = Int(scalars[2])
    for c in range(blocks.k):  # small-loop(K): the class starts
        blocks.starts.append(scalars[4 + c])
    return blocks^


def _dart_pack(fields: PythonObject, blocks: _DartBlocks, first: PythonObject, first_fields: PythonObject, seed: Int,
    context: PythonObject, mut lent: List[Int64], lent_pins: PythonObject) raises:
    dart_pack_blocks(fields, blocks.arenas, blocks.members, blocks.count, blocks.coefs, blocks.n_coefs,
        blocks.weights, blocks.n_weights, blocks.starts, blocks.k, blocks.d, first, first_fields, seed, context,
        lent, lent_pins)


def dart_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`, as
    the estimator's own fit does (see the module docstring). Before wave 4
    every block was copied into a List and then into the Arrays; now each
    word is copied once, from the EXPORT view."""
    var run = trees_route_context(model, context)
    var blocks = _dart_blocks(plan, state)
    var words = dart_words(fields, run)
    var first = PythonObject(None)
    var first_fields = PythonObject(None)
    if blocks.count > 0:
        var built = dart_first_request(fields, words.seed, run)
        first = built[0]
        first_fields = built[1]
    if blocks.kind != 0:
        py_setitem(fields, "_KIND", PythonObject(blocks.kind))
    # A meta caller's state is its own (freed by it): nothing is lent.
    var unlent = List[Int64]()
    _dart_pack(fields, blocks, first, first_fields, words.seed, run, unlent, PythonObject(None))


def _view_of(source: PythonObject, typestr: String, context: PythonObject) raises -> PythonObject:
    # C order (wave 5 audit A3b): `dart_member_state` copies `size` contiguous words from the view's address, so a
    # strided per-tree array (a slice, a reversed view) was read as the wrong words, and a negative stride read
    # past its buffer. `admit_c_view` returns a C-contiguous view as it is and one C-order copy of anything else
    # (once per array, on an import only).
    var view = admit_c_view(source, "DART model", context)
    if admitted_dtype(view, context) != typestr:
        raise Error("TypeError: mojolearn: a DART model array of dtype " + admitted_dtype(view, context)
            + " where " + typestr + " was expected")
    return view


def dart_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, query: Bool = False) raises -> Int:
    """UNPACK: `_dart_state_lent` collecting nothing (a meta caller's state, the leaf door's: nothing is lent)."""
    var unlent = List[Int64]()
    return _dart_state_lent(model, fields, context, b, plan, unlent, PythonObject(None), query)


def _dart_state_lent(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, mut lent: List[Int64], lent_pins: PythonObject, query: Bool) raises -> Int:
    """UNPACK: a new member state holding the fitted members of `model`
    (their five model arrays and leaf values, laid into the six arenas), its
    coefficients, weights and starts. The caller frees it (`member_free`).
    `query` True (the public predicts' hold miss, `_dart_hold`): only what the
    old predict read is required (below). `lent_pins` a Python list (THE LENT
    TREES, wave 7b TREE-D D2): per tree the address and word count of the
    admitted `_offsets`, `_colid`, `_quesval`, `_left_child` and leaf values
    this import copied are appended to `lent` (DART_LEND_WORDS per tree, in
    the copy loop) and those admitted arrays to `lent_pins` (the very arrays
    read: a C-order copy `_view_of` made is the one pinned), for `_dart_keep`
    to lend and pin; None: nothing is collected."""
    # wave 6 lane ANB (`query`): the old predict (f2ed0dbf1e bindings/trees_public_dart_door.mojo `_dart_forest`
    # :380-423, `_dart_raw` :481-508, `dart_codes` :527-542) read trees_ (each tree's _offsets, _colid, _quesval,
    # _left_child), tree_values_, tree_coefs_ and init_score_ over min(len) of the three sequences, n_classes_ with
    # a default of 1 (`_dart_k`) and n_features_in_; never tree_weights_, _KIND, a tree's _leaves, n_features_in_,
    # _n_trees or _num_outputs (and classes_ only to decode a classifier's labels, after the member). Before, the
    # import required each of those (an absent or non-number tree_weights_ entry, a missing n_classes_, a classifier
    # without _KIND (the member's kind check), a non-float32 _leaves, sequences of different lengths: refused). Now,
    # on the public miss: the trees counted as min(len(trees_), len(tree_values_)) (the member predicts over
    # min(members, coefficients), so the old min of three), the old K, the kind from K as the fit wrote it
    # (2 for K > 1, else 1; 0 for a regressor), and the never-read fields as export words / empty blocks: nothing
    # is published (the miss re-points nothing). The META import is unchanged.
    var trees_source = py_get(fields, PythonObject("trees_"))
    if trees_source is None:
        raise Error("NotFittedError: this member is not fitted yet")
    var trees = trees_source
    var values = py_item(fields, PythonObject("tree_values_"))
    var count = len(trees)
    if query:
        count = min(count, len(values))
    elif len(values) != count:
        raise Error("ValueError: a DART model holds one leaf-value array per tree")
    var names = Python.tuple("_offsets", "_colid", "_quesval", "_left_child", "_leaves")
    var typestrs: List[String] = ["<i4", "<i4", "<f4", "<i4", "<f4", "<f4"]
    # Per tree: six views (the five model arrays and its leaf values).
    var views = List[PythonObject]()
    var sizes = List[Int]()
    var totals = List[Int](length=_ARENAS, fill=0)
    var members = List[Float64](length=count * DART_M_WORDS, fill=0.0)
    for j in range(count):  # driver-loop: over the fitted member trees, once per import
        var tf = py_fields(trees[j])
        var base = j * DART_M_WORDS
        for f in range(_ARENAS):  # driver-loop: over the six arrays of one tree
            if query and f == 4:
                # A tree's _leaves (no predict reads it): held when admissible, else an empty part of its arena.
                # (No PythonObject is reassigned in the except arm: bindings/trees_public_forest_door.mojo
                # `_float_or_absent`'s note, modular/modular#7546. A size of 0 never reads the view.)
                var leaves = PythonObject(None)
                var leaves_size = 0
                try:
                    leaves = _view_of(py_item(tf, names[f]), typestrs[f], context)
                    leaves_size = Int(py=leaves.size)
                except:
                    leaves_size = 0
                views.append(leaves)
                sizes.append(leaves_size)
                continue
            var source = values[j] if f == 5 else py_item(tf, names[f])
            var view = _view_of(source, typestrs[f], context)
            var size = Int(py=view.size)
            views.append(view)
            sizes.append(size)
        members[base + DART_M_OFF_START] = Float64(totals[0])
        members[base + DART_M_OFF_N] = Float64(sizes[j * _ARENAS])
        members[base + DART_M_NODE_START] = Float64(totals[1])
        members[base + DART_M_NODES] = Float64(sizes[j * _ARENAS + 1])
        members[base + DART_M_LEAF_START] = Float64(totals[4])
        members[base + DART_M_LEAF_N] = Float64(sizes[j * _ARENAS + 4])
        members[base + DART_M_VAL_START] = Float64(totals[5])
        members[base + DART_M_VAL_N] = Float64(sizes[j * _ARENAS + 5])
        if query:
            # Export words only (no predict reads them): 0 when absent or not a number.
            try:
                members[base + DART_M_COLS] = Float64(py=py_item(tf, PythonObject("n_features_in_")))
            except:
                members[base + DART_M_COLS] = 0.0
            try:
                members[base + DART_M_TREES] = Float64(py=py_item(tf, PythonObject("_n_trees")))
            except:
                members[base + DART_M_TREES] = 0.0
            try:
                members[base + DART_M_OUTPUTS] = Float64(py=py_item(tf, PythonObject("_num_outputs")))
            except:
                members[base + DART_M_OUTPUTS] = 0.0
        else:
            members[base + DART_M_COLS] = Float64(py=py_item(tf, PythonObject("n_features_in_")))
            members[base + DART_M_TREES] = Float64(py=py_item(tf, PythonObject("_n_trees")))
            members[base + DART_M_OUTPUTS] = Float64(py=py_item(tf, PythonObject("_num_outputs")))
        for f in range(_ARENAS):  # driver-loop: over the six arrays of one tree
            totals[f] += sizes[j * _ARENAS + f]
    if totals[1] != totals[2] or totals[1] != totals[3]:
        raise Error("ValueError: a DART member's node arrays differ in length")
    var arena_i32 = List[List[Int32]]()
    var arena_f32 = List[List[Float32]]()
    for f in range(_ARENAS):  # driver-loop: over the six arenas
        if typestrs[f] == "<i4":
            arena_i32.append(List[Int32](length=max(totals[f], 1), fill=0))
        else:
            arena_f32.append(List[Float32](length=max(totals[f], 1), fill=0.0))
    var at = List[Int](length=_ARENAS, fill=0)
    var lending = lent_pins is not None
    for j in range(count):  # driver-loop: over the fitted member trees (one copy per array)
        var i32 = 0
        var f32 = 0
        for f in range(_ARENAS):  # driver-loop: over the six arrays of one tree
            var size = sizes[j * _ARENAS + f]
            # An empty part (a query import's unheld _leaves has no view) reads no address.
            var src = Int(py=classical_address(views[j * _ARENAS + f])) if size > 0 else 0
            if lending and f != 4:
                # THE LENT TREES: every array but `_leaves` (no predict reads it), in the arena order.
                lent.append(Int64(src))
                lent.append(Int64(size))
                _ = py_call(lent_pins.append, views[j * _ARENAS + f])
            var dst = 0
            if typestrs[f] == "<i4":
                dst = Int(arena_i32[i32].unsafe_ptr()) + 4 * at[f]
                i32 += 1
            else:
                dst = Int(arena_f32[f32].unsafe_ptr()) + 4 * at[f]
                f32 += 1
            if size > 0:
                unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst),
                    src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src), count=4 * size)
            at[f] += size
    var coefs = List[Float64]()
    var coef_source = py_item(fields, PythonObject("tree_coefs_"))
    # `query`: the coefficients the old predict converted (`_float` of the first min(len) entries).
    var coef_count = min(len(coef_source), count) if query else len(coef_source)
    for i in range(coef_count):  # driver-loop: over the tree coefficients (trees-sized, UNPACK)
        coefs.append(Float64(py=coef_source[i]) if not query else Float64(py=_float(coef_source[i])))
    var weights = List[Float64]()
    if not query:
        # `query`: tree_weights_ is not read (an empty export block: no predict reads it).
        var weight_source = py_item(fields, PythonObject("tree_weights_"))
        for i in range(len(weight_source)):  # driver-loop: over the tree weights (rounds-sized, UNPACK)
            weights.append(Float64(py=weight_source[i]))
    var K = 0
    var kind = 0
    var classes = 0
    if query:
        K = _dart_k(fields)
        if plan.kind == 0:
            kind = 2 if K > 1 else 1
            var labels = py_get(fields, PythonObject("classes_"))
            if labels is not None:
                try:
                    classes = len(labels)
                except:
                    classes = 0
    else:
        K = Int(py=py_item(fields, PythonObject("n_classes_")))
        var kind_source = py_get(fields, PythonObject("_KIND"))
        kind = 0 if plan.kind != 0 or kind_source is None else Int(py=kind_source)
        var classes_source = py_get(fields, PythonObject("classes_"))
        classes = 0 if plan.kind != 0 or classes_source is None else len(classes_source)
    var scalars: List[Float64] = [Float64(py=py_item(fields, PythonObject("n_features_in_"))), Float64(K),
        Float64(kind), Float64(classes)]
    var init = py_item(fields, PythonObject("init_score_"))
    if K == 1:
        scalars.append(Float64(py=init))
    else:
        for c in range(K):  # small-loop(K): the class starts
            scalars.append(Float64(py=init[c]))
    var call = member_new(plan)
    try:
        var blocks: List[Int] = [Int(arena_i32[0].unsafe_ptr()), Int(arena_i32[1].unsafe_ptr()),
            Int(arena_f32[0].unsafe_ptr()), Int(arena_i32[2].unsafe_ptr()), Int(arena_f32[1].unsafe_ptr()),
            Int(arena_f32[2].unsafe_ptr())]
        for f in range(_ARENAS):  # driver-loop: over the six arenas
            call.block = MEMBER_BLOCK_FAMILY + f
            call.x = MemberMatrix(blocks[f], 1, totals[f], MEMBER_I32 if typestrs[f] == "<i4" else MEMBER_F32)
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_FAMILY + 6
        call.x = MemberMatrix(Int(members.unsafe_ptr()), count, DART_M_WORDS, MEMBER_F64)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_FAMILY + 7
        call.x = MemberMatrix(Int(coefs.unsafe_ptr()), 1, len(coefs), MEMBER_F64)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_FAMILY + 8
        call.x = MemberMatrix(Int(weights.unsafe_ptr()), 1, len(weights), MEMBER_F64)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = views^
    _ = len(members)
    _ = len(coefs)
    _ = len(weights)
    _ = len(scalars)
    _ = len(arena_i32)
    _ = len(arena_f32)
    return call.state


# ------------------------------------------------------- THE PUBLIC ADAPTER
# (lane typed-core-L3, wave 4, 2026-12-04). Per-call cost against the door it
# replaces (bindings/trees_public_dart_door.mojo at f2ed0dbf1e):
#   fit:     the same X / y admissions, labels, `dart_words` and ONE
#            `dart_first_request`; the plan resolved on the estimator's first
#            fit only (`member_held_route_plan`), the door resolved `xd_ref`
#            per fit; member_new (store lock); the same RUN inside FIT
#            (`dart_starts`, `dart_round_admit`, `dart_round_plan`,
#            `dart_rounds_run`); ten EXPORT views; the same PACK (T trees, one
#            copy per word); one owner + one record write. Removed: the side
#            record drop and the resident-table forget.
#   predict: the same X admission and width check; the hold (four field
#            reads, three lengths, one record read, one key-count compare,
#            6-8 key compares ((0, identity) per sequence; wave 5 lane L3d)
#            and 5-6 word compares) replaces `_dart_key` (four field reads, a generation
#            read, a nine-entry key list), the side-record read and key
#            compare, the x_trees `xd_ref` + caps read, and the resident
#            table's find / pin / unpin with its mirrors list; then one
#            `member_call` (the member's first-predict flag is one acquire
#            load) running XD_FOREST_PREDICT or XD_PREDICT and the glue steps.
#   miss (load, unpickle, clone, a replaced sequence): one IMPORT (the
#            door rebuilt its flat per-tree arrays and its device forest at
#            the same moment) and the arrays' read-only rule (`_dart_freeze`).


struct _DartKey(Movable):
    """THE BLOCK LIST of the DART hold (module docstring)."""
    var views: List[Int]
    var words: List[Float64]
    var held: PythonObject

    def __init__(out self):
        # At most four (0, identity) pairs (`_dart_key`): one allocation, no growth.
        self.views = List[Int](capacity=8)
        self.words = List[Float64]()
        self.held = PythonObject(None)


def _dart_key(fields: PythonObject, K: Int, d: Int) raises -> _DartKey:
    """The hold key of the fitted sequences as `fields` holds them now."""
    var key = _DartKey()
    var trees = fields["trees_"]
    var values = fields["tree_values_"]
    var coefs = fields["tree_coefs_"]
    var init = fields["init_score_"]
    # THE OBJECT FORM, case (b): (0, identity) per pinned sequence, the same on both sides.
    member_held_key(key.views, trees, 0)
    member_held_key(key.views, values, 0)
    member_held_key(key.views, coefs, 0)
    key.words.append(Float64(K))
    key.words.append(Float64(d))
    key.words.append(Float64(len(trees)))
    key.words.append(Float64(len(values)))
    key.words.append(Float64(len(coefs)))
    if K == 1:
        key.words.append(Float64(py=_float(init)))
    else:
        member_held_key(key.views, init, 0)
    key.held = Python.tuple(trees, values, coefs, init)
    return key^


def _dart_keep(model: PythonObject, xt: PythonObject, context: PythonObject, pins: PythonObject, plan: MemberPlan,
    state: Int, mut key: _DartKey, lent: List[Int64], lent_pins: PythonObject) raises -> PythonObject:
    """THE OBJECT FORM's keep of `state` with `key` (`member_held_object_keep`, then
    `member_held_view_identify` with the key's (0, identity) pairs: no view of the state is published, the
    per-tree arrays are not views of it); the owner also pins the keyed sequences. Frees the state only when no
    owner was made.

    THE LENT TREES (wave 7b TREE-D D2, option (b); gbdt/dart_member.mojo DART_FLAG_LEND): first, while `state` is
    still this call's alone (not yet published: no predict reads its words), the state is lent the per-tree
    arrays `lent` lists (DART_LEND_WORDS per member: the fit's PACK copies, or the arrays a miss imported) and
    frees its six arenas, so the fitted forest lives once on the host, in the per-tree arrays, as with the old
    door (which read them by address through its flat per-tree words). The owner pins `lent_pins`, the arrays
    themselves (not only the lists: an array replaced inside a tree or a list stays alive while the state reads
    it), for the state's whole life. A model without trees lends nothing. Per fit or miss: one member call."""
    var members = len(lent) // _DART_LEND_WORDS
    if members > 0:
        var lend = MemberCall(plan.route, state)
        lend.block = MEMBER_BLOCK_FAMILY
        lend.x = MemberMatrix(Int(lent.unsafe_ptr()), members, _DART_LEND_WORDS, MEMBER_I64)
        lend.flags = _DART_FLAG_LEND
        try:
            _ = member_call(plan.member, MEMBER_OP_IMPORT, lend)
        except error:
            member_free(plan, lend)
            raise error^
    # Swapped out, never moved out of the aggregate (part 6).
    var words = List[Float64]()
    swap(words, key.words)
    var owner = PythonObject(None)
    try:
        owner = member_held_object_keep(model, xt, context, Python.tuple(pins, key.held, lent_pins), plan, state,
                                        words^)
    except error:
        if not member_held_type_ready():
            var call = MemberCall(plan.route, state)
            member_free(plan, call)
        raise error^
    member_held_view_identify(owner, key.views, List[Int]())
    return owner


def _dart_public_plan(model: PythonObject, xt: PythonObject, context: PythonObject, classifier: Bool) raises -> MemberPlan:
    """The member plan of this estimator's x_trees table: the one its held
    state was made with (a refit or an import resolves nothing), else
    resolved ONCE here. The parameter words are the caller's."""
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, xt, context)
    if prior.published:
        swap(plan, prior.plan)
    else:
        plan.family = MEMBER_FAMILY_DART
        plan.kind = 0 if classifier else 1
        plan.route = _dart_route(xt)
        plan.member = member_resolve_family(MEMBER_FAMILY_DART, plan.route)
    return plan^


def _dart_restore(fields: PythonObject, names: PythonObject, previous: PythonObject, missing: PythonObject) raises:
    """The five fitted fields a refit cleared, put back (a target refusal: the door raised it before its clear)."""
    for i in range(5):  # driver-loop: over the five cleared fields
        if previous[i] is missing:
            _ = py_call(fields.pop, names[i], PythonObject(None))
        else:
            py_setitem(fields, names[i], previous[i])


def _dart_earlier_refusals(fields: PythonObject, names: PythonObject, previous: PythonObject,
    missing: PythonObject, xt: PythonObject, words: DartWords, y: Int, n: Int, classes: Int,
    classifier: Bool) raises:
    """FAILURE PATH ONLY (the first member was refused): the two refusals the door's `_dart_boost` raised
    BEFORE it built the first member, in its order, which the member runs inside FIT after it: the target's
    (`dart_starts`; then the five cleared fields are put back, as the door refused before clearing them), then
    the round's admission (`dart_round_admit`; the door had cleared the fields by then). Returns when neither
    refuses (the caller raises the first member's error). A classifier's target cannot be refused there: its
    codes come from the encoded labels with at least two classes (both present for a binary), so only a
    regressor's y is tested (one pass over y, on this path only)."""
    if not classifier:
        try:
            _ = dart_starts(_xr(xt), y, n, 1, 0)
        except error:
            _dart_restore(fields, names, previous, missing)
            raise error^
    var k = 1 if (not classifier or classes == 2) else classes
    dart_round_admit(xd_ref(_xk(xt)), words.n_iters, k, words.node_cap)


def _dart_public_fit_run(model: PythonObject, fields: PythonObject, x: Int, n: Int, d: Int, y: Int, classes: Int,
    classifier: Bool, context: PythonObject) raises:
    """UNPACK (the door's `_dart_boost` order: the table, the settings, the
    cleared fields, the first member), RUN (a NEW member state fitted, GIL
    released: the member is MEMBER_GIL_FREE), PACK and HOLD."""
    var xt = _xt(fields, context)
    var words = dart_words(fields, context)
    # The door refused a target in `dart_starts` BEFORE it cleared the fitted fields (a refit refused for its y
    # left the previous fit predicting); the member runs the starts inside FIT, after the clear below, so the
    # previous fields are kept here and put back on exactly those two refusals (wave 5 audit A3). Five reads.
    var names = Python.tuple("trees_", "tree_values_", "tree_coefs_", "tree_weights_", "_bag_at")
    var previous = Python.list()
    var missing = Python.list()  # a fresh object: the "field absent" mark
    for i in range(5):  # driver-loop: over the five cleared fields
        _ = py_call(previous.append, py_get(fields, names[i], missing))
    # A failed fit leaves no previous fit's trees behind (as before).
    py_setitem(fields, "trees_", Python.list())
    py_setitem(fields, "tree_values_", Python.list())
    py_setitem(fields, "tree_coefs_", Python.list())
    py_setitem(fields, "tree_weights_", Python.list())
    py_setitem(fields, "_bag_at", PythonObject(None))
    var built = PythonObject(None)
    var first = PythonObject(None)
    var first_fields = PythonObject(None)
    var pins = Python.list(xt, context)
    if words.n_iters > 0:
        # The first member, validated once (the door: `n_iters * K > 0`, K >= 1).
        try:
            built = dart_first_request(fields, words.seed, context)
        except error:
            # A fit refused for its first member AND for something the door tested before it (wave 5 audit A3b):
            # the door's order, on this failure path only (no cost to a fit that passes).
            _dart_earlier_refusals(fields, names, previous, missing, xt, words, y, n, classes, classifier)
            raise error^
        first = built[0]
        first_fields = built[1]
        _ = py_call(pins.append, built[2])
    var plan = _dart_public_plan(model, xt, context, classifier)
    plan.params = _dart_params(fields, 0 if classifier else 1, words, built, plan.route)
    plan.classes = classes
    # The previous fit's state (its kept device forest included) goes before the new one is made, as the door
    # dropped its side record and resident forest at the start of a refit (wave 5 audit A3: it was kept until
    # the new owner replaced it, two forests alive through the fit). The plan above was read first.
    member_held_drop(model)
    var call = member_new(plan)
    call.x = MemberMatrix(x, n, d, MEMBER_F32)
    call.y = MemberMatrix(y, n, 1, MEMBER_I32 if classifier else MEMBER_F32)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = pins
        _ = first_fields
        _ = missing
        _ = previous
        _ = first
        _ = names
        _ = xt
        member_free(plan, call)
        var text = String(error)
        if text == "Input y contains NaN or infinity." or text == "y must hold both classes":
            # `dart_starts`' refusals: the door raised them before the clear.
            _dart_restore(fields, names, previous, missing)
        raise error^
    var state = call.state
    var lent = List[Int64]()
    var lent_pins = Python.list()
    var key = _DartKey()
    try:
        var blocks = _dart_blocks(plan, state)
        _dart_pack(fields, blocks, first, first_fields, words.seed, context, lent, lent_pins)
        # OBLIGATION 4 (w7 round 3 R3-TREE): the key's reads (`n_classes_`, the fitted sequences, a K == 1
        # `init_score_` converted) are between NEW and the keep: a raise there frees the new state too.
        key = _dart_key(fields, _dart_k(fields), d)
    except error:
        member_free(plan, call)
        raise error^
    _ = _dart_keep(model, xt, context, pins, plan, state, key, lent, lent_pins)


def _dart_k(fields: PythonObject) raises -> Int:
    """The fitted class-score count (`n_classes_`; 1 for a regressor or a
    binary classifier), as the door's predict read it."""
    return Int(py=_int(py_get(fields, "n_classes_", _P(1))))


def dart_public_fit(model: PythonObject, args: PythonObject, classifier: Bool, context: PythonObject) raises -> PythonObject:
    """DARTRegressor / DARTClassifier `fit` (the door's `dart_fit`)."""
    var fields = py_fields(model)
    var x = _x_f32(args[0], context)
    if not classifier:
        var y32 = admit_f32(args[1], 1, "y", context, finite=False)
        _y_rows_check(y32.rows, x.rows)
        _dart_public_fit_run(model, fields, x.address, x.rows, x.cols, y32.address, 0, False, context)
        _ = x  # owner pins: the views above read their words
        _ = y32
        return model
    var labels = trees_encode_labels(args[1], labels_scope(model, context))
    py_setitem(fields, "classes_", labels.classes)
    var K = len(labels.classes)
    if K < 2:
        raise Error("y must hold at least two classes")
    _y_rows_check(labels.n, x.rows)
    var kind = 1 if K == 2 else 2
    py_setitem(fields, "_KIND", _P(kind))
    # The member reads the int32 codes and makes the float32 targets itself
    # (the door cast them with the glue first: the same words).
    _dart_public_fit_run(model, fields, x.address, x.rows, x.cols, trees_address(labels.codes), K, True, context)
    _ = labels  # the codes are read through their address above
    _ = x  # owner pin: the view above reads its words
    return model


def _dart_hold(model: PythonObject, fields: PythonObject, xt: PythonObject, K: Int, d: Int, classifier: Bool,
    context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state when the fitted sequences are
    still the ones it was kept with; else (load, unpickle, clone, a replaced
    sequence) the fields imported ONCE into a new state and kept under their
    own identities (nothing is re-pointed: the per-tree arrays are copies
    and read-only)."""
    var key = _dart_key(fields, K, d)
    var held = member_held_object_view(model, xt, context, key.views, key.words)
    if held.published:
        return held^
    var plan = _dart_public_plan(model, xt, context, classifier)
    if len(plan.params) < _HEAD:
        # A predict-only state: the kind word and no member slots (MEMBER_OP_NEW
        # reads nothing else before an import; a fit always makes its own).
        var params = List[Float64](length=_HEAD, fill=0.0)
        params[0] = 0.0 if classifier else 1.0
        plan.params = params^
    # The read-only rule of the mirrored arrays (the door applied it when it
    # built its kept device forest from them): the state below is a copy.
    _dart_freeze(fields, context)
    var lent = List[Int64]()
    var lent_pins = Python.list()
    var state = _dart_state_lent(model, fields, context, PythonObject(None), plan, lent, lent_pins, True)
    var owner = _dart_keep(model, xt, context, Python.list(xt, context), plan, state, key, lent, lent_pins)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def _dart_run(held: MemberHeldView, operation: Int, x: Int, n: Int, d: Int, dst: Int, cols: Int, dtype: Int) raises:
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(x, n, d, MEMBER_F32)
    call.dst = MemberMatrix(dst, n, cols, dtype)
    var py = Python()
    with GILReleased(py):
        _ = member_call(held.plan.member, operation, call)


struct _DartInput(Movable):
    """One predict's admitted X, its width checked against the fitted one
    (the door's `_dart_raw` order: fitted, X, width), and the fitted K."""
    var x: PythonObject
    var address: Int
    var n: Int
    var d: Int
    var k: Int

    def __init__(out self, x: PythonObject, address: Int, n: Int, d: Int, k: Int):
        self.x = x
        self.address = address
        self.n = n
        self.d = d
        self.k = k


def _dart_input(fields: PythonObject, X: PythonObject, context: PythonObject) raises -> _DartInput:
    if not py_contains(fields, "trees_"):
        raise Error("RuntimeError: this estimator is not fitted yet")
    var x = _x_f32(X, context)
    var fitted = Int(py=_int(fields["n_features_in_"]))
    trees_check_features(x.cols, fitted)
    var admitted = _DartInput(x.array, x.address, x.rows, x.cols, _dart_k(fields))
    _ = x
    return admitted^


def _dart_scores(model: PythonObject, fields: PythonObject, X: PythonObject, operation: Int, classifier: Bool,
    context: PythonObject) raises -> PythonObject:
    """predict (regressor: K * n raw float64), decision_function (n x K, a
    1-D n for K == 1) or predict_proba (n x 2 or n x K), RUN by the held
    state; zero rows return the door's empty result without the hold."""
    var input = _dart_input(fields, X, context)
    var n = input.n
    var K = input.k
    var cols = 1 if (operation == MEMBER_OP_PREDICT or (operation == MEMBER_OP_DECISION and K == 1)) else (
        2 if K == 1 else K)
    var out = admitted_vector(n * cols, "<f8", context)
    if n > 0:
        var xt = _xt(fields, context)
        var held = _dart_hold(model, fields, xt, K, input.d, classifier, context)
        _dart_run(held, operation, input.address, n, input.d, trees_address(out), cols, MEMBER_F64)
        _ = held.keeper
    _ = input.x  # keep X alive through the member call above
    if cols == 1:
        return out
    return trees_reshape(out, Python.tuple(n, cols), context)


def dart_public_codes(model: PythonObject, fields: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """DARTClassifier's predicted class codes (int32), undecoded (the door's
    `dart_codes`)."""
    var input = _dart_input(fields, X, context)
    var n = input.n
    var codes = admitted_vector(n, "<i4", context)
    if n > 0:
        var xt = _xt(fields, context)
        var held = _dart_hold(model, fields, xt, input.k, input.d, True, context)
        _dart_run(held, MEMBER_OP_PREDICT, input.address, n, input.d, trees_address(codes), 1, MEMBER_I32)
        _ = held.keeper
    _ = input.x
    return codes


def dart_public_predict(model: PythonObject, args: PythonObject, classifier: Bool, context: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    if not classifier:
        return _dart_scores(model, fields, args[0], MEMBER_OP_PREDICT, False, context)
    return trees_decode_labels(fields["classes_"], dart_public_codes(model, fields, args[0], context), context)


def dart_public_decision(model: PythonObject, args: PythonObject, classifier: Bool, context: PythonObject) raises -> PythonObject:
    return _dart_scores(model, py_fields(model), args[0], MEMBER_OP_DECISION, classifier, context)


def dart_public_proba(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    return _dart_scores(model, py_fields(model), args[0], MEMBER_OP_PREDICT_PROBA, True, context)
