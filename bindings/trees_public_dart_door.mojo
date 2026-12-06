# SPDX-License-Identifier: Apache-2.0
# DARTRegressor / DARTClassifier's UNPACK / PACK helpers and RandomTreesEmbedding's public operations
# (bindings/mojolearn/_expansion_trees.py), one native call each. Moved WHOLE, text unchanged, out of
# bindings/trees_public_boost_door.mojo (lane family-host-split-1, 2026-11-28).
# DART's public fit / predict / decision_function / predict_proba are the Dart member's adapter since lane
# typed-core-L3 (wave 4, 2026-12-04): bindings/member_dart_boundary_door.mojo `dart_public_*`, over the
# member gbdt/dart_member.mojo held from fit to predict (bindings/member_held_view_door.mojo). This file keeps
# what that adapter and the member's meta PACK share: the settings (`dart_words`, `dart_member_shape`), the first
# member's constructor checks (`dart_first_request`), the PACK of the fitted blocks (`dart_pack_blocks`) and the
# read-only rule of the mirrored arrays (`_dart_freeze`). Deleted here (recoverable at f2ed0dbf1e): the door's own
# fit (`_dart_boost`, `dart_fit`, `dart_pack_rounds`) and predict (`_DART_SLOT` side record, `_dart_key`,
# `_dart_words`, `_dart_forest`, `_dart_resident_predict`, `_dart_raw`, `_dart_raw_rows`, `dart_codes`,
# `dart_predict`, `dart_decision_function`, `dart_predict_proba`): the member runs the same RUN and predict
# entries (dart_rounds_run; XD_PREDICT or the kept XD_FOREST_PREPARE / XD_FOREST_PREDICT; the glue codes,
# transpose, argmax, stack and softmax) and keeps its device forest per fitted state.
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem, py_fields, py_item
from bindings.trees_public_inputs_door import (
    trees_builtins,
    trees_table,
    trees_reshape,
    trees_address,
    trees_freeze,
)
from bindings.admitted_input_unpack import AdmittedX, admitted_vector
from bindings.admitted_input_run import AdmittedXView
from xtrees.trees_forest_run import trees_check_features, forest_export_dtype
from core.trees_dart_rounds_run import (
    DartWords, DART_M_OFF_START, DART_M_OFF_N, DART_M_NODE_START, DART_M_NODES, DART_M_LEAF_START, DART_M_LEAF_N,
    DART_M_VAL_START, DART_M_VAL_N, DART_M_COLS, DART_M_TREES, DART_M_OUTPUTS, DART_M_WORDS, DartMemberShape,
)
from bindings.trees_meta_validate_unpack import meta_seed as _seed
from xtrees.trees_boost_run import (
    _sub_seed, _dart_thr,
    rte_fit_run, rte_numbering_run, rte_transform_run,
)
from bindings.trees_public_forest_door import (
    forest_refresh,
    forest_capture_mode,
    forest_export_handle,
    forest_key,
    _int,
    _float,
    _truthy,
    forest_config,
    forest_et_store_fit,
    _x_for,
    _finite_or_refuse,
    _model_list,
    _report_engine,
)
from core.forest_fit_request import XF_CAP_DEVICE_SCAN
from xtrees.trees_forest_run import forest_export_selection
from bindings.trees_keys_unpack import trees_keys
from core.forest_calls import xf_caps
from xtrees.trees_forest_run import _refuse
from bindings.p3nc_fitted_freeze_unpack import fitted_freeze, fitted_is_freezable
from bindings.p3nc_fitted_freeze_pack import _fitted_slot
from bindings.trees_public_boost_common_door import (
    _xt, _xr, _P, _F, _i32_word, _x_f32, trees_block_copy,
    _new_member, _member_like, _fitted, _member_store,
)


# -------------------------------------------------------------------- DART




# Lane py-trees (2026-11-14): the round loop (`_dart_bag`, `_dart_cols`,
# `_dart_member`, `_dart_member_fit` and the loop body of `_dart_boost`) moved
# to core/trees_dart_rounds_run.mojo (`dart_rounds_run`) on typed values;
# this door keeps UNPACK (fields, starts, the first member's validated request)
# and PACK (the `trees_` members and their leaf values).


def _dart_first_member(fields: PythonObject, max_depth: PythonObject, seed: Int,
                       context: PythonObject) raises -> PythonObject:
    """`_dart_member`'s first member: a one-tree RandomForestRegressor whose
    constructor checks run once (`forest_refresh`, `forest_capture_mode`, the
    criterion check). Every later member holds the same validated fields with
    its own seed (`_member_like` at PACK). Returns `(member, fields copy)`."""
    var settings = Python.dict()
    py_setitem(settings, "n_estimators", _P(1))
    py_setitem(settings, "bootstrap", PythonObject(False))
    py_setitem(settings, "max_features", _F(1.0))
    py_setitem(settings, "max_depth", max_depth)
    py_setitem(settings, "max_leaves", _int(fields["num_leaves"]))
    py_setitem(settings, "min_samples_leaf", _int(fields["min_child_samples"]))
    py_setitem(settings, "n_bins", _int(fields["max_bin"]))
    py_setitem(settings, "random_state", _P(_sub_seed(seed, 0)))
    # Every one-tree member stores the ensemble's device (the later members
    # copy this member's validated fields, `_member_like`).
    py_setitem(settings, "device", py_get(fields, "device"))
    py_setitem(settings, "n_streams", _P(1))
    py_setitem(settings, "numeric_mode", py_get(fields, "numeric_mode"))
    var tree = _new_member(context["trees_rf_regressor"], settings, context)
    var tf = forest_refresh(tree, "rf_regressor", context)
    _ = forest_capture_mode(tf, context)
    if Int(py=tf["_cfg"]["criterion"]) != Int(py=context["trees_rf_tables"]["reg_criteria"]["squared_error"]):
        raise Error("a DART member fits squared_error")
    return Python.tuple(tree, py_call(trees_builtins().dict, tf))


def dart_words(fields: PythonObject, context: PythonObject) raises -> DartWords:
    """UNPACK: the estimator's DART settings (`DartWords`), read once with
    the checks `_DARTBase._boost` applies to them. The Dart member's
    admission (providers/python/member_dart_boundary_door.mojo) reads the
    same words."""
    var freq = Int(py=_int(fields["subsample_freq"]))
    var frac = Float64(py=_float(fields["subsample"]))
    var bag = freq > 0 and frac < 1.0
    var bag_seed = _seed(fields["bagging_seed"], context) if bag else 0
    var col_frac = Float64(py=_float(fields["colsample_bytree"]))
    var col_seed = 0
    var col_seed_refusal = String("")
    if col_frac < 1.0:
        # Read where the fit samples columns (the count needs d): an invalid
        # seed is refused by that fit, in `_seed`'s words.
        try:
            col_seed = _seed(fields["feature_fraction_seed"], context)
        except error:
            col_seed_refusal = String(error)
    return DartWords(
        n_iters=Int(py=_int(fields["n_estimators"])), node_cap=2 * Int(py=_int(fields["num_leaves"])) - 1,
        skip_thr=_dart_thr(Float64(py=_float(fields["skip_drop"]))),
        uniform=1 if _truthy(fields["uniform_drop"]) else 0, xgb=1 if _truthy(fields["xgboost_dart_mode"]) else 0,
        max_drop=Int(py=_int(fields["max_drop"])), drop_rate=Float64(py=_float(fields["drop_rate"])),
        lr=Float64(py=_float(fields["learning_rate"])), lam=Float64(py=_float(fields["reg_lambda"])),
        l1=Float64(py=_float(fields["reg_alpha"])), mds=Float64(py=_float(fields["max_delta_step"])),
        bag=bag, bag_freq=freq, bag_frac=frac, bag_seed=bag_seed, col_frac=col_frac, col_seed=col_seed,
        col_seed_refusal=col_seed_refusal, seed=_seed(fields["random_state"], context),
        drop_seed=_seed(fields["drop_seed"], context))


def dart_member_shape(fields: PythonObject) raises -> DartMemberShape:
    """UNPACK: the settings every DART member's fit reads (`DartMemberShape`,
    bindings/trees_dart_rounds_run.mojo), as `_dart_first_member` passes
    them to its one-tree RandomForestRegressor."""
    var depth_param = fields["max_depth"]
    var depth = -1 if depth_param is None else Int(py=_int(depth_param))
    return DartMemberShape(max_depth=depth, num_leaves=Int(py=_int(fields["num_leaves"])),
                           min_child_samples=Int(py=_int(fields["min_child_samples"])),
                           max_bin=Int(py=_int(fields["max_bin"])))


def dart_max_depth(fields: PythonObject) raises -> PythonObject:
    """The members' `max_depth`: None for a nonpositive or absent depth."""
    var depth_param = fields["max_depth"]
    return PythonObject(None) if depth_param is None or Int(py=_int(depth_param)) <= 0 else _int(depth_param)


def _copy_block(dst: Int, src: Int, count: Int):
    """`count` 4-byte words from a member state's arena into a public Array
    (the one copy the door's fit made from its rounds, `dart_member_into`)."""
    if count > 0:
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst),
                      src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src), count=4 * count)


def dart_pack_blocks(fields: PythonObject, arenas: List[Int], members: Int, count: Int, coefs: Int, n_coefs: Int,
                     weights: Int, n_weights: Int, starts: List[Float64], K: Int, d: Int, first: PythonObject,
                     first_fields: PythonObject, seed: Int, context: PythonObject, mut lent: List[Int64],
                     lent_pins: PythonObject) raises:
    """PACK of a DART fit from a fitted member state's EXPORT views
    (gbdt/dart_member.mojo blocks 0..8; lane typed-core-L3, wave 4):
    `init_score_`, `n_classes_`, the `trees_` members in tree order (member 0
    is `first`, the others hold `first_fields` with their own seed), each with
    its five model Arrays, its dimensions and its leaf values, and the tree
    coefficients and weights. `arenas`: the six arena addresses (offsets,
    colid, quesval, left_child, leaves, leaf values); `members`: `count` x
    DART_M_WORDS float64 member words. Each word is copied ONCE into its
    public Array, as the door's fit copied its rounds (`dart_member_into`,
    which this replaces); the per-tree arrays are exported read-only as
    before. The public fit and the Dart member's PACK both call this.

    `lent_pins` a Python list (the public fit, wave 7b TREE-D D2: THE LENT TREES, gbdt/dart_member.mojo
    DART_FLAG_LEND): per tree, the address and word count of its `_offsets`, `_colid`, `_quesval`,
    `_left_child` and leaf values are appended to `lent` (DART_LEND_WORDS per tree) and the per-tree list of its
    arrays and its leaf values to `lent_pins`, for the owner to pin; None (a meta caller's PACK): nothing is
    collected. Per tree: ten word appends and two list appends, in the loop PACK already runs."""
    var inits = Python.list()
    for c in range(len(starts)):  # driver-loop: over the K class starts (PACK)
        _ = py_call(inits.append, _F(starts[c]))
    py_setitem(fields, "init_score_", inits[0] if K == 1 else inits)
    py_setitem(fields, "n_classes_", _P(K))
    var cls = context["trees_rf_regressor"]
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=members)
    var trees = Python.list()
    var tree_values = Python.list()
    for j in range(count):  # driver-loop: over the fitted member trees (PACK, once per fit)
        var base = j * DART_M_WORDS
        var tree = first if j == 0 else _member_like(cls, first_fields, _sub_seed(seed, j))
        var node = Int(words[base + DART_M_NODE_START])
        var nodes = Int(words[base + DART_M_NODES])
        var counts: List[Int] = [Int(words[base + DART_M_OFF_N]), nodes, nodes, nodes, Int(words[base + DART_M_LEAF_N])]
        var firsts: List[Int] = [Int(words[base + DART_M_OFF_START]), node, node, node,
                                 Int(words[base + DART_M_LEAF_START])]
        var arrays = Python.list()
        var lending = lent_pins is not None
        for f in range(5):  # driver-loop: over the five model arrays
            var array = admitted_vector(counts[f], forest_export_dtype(f), context)
            var address = trees_address(array)
            _copy_block(address, arenas[f] + 4 * firsts[f], counts[f])
            _ = py_call(arrays.append, array)
            if lending and f < 4:
                lent.append(Int64(address))
                lent.append(Int64(counts[f]))
        var value_count = Int(words[base + DART_M_VAL_N])
        var values = admitted_vector(value_count, "<f4", context)
        var values_address = trees_address(values)
        _copy_block(values_address, arenas[5] + 4 * Int(words[base + DART_M_VAL_START]), value_count)
        if lending:
            lent.append(Int64(values_address))
            lent.append(Int64(value_count))
            # The arrays themselves (this per-tree list is referenced by nothing else; `_member_store` reads it).
            _ = py_call(lent_pins.append, arrays)
            _ = py_call(lent_pins.append, values)
        # Exported read-only, as `_store_model` exports the four node arrays:
        # the member state's kept device forest mirrors these leaf values.
        trees_freeze(values)
        _ = py_call(arrays.append, Python.list(PythonObject(Int(words[base + DART_M_TREES])),
                                               PythonObject(Int(words[base + DART_M_OUTPUTS]))))
        _member_store(tree, arrays, Int(words[base + DART_M_COLS]))
        _ = py_call(trees.append, tree)
        _ = py_call(tree_values.append, values)
    py_setitem(fields, "trees_", trees)
    py_setitem(fields, "tree_values_", tree_values)
    var coef_words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=coefs)
    var coef_list = Python.list()
    for i in range(n_coefs):  # driver-loop: over the tree coefficients (trees-sized, PACK)
        _ = py_call(coef_list.append, _F(coef_words[i]))
    var weight_words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=weights)
    var weight_list = Python.list()
    for i in range(n_weights):  # driver-loop: over the tree weights (rounds-sized, PACK)
        _ = py_call(weight_list.append, _F(weight_words[i]))
    py_setitem(fields, "tree_coefs_", coef_list)
    py_setitem(fields, "tree_weights_", weight_list)
    py_setitem(fields, "_bag_at", PythonObject(None))
    py_setitem(fields, "n_features_in_", _P(d))


def dart_first_request(fields: PythonObject, seed: Int, context: PythonObject) raises -> PythonObject:
    """The first member (validated once, `_dart_first_member`) and its rf
    binding: `(member, fields copy, rf binding)`."""
    var built = _dart_first_member(fields, dart_max_depth(fields), seed, context)
    var tf = py_fields(built[0])
    var rf = trees_table(context, String(tf["_fit_numeric_mode"]), "_mojolearn_rf")
    return Python.tuple(built[0], built[1], rf)


def _dart_freeze_one(value: PythonObject, cls: PythonObject, mut admitted: Bool, context: PythonObject) raises:
    """`fitted_freeze(value)`, skipped for an exact Array already read-only.
    The Array storage layout is admitted once per freeze walk (`admitted`);
    after that the `_readonly` slot is a native member read. A fresh fit
    exports every array the kept forest mirrors frozen already (the node
    arrays in `_store_model`, the leaf values at DART's PACK), so the first
    predict after a fit reads T*5 flags instead of running T*5 full
    admissions and slot writes (lane fb-infer/A, 2026-11-17: that first
    predict is every timed predict of a fit-then-predict caller)."""
    if py_type(value) is cls:
        if not admitted:
            admitted = fitted_is_freezable(value, context)
        if admitted and _fitted_slot(value, "_readonly") is PythonObject(True):
            return
    _ = fitted_freeze(value, context)


def _dart_freeze(fields: PythonObject, context: PythonObject) raises:
    """The read-only rule (p3nc_fitted_freeze) for every array the kept
    forest mirrors: each tree's node arrays and leaf values. Once per
    fitted model (the first predict); arrays already read-only (a fit's own
    exports) are only checked."""
    var trees = fields["trees_"]
    var values = fields["tree_values_"]
    var count = min(len(trees), len(values))
    var cls = context["array_class"]
    var admitted = False
    for i in range(count):  # driver-loop: over the T fitted trees, once per fitted model
        var tf = py_fields(trees[i])
        _dart_freeze_one(tf["_offsets"], cls, admitted, context)
        _dart_freeze_one(tf["_colid"], cls, admitted, context)
        _dart_freeze_one(tf["_quesval"], cls, admitted, context)
        _dart_freeze_one(tf["_left_child"], cls, admitted, context)
        _dart_freeze_one(values[i], cls, admitted, context)


# ---------------------------------------------------- RandomTreesEmbedding


def _rte_validate(fields: PythonObject, context: PythonObject) raises:
    """`RandomTreesEmbedding._validate_params`."""
    if _truthy(fields["sparse_output"]):
        _refuse("sparse_output=True", "the NumPy-free layer has no sparse container; the dense"
                + " one-hot is returned.")
    if fields["n_jobs"] is not None or _truthy(fields["verbose"]) or _truthy(fields["warm_start"]):
        _refuse("n_jobs/verbose/warm_start", "not carried in pass 1.")
    _ = _seed(fields["random_state"], context)


# Each embedding operation is three steps (lane dw-trees-boost, 2026-11-21):
#   UNPACK  the checks, X admitted once, the seed, the glue entry; for a fit
#           the embedding's forest assembled with its constructor state and
#           its configuration read once as plain values (`forest_config`);
#           for a transform the forest's model arrays through the forest
#           door's descriptor (`_model_list`), never by name.
#   RUN     typed calls only (xtrees/trees_boost_run.mojo): `rte_fit_run`
#           (the targets, their float32 words, `forest_request` + XF_FIT;
#           lane bm-rest-rte, 2026-11-23), `rte_numbering_run`,
#           `rte_transform_run`.
#   PACK    the forest's export (`forest_export_handle`) and fields
#           (`forest_et_store_fit`), the fitted attributes, the result Array
#           (allocated before RUN, which writes into it).


def _rte_fit(model: PythonObject, fields: PythonObject, x: AdmittedX, context: PythonObject) raises:
    """`RandomTreesEmbedding.fit` on a C-order float32 X: uniform targets,
    one ExtraTreesRegressor fit, the leaf numbering."""
    # UNPACK
    var d = x.cols
    var seed = _seed(fields["random_state"], context)
    var xt = _xt(fields, context)
    var glue = _xr(xt)
    var settings = Python.dict()
    py_setitem(settings, "n_estimators", _int(fields["n_estimators"]))
    py_setitem(settings, "max_depth", fields["max_depth"])
    py_setitem(settings, "max_features", _P(1))
    py_setitem(settings, "min_samples_split", fields["min_samples_split"])
    py_setitem(settings, "min_samples_leaf", fields["min_samples_leaf"])
    py_setitem(settings, "max_leaf_nodes", fields["max_leaf_nodes"])
    py_setitem(settings, "min_impurity_decrease", fields["min_impurity_decrease"])
    py_setitem(settings, "random_state", _P(seed))
    py_setitem(settings, "numeric_mode", py_get(fields, "numeric_mode"))
    # The embedding's forest stores the embedding's device (it runs in the
    # embedding's run context either way; trees_route_boundary_door).
    py_setitem(settings, "device", py_get(fields, "device"))
    var forest = _new_member(context["trees_et_regressor"], settings, context)
    # The forest's configuration as plain values, read once (the forest
    # door's own fit reads it the same way: `et_fit`).
    var nk = trees_keys()
    var ff = forest_refresh(forest, "et_regressor", context)
    var mode = forest_capture_mode(ff, context)
    var et = trees_table(context, mode, "_mojolearn_trees")
    var config = forest_config(ff, py_item(ff, nk[].k__cfg), "et_regressor", True, context)
    var key = forest_key(et)
    var device_scan = (xf_caps(key) & XF_CAP_DEVICE_SCAN) != 0
    # fb-infer/D (2026-11-17): the fit takes the admitted X itself (the
    # caller's float32 C-order array when borrowed, else the door's own), as
    # 0.8.55 passed `Xa` straight to ExtraTreesRegressor.fit; the forest's
    # own admission borrows it. `_as_array` here made one more serial n x d
    # cast copy of every borrowed X before the fit (RTE fit 160 -> 754 ms on
    # a 1M x 220 float32 X, 35 -> 60 ms on 1M x 10: ~1.5 GB/s, linear in
    # n x d). Neighbours to time: 500k x 64 and any non-board float32 table.
    var xf = _x_for(x.array, True, context)
    _finite_or_refuse(xf, device_scan, context)
    # RUN (lane bm-rest-rte, 2026-11-23): the targets, their float32 words
    # and the forest's XF_FIT on typed values (xtrees/trees_boost_run.mojo).
    # Before: the targets were a Python Array, admitted again as a float32
    # Array, and the fit went through the forest door's Python-object path.
    var handle = rte_fit_run(glue, key, config, xf.address, xf.rows, xf.cols, xf.c_order, device_scan, seed)
    # PACK of the forest: the export into its model Arrays and its fields.
    var result = forest_export_handle(key, handle, forest_export_selection(), context)
    forest_et_store_fit(ff, result, xf.cols)
    _ = xf  # owner pin: the fit above read X through its address
    _fitted(forest)
    _report_engine(forest, context)
    # The forest's model through the forest door's descriptor.
    var arrays = _model_list(ff)
    var n_trees = Int(py=arrays[0].size) - 1
    var nn = _i32_word(arrays[0], n_trees)
    var node_col = admitted_vector(nn, "<i4", context)
    # RUN: the leaf numbering
    var col = rte_numbering_run(glue, trees_address(arrays[3]), trees_address(node_col), nn)
    _ = node_col  # keep the Python object alive through the native call above
    # PACK
    py_setitem(fields, "forest_", forest)
    py_setitem(fields, "_tree_base", trees_block_copy(arrays[0], 0, n_trees, "<i4", context))
    py_setitem(fields, "_node_col", node_col)
    py_setitem(fields, "n_trees_", _P(n_trees))
    py_setitem(fields, "n_output_features_", _P(col))
    py_setitem(fields, "n_features_in_", _P(d))
    _ = arrays^  # the model Arrays stay alive through the reads above


def _rte_transform(fields: PythonObject, x: AdmittedXView, context: PythonObject) raises -> PythonObject:
    """`RandomTreesEmbedding.transform` (`apply`, then the one-hot)."""
    # UNPACK
    if not py_contains(fields, "forest_"):
        raise Error("RuntimeError: this estimator is not fitted yet")
    var n = x.rows
    var d = x.cols
    var fitted = Int(py=_int(fields["n_features_in_"]))
    trees_check_features(d, fitted)
    var xt = _xt(fields, context)
    var glue = _xr(xt)
    var trees = Int(py=_int(fields["n_trees_"]))
    var width = Int(py=_int(fields["n_output_features_"]))
    # the forest's model through the forest door's descriptor, never by name
    var arrays = _model_list(py_fields(fields["forest_"]))
    var addrs = List[Int](capacity=4)
    for i in range(4):  # driver-loop: over the four model arrays `apply` reads
        addrs.append(trees_address(arrays[i]))
    var tree_base = fields["_tree_base"]
    var node_col = fields["_node_col"]
    var nodes = admitted_vector(n * trees, "<i4", context)
    var out = admitted_vector(n * width, "<f8", context)
    # RUN
    rte_transform_run(glue, addrs, x.address, trees_address(nodes), trees_address(tree_base), trees_address(node_col),
                      trees_address(out), n, d, trees, width)
    _ = arrays^  # the model Arrays stay alive through the native calls above
    _ = tree_base
    _ = node_col
    _ = nodes  # keep the Python object alive through the native call above
    _ = out  # keep the Python object alive through the native call above
    # PACK
    return trees_reshape(out, Python.tuple(n, width), context)


def rte_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    _rte_validate(fields, context)
    var x = _x_f32(args[0], context)
    _rte_fit(model, fields, x, context)
    return model


def rte_transform(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    if not py_contains(fields, "forest_"):
        raise Error("RuntimeError: this estimator is not fitted yet")
    var x = _x_f32(args[0], context)
    var out = _rte_transform(fields, x.view(), context)
    _ = x  # owner pin: the view above reads its words
    return out


def rte_fit_transform(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`fit(X).transform(X)` with X converted once."""
    var fields = py_fields(model)
    _rte_validate(fields, context)
    var x = _x_f32(args[0], context)
    _rte_fit(model, fields, x, context)
    var out = _rte_transform(fields, x.view(), context)
    _ = x  # owner pin: the view above reads its words
    return out
