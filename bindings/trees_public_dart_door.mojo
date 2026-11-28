# SPDX-License-Identifier: Apache-2.0
# DARTRegressor / DARTClassifier and RandomTreesEmbedding's public operations (python/mojolearn/_expansion_trees.py),
# one native call each. Moved WHOLE, text unchanged, out of bindings/trees_public_boost_door.mojo (lane
# family-host-split-1, 2026-11-28), which held them beside Bagging and AdaBoost: those two hold a member of any
# family, these two are tree estimators whose members are the forest owner's own trees
# (bindings/trees_public_forest_door.mojo), so this file imports no member door. The kind dispatch
# (`boost_operation_of`, `boost_predict_codes`) stays in bindings/trees_public_boost_door.mojo and calls the entries
# below; the header of that file describes the steps (the round's own `x_trees_dart_open`, the embedding's one
# conversion of X).
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem, py_fields, py_item
from bindings.labels_descriptor_boundary_door import labels_scope
from bindings.py_typed_call import py_call_typed
from bindings.trees_side_records_unpack import trees_side_get, trees_side_put, trees_side_drop, trees_key_same
from bindings.classical_arrays_door import classical_wrap_array
from bindings.trees_public_inputs_door import (
    trees_builtins,
    trees_table,
    trees_reshape,
    trees_address,
    trees_freeze,
    trees_encode_labels,
    trees_decode_labels,
    trees_cast,
)
from bindings.admitted_input_unpack import AdmittedX, admit_f32, admitted_words, admitted_vector
from bindings.admitted_input_run import AdmittedXView
from xtrees.trees_forest_run import trees_check_features, forest_export_dtype
from core.forest_fit_request import ForestFitArgs
from bindings.trees_dart_rounds_run import (
    DartRoundPlan, DartRounds, DartWords, dart_starts, dart_round_plan,
    dart_round_admit, dart_rounds_run, dart_member_into, DART_M_OFF_N, DART_M_NODES,
    DART_M_LEAF_N, DART_M_VAL_N, DART_M_COLS, DART_M_TREES, DART_M_OUTPUTS,
    DartMemberShape, dart_member_request,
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
    _store_model,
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
from xtrees.trees_forest_run import _refuse, _y_rows_check
from bindings.py_trees_resident import (
    TREES_RESIDENT_DART, trees_resident_find, trees_resident_put_native, trees_resident_pin, trees_resident_watch,
    trees_resident_forget, trees_resident_unpin,
)
from bindings.py_model_records import model_identity_key, model_generation
from bindings.p3nc_fitted_freeze_unpack import fitted_freeze, fitted_is_freezable
from bindings.p3nc_fitted_freeze_pack import _fitted_slot
from core.entry_table import EntryRef
from xtrees.dart_abi import XD_CAP_RESIDENT, XD_FOREST_RELEASE
from xtrees.dart_calls import (
    xd_ref, xd_caps, xd_predict, xd_forest_prepare, xd_forest_predict,
    xd_forest_release,
)
from xtrees.glue_calls import xt_positive_codes, xt_softmax_rows, xt_stack_w64
from bindings.trees_public_boost_common_door import (
    _xt, _xr, _xk, _x, _P, _F, _A, _i32_word, _x_f32, _copy_i32, _argmax,
    _new_member, _member_like, _fitted, _member_store,
)


# -------------------------------------------------------------------- DART




# Lane py-trees (2026-11-14): the round loop (`_dart_bag`, `_dart_cols`,
# `_dart_member`, `_dart_member_fit` and the loop body of `_dart_boost`) moved
# to bindings/trees_dart_rounds_run.mojo (`dart_rounds_run`) on typed values;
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


def dart_pack_rounds(model: PythonObject, fields: PythonObject, rounds: DartRounds, starts: List[Float64], K: Int,
                     d: Int, first: PythonObject, first_fields: PythonObject, seed: Int,
                     context: PythonObject) raises:
    """PACK of a DART fit: `init_score_`, `n_classes_`, the `trees_`
    members in tree order (member 0 is `first`, the others hold
    `first_fields` with their own seed), each with its five model Arrays,
    its dimensions and its leaf values, and the tree coefficients and
    weights. The door's fit and the Dart member's PACK both call this."""
    var inits = Python.list()
    for c in range(len(starts)):  # driver-loop: over the K class starts (PACK)
        _ = py_call(inits.append, _F(starts[c]))
    py_setitem(fields, "init_score_", inits[0] if K == 1 else inits)
    py_setitem(fields, "n_classes_", _P(K))
    var cls = context["trees_rf_regressor"]
    var trees = Python.list()
    var tree_values = Python.list()
    for j in range(rounds.count()):  # driver-loop: over the fitted member trees (PACK, once per fit)
        var tree = first if j == 0 else _member_like(cls, first_fields, _sub_seed(seed, j))
        var counts: List[Int] = [rounds.word(j, DART_M_OFF_N), rounds.word(j, DART_M_NODES),
                                 rounds.word(j, DART_M_NODES), rounds.word(j, DART_M_NODES),
                                 rounds.word(j, DART_M_LEAF_N)]
        var arrays = Python.list()
        var dst = List[Int]()
        for f in range(5):  # driver-loop: over the five model arrays
            var array = admitted_vector(counts[f], forest_export_dtype(f), context)
            dst.append(trees_address(array))
            _ = py_call(arrays.append, array)
        var values = admitted_vector(rounds.word(j, DART_M_VAL_N), "<f4", context)
        dst.append(trees_address(values))
        dart_member_into(rounds, j, dst)
        _ = arrays  # the Arrays own the addresses written above
        _ = values
        # Exported read-only, as `_store_model` exports the four node arrays:
        # the kept device forest mirrors these leaf values (`_dart_freeze`
        # then only reads the flag at the first predict).
        trees_freeze(values)
        _ = py_call(arrays.append, Python.list(PythonObject(rounds.word(j, DART_M_TREES)),
                                               PythonObject(rounds.word(j, DART_M_OUTPUTS))))
        _member_store(tree, arrays, rounds.word(j, DART_M_COLS))
        _ = py_call(trees.append, tree)
        _ = py_call(tree_values.append, values)
    py_setitem(fields, "trees_", trees)
    py_setitem(fields, "tree_values_", tree_values)
    var coefs = Python.list()
    for i in range(len(rounds.coefs)):  # driver-loop: over the tree coefficients (trees-sized, PACK)
        _ = py_call(coefs.append, _F(rounds.coefs[i]))
    var weights = Python.list()
    for i in range(len(rounds.weights)):  # driver-loop: over the tree weights (rounds-sized, PACK)
        _ = py_call(weights.append, _F(rounds.weights[i]))
    py_setitem(fields, "tree_coefs_", coefs)
    py_setitem(fields, "tree_weights_", weights)
    py_setitem(fields, "_bag_at", PythonObject(None))
    py_setitem(fields, "n_features_in_", _P(d))


def dart_first_request(fields: PythonObject, seed: Int, context: PythonObject) raises -> PythonObject:
    """The first member (validated once, `_dart_first_member`) and its rf
    binding: `(member, fields copy, rf binding)`."""
    var built = _dart_first_member(fields, dart_max_depth(fields), seed, context)
    var tf = py_fields(built[0])
    var rf = trees_table(context, String(tf["_fit_numeric_mode"]), "_mojolearn_rf")
    return Python.tuple(built[0], built[1], rf)


def _dart_boost(model: PythonObject, fields: PythonObject, x: AdmittedXView, y32: AdmittedXView, K: Int, kind: Int,
                context: PythonObject) raises -> PythonObject:
    """`_DARTBase._boost`: UNPACK into `DartRoundPlan` (`dart_words`,
    `dart_starts`, `dart_round_plan`), the typed round loop
    (`dart_rounds_run`), then PACK (`dart_pack_rounds`)."""
    var n = x.rows
    var d = x.cols
    var xt = _xt(fields, context)
    var words = dart_words(fields, context)
    var glue = _xr(xt)
    var starts = dart_starts(glue, y32.address, y32.rows, K, kind)
    # A failed fit leaves no previous fit's trees behind (as before).
    py_setitem(fields, "trees_", Python.list())
    py_setitem(fields, "tree_values_", Python.list())
    py_setitem(fields, "tree_coefs_", Python.list())
    py_setitem(fields, "tree_weights_", Python.list())
    py_setitem(fields, "_bag_at", PythonObject(None))
    # TOMBSTONE: A8C_BOOST_HOST_FINITE_SCAN (removed: superseded by the open's device test) deleted 2026-11-09 by aef0ae764d; code recoverable at aef0ae764d^.
    # Restore: git apply experiments/removed/A8C_BOOST_HOST_FINITE_SCAN.patch
    # (the DART door's host finite scan of X; `x_trees_dart_open` tests the X it uploads, xtrees/dart_device.mojo,
    # the host column in xtrees/dart_host.mojo, and the refusal is mapped to TREES_NONFINITE at the open in
    # bindings/trees_dart_rounds_run.mojo)
    # `_dart_device`: the round's entries and the leaf-value cap. Resolved
    # once for the whole fit (lane entry-table-zero-alloc).
    var dart = xd_ref(_xk(xt))
    dart_round_admit(dart, words.n_iters, K, words.node_cap)
    # The first member, validated once, and its fit request (UNPACK); the
    # rows, columns and seed slots are rewritten per member in RUN.
    var first = PythonObject(None)
    var first_fields = PythonObject(None)
    var forest = dart  # replaced below when a member is fitted
    var request = ForestFitArgs(0, 0, List[Int](), List[Float64](), List[UInt8](), -1)
    if words.n_iters * K > 0:
        var built = dart_first_request(fields, words.seed, context)
        first = built[0]
        first_fields = built[1]
        forest = forest_key(built[2])
        # The typed request (lane bm-trees: `dart_member_request`, from the
        # estimator's settings, not read back from the Python member's
        # `_cfg`). Once per fit; the X, y and trailing words stay 0.
        request = dart_member_request(dart_member_shape(fields), words.seed, n, d)
    var plan = dart_round_plan(words, dart, _xk(xt), forest, x.address, y32.address, starts.copy(), n, d, K, kind)
    var rounds = dart_rounds_run(plan, request^)
    dart_pack_rounds(model, fields, rounds, starts, K, d, first, first_fields, words.seed, context)
    return model


def dart_fit(model: PythonObject, args: PythonObject, classifier: Bool, context: PythonObject) raises -> PythonObject:
    """DARTRegressor / DARTClassifier `fit`."""
    var fields = py_fields(model)
    # The previous fit's cached address lists hold its trees: drop them now,
    # with its kept device forest.
    trees_side_drop(_DART_SLOT, model)
    trees_resident_forget(model_identity_key(model))
    var x = _x_f32(args[0], context)
    if not classifier:
        var y32 = admit_f32(args[1], 1, "y", context, finite=False)
        _y_rows_check(y32.rows, x.rows)
        var fitted = _dart_boost(model, fields, x.view(), y32.view(), 1, 0, context)
        _ = x  # owner pins: the views above read their words
        _ = y32
        return fitted
    var labels = trees_encode_labels(args[1], labels_scope(model, context))
    py_setitem(fields, "classes_", labels.classes)
    var K = len(labels.classes)
    if K < 2:
        raise Error("y must hold at least two classes")
    _y_rows_check(labels.n, x.rows)
    var codes = admitted_vector(labels.n, "<f4", context)
    trees_cast(trees_address(labels.codes), "<i4", trees_address(codes), "<f4", labels.n, context)
    _ = codes  # keep the Python object alive through the native call above
    var y32 = admitted_words(codes, trees_address(codes), labels.n, 1)
    _ = codes  # keep the Python object alive through the native call above
    var kind = 1 if K == 2 else 2
    py_setitem(fields, "_KIND", _P(kind))
    var _keep_ret_codes = _dart_boost(model, fields, x.view(), y32.view(), 1 if K == 2 else K, kind, context)
    _ = codes  # keep the Python object alive through the native call above
    _ = x  # owner pin: the view above reads its words
    return _keep_ret_codes^


comptime _DART_SLOT = "trees_dart_forest_v2"


def _dart_key(model: PythonObject, fields: PythonObject, K: Int) raises -> PythonObject:
    """The validity key of the kept DART forest (N003, ne1-a-trees,
    2026-11-06): K, the model's generation word (bindings/py_model_records:
    a refit, set_params or __setstate__ bumps it), the identities of the
    three per-tree sequences and `init_score_`, and the sequences' lengths.
    Nine words, no per-tree walk: the O(T) identity walk of every tree's
    arrays it replaces cost about 9T Python reads per predict. The per-tree
    arrays the kept forest mirrors are frozen when it is built
    (`_dart_freeze`), so they cannot change in place; a sequence replaced by
    assignment changes its identity. Not noticed (as for any list a family
    does not own): an item assigned INTO an existing fitted list."""
    var trees = fields["trees_"]
    var values = fields["tree_values_"]
    var tree_coefs = fields["tree_coefs_"]
    return Python.list(PythonObject(K), PythonObject(model_generation(model)), trees, values, tree_coefs,
                       fields["init_score_"], PythonObject(len(trees)), PythonObject(len(values)),
                       PythonObject(len(tree_coefs)))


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


def _dart_words(values: PythonObject, code: String, typestr: String, context: PythonObject) raises -> PythonObject:
    """One flat native array of a Python list of words (UNPACK, once per
    fitted state): its address is what the native DART calls read."""
    var store = py_call(context["array_type"], PythonObject(code), values)
    return classical_wrap_array(store, Python.tuple(len(values)), typestr, "C", context)


def _dart_forest(model: PythonObject, fields: PythonObject, K: Int, context: PythonObject) raises -> PythonObject:
    """`(key, colids, quesvals, lefts, leaf_values, sizes, coefs, starts, T)`:
    the per-tree words the native DART predict reads (xtrees/dart_abi.mojo
    XD_PREDICT / XD_FOREST_PREPARE), as flat int64 / float64 arrays built once
    per fitted state and kept in the native side table (lane perf-trees-owed,
    2026-11-06; lane calltable-gbdt-forest-dart, 2026-11-11: flat arrays, not
    Python lists the callee walked on every predict). The key holds the
    arrays, so the cached addresses stay valid; a replaced tree, array or
    sequence item changes the key and the arrays are rebuilt. The addresses
    and values are the ones the per-call build produced, so the launch and
    its bits are unchanged."""
    var key = _dart_key(model, fields, K)
    var held = trees_side_get(_DART_SLOT, model)
    if held is not None and trees_key_same(held[0], key):
        return held
    var b = trees_builtins()
    var cols = Python.list()
    var ques = Python.list()
    var lefts = Python.list()
    var vals = Python.list()
    var sizes = Python.list()
    var coefs = Python.list()
    var trees = fields["trees_"]
    var values = fields["tree_values_"]
    var tree_coefs = fields["tree_coefs_"]
    var count = min(len(trees), min(len(values), len(tree_coefs)))
    for i in range(count):  # driver-loop: over the T fitted trees (one address per tree and array)
        var tf = py_fields(trees[i])
        var lo = _i32_word(tf["_offsets"], 0)
        _ = py_call(cols.append, _P(trees_address(tf["_colid"]) + 4 * lo))
        _ = py_call(ques.append, _P(trees_address(tf["_quesval"]) + 4 * lo))
        _ = py_call(lefts.append, _P(trees_address(tf["_left_child"]) + 4 * lo))
        _ = py_call(vals.append, _A(values[i]))
        _ = py_call(sizes.append, _P(_i32_word(tf["_offsets"], 1) - lo))
        _ = py_call(coefs.append, _float(tree_coefs[i]))
    var init = fields["init_score_"]
    var starts = Python.list(_float(init)) if K == 1 else py_call(b.list, py_call(b.map, b.float, init))
    var record = Python.list(key, _dart_words(cols, "q", "<i8", context), _dart_words(ques, "q", "<i8", context),
                             _dart_words(lefts, "q", "<i8", context), _dart_words(vals, "q", "<i8", context),
                             _dart_words(sizes, "q", "<i8", context), _dart_words(coefs, "d", "<f8", context),
                             _dart_words(starts, "d", "<f8", context), PythonObject(count))
    _ = trees_side_put(_DART_SLOT, model, record)
    return record


def _dart_resident_predict(model: PythonObject, fields: PythonObject, forest: PythonObject, xt: PythonObject,
                           dart: EntryRef, x_addr: Int, n: Int, d: Int, K: Int, score: PythonObject,
                           context: PythonObject) raises:
    """DART's raw score over the device-kept forest (N039 / N041): the
    forest is uploaded once per fitted model (XD_FOREST_PREPARE) and kept in
    the tree resident table under the model's identity and generation, the
    dimensions and the identities of the fitted sequences, with the image's
    native XD_FOREST_RELEASE as its release; a predict uploads X only. Same
    buffers, same launch: no bit change."""
    var nt = Int(py=forest[8])
    var mirrors = List[PythonObject]()
    mirrors.append(fields["trees_"])
    mirrors.append(fields["tree_values_"])
    mirrors.append(fields["tree_coefs_"])
    mirrors.append(fields["init_score_"])
    var words = List[Int]()
    words.append(K)
    words.append(d)
    words.append(nt)
    var model_key = model_identity_key(model)
    var generation = model_generation(model)
    var handle = trees_resident_find(model_key, generation, TREES_RESIDENT_DART, xt, words, mirrors)
    var kept = handle > 0
    if not kept:
        _dart_freeze(fields, context)
        var made: List[Int] = [0, 0]
        handle = xd_forest_prepare(dart, trees_address(forest[1]), trees_address(forest[2]), trees_address(forest[3]),
                                   trees_address(forest[4]), trees_address(forest[5]), trees_address(forest[6]),
                                   trees_address(forest[7]), Int(made.unsafe_ptr()), d, K, nt)
        var made_bytes = made[1]
        _ = made
        _ = forest  # keep the flat arrays alive through the native call above
        try:
            if trees_resident_watch(model, model_key):
                kept = trees_resident_put_native(model_key, generation, TREES_RESIDENT_DART, xt, dart.call,
                                                 XD_FOREST_RELEASE, handle, words^, mirrors^, made_bytes)
        except error:
            _ = xd_forest_release(dart, handle)
            raise error^
    if kept:
        trees_resident_pin(handle)
    try:
        _ = xd_forest_predict(dart, handle, x_addr, trees_address(score), n, d, K)
    finally:
        # End the call's use of the snapshot: unpin a kept one, release one
        # the call owns alone (non-raising on this path).
        if kept:
            trees_resident_unpin(handle)
        else:
            try:
                _ = xd_forest_release(dart, handle)
            except:
                pass
    _ = score  # keep the Python object alive through the native call above


def _dart_raw(model: PythonObject, fields: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_DARTBase._raw`: class-major raw scores (K * n) float64 from ONE
    native walk of every row through every tree."""
    if not py_contains(fields, "trees_"):
        raise Error("RuntimeError: this estimator is not fitted yet")
    var x = _x_f32(X, context)
    var fitted = Int(py=_int(fields["n_features_in_"]))
    trees_check_features(x.cols, fitted)
    var n = x.rows
    var d = x.cols
    var K = Int(py=_int(py_get(fields, "n_classes_", _P(1))))
    var score = admitted_vector(K * n, "<f8", context)
    if n == 0:
        return score
    var forest = _dart_forest(model, fields, K, context)
    var xt = _xt(fields, context)
    var dart = xd_ref(_xk(xt))
    if (xd_caps(dart) & XD_CAP_RESIDENT) != 0:
        _dart_resident_predict(model, fields, forest, xt, dart, x.address, n, d, K, score, context)
    else:
        _ = xd_predict(dart, x.address, trees_address(score), trees_address(forest[1]), trees_address(forest[2]),
                       trees_address(forest[3]), trees_address(forest[4]), trees_address(forest[5]),
                       trees_address(forest[6]), trees_address(forest[7]), n, d, K, Int(py=forest[8]))
    _ = forest  # keep the flat arrays alive through the native call above
    _ = x  # keep the Python object alive through the native call above
    _ = score  # keep the Python object alive through the native call above
    _ = x^
    return score


def _dart_raw_rows(model: PythonObject, fields: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_DARTBase._raw_rows`: (n, K) row-major raw scores."""
    var raw = _dart_raw(model, fields, X, context)
    var K = Int(py=_int(fields["n_classes_"]))
    var n = Int(py=raw.size) // K
    var out = admitted_vector(n * K, "<f8", context)
    _ = py_call_typed(_x(_xt(fields, context), "x_trees_transpose_f64"), _A(raw), _A(out), Python.list(_P(K), _P(n)))
    _ = out  # keep the Python object alive through the native call above
    _ = raw  # keep the Python object alive through the native call above
    return trees_reshape(out, Python.tuple(n, K), context)


def _multiclass(fields: PythonObject) raises -> Bool:
    return Int(py=_int(py_get(fields, "n_classes_", _P(1)))) > 1


def dart_codes(model: PythonObject, fields: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """DARTClassifier's predicted class codes (int32), undecoded."""
    var xt = _xt(fields, context)
    if _multiclass(fields):
        var acc = _dart_raw_rows(model, fields, X, context)
        var n = Int(py=acc.shape[0])
        var K = Int(py=acc.shape[1])
        return _argmax(xt, acc, n, K, context)
    var raw = _dart_raw(model, fields, X, context)
    var n = Int(py=raw.size)
    var codes = admitted_vector(n, "<i4", context)
    var glue = _xr(xt)
    _ = xt_positive_codes(glue, trees_address(raw), trees_address(codes), n)
    _ = codes  # keep the Python object alive through the native call above
    _ = raw  # keep the Python object alive through the native call above
    return codes


def dart_predict(model: PythonObject, args: PythonObject, classifier: Bool, context: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    if not classifier:
        return _dart_raw(model, fields, args[0], context)
    return trees_decode_labels(fields["classes_"], dart_codes(model, fields, args[0], context), context)


def dart_decision_function(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    if _multiclass(fields):
        return _dart_raw_rows(model, fields, args[0], context)
    return _dart_raw(model, fields, args[0], context)


def dart_predict_proba(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    var xt = _xt(fields, context)
    var glue = _xr(xt)
    if _multiclass(fields):
        var acc = _dart_raw_rows(model, fields, args[0], context)
        var n = Int(py=acc.shape[0])
        var K = Int(py=acc.shape[1])
        var flat = trees_reshape(acc, Python.tuple(n * K), context)
        _ = xt_softmax_rows(glue, trees_address(flat), n, K)
        _ = flat  # keep the Python object alive through the native call above
        return trees_reshape(flat, Python.tuple(n, K), context)
    var raw = _dart_raw(model, fields, args[0], context)
    var n = Int(py=raw.size)
    var acc = admitted_vector(2 * n, "<f8", context)
    var zero = admitted_vector(n, "<f8", context)
    _ = xt_stack_w64(glue, [trees_address(acc), trees_address(zero), trees_address(raw)], n)
    _ = zero  # keep the Python object alive through the native call above
    _ = acc  # keep the Python object alive through the native call above
    _ = raw  # keep the Python object alive through the native call above
    _ = xt_softmax_rows(glue, trees_address(acc), n, 2)
    _ = acc  # keep the Python object alive through the native call above
    _ = zero^
    return trees_reshape(acc, Python.tuple(n, 2), context)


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
    py_setitem(fields, "_tree_base", _copy_i32(arrays[0], 0, n_trees, context))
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
