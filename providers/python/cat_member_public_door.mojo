# SPDX-License-Identifier: Apache-2.0
"""CategoricalNB public operations over its member (MEMBER_FAMILY_NAIVE_BAYES
kind 4, core/naive_bayes_member.mojo) with THE VIEW HOLD (lane typed-core-L2,
wave 4j; the form of providers/python/dnb_member_public_door.mojo, whose
plan, X, run and export helpers it reuses). The caller is
bindings/prep_classify_native_door.mojo `_dispatch`.

  * fit: UNPACK as the old door's `_cat_fit_op` (alpha, the class prior and
    min_categories as the parameter words, X, the label encoding, the
    weights, the process mode); NEW + FIT of a new member state (the same
    `cls_cat_count_program` / `cls_cat_table_program`); PACK: `_cc`, `_flp`,
    class_count_ and class_log_prior_ are VIEWS of the state's blocks;
    category_count_ and feature_log_prob_ (per-feature (K, n_categories_[j])
    slices of the strided (d, K, cmax) tables) and n_categories_ (int64; the
    block is float64) are copies, as the old door built them per call;
    `_cmax`, numeric_mode_ and n_features_in_ written as it wrote them.
  * partial_fit: UNPACK as `_cat_partial_fit`; the held state when its four
    blocks are still the fields' and its words the call's, else a new state
    (first call) or ONE import; PARTIAL_FIT merges into the state. Blocks of
    an unchanged size are written in place (the views stay the state's); a
    grown category count gives `_cc` / `_flp` new blocks (the old ones
    RETIRED in the state, never freed before it, so a view of them stays
    readable): the two fields are re-pointed and the owner's view words with
    them. The copies are rebuilt per call, as the old door did.
  * predict, predict_proba, predict_log_proba, predict_joint_log_proba,
    score: the held state (the four block addresses and the identity of
    `numeric_mode_`), else ONE import and the fields re-pointed; the same
    scoring program and the same category range refusals (over the state's
    own n_categories_).

SERIAL BY NATURE: one public call drives one member operation.
"""
from std.python import Python, PythonObject
from bindings.classical_arrays_door import classical_address, classical_typed
from bindings.classical_labels_door import classical_decode_labels, classical_score_from_codes
from bindings.member_held_owner_unpack import MemberHeldOwner
from bindings.member_held_view_door import (
    MemberHeldView, member_held_object_keep, member_held_view_identify, member_held_object_view,
)
from bindings.member_view_array_pack import member_view_array
from bindings.prep_classify_common_door import (
    check_fitted, check_width, cls_x2d, cls_mode, cls_name, encode_y, nb_alpha, partial_codes, partial_walk,
)
from bindings.prep_classify_prog_door import i32_array
from bindings.prep_keys_unpack import prep_keys
from bindings.py_balanced import py_get, py_item, py_setitem, py_fields
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_new, member_free,
    MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_BLOCK_SCALARS, MEMBER_FAMILY_QUERY, MEMBER_F32, MEMBER_F64, MEMBER_I32,
)
from core.naive_bayes_member import (
    NB_KIND_CATEGORICAL, NB_BLOCK_LOG_PROB, NB_BLOCK_LOG_PRIOR, NB_BLOCK_FEATURE_COUNT, NB_BLOCK_CLASS_COUNT,
    NB_BLOCK_CATEGORIES, NB_ROUTE_PROBA64, NB_PARTIAL_CODES, NB_QUERY_LOG_PROBA, NB_QUERY_JOINT, NB_FIT_ROWS_TAKEN,
)
from providers.python.gnb_member_public_door import (
    GNB_PREDICT, GNB_PROBA, GNB_LOG_PROBA, GNB_JOINT, GNB_SCORE, nb_weights, _gnb_address, _mode_words,
    _gnb_plan, _gnb_x, _gnb_run, _gnb_export, _gnb_same_words, nb_field_key,
)
from providers.python.dnb_member_public_door import _dnb_import_words
from providers.python.member_naive_bayes_boundary_door import (
    naive_bayes_discrete_words, naive_bayes_member_state, naive_bayes_query_state, _cat_blocks,
)

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


def _cat_field_keys(fields: PythonObject) raises -> List[Int]:
    """THE VIEW HOLD's key (THE OBJECT FORM: each field's data address and
    identity): the fields the scoring program reads (`_flp`,
    class_log_prior_) and the merge reads (`_cc`, class_count_), in the
    state's block order (`_cat_blocks_of`), then n_categories_ (the old
    scoring read it per call for its range refusal, f2ed0dbf1e
    `_score_refusals` / `_ncat_address` :218-253: an assigned one is a miss
    and one import that reads it; w7 round 2, R2-SVM. An in-place write of
    its words is not seen: the member refuses over its own counts). Not
    compared: `_cmax` alone. At PACK it is read from the fields as `_cat_set`
    published them (the views themselves, each the root of its base chain)."""
    var nk = prep_keys()
    var keys = List[Int](capacity=10)
    nb_field_key(keys, fields, nk[].k_nb__flp)
    nb_field_key(keys, fields, nk[].k_class_log_prior_)
    nb_field_key(keys, fields, nk[].k_nb__cc)
    nb_field_key(keys, fields, nk[].k_gnb_class_count_)
    nb_field_key(keys, fields, nk[].k_n_categories_)
    return keys^


struct _CatOut(Movable):
    """One state's exported words: the scalars, n_categories_ and the four
    block addresses in `_cat_field_keys` order."""
    var d: Int
    var K: Int
    var cmax: Int
    var ncat: List[Int]
    var views: List[Int]
    # Whether the state holds each of the four blocks (a query import's scoring state may not hold `_cc` or
    # class_count_: its export answers zero rows, wave 6 lane ANB, NB_IMPORT_SCORED). A fit's state holds all four.
    var held: List[Bool]

    def __init__(out self):
        self.d = 0
        self.K = 0
        self.cmax = 0
        self.ncat = List[Int]()
        self.views = List[Int]()
        self.held = List[Bool]()


def _cat_out(plan: MemberPlan, state: Int, counts: Bool) raises -> _CatOut:
    """EXPORT of the scalars, the four blocks and (`counts`) n_categories_:
    views, no copy."""
    var out = _CatOut()
    var call = MemberCall(plan.route, state)
    var scalars = _gnb_export(plan, call, MEMBER_BLOCK_SCALARS)
    var head = _F64P(unsafe_from_address=scalars.data)
    out.d = Int(head[0])
    out.K = Int(head[1])
    out.cmax = Int(head[2])
    var blocks: List[Int] = [NB_BLOCK_LOG_PROB, NB_BLOCK_LOG_PRIOR, NB_BLOCK_FEATURE_COUNT, NB_BLOCK_CLASS_COUNT]
    out.views = List[Int](capacity=4)
    out.held = List[Bool](capacity=4)
    for i in range(len(blocks)):  # driver-loop: over the four fitted blocks
        var view = _gnb_export(plan, call, blocks[i])
        out.views.append(view.data)
        out.held.append(view.rows > 0)
    if counts:
        var categories = _gnb_export(plan, call, NB_BLOCK_CATEGORIES)
        var words = _F64P(unsafe_from_address=categories.data)
        out.ncat = List[Int](capacity=out.d)
        for j in range(out.d):  # driver-loop: over the feature columns (model structure)
            out.ncat.append(Int(words[j]))
    return out^


def _cat_set(fields: PythonObject, owner: PythonObject, out: _CatOut, mode: PythonObject, tables: Bool,
    classes: Bool, publish: Bool, context: PythonObject) raises:
    """PACK in the old door's attribute order: `tables` the `_cc` / `_flp`
    views, `classes` the class_count_ / class_log_prior_ views, `publish`
    the copies and words a fit or partial_fit wrote (category_count_,
    n_categories_, `_cmax`, feature_log_prob_, numeric_mode_,
    n_features_in_)."""
    var nk = prep_keys()
    # The array context the old door's ClsProg.get published through (mojolearn Arrays).
    var oc = py_item(context, nk[].k_output_context)
    var words = out.d * out.K * out.cmax
    # A block the state does not hold (`out.held`, a query import's scoring state) is never re-pointed: its field
    # stays as the model has it, and `_cat_field_keys` keys it as it is.
    if tables and out.held[2]:
        py_setitem(fields, nk[].k_nb__cc, member_view_array(owner, out.views[2], words, 0, "<f4", oc))
    if publish:
        py_setitem(fields, nk[].k_nb_category_count_,
                   _cat_blocks(MemberMatrix(out.views[2], out.d * out.K, out.cmax), out.d, out.K, out.cmax,
                               out.ncat, context))
        var counts = classical_typed(Python.tuple(out.d), "<i8", oc)
        var cp = _I64P(unsafe_from_address=Int(py=classical_address(counts)))
        for j in range(out.d):  # driver-loop: over the feature columns (model structure)
            cp[j] = Int64(out.ncat[j])
        _ = counts  # keep the Python object alive through the writes above
        py_setitem(fields, nk[].k_n_categories_, counts)
    if tables:
        py_setitem(fields, nk[].k_nb__flp, member_view_array(owner, out.views[0], words, 0, "<f4", oc))
    if publish:
        py_setitem(fields, nk[].k__cmax, PythonObject(out.cmax))
        py_setitem(fields, nk[].k_feature_log_prob_,
                   _cat_blocks(MemberMatrix(out.views[0], out.d * out.K, out.cmax), out.d, out.K, out.cmax,
                               out.ncat, context))
    if classes:
        if out.held[3]:
            py_setitem(fields, nk[].k_gnb_class_count_, member_view_array(owner, out.views[3], out.K, 0, "<f4", oc))
        py_setitem(fields, nk[].k_class_log_prior_, member_view_array(owner, out.views[1], out.K, 0, "<f4", oc))
    if publish:
        py_setitem(fields, nk[].k_numeric_mode_, mode)
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(out.d))


def _cat_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    route_pins: PythonObject, mode: PythonObject, publish: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner and point
    the four fitted fields at views of its blocks (no copy); `publish` also
    writes the copies and words of a fit. Frees `state` when it raises
    before the owner holds it. Returns the owner."""
    var out = _CatOut()
    try:
        out = _cat_out(plan, state, publish)
    except error:
        var free = MemberCall(plan.route, state)
        member_free(plan, free)
        raise error^
    # THE OBJECT FORM (bindings/member_held_view_door.mojo): the owner first, the views, then their keys.
    var owner = member_held_object_keep(model, context, context, Python.tuple(route_pins, mode), plan, state,
        _mode_words(mode))
    _cat_set(fields, owner, out, mode, True, True, publish, context)
    member_held_view_identify(owner, _cat_field_keys(fields), List[Int]())
    return owner


def _cat_hold(model: PythonObject, fields: PythonObject, mode: PythonObject,
    context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state while the four fitted fields
    are still its blocks and numeric_mode_ the object it was kept with; else
    the fitted fields imported ONCE with the image of `mode`, kept, and
    re-pointed."""
    var key = _mode_words(mode)
    var held = member_held_object_view(model, context, context, _cat_field_keys(fields), key)
    if held.published:
        return held^
    var route_pins = PythonObject(None)
    var plan = _gnb_plan(model, mode, context, _dnb_import_words(NB_KIND_CATEGORICAL, key), route_pins,
                         NB_KIND_CATEGORICAL)
    # The scoring state (wave 6 lane ANB): the blocks the old scoring read, the rest when held.
    var state = naive_bayes_query_state(model, fields, context, plan)
    var owner = _cat_pack_views(model, py_fields(model), context, plan, state, route_pins, mode, False)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def cat_public_fit(model: PythonObject, fields: PythonObject, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """CategoricalNB.fit; args = (X, y, sample_weight)."""
    var nk = prep_keys()
    # The old door's order (f2ed0dbf1e `_cat_fit_op` / `_cat_fit_programs`): alpha first (in the model's class
    # name), X, y and the weights, then the class prior (count, then values) and min_categories.
    var who = cls_name(model)
    var alpha = nb_alpha(fields, who, context)
    var arr = cls_x2d(args[0], context)
    var n = arr.n
    var codes = encode_y(model, fields, args[1], n, context)
    var K = len(py_item(fields, nk[].k_classes_))
    var w = nb_weights(args[2], n, context)
    var words = naive_bayes_discrete_words(model, fields, NB_KIND_CATEGORICAL, context, K, alpha, who)
    var mode = cls_mode(context)
    var route_pins = PythonObject(None)
    var plan = _gnb_plan(model, mode, context, words^, route_pins, NB_KIND_CATEGORICAL)
    # A DeviceRows fold: its base + int64 row numbers on a route that gathers, the rows gathered on the device as
    # the old door's `ClsProg.run` gathered them (`_mojolearn_device_rows`); else its host rows. Its labels and
    # weights are the fold's own (NB_FIT_ROWS_TAKEN), as GaussianNB's fit. (w7 round 1 cost audit: this took the
    # fold's host rows and uploaded them per fit since d9402d62b1.)
    var x = _gnb_x(arr, plan.route.flags, True, context)
    var call = member_new(plan)
    call.x = x.x
    call.row_index = x.index
    call.block = NB_FIT_ROWS_TAKEN
    call.y = MemberMatrix(Int(py=classical_address(codes)), n, 1, MEMBER_I32)
    call.classes = K
    if w is not None:
        call.weights = MemberMatrix(Int(py=classical_address(w)), n, 1)
    try:
        _gnb_run(plan, call, MEMBER_OP_FIT, x.pin_source, context)
    except error:
        member_free(plan, call)
        raise error^
    _ = x.keep  # X's words are read by address through the call above
    _ = codes
    _ = w
    _ = _cat_pack_views(model, fields, context, plan, call.state, route_pins, mode, True)
    return model


def cat_public_partial_fit(model: PythonObject, fields: PythonObject, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """CategoricalNB.partial_fit; args = (X, y, classes, sample_weight)."""
    var nk = prep_keys()
    # The old door's order (f2ed0dbf1e `_cat_partial_fit`): alpha first; X, the labels, the width, the weights;
    # then the class prior (count, then values) and min_categories.
    var who = cls_name(model)
    var alpha = nb_alpha(fields, who, context)
    var arr = cls_x2d(args[0], context)
    var n = arr.n
    var d = arr.d
    var pc = partial_codes(model, fields, args[1], args[2], n, context)
    var K = len(py_item(fields, nk[].k_classes_))
    var mode = cls_mode(context)
    if not pc.first:
        check_width(model, fields, d)
        mode = py_item(fields, nk[].k_numeric_mode_)
    var w = nb_weights(args[3], n, context)
    var words = naive_bayes_discrete_words(model, fields, NB_KIND_CATEGORICAL, context, K, alpha, who)
    var route_pins = PythonObject(None)
    var plan = MemberPlan()
    var state = 0
    # `fresh`: a state this call made (the first call's, or one import).
    var fresh = True
    var keeper = PythonObject(None)
    if pc.first:
        plan = _gnb_plan(model, mode, context, words.copy(), route_pins, NB_KIND_CATEGORICAL)
        var made = member_new(plan)
        state = made.state
    else:
        var held = member_held_object_view(model, context, context, _cat_field_keys(fields), _mode_words(mode))
        if held.published and _gnb_same_words(held.plan.params, words):
            plan = MemberPlan()
            swap(plan, held.plan)  # moved out of the view: no second copy (SHR-B)
            state = held.state
            keeper = held.keeper
            fresh = False
        else:
            plan = _gnb_plan(model, mode, context, words.copy(), route_pins, NB_KIND_CATEGORICAL)
            state = naive_bayes_member_state(model, fields, context, PythonObject(None), plan)
    var x = _gnb_x(arr, plan.route.flags, False, context)
    var call = MemberCall(plan.route, state)
    call.x = x.x
    call.classes = K
    if pc.dev:
        # the raw label words, looked up among the K class words on the device
        call.block = 1 + pc.kind
        call.y = MemberMatrix(Int(py=classical_address(pc.words)), Int(py=pc.words.size), 1, MEMBER_I32)
        call.dst = MemberMatrix(Int(py=classical_address(pc.cats)), Int(py=pc.cats.size), 1, MEMBER_F32)
    else:
        call.block = NB_PARTIAL_CODES
        call.y = MemberMatrix(Int(py=classical_address(pc.codes)), n, 1, MEMBER_I32)
    if w is not None:
        call.weights = MemberMatrix(Int(py=classical_address(w)), n, 1)
    try:
        _gnb_run(plan, call, MEMBER_OP_PARTIAL_FIT, x.pin_source, context)
    except error:
        if fresh:
            member_free(plan, call)
        raise error^
    _ = x.keep  # X's words are read by address through the call above
    _ = w
    if call.value > 0.0:
        # an unknown device-coded label: the state is unchanged; the walk names it
        if fresh:
            member_free(plan, call)
        _ = partial_walk(fields, pc.y, pc.n, context)
        raise Error("mojolearn: a target label in y does not exist in the initial classes")
    if fresh:
        _ = _cat_pack_views(model, fields, context, plan, state, route_pins, mode, True)
        return model
    # The held state merged in place. A grown category count gave `_cc` /
    # `_flp` new blocks (the old ones retired in the state): re-point the two
    # fields and give the owner their new keys; the copies and words as the
    # old door published them per call. The owner's key list in THE OBJECT
    # FORM is [count, then an (address, identity) pair per field in
    # `_cat_field_keys` order]: `_flp`'s address at 1, `_cc`'s at 5 (the hit
    # above matched all four pairs, so both exist).
    var out = _cat_out(plan, state, True)
    var native = keeper.downcast_value_ptr[MemberHeldOwner]()
    var moved = native[].views[1] != out.views[0] or native[].views[5] != out.views[2]
    _cat_set(fields, keeper, out, mode, moved, False, True, context)
    # The key again: the re-pointed tables when they moved, and every call the n_categories_ copy just published
    # (`_cat_field_keys` keys it by identity).
    member_held_view_identify(keeper, _cat_field_keys(fields), List[Int]())
    _ = keeper  # the owner holds the state through the calls above
    return model


def cat_public_query(model: PythonObject, fields: PythonObject, X: PythonObject, y: PythonObject, query: Int,
    context: PythonObject) raises -> PythonObject:
    """predict (GNB_PREDICT), predict_proba, predict_log_proba,
    predict_joint_log_proba and score over the held state; `y` is read by
    score only."""
    var nk = prep_keys()
    check_fitted(model, fields)
    var mode = py_item(fields, nk[].k_numeric_mode_)
    var arr = cls_x2d(X, context)
    check_width(model, fields, arr.d)
    var n = arr.n
    var classes = py_item(fields, nk[].k_classes_)
    var K = len(classes)
    var held = _cat_hold(model, fields, mode, context)
    # A DeviceRows fold: base + row numbers on a route that gathers, gathered on the device as the old door's
    # `ClsProg.run` did; else its host rows (GaussianNB's query form). w7 round 1 cost audit: this took the fold's
    # host rows and uploaded them per call since d9402d62b1.
    var x = _gnb_x(arr, held.plan.route.flags, True, context)
    var call = MemberCall(held.plan.route, held.state)
    call.row_index = x.index
    var oc = py_item(context, nk[].k_output_context)
    var result = PythonObject(None)
    var operation = MEMBER_OP_PREDICT
    if query == GNB_PROBA:
        # float64 probabilities on an image that exports x_prep_proba64
        var p64 = (held.plan.route.flags & NB_ROUTE_PROBA64) != 0
        result = classical_typed(Python.tuple(n, K), "<f8" if p64 else "<f4", oc)
        call.dst = MemberMatrix(Int(py=classical_address(result)), n, K, MEMBER_F64 if p64 else MEMBER_F32)
        operation = MEMBER_OP_PREDICT_PROBA
    elif query == GNB_LOG_PROBA or query == GNB_JOINT:
        result = classical_typed(Python.tuple(n, K), "<f4", oc)
        call.dst = MemberMatrix(Int(py=classical_address(result)), n, K, MEMBER_F32)
        call.flags = MEMBER_FAMILY_QUERY
        call.block = NB_QUERY_LOG_PROBA if query == GNB_LOG_PROBA else NB_QUERY_JOINT
    else:
        result = i32_array(n, context)
        call.dst = MemberMatrix(Int(py=classical_address(result)), n, 1, MEMBER_I32)
    call.x = x.x
    _gnb_run(held.plan, call, operation, x.pin_source, context)
    _ = x.keep  # X's words are read by address through the call above
    _ = held.keeper  # the owner holds the state through the call above
    if query == GNB_PREDICT:
        return classical_decode_labels(classes, result, context)
    if query == GNB_SCORE:
        return PythonObject(classical_score_from_codes(y, classes, result, PythonObject(None), PythonObject(None),
                                                       context))
    return result
