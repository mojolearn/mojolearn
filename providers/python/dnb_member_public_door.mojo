# SPDX-License-Identifier: Apache-2.0
"""MultinomialNB, BernoulliNB and ComplementNB public operations over their
member (MEMBER_FAMILY_NAIVE_BAYES kinds 1-3, core/naive_bayes_member.mojo)
with THE VIEW HOLD (lane typed-core-L2, wave 4i; the form of
providers/python/gnb_member_public_door.mojo, whose plan, X, run and export
helpers it reuses). The caller is bindings/prep_classify_native_door.mojo
`_dispatch`, which answers `csr` as the old door decided its CSR route
(`_csr_ready`: MultinomialNB / ComplementNB, a sparse X, the image's CSR
entries; a fit also without sample weights).

  * fit: UNPACK as the old door's `_dnb_fit` (alpha and the parameter words,
    X or its CSR arrays, the label encoding, the weights, the process mode);
    NEW + FIT of a new member state (the same `cls_dnb_counts` /
    `cls_dnb_params`, or the CSR route: NB_X_CSR); PACK AS VIEWS:
    feature_log_prob_, class_log_prior_, feature_count_, class_count_ and,
    BernoulliNB, _w and _bias are views of the state's blocks; numeric_mode_
    and n_features_in_ written as `_params` wrote them.
  * partial_fit: UNPACK as `_dnb_partial_fit`; the held state when its blocks
    are still the fields' and its words the call's, else a new state (first
    call) or ONE import; PARTIAL_FIT merges into the state's own blocks (the
    same `cls_dnb_partial_program`), so the public views stay the state's.
  * predict, predict_proba, predict_log_proba, predict_joint_log_proba,
    score: the held state (the block addresses, the identity of
    `numeric_mode_` and, BernoulliNB, the `binarize` words the old door read
    per call), else ONE import and the fields re-pointed; the same scoring
    program, or the CSR route (`_scores`).

An IDENTICAL CSR route whose image cannot densify on the device answers
NB_CSR_DENSIFY: X.toarray() here (the old door's UNPACK) and the call again.

SERIAL BY NATURE: one public call drives one member operation (two on the
densify fallback, as the old door ran two programs).
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.classical_arrays_door import classical_address, classical_typed
from bindings.classical_labels_door import classical_decode_labels, classical_score_from_codes
from bindings.member_held_view_door import (
    MemberHeldView, member_held_key, member_held_object_keep, member_held_view_identify, member_held_object_view,
)
from bindings.member_view_array_pack import member_view_array
from bindings.prep_classify_common_door import (
    check_fitted, check_width, cls_x2d, cls_mode, cls_float, cls_name, cls_str, cls_builtins, encode_y,
    partial_codes, partial_walk, csr_input, nb_alpha, XIn,
)
from bindings.prep_classify_prog_door import i32_array
from bindings.prep_keys_unpack import prep_keys
from bindings.py_balanced import py_call, py_get, py_item, py_setitem, py_fields, py_type
from bindings.x_prep_native_owner_run import xprep_r3
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free,
    MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_BLOCK_SCALARS, MEMBER_FAMILY_QUERY, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64,
)
from core.naive_bayes_member import (
    NB_KIND_MULTINOMIAL, NB_KIND_BERNOULLI, NB_KIND_COMPLEMENT, NB_DISCRETE_PARAM_HEAD,
    NB_BLOCK_LOG_PROB, NB_BLOCK_LOG_PRIOR, NB_BLOCK_FEATURE_COUNT, NB_BLOCK_CLASS_COUNT, NB_BLOCK_W, NB_BLOCK_BIAS,
    NB_ROUTE_PROBA64, NB_PARTIAL_CODES, NB_QUERY_LOG_PROBA, NB_QUERY_JOINT, NB_X_CSR, NB_CSR_DENSIFY,
    NB_FIT_ROWS_TAKEN,
)
from providers.python.gnb_member_public_door import (
    GNB_PREDICT, GNB_PROBA, GNB_LOG_PROBA, GNB_JOINT, GNB_SCORE, nb_weights, _gnb_address, _mode_words,
    _gnb_plan, _gnb_x, _gnb_run, _gnb_export, _gnb_same_words, nb_field_key,
)
from providers.python.member_naive_bayes_boundary_door import (
    naive_bayes_discrete_words, naive_bayes_member_state, naive_bayes_query_state,
)

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def dnb_kind(kind: String) -> Int:
    """The member kind of the door's kind word ("mnb", "bnb", "cnb")."""
    if kind == "mnb":
        return NB_KIND_MULTINOMIAL
    if kind == "bnb":
        return NB_KIND_BERNOULLI
    return NB_KIND_COMPLEMENT


def _dnb_field_keys(fields: PythonObject, kind: Int) raises -> List[Int]:
    """THE VIEW HOLD's key (THE OBJECT FORM): the fitted fields' data
    addresses and identities in the state's block order (`_dnb_blocks`)."""
    var nk = prep_keys()
    var keys = List[Int](capacity=12)
    nb_field_key(keys, fields, nk[].k_feature_log_prob_)
    nb_field_key(keys, fields, nk[].k_class_log_prior_)
    nb_field_key(keys, fields, nk[].k_nb_feature_count_)
    nb_field_key(keys, fields, nk[].k_gnb_class_count_)
    if kind == NB_KIND_BERNOULLI:
        nb_field_key(keys, fields, nk[].k_nb__w)
        nb_field_key(keys, fields, nk[].k_nb__bias)
    return keys^


def _dnb_key_words(mode: PythonObject, kind: Int, fields: PythonObject) raises -> List[Float64]:
    """THE VIEW HOLD's scalar words: the identity of `numeric_mode_` and,
    BernoulliNB, the `binarize` words its scoring reads (the old door read
    them per call: a set_params(binarize=...) is a miss and one import with
    the new threshold)."""
    var words = _mode_words(mode)
    if kind == NB_KIND_BERNOULLI:
        var nk = prep_keys()
        var binarize = py_item(fields, nk[].k_binarize)
        words.append(0.0 if binarize is None else 1.0)
        words.append(0.0 if binarize is None else cls_float(binarize))
    return words^


def _dnb_import_words(kind: Int, key: List[Float64]) -> List[Float64]:
    """The parameter words of a state imported for a query: the scoring
    program reads the R3 word and BernoulliNB's threshold (the key's words);
    a partial_fit compares its own words and imports again with them."""
    var words = List[Float64](length=NB_DISCRETE_PARAM_HEAD, fill=0.0)
    words[0] = Float64(kind)
    # alpha (word 1): unread by the scoring program, but MEMBER_OP_NEW refuses alpha <= 0
    # (core/naive_bayes_member.mojo `_new`: "alpha must be a positive number"). Before (wave 6 lane ANB) it was
    # 0.0, so every MultinomialNB / BernoulliNB / ComplementNB / CategoricalNB query after unpickle, load or clone
    # refused at this import's NEW. 1.0 is a positive placeholder; nothing reads it.
    words[1] = 1.0
    words[2] = 1.0
    words[3] = 1.0 if xprep_r3("work") else 0.0
    if kind == NB_KIND_BERNOULLI:
        words[6] = key[1]
        words[7] = key[2]
    return words^


def _dnb_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    route_pins: PythonObject, mode: PythonObject, kind: Int, publish: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner and point
    the fitted fields at views of its blocks (no copy); `publish` also
    writes numeric_mode_ and n_features_in_ (a fit)."""
    var nk = prep_keys()
    var views = List[Int](capacity=6)
    # Whether the state holds each block (a query import's scoring state may not hold the blocks its scoring
    # does not read: its export answers zero rows, wave 6 lane ANB, NB_IMPORT_SCORED). A fit's state holds all.
    var held = List[Bool](capacity=6)
    var d = 0
    var K = 0
    try:
        var call = MemberCall(plan.route, state)
        var scalars = _gnb_export(plan, call, MEMBER_BLOCK_SCALARS)
        var head = _F64P(unsafe_from_address=scalars.data)
        d = Int(head[0])
        K = Int(head[1])
        var blocks: List[Int] = [NB_BLOCK_LOG_PROB, NB_BLOCK_LOG_PRIOR, NB_BLOCK_FEATURE_COUNT, NB_BLOCK_CLASS_COUNT]
        if kind == NB_KIND_BERNOULLI:
            blocks.append(NB_BLOCK_W)
            blocks.append(NB_BLOCK_BIAS)
        for i in range(len(blocks)):  # driver-loop: over the fitted blocks (four or six)
            var view = _gnb_export(plan, call, blocks[i])
            views.append(view.data)
            held.append(view.rows > 0)
    except error:
        var free = MemberCall(plan.route, state)
        member_free(plan, free)
        raise error^
    # THE OBJECT FORM (bindings/member_held_view_door.mojo): the owner first, the views, then their keys (data
    # address and identity of each published view, the root of its base chain), in the block order.
    var owner = member_held_object_keep(model, context, context, Python.tuple(route_pins, mode), plan, state,
        _dnb_key_words(mode, kind, fields))
    # The array context the old door's ClsProg.get published through (mojolearn Arrays).
    var oc = py_item(context, nk[].k_output_context)
    var keys = List[Int](capacity=12)
    # Each held block re-pointed to its view, in the old order; a block the state does not hold keeps its field as
    # the model has it, keyed as the lookup keys it (`nb_field_key`), never a view.
    var log_prob = member_view_array(owner, views[0], K, d, "<f4", oc) if held[0] else PythonObject(None)
    var log_prior = member_view_array(owner, views[1], K, 0, "<f4", oc) if held[1] else PythonObject(None)
    var feature_count = member_view_array(owner, views[2], K, d, "<f4", oc) if held[2] else PythonObject(None)
    var class_count = member_view_array(owner, views[3], K, 0, "<f4", oc) if held[3] else PythonObject(None)
    if held[0]:
        py_setitem(fields, nk[].k_feature_log_prob_, log_prob)
    if held[1]:
        py_setitem(fields, nk[].k_class_log_prior_, log_prior)
    if held[2]:
        py_setitem(fields, nk[].k_nb_feature_count_, feature_count)
    if held[3]:
        py_setitem(fields, nk[].k_gnb_class_count_, class_count)
    if held[0]:
        member_held_key(keys, log_prob, views[0])
    else:
        nb_field_key(keys, fields, nk[].k_feature_log_prob_)
    if held[1]:
        member_held_key(keys, log_prior, views[1])
    else:
        nb_field_key(keys, fields, nk[].k_class_log_prior_)
    if held[2]:
        member_held_key(keys, feature_count, views[2])
    else:
        nb_field_key(keys, fields, nk[].k_nb_feature_count_)
    if held[3]:
        member_held_key(keys, class_count, views[3])
    else:
        nb_field_key(keys, fields, nk[].k_gnb_class_count_)
    if kind == NB_KIND_BERNOULLI:
        var w = member_view_array(owner, views[4], K, d, "<f4", oc)
        var bias = member_view_array(owner, views[5], K, 0, "<f4", oc)
        py_setitem(fields, nk[].k_nb__w, w)
        py_setitem(fields, nk[].k_nb__bias, bias)
        member_held_key(keys, w, views[4])
        member_held_key(keys, bias, views[5])
    member_held_view_identify(owner, keys, List[Int]())
    if publish:
        py_setitem(fields, nk[].k_numeric_mode_, mode)
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(d))
    return owner


def _dnb_hold(model: PythonObject, fields: PythonObject, kind: Int, mode: PythonObject,
    context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state while the fitted fields are
    still its blocks and the key words the call's; else the fitted fields
    imported ONCE with the image of `mode`, kept, and re-pointed."""
    var key = _dnb_key_words(mode, kind, fields)
    var held = member_held_object_view(model, context, context, _dnb_field_keys(fields, kind), key)
    if held.published:
        return held^
    var route_pins = PythonObject(None)
    var plan = _gnb_plan(model, mode, context, _dnb_import_words(kind, key), route_pins, kind)
    # The scoring state (wave 6 lane ANB): the blocks the old scoring read, the rest when held.
    var state = naive_bayes_query_state(model, fields, context, plan)
    var owner = _dnb_pack_views(model, py_fields(model), context, plan, state, route_pins, mode, kind, False)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


struct _DnbCsr(Movable):
    """A sparse X as the member's CSR record (NB_X_CSR): the six int64
    words and the owners of the arrays they address."""
    var record: List[Int64]
    var keep: PythonObject
    var n: Int
    var d: Int

    def __init__(out self):
        self.record = List[Int64]()
        self.keep = PythonObject(None)
        self.n = 0
        self.d = 0

    def __init__(out self, X: PythonObject, context: PythonObject) raises:
        var csr = csr_input(X, context)
        self.record = [Int64(Int(py=classical_address(csr.indptr))), Int64(Int(py=classical_address(csr.indices))),
                       Int64(Int(py=classical_address(csr.data))), Int64(csr.n), Int64(csr.d), Int64(csr.nnz)]
        self.keep = Python.tuple(csr.indptr, csr.indices, csr.data)
        self.n = csr.n
        self.d = csr.d

    def matrix(self) -> MemberMatrix:
        return MemberMatrix(Int(self.record.unsafe_ptr()), 6, 1, MEMBER_I64)


def _dnb_run_plain(plan: MemberPlan, mut call: MemberCall, operation: Int) raises:
    """RUN of one member operation over a CSR X (nothing to pin): the GIL
    released around it, as the door's native CSR calls."""
    call.pin = 0
    with GILReleased(Python()):
        _ = member_call(plan.member, operation, call)


def dnb_public_fit(model: PythonObject, fields: PythonObject, kind_word: String, args: PythonObject, csr: Bool,
    context: PythonObject) raises -> PythonObject:
    """MultinomialNB / BernoulliNB / ComplementNB .fit; args = (X, y,
    sample_weight); `csr`: the door's CSR route decision."""
    var nk = prep_keys()
    var kind = dnb_kind(kind_word)
    # The old door's order (f2ed0dbf1e `_dnb_fit` / `_fit_counts`): alpha first, then X, y and the weights, then
    # the parameter words (binarize, the class prior: count, then values), in the model's class name.
    var who = cls_name(model)
    var alpha = nb_alpha(fields, who, context)
    var mode = cls_mode(context)
    var route_pins = PythonObject(None)
    if csr:
        var sparse = _DnbCsr(args[0], context)
        var codes = encode_y(model, fields, args[1], sparse.n, context)
        var K = len(py_item(fields, nk[].k_classes_))
        var words = naive_bayes_discrete_words(model, fields, kind, context, K, alpha, who)
        var plan = _gnb_plan(model, mode, context, words^, route_pins, kind)
        var call = member_new(plan)
        call.flags = NB_X_CSR
        call.column_index = sparse.matrix()
        call.y = MemberMatrix(Int(py=classical_address(codes)), sparse.n, 1, MEMBER_I32)
        call.classes = K
        try:
            _dnb_run_plain(plan, call, MEMBER_OP_FIT)
            if call.value == NB_CSR_DENSIFY:
                # IDENTICAL refused the rows and the image cannot densify on the
                # device: the dense program over X.toarray() (the old door's fallback)
                var arr = cls_x2d(py_call(args[0].toarray), context)
                var x = _gnb_x(arr, plan.route.flags, False, context)
                call.flags = 0
                call.column_index = MemberMatrix()
                call.x = x.x
                _gnb_run(plan, call, MEMBER_OP_FIT, x.pin_source, context)
                _ = x.keep  # X's words are read by address through the call above
        except error:
            member_free(plan, call)
            raise error^
        _ = sparse.keep  # the CSR arrays are read by address through the calls above
        _ = len(sparse.record)
        _ = codes
        _ = _dnb_pack_views(model, fields, context, plan, call.state, route_pins, mode, kind, True)
        return model
    var arr = cls_x2d(args[0], context)
    var n = arr.n
    var codes = encode_y(model, fields, args[1], n, context)
    var K = len(py_item(fields, nk[].k_classes_))
    var w = nb_weights(args[2], n, context)
    var words = naive_bayes_discrete_words(model, fields, kind, context, K, alpha, who)
    var plan = _gnb_plan(model, mode, context, words^, route_pins, kind)
    # A DeviceRows fold: its base + int64 row numbers on a route that gathers, the rows gathered on the device as
    # the old door's `ClsProg.run` gathered them (`_mojolearn_device_rows`); else its host rows. Its labels and
    # weights are the fold's own (NB_FIT_ROWS_TAKEN), as GaussianNB's fit. (w7 round 1 cost audit: this took the
    # fold's host rows and uploaded them per fit since 03bffc39d6.)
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
    _ = _dnb_pack_views(model, fields, context, plan, call.state, route_pins, mode, kind, True)
    return model


def dnb_public_partial_fit(model: PythonObject, fields: PythonObject, kind_word: String, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """MultinomialNB / BernoulliNB / ComplementNB .partial_fit; args = (X, y,
    classes, sample_weight)."""
    var nk = prep_keys()
    var kind = dnb_kind(kind_word)
    # The old door's order (f2ed0dbf1e `_dnb_partial_fit`): alpha first; X, the labels, the width, the weights;
    # then binarize and the class prior (count, then values), in the model's class name.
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
    var words = naive_bayes_discrete_words(model, fields, kind, context, K, alpha, who)
    var route_pins = PythonObject(None)
    var plan = MemberPlan()
    var state = 0
    # `fresh`: a state this call made (the first call's, or one import).
    var fresh = True
    var keeper = PythonObject(None)
    if pc.first:
        plan = _gnb_plan(model, mode, context, words.copy(), route_pins, kind)
        var made = member_new(plan)
        state = made.state
    else:
        var held = member_held_object_view(model, context, context, _dnb_field_keys(fields, kind),
                                           _dnb_key_words(mode, kind, fields))
        if held.published and _gnb_same_words(held.plan.params, words):
            plan = MemberPlan()
            swap(plan, held.plan)  # moved out of the view: no second copy (SHR-B)
            state = held.state
            keeper = held.keeper
            fresh = False
        else:
            plan = _gnb_plan(model, mode, context, words.copy(), route_pins, kind)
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
        _ = _dnb_pack_views(model, fields, context, plan, state, route_pins, mode, kind, True)
        return model
    # The held state's merged blocks were copied over its own words: the
    # fields are its views already. The words the old door published per call.
    py_setitem(fields, nk[].k_numeric_mode_, mode)
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(d))
    _ = keeper  # the owner holds the state through the calls above
    return model


def dnb_public_query(model: PythonObject, fields: PythonObject, kind_word: String, X: PythonObject,
    y: PythonObject, query: Int, csr: Bool, context: PythonObject) raises -> PythonObject:
    """predict (GNB_PREDICT), predict_proba, predict_log_proba,
    predict_joint_log_proba and score over the held state; `csr`: the door's
    CSR route decision; `y` is read by score only."""
    var nk = prep_keys()
    var kind = dnb_kind(kind_word)
    check_fitted(model, fields)
    var mode = py_item(fields, nk[].k_numeric_mode_)
    var sparse = _DnbCsr()
    var n = 0
    var arr_keep = PythonObject(None)
    if csr:
        sparse = _DnbCsr(X, context)
        n = sparse.n
        # The old CSR scoring's width refusal (f2ed0dbf1e bindings/prep_classify_native_door.mojo `_scores`
        # :334-335), before any fitted block is read, in the model's class name: the member's own check (after the
        # hold's import, in the base class's name) is only its guard.
        var fitted = py_item(fields, nk[].k_n_features_in_)
        if py_type(fitted) is not cls_builtins().int or sparse.d != Int(py=fitted):
            raise Error("mojolearn: X has " + String(sparse.d) + " features, but " + cls_name(model)
                        + " was fitted with " + cls_str(fitted))
    var classes = py_item(fields, nk[].k_classes_)
    var K = len(classes)
    var x_words = MemberMatrix()
    var x_index = MemberMatrix()
    var pin_source = PythonObject(None)
    var arr = XIn(PythonObject(None), 0, 0)
    if not csr:
        arr = cls_x2d(X, context)
        check_width(model, fields, arr.d)
        n = arr.n
    var held = _dnb_hold(model, fields, kind, mode, context)
    if not csr:
        # A DeviceRows fold: base + row numbers on a route that gathers, gathered on the device as the old door's
        # `ClsProg.run` did; else its host rows (GaussianNB's query form). w7 round 1 cost audit: this took the
        # fold's host rows and uploaded them per call since 03bffc39d6.
        var held_x = _gnb_x(arr, held.plan.route.flags, True, context)
        x_words = held_x.x
        x_index = held_x.index
        arr_keep = held_x.keep
        pin_source = held_x.pin_source
    var call = MemberCall(held.plan.route, held.state)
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
    if csr:
        call.flags |= NB_X_CSR
        call.column_index = sparse.matrix()
        _dnb_run_plain(held.plan, call, operation)
        if call.value == NB_CSR_DENSIFY:
            # IDENTICAL refused the rows and the image cannot densify on the
            # device: the dense program over X.toarray() (the old door's fallback)
            var dense_arr = cls_x2d(py_call(X.toarray), context)
            check_width(model, fields, dense_arr.d)
            var dense = _gnb_x(dense_arr, 0, False, context)
            call.flags = call.flags & ~NB_X_CSR
            call.column_index = MemberMatrix()
            call.x = dense.x
            _gnb_run(held.plan, call, operation, dense.pin_source, context)
            _ = dense.keep  # X's words are read by address through the call above
        _ = len(sparse.record)  # the CSR record is read by address through the calls above
        _ = sparse.keep
    else:
        call.x = x_words
        call.row_index = x_index
        _gnb_run(held.plan, call, operation, pin_source, context)
        _ = arr_keep  # X's words are read by address through the call above
    _ = held.keeper  # the owner holds the state through the call above
    if query == GNB_PREDICT:
        return classical_decode_labels(classes, result, context)
    if query == GNB_SCORE:
        return PythonObject(classical_score_from_codes(y, classes, result, PythonObject(None), PythonObject(None),
                                                       context))
    return result
