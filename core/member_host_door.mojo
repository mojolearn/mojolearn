# SPDX-License-Identifier: Apache-2.0
"""THE HOST DOOR OF A MEMBER CALL, ONCE, FOR EVERY ADAPTER WITH NO PYTHON (lane MOJOAPI, 2026-12-05): the steps a
caller with no Python makes around a member FIT or a member operation, in the order the C library root first wrote
them (capi/mojolearn_core_capi.mojo `mojolearn_member_fit` / `mojolearn_member_call`), so that the C API (capi/)
and the Mojo API (mojo_api/) run the SAME admission, the SAME casts and the SAME lifetime rule instead of a copy
each:

  member_host_mask(plan, state)            the state's kind-exact capability mask (MEMBER_OP_CAPABILITIES with
                                           the state: fixed at NEW)
  member_host_fit(plan, call)              the input casts, admission (core/member_host_surface.mojo
                                           `member_host_admit`, the Python doors' words, the estimator named by the
                                           mask), the caller's numeric labels encoded (below), then FIT (with the
                                           training rows' output in the caller's dtype and layout, below), then THE
                                           LIFETIME RULE: a kind with MEMBER_BORROWS_FIT is sent MEMBER_EXPORT_OWN
                                           once, so the caller's arrays may go at once (core/member_abi.mojo)
  member_host_apply(plan, operation, call) the casts and admission for `operation` (x and y; no weights), then the
                                           operation, its output written in the caller's dtype and layout; a
                                           classifier fitted on labels predicts labels and scores labels
  member_host_outputs(plan, state, op, features, targets)
                                           [columns, dtype] of `op`'s output (MEMBER_OP_OUTPUTS; the label dtype for a
                                           classifier fitted on labels)
  member_host_release(family, state)       what the door keeps for a state (its labels), forgotten at FREE and at
                                           an IMPORT (lane AUDIT-ADMIT)
  member_host_labels_restore(plan, state, dtype, words, count)
                                           a restored classifier's numeric classes given back (lane AUDIT-ADMIT:
                                           the exported blocks hold codes only, so a save keeps classes_ beside
                                           them and a restore hands them back after the import)
  member_host_new_named(index, keys, values)
                                           a state of schema estimator `index` from NAMED values (lane ADAPTER-GEN:
                                           the C library's `mojolearn_estimator_new_named` and the Mojo API share it):
                                           the construct-stage checks, the NEW words (core/member_schema.mojo
                                           `schema_words_staged`), the host route of the device the values name, NEW
  member_host_fit_named(plan, call, index, keys, values, fit_keys, fit_values)
                                           `member_host_fit` of such a state with its fit-stage checks, and the fit
                                           method's KEYWORDS (lane CORE-ADMIT: RandomForest's feature_importances)
                                           checked at their stages and handed to the member as its option words
  member_host_cast(view, ints, held)       THE INPUT CAST (lane AUDIT-GEN): a float64 / int32 / int64 view, or one
                                           whose dtype word carries MEMBER_LAYOUT_COLUMN_MAJOR (R, Julia, Fortran
                                           order), becomes dense row-major float32 ONCE, by the Python door's cast
                                           (core/admitted_input.mojo `admitted_cast_f32`, row tasks over the host's
                                           cores): X, a regressor's y and (lane CORE-ADMIT) the sample weights

THE CALLER'S OUTPUT DTYPE AND LAYOUT (lane CORE-ADMIT, ABI 6). A member writes float32 or int32, row-major. A
caller names the dtype and layout it wants in the dst dtype word: float64 (the float32 values widened), int64 (the
int32 values widened), and MEMBER_LAYOUT_COLUMN_MAJOR (an R matrix as R allocates it). The member then writes into
a buffer the door holds (float32 for a float request, int32 for an integer one) and the door writes the caller's
dst once, over row tasks (`_out_close`, core/member_convert.mojo). A float32 / int32 row-major dst (every caller before ABI 6) is handed to
the member as it is: two compares, no copy; so is a column-major float32 / int32 dst of one column or one row (the
same layout). Never two copies: the conversion IS the one boundary copy the adapter made before (the R glue's
serial `ml_to_r`, deleted).

THE CALLER'S NUMERIC LABELS (lane CORE-ADMIT, Andrew's decision 2): a FIT whose `call.classes` is
MEMBER_CLASSES_LABELS takes y as the caller's numeric labels; core/member_labels.mojo encodes them after X's
admission (the Python door's order), the member fits the codes, and the classes are kept for the state: PREDICT
then writes labels, SCORE takes its y as labels, `classes_` reads them by name.

`plan` is the route core/member_route_resolve.mojo `member_route` resolved (the library's column: the CPU, or one
GPU vendor whose kernels upload the caller's host buffers once per call, as under the Python door); `call` the caller's
`MemberCall` with its views filled (`call.state` the member's state). A refusal raises the member's or the
admission's words unchanged. The Python adapter keeps its own doors (bindings/) until it joins.

Serial by nature: one member operation per call; the member's RUN, the admission's scans
(core/host_finite_scan.mojo), the casts and the output writes are split over the host's cores inside.
"""
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, member_call,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FIT, MEMBER_OP_EXPORT, MEMBER_OP_OUTPUTS, MEMBER_OP_PREDICT,
    MEMBER_OP_SCORE, MEMBER_BORROWS_FIT, MEMBER_EXPORT_OWN, MEMBER_CAN_CLASSIFIER, MEMBER_FIT_OPTIONS,
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_BLOCK_BY_INDEX, MEMBER_BLOCK_NOTICES,
    MEMBER_HOME_HOST,
)
from core.fitted_digest import fitted_digest_hex
from core.native_archive_write import NativeArchiveMember, archive_owned
from core.admitted_input import admitted_cast_f32
from core.cast_in import CAST_KIND_SIGNED, CAST_KIND_FLOAT
from core.member_convert import member_convert
from core.member_host_surface import (
    member_host_admit, member_host_admit_weights, member_host_estimator, member_host_shape, member_host_x_deferred,
    member_host_x_flags, member_host_entry_refuse,
)
from core.member_labels import (
    MemberLabels, MEMBER_CLASSES_LABELS, member_labels_encode, member_labels_put, member_labels_get,
    member_labels_drop, member_labels_decode_rows, member_labels_codes,
)
from core.member_schema import (
    schema_check_on, schema_words_staged, schema_names_check, schema_method_estimator, schema_words_on,
)
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_STAGE_CONSTRUCT, SCHEMA_STAGE_FIT, SCHEMA_STAGE_FIT_XY,
    SCHEMA_STAGE_FIT_DATA,
)
from core.member_schema_table import schema_estimator
from core.member_route_resolve import member_route
from core.member_route_rule import MEMBER_ROUTE_MODE_DEFAULT


#: Or-ed into a view's dtype word by an adapter (the C API's MOJOLEARN_LAYOUT_COLUMN_MAJOR mirrors it;
#: tools/ops/check_capi_header.py): element (i, j) at i + j * rows. An input view is cast to row-major by
#: `member_host_cast`; an output view is written column-major by `_out_close`.
comptime MEMBER_LAYOUT_COLUMN_MAJOR = 256


struct MemberNamed(Movable):
    """A member state made from named values: its host plan and state handle."""
    var plan: MemberPlan
    var state: Int

    def __init__(out self, var plan: MemberPlan, state: Int):
        self.plan = plan^
        self.state = state


def member_host_mask(plan: MemberPlan, state: Int) raises -> Int:
    """The capability mask of `state`'s kind (one metadata call)."""
    var probe = MemberCall(plan.route, state)
    return member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)


def member_host_cast(view: MemberMatrix, ints: Bool, mut held: List[Float32]) raises -> MemberMatrix:
    """A caller's view as the members take it (dense row-major float32). A float32 row-major view (and a
    column-major one of one row or one column: the same layout) is returned as it is: no copy, as before. A float64
    view (and, with `ints`, an int32 / int64 one), or a column-major one, is cast ONCE into `held` (sized here,
    uninitialised: the cast writes every element, so no second pass) by `admitted_cast_f32` (the Python door's
    classical float32 words and its float64 overflow refusal; row tasks across the host's cores). Without `ints`
    an int32 view is kept as it is (a classifier's class codes). A view of another dtype passes through for the
    member to take or refuse in its own words; a column-major one of several columns is refused here. The caller
    names `held` again after the member call that reads the returned view. Once per public call."""
    var dtype = view.dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1)
    var column_major = (view.dtype & MEMBER_LAYOUT_COLUMN_MAJOR) != 0 and view.rows > 1 and view.cols > 1
    var item = 0
    var kind = CAST_KIND_FLOAT
    if dtype == MEMBER_F32:
        item = 4
    elif dtype == MEMBER_F64:
        item = 8
    elif ints and dtype == MEMBER_I32:
        item = 4
        kind = CAST_KIND_SIGNED
    elif ints and dtype == MEMBER_I64:
        item = 8
        kind = CAST_KIND_SIGNED
    var same = view  # every other field (stride, offset, home, steps) kept
    if item == 0:
        if column_major:
            raise Error("ValueError: mojolearn core: a column-major matrix of dtype " + String(dtype)
                + " is not cast by the core (float32, float64, int32 and int64 are)")
        same.dtype = dtype  # passed through: the member takes it or refuses it in its own words
        return same
    if (dtype == MEMBER_F32 and not column_major) or not view.given() or view.cols <= 0:
        # read as it is (no copy), or nothing to read: a view not given, or of no columns, whose refusal is the
        # admission's in the float32 words the Python door's cast would give it
        same.dtype = MEMBER_F32
        return same
    var rows = view.rows
    var cols = view.cols
    held = List[Float32](unsafe_uninit_length=rows * cols)
    var first = view.data + view.offset * view.stride * item
    var s0 = item if column_major else view.stride * item
    var s1 = rows * item if column_major else item
    _ = admitted_cast_f32(first, s0, s1, rows, cols, item, kind,
                          MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(held.unsafe_ptr())))
    return MemberMatrix(Int(held.unsafe_ptr()), rows, cols, MEMBER_F32)


# ---- the caller's output dtype and layout (module note)


struct _Out(Movable):
    """A caller's output view and what the member writes instead (`member`): the caller's own view (`convert`
    False) or a buffer of the member's dtype the door holds (`held`, 4-byte elements), written into the caller's
    by `_out_close`."""
    var caller: MemberMatrix
    var member: MemberMatrix
    var held: List[UInt32]
    var convert: Bool
    var labels: Bool
    var column_major: Bool

    def __init__(out self, caller: MemberMatrix):
        self.caller = caller
        self.member = caller
        self.held = List[UInt32]()
        self.convert = False
        self.labels = False
        self.column_major = False


def _out_open(dst: MemberMatrix, labels: Bool) raises -> _Out:
    """The member's view of the caller's `dst` (module note). `labels`: the member writes class codes the door
    decodes into the caller's labels. A float32 / int32 row-major dst (and a column-major one of one row or one
    column) of a call without labels is the member's own view: two compares, no buffer, no copy."""
    # `sink`, never `out`: `out` is an argument convention (AGENTS.md part 6; lane AUDIT-ADMIT renamed it here)
    var sink = _Out(dst)
    var dtype = dst.dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1)
    sink.caller.dtype = dtype
    sink.member.dtype = dtype
    if not dst.given():
        return sink^
    var column_major = (dst.dtype & MEMBER_LAYOUT_COLUMN_MAJOR) != 0 and dst.rows > 1 and dst.cols > 1
    var native = dtype
    if labels:
        native = MEMBER_I32  # the member's class codes
    elif dtype == MEMBER_F64:
        native = MEMBER_F32
    elif dtype == MEMBER_I64:
        native = MEMBER_I32
    elif not column_major:
        return sink^  # the member writes the caller's dst itself (every caller before ABI 6)
    if dtype != MEMBER_F32 and dtype != MEMBER_F64 and dtype != MEMBER_I32 and dtype != MEMBER_I64:
        raise Error("TypeError: mojolearn core: an output is written as float32, float64, int32 or int64, not dtype "
            + String(dtype))
    if dst.stride != dst.cols or dst.offset != 0:
        raise Error("ValueError: mojolearn core: an output the core converts (its dtype or layout) is dense")
    sink.convert = True
    sink.labels = labels
    sink.column_major = column_major
    sink.held = List[UInt32](unsafe_uninit_length=dst.rows * dst.cols)  # the member writes every element
    sink.member = MemberMatrix(Int(sink.held.unsafe_ptr()), dst.rows, dst.cols, native)
    return sink^


def _out_close(sink: _Out, labels: List[MemberLabels]) raises:
    """Write what the member wrote into the caller's dst (once, over row tasks): widened, transposed to
    column-major, or (labels) decoded to the classes."""
    if not sink.convert:
        return
    var src = Int(sink.held.unsafe_ptr())
    var dst = sink.caller.data
    var rows = sink.caller.rows
    var cols = sink.caller.cols
    var dtype = sink.caller.dtype
    if sink.labels:
        member_labels_decode_rows(labels[0], src, dst, dtype, rows, cols, sink.column_major)
    else:
        member_convert(src, sink.member.dtype, cols, dst, dtype, rows, cols, sink.column_major)
    _ = len(sink.held)  # read through `src` above


# ---- fit


def _labels_of(plan: MemberPlan, state: Int, mask: Int) raises -> List[MemberLabels]:
    """The classes a CLASSIFIER state was fitted on, when it was fitted on numeric labels (empty otherwise; a
    state of any other kind pays one bit test, no lookup)."""
    if (mask & MEMBER_CAN_CLASSIFIER) == 0:
        return List[MemberLabels]()
    return member_labels_get(plan.family, state)


def _fit_method(e: SchemaEstimator) raises -> Int:
    """The index of `e`'s "fit" method (whose keywords every fit form takes: fit_predict and fit_transform pass
    theirs to fit, as scikit-learn's **fit_params)."""
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per fit given keywords)
        if e.methods[i].name == "fit":
            return i
    raise Error("ValueError: mojolearn core: " + e.name + " has no fit method in the schema")


def _fit_steps(plan: MemberPlan, mut call: MemberCall, named: Int, keys: List[String], values: List[SchemaValue],
               fit_keys: List[String], fit_values: List[SchemaValue]) raises:
    """The one FIT of the door (`member_host_fit`: `named` -1; `member_host_fit_named`: the schema index): the
    named stages where the Python surface raises them (FIT before any data, FIT_XY after X and y, FIT_DATA after
    the weights), the casts, the admission, the labels, the fit keywords, FIT, its output, the lifetime rule."""
    var keywords = len(fit_keys) > 0
    if named < 0 and keywords:
        raise Error("ValueError: mojolearn core: fit keywords are read by the schema: make the state by name")
    # an if, not a conditional expression: SchemaEstimator is Movable only (lane AUDIT-ADMIT; the same
    # move-assignment form as `fit_e` below, which the compiler takes for a Movable value)
    var e = SchemaEstimator(String(""), plan.family, 0, 0)
    if named >= 0:
        e = schema_estimator(named)
    var fit_e = SchemaEstimator(String(""), plan.family, 0, 0)
    if keywords:
        # the fit method's keyword view: an unknown keyword is refused first, as Python's call refuses it
        fit_e = schema_method_estimator(e, _fit_method(e))
        schema_names_check(fit_e, fit_keys, fit_values)
    if named >= 0:
        schema_check_on(e, keys, values, SCHEMA_STAGE_FIT, True)
    if keywords:
        schema_check_on(fit_e, fit_keys, fit_values, SCHEMA_STAGE_FIT, True)
    # X (and a regressor's y) are cast where the Python door admits them: after the FIT stage (a bad fit-stage
    # value is refused before an overflowing float64 X, as in Python)
    var labels = call.classes == MEMBER_CLASSES_LABELS
    var x_held = List[Float32]()
    var y_held = List[Float32]()
    var w_held = List[Float32]()
    var codes = List[Int32]()
    call.x = member_host_cast(call.x, True, x_held)
    if not labels:
        call.y = member_host_cast(call.y, False, y_held)
    var mask = member_host_mask(plan, call.state)
    var est = member_host_estimator(plan.family, mask)
    var classes = List[MemberLabels]()
    # X's finite test where the Python GPU door makes it (a GPU column: the member or its device entry; compile-time
    # False on the CPU column, whose scan is unchanged; lane AUDIT-CAPIDEV)
    var deferred = member_host_x_deferred(plan, MEMBER_OP_FIT)
    call.flags |= member_host_x_flags(plan.family, deferred)
    if labels:
        # X first (the Python door admits X, then reads the labels), then the labels encoded by the core
        member_host_admit(plan.family, mask, MEMBER_OP_PREDICT, call.x, MemberMatrix(), MemberMatrix(), 0, est,
                          deferred)
        if (mask & MEMBER_CAN_CLASSIFIER) == 0:
            raise Error("ValueError: mojolearn core: " + est + " is not a classifier: its y is not class labels")
        classes.append(member_labels_encode(call.y, est, codes))
        call.y = MemberMatrix(Int(codes.unsafe_ptr()), len(codes), 1, MEMBER_I32)
        call.classes = classes[0].count()
    else:
        member_host_admit(plan.family, mask, MEMBER_OP_FIT, call.x, call.y, MemberMatrix(), call.classes, est,
                          deferred)
    if named >= 0:
        schema_check_on(e, keys, values, SCHEMA_STAGE_FIT_XY, True)
    if keywords:
        schema_check_on(fit_e, fit_keys, fit_values, SCHEMA_STAGE_FIT_XY, True)
    # the sample weights, float64 (or float32) as the caller holds them, cast once (lane CORE-ADMIT: R's own
    # double -> float32 weight copy deleted), then admitted after X and y as the doors admit them
    call.weights = member_host_cast(call.weights, False, w_held)
    member_host_admit_weights(plan.family, call.weights)
    if named >= 0:
        schema_check_on(e, keys, values, SCHEMA_STAGE_FIT_DATA, True, call.x.cols)  # X's width: a max_features count
    var options = List[Float64]()
    if keywords:
        schema_check_on(fit_e, fit_keys, fit_values, SCHEMA_STAGE_FIT_DATA, True, call.x.cols)
        options = schema_words_on(fit_e, fit_keys, fit_values).words.copy()
        if len(options) > 0:
            call.flags |= MEMBER_FIT_OPTIONS  # the member reads its option words for this one fit
            call.params = Int(options.unsafe_ptr())
            call.param_count = len(options)
    var sink = _out_open(call.dst, False)
    call.dst = sink.member
    try:
        _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        if deferred:
            member_host_entry_refuse(error, est)  # the deferred test's refusal in the door's words
        raise error^
    _out_close(sink, classes)
    if labels:
        member_labels_put(plan.family, call.state, classes[0])
    elif (mask & MEMBER_CAN_CLASSIFIER) != 0:
        member_labels_drop(plan.family, call.state)  # a refit on codes: the state's older labels go
    if (mask & MEMBER_BORROWS_FIT) != 0:
        var held = MemberCall(plan.route, call.state)
        held.flags = MEMBER_EXPORT_OWN
        _ = member_call(plan.member, MEMBER_OP_EXPORT, held)
    _ = len(x_held)  # the cast X, y and weights, the codes and the options are read through call's views and
    _ = len(y_held)  # addresses: keep them alive past the FIT and the own
    _ = len(w_held)
    _ = len(codes)
    _ = len(options)


def member_host_fit(plan: MemberPlan, mut call: MemberCall) raises:
    """Cast (`member_host_cast`), admit, encode numeric labels (`call.classes` MEMBER_CLASSES_LABELS), FIT (its
    output in the caller's dtype and layout), then make the fitted state own what it would otherwise read from the
    caller's arrays."""
    _fit_steps(plan, call, -1, List[String](), List[SchemaValue](), List[String](), List[SchemaValue]())


def member_host_fit_named(plan: MemberPlan, mut call: MemberCall, index: Int, keys: List[String],
                          values: List[SchemaValue], fit_keys: List[String], fit_values: List[SchemaValue]) raises:
    """`member_host_fit` of a state made BY NAME (lane CAPI, the staged schema): the named parameters' fit stages
    run where the Python surface raises them (core/member_schema_types.mojo SCHEMA_STAGE_*): FIT before any data,
    FIT_XY after X and y, FIT_DATA after the weights, then FIT and THE LIFETIME RULE. `fit_keys` / `fit_values`:
    the fit method's keywords (lane CORE-ADMIT; none: nothing is added), checked at their stages after the
    constructor's and handed to the member as its option words (MEMBER_FIT_OPTIONS). The table is built once for
    the fit; nothing here runs on a predict."""
    _fit_steps(plan, call, index, keys, values, fit_keys, fit_values)


# ---- one operation over a fitted state


def member_host_apply(plan: MemberPlan, operation: Int, mut call: MemberCall) raises:
    """Cast (`member_host_cast`), admit `operation`'s x (and y), then run it; its output in the caller's dtype and
    layout. A classifier fitted on numeric labels predicts labels (PREDICT) and takes SCORE's y as labels (a label
    the fit did not see is a miss)."""
    var x_held = List[Float32]()
    var y_held = List[Float32]()
    var codes = List[Int32]()
    var mask = member_host_mask(plan, call.state)
    var classes = List[MemberLabels]()
    if operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_SCORE:
        classes = _labels_of(plan, call.state, mask)
    var labels = len(classes) > 0
    var est = member_host_estimator(plan.family, mask)
    call.x = member_host_cast(call.x, True, x_held)
    if labels and operation == MEMBER_OP_SCORE and call.y.given():
        member_labels_codes(classes[0], call.y, est, codes)
        call.y = MemberMatrix(Int(codes.unsafe_ptr()), len(codes), 1, MEMBER_I32)
    else:
        call.y = member_host_cast(call.y, False, y_held)
    # X's finite test where the Python GPU door makes it (`member_host_x_deferred`; CPU column: unchanged)
    var deferred = member_host_x_deferred(plan, operation)
    call.flags |= member_host_x_flags(plan.family, deferred)
    member_host_admit(plan.family, mask, operation, call.x, call.y, MemberMatrix(), 0, est, deferred)
    var sink = _out_open(call.dst, labels and operation == MEMBER_OP_PREDICT)
    call.dst = sink.member
    try:
        _ = member_call(plan.member, operation, call)
    except error:
        if deferred:
            member_host_entry_refuse(error, est)  # the deferred test's refusal in the door's words
        raise error^
    _out_close(sink, classes)
    _ = len(x_held)  # read through call's views: keep them alive past the operation
    _ = len(y_held)
    _ = len(codes)


def member_host_outputs(plan: MemberPlan, state: Int, operation: Int, features: Int, targets: Int) raises -> List[Int]:
    """[columns per row, dtype] of `operation`'s output for a call of `features` X columns and `targets` y columns
    (MEMBER_OP_OUTPUTS; dtype -1: the member does not say). A classifier fitted on numeric labels answers its
    PREDICT in the labels' dtype (float64 or int64)."""
    var call = MemberCall(plan.route, state)
    call.flags = operation
    call.x.cols = features
    call.y.cols = targets
    _ = member_call(plan.member, MEMBER_OP_OUTPUTS, call)
    var answer: List[Int] = [call.out_cols, call.out_dtype]
    if operation == MEMBER_OP_PREDICT and state != 0:
        var classes = _labels_of(plan, state, member_host_mask(plan, state))
        if len(classes) > 0:
            answer[1] = classes[0].dtype
    return answer^


def member_host_release(family: Int, state: Int):
    """Forget what the door keeps for `family`'s `state` (its labels): at FREE, after the member's, and at an IMPORT
    (the imported blocks replace the fit the labels belonged to). Never raises."""
    member_labels_drop(family, state)


def member_host_labels_restore(plan: MemberPlan, state: Int, dtype: Int, words: Int, count: Int) raises:
    """Give a fitted CLASSIFIER `state` back the classes of a fit on numeric labels (lane AUDIT-ADMIT): an adapter
    that saved a state (its exported blocks, which hold class codes only) saves its `classes_` beside them and,
    after importing the blocks into a new state, hands them back here, so the restored state predicts, scores and
    serves `classes_` in labels as the saved one did. `words`: `count` 8-byte words of `dtype` (MEMBER_F64 or
    MEMBER_I64: the dtype `classes_` answered), strictly increasing (the encoder's order), as many as the state's
    classes. Refused in words otherwise, nothing kept. Once per restore; nothing here runs on a fit or a call."""
    var mask = member_host_mask(plan, state)
    var est = member_host_estimator(plan.family, mask)
    if (mask & MEMBER_CAN_CLASSIFIER) == 0:
        raise Error("ValueError: mojolearn core: " + est + " is not a classifier: it keeps no class labels")
    var shape = member_host_shape(plan, state, mask)  # an unfitted state is refused here, in the member's words
    if dtype != MEMBER_F64 and dtype != MEMBER_I64:
        raise Error("TypeError: mojolearn core: the classes of a labelled fit are float64 or int64 words, not dtype "
            + String(dtype))
    if words == 0 or count != shape[2]:
        raise Error("ValueError: mojolearn core: " + est + " was fitted on " + String(shape[2]) + " classes; "
            + String(count) + " labels were given back")
    var held = List[UInt64](capacity=count)
    var src = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=words)
    for i in range(count):  # small-loop(the fit's classes, once per restore)
        held.append(src[i])
    for i in range(1, count):  # small-loop(the fit's classes: the encoder's strictly increasing order)
        var rising: Bool
        if dtype == MEMBER_F64:
            var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(held.unsafe_ptr()))
            rising = Bool(f[i - 1] < f[i])  # False for a NaN
        else:
            var g = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(held.unsafe_ptr()))
            rising = Bool(g[i - 1] < g[i])
        if not rising:
            raise Error("ValueError: mojolearn core: the labels given back to " + est + " are not the strictly "
                + "increasing classes_ of a fit")
    if dtype == MEMBER_F64 and count > 0:
        var first = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(held.unsafe_ptr()))[0]
        if first != first:
            raise Error("ValueError: mojolearn core: the labels given back to " + est + " are not the strictly "
                + "increasing classes_ of a fit")
    member_labels_put(plan.family, state, MemberLabels(dtype, held^))


# ---- the fitted digest (lane CAPI-DEVICES, ABI 7)


def _digest_dtype(dtype: Int) raises -> String:
    """The archive's dtype word of a member dtype (core/native_archive_write.mojo writes "<f8", "<i8")."""
    if dtype == MEMBER_F32:
        return String("<f4")
    if dtype == MEMBER_F64:
        return String("<f8")
    if dtype == MEMBER_I32:
        return String("<i4")
    if dtype == MEMBER_I64:
        return String("<i8")
    if dtype == MEMBER_U8:
        return String("|u1")
    raise Error("RuntimeError: mojolearn core: a fitted block of dtype " + String(dtype) + " has no digest word")


def _digest_block_name(block: Int) -> String:
    """A fitted block's member name: "block" and its MEMBER_BLOCK_* name word in six digits, so the members' NAME
    order (the digest's order, as `digest_` sorts its fields) is the blocks' numeric order."""
    var digits = String(block)
    var name = String("block")
    for _ in range(6 - digits.byte_length()):  # small-loop(the padding of one six-digit name)
        name += "0"
    return name + digits


def member_host_digest(plan: MemberPlan, state: Int) raises -> String:
    """THE FITTED DIGEST of a member state (lane CAPI-DEVICES, ABI 7: `mojolearn_member_digest`, the Mojo API's
    `Member.digest`): 64 lowercase hex digits from core/fitted_digest.mojo `fitted_digest_hex` (the digest function
    `model.digest_` and `python -m mojolearn verify` use; their fields differ, below), over this state's fitted fields in NAME order
    under the public class name of its kind:
      * every block the state exports by index (MEMBER_BLOCK_BY_INDEX: exactly what a SAVE writes), named
        `_digest_block_name(name word)`, its dtype, its shape (rows, cols) and its bytes read in place through the
        export's view (no copy; the views stay valid until the state's next fit, import or free); the notices block
        (how the fit ran, not what the model answers) is left out, as `digest_` leaves out the training record;
      * `classes_`, the sorted classes of a fit on numeric labels the core keeps (core/member_labels.mojo), when it
        keeps them: they decide what PREDICT answers.
    Nothing of the route, device or vendor is hashed: the same fit gives the same digest on every column, and the
    `identical` contract is that it does. An unfitted state is refused by its export, in the member's words.
    A state of a FAST library is refused in `digest_`'s own words (bindings/fitted_digest_door.mojo: fast promises
    no identical bits; lane AUDIT-CAPIDEV); a `fast` an identical library answered ran the identical kernels and has
    its digest.
    NOT YET THE SAME STRING AS `model.digest_` (lane AUDIT-CAPIDEV, audit-capidev-RESULT.md "THE DIGEST"): the
    function and the format are the same, the FIELDS are not: `digest_` hashes the class's save schema's answer
    members under their saved names (bindings/mojolearn/_digest_fields.py `answer_steps`: the format tag, the
    estimator name, the mode word, the answer parameters and the fitted arrays by attribute name), this the member's
    exported blocks under `blockNNNNNN`. Identity across adapters is decided on ONE side's digest until the C side
    hashes the same members (the change written in that RESULT).
    Once per digest read; never on a fit or a call. The block walk is serial by nature (a handful of exports); the
    hash is split over the host's cores inside `fitted_digest_hex`."""
    if plan.route.mode == 0:
        raise Error("AttributeError: digest_ exists in identical mode only: fast mode promises no identical bits, "
            + "so a fast model has no digest")
    var mask = member_host_mask(plan, state)
    var est = member_host_estimator(plan.family, mask)
    var probe = MemberCall(plan.route, state)
    probe.block = 0
    probe.flags = MEMBER_BLOCK_BY_INDEX
    _ = member_call(plan.member, MEMBER_OP_EXPORT, probe)  # refuses an unfitted state in the member's words
    var count = probe.out_cols
    var names = List[String]()
    var words = List[Int]()
    var views = List[MemberMatrix]()
    for i in range(count):  # driver-loop: over the state's fitted blocks (a handful)
        var call = MemberCall(plan.route, state)
        call.block = i
        call.flags = MEMBER_BLOCK_BY_INDEX
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        if call.block == MEMBER_BLOCK_NOTICES:
            continue
        if call.dst.given() and call.dst.home != MEMBER_HOME_HOST:
            raise Error("RuntimeError: mojolearn core: " + est + " exports block " + String(call.block)
                + " off the host; its digest reads host words")
        names.append(_digest_block_name(call.block))
        words.append(call.block)
        views.append(call.dst)
    var classes = _labels_of(plan, state, mask)
    # the members in NAME order, which is the block words' numeric order (`_digest_block_name` pads six digits):
    # a handful, ordered by an insertion on the Int words (lane AUDIT-CAPIDEV: no String ordering, no List.insert)
    var order = List[Int]()
    for i in range(len(names)):  # small-loop(the state's blocks: insertion by block word)
        order.append(i)
        var at = len(order) - 1
        while at > 0 and words[order[at - 1]] > words[i]:
            order[at] = order[at - 1]
            at -= 1
        order[at] = i
    var members = List[NativeArchiveMember]()
    for k in range(len(order)):  # small-loop(the state's blocks, in name order)
        var view = views[order[k]]
        var width = view.element_bytes()
        var rows = view.rows if view.given() else 0
        var cols = view.cols if view.cols > 0 else 0
        var first = view.data + view.offset * view.stride * width if rows > 0 else 0
        var shape: List[Int] = [rows, cols]
        var strides: List[Int] = [view.stride * width, width]
        members.append(NativeArchiveMember(names[order[k]].copy(), _digest_dtype(view.dtype), shape^, strides^,
                                           first, rows * cols * width, width, List[UInt8]()))
    if len(classes) > 0:
        # "classes_" sorts after every "block..." name
        var n = classes[0].count()
        var bytes = List[UInt8](length=8 * n, fill=0)
        var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=classes[0].address())
        for b in range(8 * n):  # small-loop(the fit's classes, 8 bytes each, once per digest)
            bytes[b] = src[b]
        members.append(archive_owned(String("classes_"), _digest_dtype(classes[0].dtype),
                                     List[Int](length=1, fill=n), 8, bytes^))
    var digest = fitted_digest_hex(est, members)
    _ = len(classes)  # the label words were copied above; the block views are the state's (kept by the store)
    return digest^


def member_host_new_named(index: Int, keys: List[String], values: List[SchemaValue]) raises -> MemberNamed:
    """A state of schema estimator `index` from named values (moved here from the C library root, lane
    ADAPTER-GEN, so the C and Mojo adapters run one copy). Refuses only what the Python constructor refuses: an
    unknown or repeated name and the construct-stage checks; the packed words never refuse (a value a later stage
    refuses packs its default; core/member_schema.mojo `schema_words_staged`). The plan is this library's route
    (core/member_route_resolve.mojo `member_route`) for the device the values name (None: the library's column; a
    device of another column is refused in words, at construction: the `device` parameter's stage), in the
    library's numeric mode (`numeric_mode` is checked at its own stage, the fit). Once per construction."""
    var e = schema_estimator(index)
    schema_check_on(e, keys, values, SCHEMA_STAGE_CONSTRUCT, True)
    var packed = schema_words_staged(index, keys, values)
    var plan = member_route(e.family, packed.device, MEMBER_ROUTE_MODE_DEFAULT, -1)
    var call = MemberCall(plan.route)
    call.params = Int(packed.words.unsafe_ptr())
    call.param_count = len(packed.words)
    _ = member_call(plan.member, MEMBER_OP_NEW, call)
    _ = len(packed.words)  # the words are read by NEW through the address above: keep them alive past it
    return MemberNamed(plan^, call.state)
