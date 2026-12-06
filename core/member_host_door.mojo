# SPDX-License-Identifier: Apache-2.0
"""THE HOST DOOR OF A MEMBER CALL, ONCE, FOR EVERY ADAPTER WITH NO PYTHON (lane MOJOAPI, 2026-12-05): the steps a
caller with no Python makes around a member FIT or a member operation, in the order the C library root first wrote
them (capi/mojolearn_core_capi.mojo `mojolearn_member_fit` / `mojolearn_member_call`), so that the C API (capi/)
and the Mojo API (mojo_api/) run the SAME admission, the SAME casts and the SAME lifetime rule instead of a copy
each:

  member_host_mask(plan, state)            the state's kind-exact capability mask (MEMBER_OP_CAPABILITIES with
                                           the state: fixed at NEW; read once, at construction, into the record)
  member_host_record(plan, state)          the record of a state NOT made by name (its mask and class name), once
                                           per construction; a state made by name gets its record from
                                           `member_host_new_named`

THE STATE'S RECORD (lane CAPI-STATE, 2026-12-06): every function below that serves a made state takes its `record`
(core/member_schema_state.mojo `MemberSchemaRecord`), which the state's OWNER holds (the C library's state-table
entry, the Mojo API's `Member`) and passes by reference: its mask, class name, schema estimator, named values, call
words, call refusal, pending methods, fitted shape and fit labels are read through it, with no lock, no scan and no
copy (they were three process-wide stores every call locked and scanned). A fit RETURNS what it changed
(`MemberFitKept`), which the owner keeps (`MemberSchemaRecord.keep_fit`); an import is the owner's `forget_fit`.

  member_host_fit(plan, record, call, fit_keys, fit_values)
                                           the input casts, admission (core/member_host_surface.mojo
                                           `member_host_admit`, the Python doors' words, the estimator named by the
                                           mask), the caller's numeric labels encoded (below), then FIT (with the
                                           training rows' output in the caller's dtype and layout, below), then THE
                                           LIFETIME RULE: a kind with MEMBER_BORROWS_FIT is sent MEMBER_EXPORT_OWN
                                           once, so the caller's arrays may go at once (core/member_abi.mojo)
                                           A state made by name runs its fit-stage checks and the fit method's
                                           KEYWORDS (lane CORE-ADMIT: RandomForest's feature_importances), checked at
                                           their stages and handed to the member as its option words (the former
                                           `member_host_fit_named`: the record says whether the state was named)
  member_host_apply(plan, record, operation, call)
                                           the casts and admission for `operation` (x and y; no weights), then the
                                           operation, its output written in the caller's dtype and layout; a
                                           classifier fitted on labels predicts labels and scores labels
  member_host_outputs(plan, record, state, op, features, targets)
                                           [columns, dtype] of `op`'s output (MEMBER_OP_OUTPUTS; the label dtype for a
                                           classifier fitted on labels)
  member_host_labels_restore(plan, record, state, dtype, words, count)
                                           a restored classifier's numeric classes, checked and returned for the
                                           owner's record (lane AUDIT-ADMIT: the exported blocks hold codes only, so a
                                           save keeps classes_ beside them and a restore hands them back after the
                                           import)
  member_host_new_named(index, keys, values)
                                           a state of schema estimator `index` from NAMED values (lane ADAPTER-GEN:
                                           the C library's `mojolearn_estimator_new_named` and the Mojo API share it):
                                           the construct-stage checks, the NEW words (core/member_schema.mojo
                                           `schema_words_staged`), the host route of the device the values name, NEW,
                                           and the state's record
  member_host_cast(view, ints, held)       THE INPUT CAST (lane AUDIT-GEN): a float64 / int32 / int64 view, or one
                                           whose dtype word carries MEMBER_LAYOUT_COLUMN_MAJOR (R, Julia, Fortran
                                           order), becomes dense row-major float32 ONCE, by the Python door's cast
                                           (core/admitted_input.mojo `admitted_cast_f32`, row tasks over the host's
                                           cores): X, a regressor's y and (lane CORE-ADMIT) the sample weights

THE CALLER'S OUTPUT DTYPE AND LAYOUT (lane CORE-ADMIT, ABI 6). A member writes float32 or int32, row-major, or,
when its MEMBER_OP_OUTPUTS says so, float64 / int64 (LogisticRegression's int64 codes and float64 probabilities,
SVC / GaussianProcessClassifier / AdaBoost / DART / the binary GBDT's float64 probabilities, LocalOutlierFactor's
and OneClassSVM's int64 labels; lanes cfix-a, cfix-b, cfix-shared). A caller names the dtype and layout it wants
in the dst dtype word: float64, int64, and MEMBER_LAYOUT_COLUMN_MAJOR (an R matrix as R allocates it). Only a
WIDE request (a float64 / int64 dst, or a predict decoded to labels) asks the member its own dtype (one
MEMBER_OP_OUTPUTS call, `_member_said`): a member that writes that wide dtype is handed the caller's row-major dst
as it is; otherwise the member writes into a buffer the door holds (its own dtype: float32 / int32, or the wide
one it said) and the door writes the caller's dst once, over row tasks (`_out_close`, core/member_convert.mojo).
A float32 / int32 row-major dst (every caller before ABI 6) is handed to the member as it is: two compares, no
call, no copy; so is a column-major float32 / int32 dst of one column or one row (the same layout). Never two
copies: the conversion IS the one boundary copy the adapter made before (the R glue's serial `ml_to_r`, deleted).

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
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_EXPORT, MEMBER_OP_OUTPUTS,
    MEMBER_OP_PREDICT,
    MEMBER_OP_SCORE, MEMBER_BORROWS_FIT, MEMBER_EXPORT_OWN, MEMBER_CAN_CLASSIFIER, MEMBER_FIT_OPTIONS,
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_BLOCK_BY_INDEX, MEMBER_BLOCK_NOTICES,
    MEMBER_HOME_HOST, MEMBER_FAMILY_QUERY, MEMBER_OP_TRANSFORM, MEMBER_OP_PARTIAL_FIT, MEMBER_DTYPE_UNSAID,
)
from core.fitted_digest import fitted_digest_hex
from core.native_archive_write import NativeArchiveMember, archive_owned
from core.admitted_input import admitted_cast_f32
from core.cast_in import CAST_KIND_SIGNED, CAST_KIND_FLOAT
from core.member_convert import member_convert
from core.member_host_surface import (
    member_host_admit, member_host_admit_weights, member_host_estimator, member_host_shape, member_host_x_deferred,
    member_host_x_flags, member_host_entry_refuse, member_host_admit_shape, member_host_admit_settings,
    member_host_admit_after_xy, member_host_x_deferred_kernel_svm, member_host_shape_from_fit,
)
from core.kernel_family_admit import kernel_family_fit_flags
from core.member_families import (
    MEMBER_FAMILY_SCALER, MEMBER_FAMILY_DECOMPOSITION, MEMBER_FAMILY_SPECTRAL, MEMBER_FAMILY_XNEIGHBORS,
    MEMBER_FAMILY_CHOLESKY, MEMBER_FAMILY_PREP, MEMBER_FAMILY_SELECT, MEMBER_FAMILY_FORECAST,
    MEMBER_FAMILY_FORECAST_SEQ, member_family_name,
)
from core.member_schema_state import MemberSchemaRecord, MemberFitKept
from core.member_score import (
    member_score_accuracy, member_score_accuracy_weighted, member_score_r2, member_score_r2_weighted,
)
from core.metrics_reg_run import reg_check_weights
from core.member_route_resolve import member_route_refusal, member_route_serves
from core.member_labels import (
    MemberLabels, MEMBER_CLASSES_LABELS, member_labels_encode, member_labels_decode_rows, member_labels_codes,
)
from core.member_schema import (
    schema_check_on, schema_check_at, schema_words_staged_on, schema_names_check, schema_method_estimator,
    schema_words_on, SchemaAt,
)
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_STAGE_CONSTRUCT, SCHEMA_STAGE_FIT, SCHEMA_STAGE_FIT_XY,
    SCHEMA_STAGE_FIT_DATA, SCHEMA_STAGE_FIT_X, SCHEMA_STAGE_CALL, SCHEMA_INPUT_Y_LABELS, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_INT, SCHEMA_SCORE_MEMBER, SCHEMA_SCORE_ACCURACY,
    SCHEMA_SCORE_R2,
)
from core.member_schema_table import schema_estimator
from core.member_route_resolve import member_route, member_route_words
from core.member_route_rule import MEMBER_ROUTE_MODE_DEFAULT


#: Or-ed into a view's dtype word by an adapter (the C API's MOJOLEARN_LAYOUT_COLUMN_MAJOR mirrors it;
#: tools/ops/check_capi_header.py): element (i, j) at i + j * rows. An input view is cast to row-major by
#: `member_host_cast`; an output view is written column-major by `_out_close`.
comptime MEMBER_LAYOUT_COLUMN_MAJOR = 256


struct MemberNamed(Movable):
    """A member state made from named values: its host plan, state handle and record (the owner keeps all three)."""
    var plan: MemberPlan
    var state: Int
    var record: MemberSchemaRecord

    def __init__(out self, var plan: MemberPlan, state: Int, var record: MemberSchemaRecord):
        self.plan = plan^
        self.state = state
        self.record = record^


def member_host_mask(plan: MemberPlan, state: Int) raises -> Int:
    """The capability mask of `state`'s kind (one metadata call)."""
    var probe = MemberCall(plan.route, state)
    return member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)


def member_host_record(plan: MemberPlan, state: Int) raises -> MemberSchemaRecord:
    """The record of a state NOT made by name (lane CAPI-STATE): no schema estimator (index and kind -1), its
    kind-exact capability mask (one metadata call) and its public class name by the mask's rule. A refusal raises
    the member's words; the caller frees the NEW state. Once per construction."""
    var record = MemberSchemaRecord()
    record.mask = member_host_mask(plan, state)
    record.name = member_host_estimator(plan.family, record.mask)
    return record^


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
    var cast = MemberMatrix(Int(held.unsafe_ptr()), rows, cols, MEMBER_F32)
    cast.steps = view.steps  # a rank-3 X keeps its T (lane PASS2-WIRE: the cast dropped it)
    return cast


# ---- the caller's output dtype and layout (module note)


struct _Out(Movable):
    """A caller's output view and what the member writes instead (`member`): the caller's own view (`convert`
    False) or a buffer of the member's dtype the door holds (`held`, one 4-byte word an element of float32 / int32,
    two of float64 / int64), written into the caller's by `_out_close`."""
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


def _out_wide(dst: MemberMatrix, labels: Bool) -> Bool:
    """The call asks a wide output: a given float64 / int64 dst, or a predict decoded to labels. Only such a call
    asks the member its own dtype (`_member_said`); a float32 / int32 dst pays these compares and nothing else."""
    if not dst.given():
        return False
    var wanted = dst.dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1)
    return labels or wanted == MEMBER_F64 or wanted == MEMBER_I64


def _member_said(plan: MemberPlan, state: Int, operation: Int, features: Int, targets: Int) -> Int:
    """The member's own dtype of `operation`'s output for its live `state` (MEMBER_OP_OUTPUTS `out_dtype`), or
    MEMBER_DTYPE_UNSAID when it does not answer (no word, or an operation its OUTPUTS does not size: the operation
    itself then refuses in its own words). Asked only for a wide request (`_out_wide`), once per call (lanes cfix-a,
    cfix-b, reconciled by cfix-shared: X's and y's columns as `member_host_outputs` gives them)."""
    try:
        var ask = MemberCall(plan.route, state)
        ask.flags = operation
        ask.x.cols = features
        ask.y.cols = targets
        _ = member_call(plan.member, MEMBER_OP_OUTPUTS, ask)
        return ask.out_dtype
    except error:
        _ = error
        return MEMBER_DTYPE_UNSAID


def _out_open(dst: MemberMatrix, labels: Bool, said: Int) raises -> _Out:
    """The member's view of the caller's `dst` (module note). `labels`: the member writes class codes the door
    decodes into the caller's labels. `said`: the member's own dtype of this output (`_member_said`, asked only for
    a wide request; MEMBER_DTYPE_UNSAID otherwise: float32 / int32). A float32 / int32 row-major dst (and a
    column-major one of one row or one column) of a call without labels is the member's own view: two compares, no
    buffer, no copy; so is a float64 / int64 one of a member that said that dtype."""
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
        # the member's class codes: int64 from a member that says so (LogisticRegression), else int32
        native = MEMBER_I64 if said == MEMBER_I64 else MEMBER_I32
    elif dtype == MEMBER_F64 or dtype == MEMBER_I64:
        # the member's own dtype when it said one the caller's dtype holds exactly (it refuses any other): the
        # caller's dst itself when they agree, else the held buffer of that dtype, converted once (an int32 / int64
        # code column widened into a float64 dst; int32 into int64). Unsaid, or a float an int64 dst would truncate:
        # float32 / int32, as before (the member then takes it or refuses in its own words).
        var exact = said == MEMBER_I32 or said == MEMBER_I64 or (dtype == MEMBER_F64 and said == MEMBER_F32)
        if said == dtype and not column_major:
            return sink^  # the member writes the caller's float64 / int64 dst itself
        if said == dtype or exact:
            native = said
        else:
            native = MEMBER_F32 if dtype == MEMBER_F64 else MEMBER_I32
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
    var width = 2 if native == MEMBER_F64 or native == MEMBER_I64 else 1  # 4-byte words an element
    sink.held = List[UInt32](unsafe_uninit_length=dst.rows * dst.cols * width)  # the member writes every element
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
        member_labels_decode_rows(labels[0], src, dst, dtype, rows, cols, sink.column_major, sink.member.dtype)
    else:
        member_convert(src, sink.member.dtype, cols, dst, dtype, rows, cols, sink.column_major)
    _ = len(sink.held)  # read through `src` above


# ---- fit


def _labelled(record: MemberSchemaRecord) -> Bool:
    """A CLASSIFIER state fitted on numeric labels: its classes are `record.labels[0]` (lane CAPI-STATE: read in
    the owner's record, no lookup; was a locked scan of a process-wide store and a copy of the classes). A state of
    any other kind pays one bit test."""
    return (record.mask & MEMBER_CAN_CLASSIFIER) != 0 and len(record.labels) > 0


def _fit_method(e: SchemaEstimator, name: String) raises -> Int:
    """The index of `e`'s method `name`: "fit" (whose keywords every fit form takes: fit_predict and fit_transform
    pass theirs to fit, as scikit-learn's **fit_params) or "partial_fit"."""
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per fit given keywords)
        if e.methods[i].name == name:
            return i
    raise Error("ValueError: mojolearn core: " + e.name + " has no " + name + " method in the schema")


def _fit_takes_labels(e: SchemaEstimator, keys: List[String], values: List[SchemaValue]) -> Bool:
    """The estimator's fit takes y as labels (SCHEMA_INPUT_Y_LABELS on its "fit" method; spec C32: a transformer
    whose y is labels has them encoded by the core as a classifier's). With `y_by_param` (spec C41: SelectKBest's
    score_func) the parameter's final spelling decides: one of `y_labels_spellings` takes labels, any other value
    float32 targets."""
    if e.y_by_param >= 0 and e.y_by_param < len(e.params):
        var chosen = e.params[e.y_by_param].default_value.copy()
        for k in range(len(keys)):  # small-loop(the caller's named values, once per labelled fit)
            if keys[k] == e.params[e.y_by_param].name:
                chosen = values[k].copy()
        if chosen.kind != SCHEMA_VALUE_TEXT:
            return False
        for s in range(len(e.y_labels_spellings)):  # small-loop(the spellings that take labels)
            if e.y_labels_spellings[s] == chosen.text:
                return True
        return False
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per labelled fit)
        if e.methods[i].name == "fit":
            return (e.methods[i].inputs & SCHEMA_INPUT_Y_LABELS) != 0
    return False


def _has_stage(e: SchemaEstimator, stage: Int) -> Bool:
    """Some parameter of `e` is checked at `stage` (its kind or its value stage)."""
    for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per fit)
        if e.params[j].stage == stage or e.params[j].value_stage == stage:
            return True
    return False


def _precomputed(e: SchemaEstimator, keys: List[String], values: List[SchemaValue]) -> Bool:
    """The estimator's affinity / metric / kernel is 'precomputed' (given; spec C30's Spectral and OneClassSVM
    rows: X is then a square matrix). A default of 'precomputed' is read too."""
    for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per fit)
        ref p = e.params[j]
        if p.name != "affinity" and p.name != "metric" and p.name != "kernel":
            continue
        var text = p.default_value.text.copy() if p.default_value.kind == SCHEMA_VALUE_TEXT else String("")
        for k in range(len(keys)):  # small-loop(the caller's named values)
            if keys[k] == p.name:
                text = values[k].text.copy() if values[k].kind == SCHEMA_VALUE_TEXT else String("")
        if text == "precomputed":
            return True
    return False


def _fit_steps(plan: MemberPlan, record: MemberSchemaRecord, mut call: MemberCall, fit_keys: List[String],
               fit_values: List[SchemaValue], operation: Int) raises -> MemberFitKept:
    """The one FIT of the door (`member_host_fit`, `member_host_partial_fit`): for a state made by name (`record`'s
    schema index), the named stages where the Python surface raises them (FIT before any data, FIT_XY after X and
    y, FIT_DATA after the weights); the casts, the admission, the labels, the fit keywords, FIT, its output, the
    lifetime rule. `operation` MEMBER_OP_FIT, or MEMBER_OP_PARTIAL_FIT (lane PASS2-WIRE: one more batch over the
    state, after the same casts, admission and weights; its keywords are the partial_fit method's). Returns what the
    fit changed in the record, for its owner to keep (lane CAPI-STATE: was three locked store writes)."""
    var partial = operation == MEMBER_OP_PARTIAL_FIT
    var keywords = len(fit_keys) > 0
    var named = record.index
    ref keys = record.keys
    ref values = record.values
    if named < 0 and keywords:
        raise Error("ValueError: mojolearn core: fit keywords are read by the schema: make the state by name")
    # an if, not a conditional expression: SchemaEstimator is Movable only (lane AUDIT-ADMIT; the same
    # move-assignment form as `fit_e` below, which the compiler takes for a Movable value)
    var e = SchemaEstimator(String(""), plan.family, 0, 0)
    var kind = -1
    if named >= 0:
        e = schema_estimator(named)
        kind = e.kind
    # what the construction kept (the record: its NEW words, the constructor's fit option words and flags), read
    # in place; a state not made by name has none
    ref settings = record.words
    # a fit method the C path does not serve yet (spec C27), told apart by its fit_output (a partial_fit by its
    # operation), before anything is read
    for k in range(len(record.pending_ops)):  # small-loop(the pending methods of one estimator)
        if record.pending_ops[k] == operation and (partial or record.pending_queries[k] == call.fit_output):
            raise Error(record.pending_texts[k])
    var kept = MemberFitKept()
    var fit_e = SchemaEstimator(String(""), plan.family, 0, 0)
    if keywords:
        # the fit method's keyword view: an unknown keyword is refused first, as Python's call refuses it
        fit_e = schema_method_estimator(e, _fit_method(e, String("partial_fit") if partial else String("fit")))
        schema_names_check(fit_e, fit_keys, fit_values)
    # what each stage knows of the data (core/member_schema.mojo SchemaAt): y given, then X's shape (fit_x), the
    # class count (fit_data), the fitted rows (the call stage)
    var at = SchemaAt()
    at.input_y = call.y.given()
    if named >= 0:
        schema_check_at(e, keys, values, SCHEMA_STAGE_FIT, True, at)
    if keywords:
        schema_check_at(fit_e, fit_keys, fit_values, SCHEMA_STAGE_FIT, True, at)
    # X (and a regressor's y) are cast where the Python door admits them: after the FIT stage (a bad fit-stage
    # value is refused before an overflowing float64 X, as in Python)
    var labels = call.classes == MEMBER_CLASSES_LABELS
    if (not labels and not partial and named >= 0 and e.y_by_param >= 0 and call.classes == 0 and call.y.given()
            and _fit_takes_labels(e, keys, values)):
        # spec C41 (lane cfix-f SHARED FIX 2): a spelling whose y is labels (SelectKBest's default f_classif, chi2,
        # mutual_info_classif) takes the caller's y as labels in any dtype the encoder takes, unmarked: the Python
        # door encodes any y there (bindings/select_public_door.mojo:378 `classical_encode_labels`). Class codes
        # with their count (classes > 0) are kept as they are. Only an estimator with y_by_param pays the test.
        labels = True
    if labels and partial:
        # the classes of every batch are fixed by the first (scikit-learn's partial_fit(classes=)), which the C path
        # does not carry: a batch's own labels encoded alone would give another batch's codes other meanings
        raise Error("NotImplementedError: mojolearn core C API: a partial fit takes y as class codes (classes = the "
            + "class count), not numeric labels")
    var x_held = List[Float32]()
    var y_held = List[Float32]()
    var w_held = List[Float32]()
    var codes = List[Int32]()
    call.x = member_host_cast(call.x, True, x_held)
    if not labels:
        call.y = member_host_cast(call.y, False, y_held)
    # the kind-exact mask and the public class (the schema estimator a state was made from, spec C30, else the
    # capability mask's rule), both read once at construction into the record (lane CAPI-STATE: was a metadata call
    # and a String build per fit)
    var mask = record.mask
    ref est = record.name
    var classes = List[MemberLabels]()
    # X's finite test where the Python GPU door makes it (a GPU column: the member or its device entry; compile-time
    # False on the CPU column, whose scan is unchanged; lane AUDIT-CAPIDEV)
    var deferred = member_host_x_deferred(plan, MEMBER_OP_FIT)
    call.flags |= member_host_x_flags(plan.family, deferred)
    # X's shape (the family's own empty-X words), then the FIT_X stage, which knows X's rows and columns (C11)
    member_host_admit_shape(plan.family, kind, MEMBER_OP_FIT, call.x, est)
    at.n_samples = call.x.rows if call.x.rows > 0 else 0
    at.n_features = call.x.cols if call.x.cols > 0 else 0
    if named >= 0:
        schema_check_at(e, keys, values, SCHEMA_STAGE_FIT_X, True, at)
    if keywords:
        schema_check_at(fit_e, fit_keys, fit_values, SCHEMA_STAGE_FIT_X, True, at)
    if labels:
        # X first (the Python door admits X, then reads the labels), then the labels encoded by the core: a
        # classifier's, or a transformer's whose fit takes y as labels (spec C32: HVG batches, TargetEncoder, ...)
        member_host_admit(plan.family, kind, mask, MEMBER_OP_PREDICT, call.x, MemberMatrix(), MemberMatrix(), 0, est,
                          deferred)
        var y_labels = named >= 0 and _fit_takes_labels(e, keys, values)
        if (mask & MEMBER_CAN_CLASSIFIER) == 0 and not y_labels:
            raise Error("ValueError: mojolearn core: " + est + " is not a classifier: its y is not class labels")
        classes.append(member_labels_encode(call.y, est, codes))
        call.y = MemberMatrix(Int(codes.unsafe_ptr()), len(codes), 1, MEMBER_I32)
        call.classes = classes[0].count()
    else:
        member_host_admit(plan.family, kind, mask, MEMBER_OP_FIT, call.x, call.y, MemberMatrix(), call.classes, est,
                          deferred)
    member_host_admit_settings(plan.family, kind, MEMBER_OP_FIT, call.x, est, settings,
                               _precomputed(e, keys, values) if named >= 0 else False, plan.route.mode, -1)
    if named >= 0:
        schema_check_at(e, keys, values, SCHEMA_STAGE_FIT_XY, True, at)
    if keywords:
        schema_check_at(fit_e, fit_keys, fit_values, SCHEMA_STAGE_FIT_XY, True, at)
    member_host_admit_after_xy(plan.family, kind, mask, MEMBER_OP_FIT, call.x, call.y, est, settings)
    # the sample weights, float64 (or float32) as the caller holds them, cast once (lane CORE-ADMIT: R's own
    # double -> float32 weight copy deleted), then admitted after X and y as the doors admit them
    call.weights = member_host_cast(call.weights, False, w_held)
    member_host_admit_weights(plan.family, kind, call.weights, call.x.rows)
    if call.classes > 0:
        at.classes = call.classes
    if named >= 0:
        schema_check_at(e, keys, values, SCHEMA_STAGE_FIT_DATA, True, at)  # X's width: a max_features count
    # the fit's flags (C19): the estimator's own and a union form's (packed at construction), and KernelRidge's
    # y-tested bit when its admission scanned y (spec C30)
    call.flags |= record.fit_flags  # 0 for a state not made by name
    call.flags |= kernel_family_fit_flags(plan.family)
    var options = List[Float64]()
    if keywords:
        schema_check_at(fit_e, fit_keys, fit_values, SCHEMA_STAGE_FIT_DATA, True, at)
        options = schema_words_on(fit_e, fit_keys, fit_values).words.copy()
    if len(record.fit_words) > 0:
        # the constructor's fit_option words (C21) merged with the keywords': the generator gives the two disjoint
        # option indexes (it refuses an index both use) and each list is 0 where the other writes, so the merge is
        # their sum word by word
        while len(options) < len(record.fit_words):  # small-loop(the fit's option words, once per fit)
            options.append(0.0)
        for k in range(len(record.fit_words)):  # small-loop(the constructor's fit option words)
            options[k] = options[k] + record.fit_words[k]
    if named >= 0 and e.classes_option >= 0 and call.classes > 0:
        # spec C42 (C33's data_words): the class count of a labelled fit into its fit option word (HighlyVariable-
        # Genes' batch count); the member's reading of it is pass 2's
        while len(options) <= e.classes_option:  # small-loop(the fit's option words, once per fit)
            options.append(0.0)
        options[e.classes_option] = Float64(call.classes)
    if len(options) > 0:
        call.flags |= MEMBER_FIT_OPTIONS  # the member reads its option words for this one fit
        call.params = Int(options.unsafe_ptr())
        call.param_count = len(options)
    var said = MEMBER_DTYPE_UNSAID
    if call.fit_output != 0 and _out_wide(call.dst, False):
        # a float64 / int64 fit output (LocalOutlierFactor / OneClassSVM fit_predict: int64 labels): the member's
        # own dtype of the operation it writes, once per such fit (lane cfix-shared, the fit side of cfix-a's fix)
        said = _member_said(plan, call.state, call.fit_output, call.x.cols, call.y.cols if call.y.given() else 0)
    var sink = _out_open(call.dst, False, said)
    call.dst = sink.member
    try:
        _ = member_call(plan.member, operation, call)
    except error:
        if deferred:
            member_host_entry_refuse(error, est, plan.family)  # the deferred test's refusal in the door's words
        raise error^
    _out_close(sink, classes)
    if labels:
        kept.labels_set = True
        swap(kept.labels, classes)  # the one encoded class list, for the record (no copy)
    elif (mask & MEMBER_CAN_CLASSIFIER) != 0 and not partial:
        kept.labels_set = True  # a refit on codes: the state's older labels go (kept.labels is empty)
    if named >= 0 and member_host_shape_from_fit(plan.family):
        # the fitted shape of a family with no shape reading of its own (lane PASS2-WIRE: n_features_in_,
        # n_outputs_, n_classes_ by name), the shape this fit saw; once per fit of those families only
        var features = call.x.cols if call.x.cols > 0 else 0
        if call.x.steps > 0 and features % call.x.steps == 0:
            features = features // call.x.steps
        var outputs = call.y.cols if call.y.given() else 0
        var fitted: List[Int] = [features, outputs, call.classes if call.classes > 0 else 0]
        kept.shape_set = True
        swap(kept.shape, fitted)
    # THE LIFETIME RULE. The forecast members answer MEMBER_BORROWS_FIT state-exactly (only while a series-major fit
    # borrows: lane PASS2-WIRE, afam2-g W5, so a meta path that never borrows holds no gathered block), so they are
    # asked again AFTER the fit (one metadata call per fit of those two families); every other family's mask is
    # kind-exact and the one read before the fit answers (two compares, no call)
    var borrows = (mask & MEMBER_BORROWS_FIT) != 0
    if plan.family == MEMBER_FAMILY_FORECAST or plan.family == MEMBER_FAMILY_FORECAST_SEQ:
        borrows = (member_host_mask(plan, call.state) & MEMBER_BORROWS_FIT) != 0
    if borrows:
        var held = MemberCall(plan.route, call.state)
        held.flags = MEMBER_EXPORT_OWN
        _ = member_call(plan.member, MEMBER_OP_EXPORT, held)
    if named >= 0 and _has_stage(e, SCHEMA_STAGE_CALL):
        # THE CALL STAGE (spec C11): checked ONCE after a successful fit, against the fitted rows; its refusal is
        # kept and raised by the state's next non-fit call (one compare on that call's path), as Python refuses at
        # the first predict / transform / kneighbors
        var fitted = at.copy()
        fitted.n_samples_fit = at.n_samples
        var refusal = String("")
        try:
            schema_check_at(e, keys, values, SCHEMA_STAGE_CALL, True, fitted)
        except error:
            refusal = String(error)
        kept.refusal_set = True
        swap(kept.refusal, refusal)
    _ = len(x_held)  # the cast X, y and weights, the codes and the options are read through call's views and
    _ = len(y_held)  # addresses: keep them alive past the FIT and the own
    _ = len(w_held)
    _ = len(codes)
    _ = len(options)
    return kept^


def member_host_fit(plan: MemberPlan, record: MemberSchemaRecord, mut call: MemberCall, fit_keys: List[String],
                    fit_values: List[SchemaValue]) raises -> MemberFitKept:
    """Cast (`member_host_cast`), admit, encode numeric labels (`call.classes` MEMBER_CLASSES_LABELS), FIT (its
    output in the caller's dtype and layout), then make the fitted state own what it would otherwise read from the
    caller's arrays. A state made BY NAME (lane CAPI, the staged schema; `record.index` >= 0) runs its named
    parameters' fit stages where the Python surface raises them (core/member_schema_types.mojo SCHEMA_STAGE_*): FIT
    before any data, FIT_XY after X and y, FIT_DATA after the weights; `fit_keys` / `fit_values`: the fit method's
    keywords (lane CORE-ADMIT; none: nothing is added), checked at their stages after the constructor's and handed
    to the member as its option words (MEMBER_FIT_OPTIONS); a state not made by name takes no keywords. Returns what
    the fit changed in `record`: the owner keeps it (`MemberSchemaRecord.keep_fit`). Nothing here runs on a
    predict."""
    return _fit_steps(plan, record, call, fit_keys, fit_values, MEMBER_OP_FIT)


def member_host_partial_fit(plan: MemberPlan, record: MemberSchemaRecord, mut call: MemberCall,
                            fit_keys: List[String], fit_values: List[SchemaValue]) raises -> MemberFitKept:
    """PARTIAL_FIT of a state (lane PASS2-WIRE: the C library's mojolearn_member_fit with MOJOLEARN_OP_PARTIAL_FIT,
    the Mojo API's `Member.update`): one more batch over the state, after the same casts, admission, weights and
    (a state made by name) fit stages as `member_host_fit`, with the partial_fit method's keywords; a partial_fit
    the C path does not serve yet (its c_pending) is refused first. y is a classifier's class codes (numeric labels
    are refused: the classes of every batch). Returns what it changed, as `member_host_fit`."""
    return _fit_steps(plan, record, call, fit_keys, fit_values, MEMBER_OP_PARTIAL_FIT)


# ---- one operation over a fitted state


def member_host_apply(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, mut call: MemberCall) raises:
    """Cast (`member_host_cast`), admit `operation`'s x (and y), then run it; its output in the caller's dtype and
    layout. A classifier fitted on numeric labels predicts labels (PREDICT) and takes SCORE's y as labels (a label
    the fit did not see is a miss)."""
    # the state's record (core/member_schema_state.mojo), held by its owner and read in place: its schema estimator
    # and kind, mask and class name, call-stage refusal and call words, SCORE composition, the methods the C path
    # does not serve yet, its fit labels (lane CAPI-STATE: was a locked scan of every live state's record, a second
    # one for the labels with a copy of the classes, a metadata call for the mask and a String build for the name)
    if len(record.pending_ops) > 0:
        # a method the C path does not serve yet (spec C27: the method's c_pending words), before anything is read
        var query = call.block if (call.flags & MEMBER_FAMILY_QUERY) != 0 else -1
        for k in range(len(record.pending_ops)):  # small-loop(the pending methods of one estimator)
            if record.pending_ops[k] == operation and record.pending_queries[k] == query:
                raise Error(record.pending_texts[k])
    if record.call_refusal.byte_length() > 0:
        raise Error(record.call_refusal)  # the CALL stage's refusal, kept after the fit (spec C11)
    if operation == MEMBER_OP_SCORE and record.score != SCHEMA_SCORE_MEMBER:
        _score_composed(plan, record, call)
        return
    var x_held = List[Float32]()
    var y_held = List[Float32]()
    var codes = List[Int32]()
    var mask = record.mask
    var labels = (operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_SCORE) and _labelled(record)
    ref est = record.name
    call.x = member_host_cast(call.x, True, x_held)
    if labels and operation == MEMBER_OP_SCORE and call.y.given():
        member_labels_codes(record.labels[0], call.y, est, codes)
        call.y = MemberMatrix(Int(codes.unsafe_ptr()), len(codes), 1, MEMBER_I32)
    else:
        call.y = member_host_cast(call.y, False, y_held)
    # X's finite test where the Python GPU door makes it (`member_host_x_deferred`, KernelSvm's query rule; CPU column:
    # unchanged)
    var deferred = member_host_x_deferred(plan, operation) or member_host_x_deferred_kernel_svm(
        plan, operation, record.precomputed or not record.named())
    call.flags |= member_host_x_flags(plan.family, deferred)
    member_host_admit_shape(plan.family, record.kind, operation, call.x, est)
    member_host_admit(plan.family, record.kind, mask, operation, call.x, call.y, MemberMatrix(), 0, est, deferred)
    var w_held = List[Float32]()
    if operation == MEMBER_OP_SCORE and call.weights.given():
        # SCORE's sample_weight (lane PASS2-WIRE: the C call carries it), cast once and admitted after X and y as a
        # fit's are; every other operation takes none (the C library refuses weights there). Nothing on a call
        # without weights.
        call.weights = member_host_cast(call.weights, False, w_held)
        member_host_admit_weights(plan.family, record.kind, call.weights, call.x.rows)
    if _needs_settings(plan.family):
        # the NEW words and the precomputed flag read in place (were copied out of the store per call)
        var fitted_n = -1
        if plan.family == MEMBER_FAMILY_CHOLESKY:
            fitted_n = member_host_shape(plan, call.state, mask, record.kind, record.fitted_shape)[0]
        member_host_admit_settings(plan.family, record.kind, operation, call.x, est, record.words,
                                   record.precomputed, plan.route.mode, fitted_n)
        if operation == MEMBER_OP_TRANSFORM:
            member_host_admit_after_xy(plan.family, record.kind, mask, operation, call.x, call.y, est, record.words)
    if len(record.call_words) > 0:
        # the call-stage params' option words (spec C22: the MEMBER_FIT_OPTIONS bit, reused on a non-fit call), read
        # by the member through the record's own words for this call (no copy: the record outlives the call)
        call.flags |= MEMBER_FIT_OPTIONS
        call.params = Int(record.call_words.unsafe_ptr())
        call.param_count = len(record.call_words)
    var decoded = labels and operation == MEMBER_OP_PREDICT
    var said = MEMBER_DTYPE_UNSAID
    if _out_wide(call.dst, decoded) and (call.flags & MEMBER_FAMILY_QUERY) == 0:
        # a float64 / int64 dst or a labelled predict: the member's own dtype (module note), one OUTPUTS call per
        # such call; a float32 / int32 dst pays the compares only (lanes cfix-a, cfix-b, cfix-shared). A family
        # query (predict_log_proba, a score query) is not sized by OUTPUTS, which answers the plain operation: it
        # keeps the float32 / int32 view, as before
        said = _member_said(plan, call.state, operation, call.x.cols, call.y.cols if call.y.given() else 0)
    var sink = _out_open(call.dst, decoded, said)
    call.dst = sink.member
    try:
        _ = member_call(plan.member, operation, call)
    except error:
        if deferred:
            member_host_entry_refuse(error, est, plan.family)  # the deferred test's refusal in the door's words
        raise error^
    # StandardScaler(copy=False) (core/schema/scaler.json FILE FIX "in_place"): the caller passes its X as the
    # transform's dst (an explicit output; an elementwise transform may alias X), so the core never writes the
    # caller's const X (lane AUDIT-READER: the write into x is gone; capi/mojolearn_core.h mojolearn_member_call)
    _out_close(sink, record.labels)  # read only when the predict was decoded to labels
    _ = len(x_held)  # read through call's views: keep them alive past the operation
    _ = len(y_held)
    _ = len(w_held)
    _ = len(codes)


def _needs_settings(family: Int) -> Bool:
    """The families whose admission reads a setting of the state (core/member_host_surface.mojo
    `member_host_admit_settings`) or makes a data check before a transform (`member_host_admit_after_xy`)."""
    return (family == MEMBER_FAMILY_DECOMPOSITION or family == MEMBER_FAMILY_SPECTRAL
            or family == MEMBER_FAMILY_XNEIGHBORS or family == MEMBER_FAMILY_CHOLESKY or family == MEMBER_FAMILY_PREP
            or family == MEMBER_FAMILY_SELECT)


def _score_weights(mut call: MemberCall, rows: Int, caller: String, mut held: List[Float32]) raises -> Int:
    """The composed SCORE's sample_weight (`call.weights`; not given: 0), admitted by the SCORE's own rule, where and as
    Python's score admits it: after the predict ran (scikit-learn's `score` calls `accuracy_score(y, self.predict(X),
    sample_weight=...)` / `r2_score(...)`), by `_metrics_impl._sample_weight_f32` (bindings/metrics_reg_door.mojo:179
    `_reg_weights`, bindings/metrics_matrix_input_pyapi_unpack.mojo:16-22 for an exact vector): n entries, cast to
    float32, finite and nonnegative, a positive total, in the texts `mojolearn <caller>: sample_weight ...`
    (core/metrics_reg_run.mojo `reg_check_weights`). `caller`: "accuracy_score" (bindings/mcls_classify_door.mojo:947)
    or "r2_score" (bindings/mcls_cluster_door.mojo:669). Lane AUDIT-WIRE: lane PASS2-WIRE admitted them by the
    FAMILY'S FIT rule before the predict (another order and other words; a zero total was not refused). Returns the
    float32 words' address; `held` keeps a cast. Once per score call."""
    if not call.weights.given():
        return 0
    if call.weights.rows != rows:
        raise Error("mojolearn " + caller + ": sample_weight has " + String(call.weights.rows) + " entries for "
            + String(rows) + " samples")
    call.weights = member_host_cast(call.weights, False, held)
    if not call.weights.dense_host(MEMBER_F32):
        raise Error("mojolearn " + caller + ": sample_weight must be 1-D, got " + String(call.weights.cols)
            + " columns")
    reg_check_weights(call.weights.data, rows, caller)
    return call.weights.data


def _score_composed(plan: MemberPlan, record: MemberSchemaRecord, mut call: MemberCall) raises:
    """SCORE through PREDICT and a metric (spec C25): the member's PREDICT into a core buffer (its class codes, or
    its float32 values), then the metric in core (core/member_score.mojo) into `call.value`. y: class codes or the
    fit's labels (mapped to codes as a labelled SCORE maps them; a label the fit did not see is a miss) for
    accuracy, float32 targets for R^2. sample_weight (`call.weights`, lane PASS2-WIRE, afam2-g item 5): the
    weighted accuracy and the weighted R^2, as each class's Python score computes them. The predict runs with the
    state's call-stage option words (`record`'s, spec C22) as `member_host_apply`'s predict does (afam2-g item 5:
    a recurrent `_predict` reads its chunk from them). Once per score call."""
    var x_held = List[Float32]()
    var y_held = List[Float32]()
    var w_held = List[Float32]()
    var codes = List[Int32]()
    var mask = record.mask
    ref est = record.name  # the schema estimator's name (a composed SCORE exists only for a state made by name)
    var labelled = _labelled(record)
    if not call.y.given():
        raise Error("TypeError: " + est + ".score() missing 1 required positional argument: 'y'")
    call.x = member_host_cast(call.x, True, x_held)
    # the predict's X test where the Python GPU door makes it (KernelSvm's query rule; CPU column: the host scan)
    var deferred = member_host_x_deferred_kernel_svm(plan, MEMBER_OP_PREDICT, record.precomputed or not record.named())
    member_host_admit_shape(plan.family, record.kind, MEMBER_OP_PREDICT, call.x, est)
    member_host_admit(plan.family, record.kind, mask, MEMBER_OP_PREDICT, call.x, MemberMatrix(), MemberMatrix(), 0,
                      est, deferred)
    var rows = call.x.rows
    if call.y.rows != rows:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(rows) + ", "
            + String(call.y.rows) + "]")
    var weights = 0
    var predict = MemberCall(plan.route, call.state)
    predict.x = call.x
    if len(record.call_words) > 0:
        # the call-stage params' option words (spec C22), as every other non-fit call of the state reads them (the
        # record's own words, no copy)
        predict.flags |= MEMBER_FIT_OPTIONS
        predict.params = Int(record.call_words.unsafe_ptr())
        predict.param_count = len(record.call_words)
    if record.score == SCHEMA_SCORE_ACCURACY:
        if labelled:
            member_labels_codes(record.labels[0], call.y, est, codes)
        else:
            var y = call.y
            if (y.dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1)) != MEMBER_I32 or y.cols != 1:
                raise Error("TypeError: mojolearn core: " + est + ".score takes y as int32 class codes (one column) "
                    + "or, for a fit on numeric labels, the labels")
            codes = List[Int32](unsafe_uninit_length=rows)
            member_convert(y.data + y.offset * y.stride * 4, MEMBER_I32, y.stride, Int(codes.unsafe_ptr()), MEMBER_I32,
                           rows, 1, False)
        var predicted = List[Int32](unsafe_uninit_length=rows)
        predict.dst = MemberMatrix(Int(predicted.unsafe_ptr()), rows, 1, MEMBER_I32)
        try:
            _ = member_call(plan.member, MEMBER_OP_PREDICT, predict)
        except error:
            if deferred:
                member_host_entry_refuse(error, est, plan.family)  # the deferred test's refusal in the door's words
            raise error^
        weights = _score_weights(call, rows, "accuracy_score", w_held)
        if weights != 0:
            # the fit's class count: the labels' (a fit on numeric labels) or the fitted state's
            var k = record.labels[0].count() if labelled else member_host_shape(plan, call.state, mask, record.kind,
                                                                                record.fitted_shape)[2]
            call.value = member_score_accuracy_weighted(Int(codes.unsafe_ptr()), Int(predicted.unsafe_ptr()), rows, k,
                                                        weights)
        else:
            call.value = member_score_accuracy(Int(codes.unsafe_ptr()), Int(predicted.unsafe_ptr()), rows)
        _ = len(predicted)
    else:
        call.y = member_host_cast(call.y, False, y_held)
        var targets = call.y.cols if call.y.cols > 0 else 1
        var y = call.y
        if y.stride != targets or y.offset != 0:
            raise Error("ValueError: mojolearn core: " + est + ".score takes y as dense rows")
        if record.score == SCHEMA_SCORE_R2 and targets != 1:
            # SVR / GPR / SVGP's door scores one target (its `_r2_sums_of` program is single-output)
            raise Error("ValueError: mojolearn core: " + est + ".score takes y as one target, got " + String(targets)
                + " columns")
        var predicted = List[Float32](unsafe_uninit_length=rows * targets)
        predict.dst = MemberMatrix(Int(predicted.unsafe_ptr()), rows, targets, MEMBER_F32)
        try:
            _ = member_call(plan.member, MEMBER_OP_PREDICT, predict)
        except error:
            if deferred:
                member_host_entry_refuse(error, est, plan.family)  # the deferred test's refusal in the door's words
            raise error^
        weights = _score_weights(call, rows, "r2_score", w_held)
        # the door's own program for the class (core/member_score.mojo module note): bits equal on the column; with
        # sample_weight the R^2 table's weighted body (scikit-learn's r2_score(sample_weight=...))
        if record.score == SCHEMA_SCORE_R2 and weights == 0:
            call.value = member_score_r2(y.data, Int(predicted.unsafe_ptr()), rows)
        else:
            call.value = member_score_r2_weighted(y.data, Int(predicted.unsafe_ptr()), rows, targets, weights)
        _ = len(predicted)
    _ = len(x_held)  # read through the views above: keep them alive past the metric
    _ = len(y_held)
    _ = len(w_held)
    _ = len(codes)


def member_host_outputs(plan: MemberPlan, record: MemberSchemaRecord, state: Int, operation: Int, features: Int,
                        targets: Int) raises -> List[Int]:
    """[columns per row, dtype] of `operation`'s output for a call of `features` X columns and `targets` y columns
    (MEMBER_OP_OUTPUTS; dtype -1: the member does not say). A classifier fitted on numeric labels answers its
    PREDICT in the labels' dtype (float64 or int64), read in its `record`."""
    var call = MemberCall(plan.route, state)
    call.flags = operation
    call.x.cols = features
    call.y.cols = targets
    _ = member_call(plan.member, MEMBER_OP_OUTPUTS, call)
    var answer: List[Int] = [call.out_cols, call.out_dtype]
    if operation == MEMBER_OP_PREDICT and state != 0 and _labelled(record):
        answer[1] = record.labels[0].dtype
    return answer^


# lane CAPI-STATE: `member_host_release` (forget a state's fit at an IMPORT) and `member_host_free` (forget its labels
# and schema record at FREE) are gone with the stores they wrote: the owner's record forgets its fit
# (`MemberSchemaRecord.forget_fit`) and goes with the state (the table entry's release, the Mojo value's end).


def member_host_labels_restore(plan: MemberPlan, record: MemberSchemaRecord, state: Int, dtype: Int, words: Int,
                               count: Int) raises -> MemberLabels:
    """The classes of a fit on numeric labels given back to a fitted CLASSIFIER `state` (lane AUDIT-ADMIT), checked
    and returned for its owner to keep (`MemberSchemaRecord.keep_labels`): an adapter that saved a state (its
    exported blocks, which hold class codes only) saves its `classes_` beside them and, after importing the blocks
    into a new state, hands them back here, so the restored state predicts, scores and serves `classes_` in labels as
    the saved one did. `words`: `count` 8-byte words of `dtype` (MEMBER_F64 or MEMBER_I64: the dtype `classes_`
    answered), strictly increasing (the encoder's order), as many as the state's classes. Refused in words
    otherwise, nothing kept. Once per restore; nothing here runs on a fit or a call."""
    var mask = record.mask
    var est = member_host_estimator(plan.family, mask)
    if (mask & MEMBER_CAN_CLASSIFIER) == 0:
        raise Error("ValueError: mojolearn core: " + est + " is not a classifier: it keeps no class labels")
    # an unfitted state is refused here, in the member's words
    var shape = member_host_shape(plan, state, mask, record.fitted_shape)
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
    return MemberLabels(dtype, held^)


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


def member_host_digest(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> String:
    """THE FITTED DIGEST of a member state (lane CAPI-DEVICES, ABI 7: `mojolearn_member_digest`, the Mojo API's
    `Member.digest`): 64 lowercase hex digits from core/fitted_digest.mojo `fitted_digest_hex` (the digest function
    `model.digest_` and `python -m mojolearn verify` use; their fields differ, below), over this state's fitted
    fields in NAME order under the public class name of its kind:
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
    var mask = record.mask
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
    var labelled = _labelled(record)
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
    if labelled:
        # "classes_" sorts after every "block..." name
        var n = record.labels[0].count()
        var bytes = List[UInt8](length=8 * n, fill=0)
        var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=record.labels[0].address())
        for b in range(8 * n):  # small-loop(the fit's classes, 8 bytes each, once per digest)
            bytes[b] = src[b]
        members.append(archive_owned(String("classes_"), _digest_dtype(record.labels[0].dtype),
                                     List[Int](length=1, fill=n), 8, bytes^))
    var digest = fitted_digest_hex(est, members)
    return digest^


def member_host_named_refusal(e: SchemaEstimator) -> String:
    """What the C path refuses of schema estimator `e` FIRST, before any argument or parameter is read (spec C27,
    C31): an estimator the C path does not serve yet, in its own words (`c_pending`), then a family this library has
    no route row for, in the route's words (core/member_route_resolve.mojo `member_route_refusal`). "" when it is
    served. Two compares on the success path; once per construction."""
    if e.c_pending.byte_length() > 0:
        return e.c_pending.copy()
    if not e.routed or not member_route_serves(e.family):
        var refusal = member_route_refusal(e.family, e.kind, -1, -1, -1)
        if refusal.byte_length() == 0:
            refusal = ("NotImplementedError: mojolearn core: the " + member_family_name(e.family) + " member family ("
                + String(e.family) + ") has no route in this library")
        return refusal^
    return String("")


def member_host_new_named(index: Int, keys: List[String], values: List[SchemaValue]) raises -> MemberNamed:
    """A state of schema estimator `index` from named values (moved here from the C library root, lane
    ADAPTER-GEN, so the C and Mojo adapters run one copy). Refuses only what the Python constructor refuses: an
    unknown or repeated name and the construct-stage checks; the packed words never refuse (a value a later stage
    refuses packs its default; core/member_schema.mojo `schema_words_staged`). The plan is this library's route
    (core/member_route_resolve.mojo `member_route`) for the device the values name (None: the library's column; a
    device of another column is refused in words, at construction: the `device` parameter's stage), in the
    library's numeric mode (`numeric_mode` is checked at its own stage, the fit). Once per construction."""
    var e = schema_estimator(index)
    var refusal = member_host_named_refusal(e)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    schema_check_on(e, keys, values, SCHEMA_STAGE_CONSTRUCT, True)
    var packed = schema_words_staged_on(e, keys, values)
    # the route of THIS estimator's kind, resolved once here and kept with the state by the caller (the C library's
    # state table, the Mojo API's `Member.plan`): no later call resolves it again
    var plan = member_route(e.family, e.kind, packed.device, MEMBER_ROUTE_MODE_DEFAULT, -1)
    # the NEW words the member reads from its image (spec C20), once, before NEW: they may grow the words, so the
    # address is taken after
    member_route_words(e.family, e.kind, plan, packed.words)
    var call = MemberCall(plan.route)
    call.params = Int(packed.words.unsafe_ptr())
    call.param_count = len(packed.words)
    if len(packed.aux) > 0:
        # an ARRAY lent to the member as an auxiliary buffer (spec C5) needs the member's aux slot: pass 2
        raise Error("NotImplementedError: mojolearn core C API: " + e.name + " takes an array parameter the member "
            + "reads as an auxiliary buffer, which the C path does not lend yet")
    _ = member_call(plan.member, MEMBER_OP_NEW, call)
    _ = len(packed.words)  # the words are read by NEW through the address above: keep them alive past it
    # what the state's later fits and calls read (core/member_schema_state.mojo), once per construction, for the
    # owner to keep beside the plan (lane CAPI-STATE: was put into a process-wide locked store)
    var record = MemberSchemaRecord()
    try:
        # the kind-exact capability mask, read once here (every later call read it again before); a refusal frees
        # the NEW state and raises the member's words
        record.mask = member_host_mask(plan, call.state)
    except error:
        var free = MemberCall(plan.route, call.state)
        try:
            _ = member_call(plan.member, MEMBER_OP_FREE, free)
        except:
            pass  # best effort: the first refusal is raised
        raise error^
    record.index = index
    record.kind = e.kind
    record.name = e.name.copy()
    record.keys = keys.copy()  # the named values the fit stages read (was the C library's own named store)
    record.values = values.copy()
    record.words = packed.words.copy()
    record.fit_words = packed.fit_words.copy()
    record.fit_flags = packed.fit_flags
    record.call_words = packed.call_words.copy()
    record.y_labels = _fit_takes_labels(e, keys, values)
    record.precomputed = _precomputed(e, keys, values)
    for m in range(len(e.methods)):  # small-loop(the estimator's methods: its SCORE composition, its pending ones)
        if e.methods[m].c_pending.byte_length() > 0:
            # a method the C path does not serve yet (spec C27): refused in its words by a call of its op and query
            # (a FIT method is told apart by its fit_output: fit / fit_predict / fit_transform)
            record.pending_ops.append(e.methods[m].op)
            record.pending_queries.append(e.methods[m].fit_output if e.methods[m].op == MEMBER_OP_FIT
                                          else e.methods[m].query)
            record.pending_texts.append(e.methods[m].c_pending.copy())
        elif e.methods[m].op == MEMBER_OP_SCORE:
            record.score = e.methods[m].score
    return MemberNamed(plan^, call.state, record^)
