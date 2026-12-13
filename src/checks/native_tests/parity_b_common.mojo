# SPDX-License-Identifier: Apache-2.0
"""The shared steps of the parity_b_* native checks (lane checks-b, 2026-12-09): the behaviours of old Python tests
with no successor (parity-audit-E chunks 5 to 8, verdict MISSING), driven through the core the way the C library
drives a state made by name. No `main()` and no `test_*` here: a helper module, never a check file of its own.

Every step is the C entry's core body (capi/mojolearn_core_capi.mojo), as checks/native_tests/c_smoke_fixes_check.mojo
and conformal_member_check.mojo call them:

  make       core/member_state_ops.mojo `member_state_new_named` (the estimator by its Python class name, its named
             values checked at the construct stage, the library's column route)
  fit        `member_state_fit` (the fit stages of a state made by name, the lifetime rule)
  call       core/member_host_door.mojo `member_host_call_result` (a method found by NAME in the schema: its member
             operation and query block; every output sized and kept by the core)
  attribute  core/member_schema_run.mojo `schema_attribute_read` / `schema_attribute_copy` (copied as stored, widened
             here to float64 for the comparison)
  params     core/member_host_params.mojo `member_host_param_value` / `member_host_set_params`

`Kw` holds named values (a constructor's, a fit's or a call's keywords). Refusal helpers answer the core's words
("" when the step succeeded) so a check compares the class word and the text the core writes.

Every helper names its input lists again after the call that read them through an address (AGENTS.md part 6: Mojo
frees a local at its last named use). One step per call; serial by nature (a state is used from one thread).
"""
from checks.native_tests.testsuite_cases import require
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_FAMILY_QUERY,
    MEMBER_OP_FIT,
    MEMBER_OP_PARTIAL_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_PREDICT,
)
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import (
    schema_attribute_find, schema_attribute_read, schema_attribute_copy, schema_method_find, schema_attribute_item,
)
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_VALUE_DICT,
)
from core.member_state_ops import member_state_new_named, member_state_free, member_state_fit, member_state_hold_callers
from core.member_state_ops import member_state_mint_made, member_state_clone
from core.member_state_table import member_state_find
from core.member_host_door import member_host_call_result, member_host_nested, member_host_attribute_state
from core.member_host_door import member_host_grid
from core.seam_meta import seam_meta_admit_result
from core.member_container_result import member_container_result
from core.member_host_params import member_host_estimator_value
from core.member_meta_archive import meta_model_file_bytes, meta_model_load, meta_model_load_as
from core.member_meta_archive import meta_state_bytes, meta_state_load
from core.archive_member_common import ARCHIVE_DEVICE_DEFAULT
from core.device_route import DEVICE_INSTALL, DEVICE_CPU
from core.member_used import member_used
from core.member_host_params import member_host_set_params, member_host_param_value
from core.result_store import ResultArray, result_item_bytes
from core.member_csr_input import MEMBER_LAYOUT_SPARSE
from core.member_labels import MEMBER_CLASSES_LABELS, MEMBER_LABELS_TEXT
from core.member_array_block import MemberArrayBlock, member_array_block, member_array_block_into

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


struct Kw(Copyable, Movable):
    """Named values in the order given (a constructor's, set_params', a fit's or a call's keywords)."""
    var keys: List[String]
    var values: List[SchemaValue]

    def __init__(out self):
        self.keys = List[String]()
        self.values = List[SchemaValue]()

    def put_int(mut self, key: String, v: Int):
        self.keys.append(key)
        self.values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(v), Int64(v), String("")))

    def put_float(mut self, key: String, v: Float64):
        self.keys.append(key)
        self.values.append(SchemaValue(SCHEMA_VALUE_FLOAT, v, String("")))

    def put_bool(mut self, key: String, v: Bool):
        self.keys.append(key)
        self.values.append(SchemaValue(SCHEMA_VALUE_BOOL, Float64(1.0) if v else Float64(0.0), String("")))

    def put_text(mut self, key: String, v: String):
        self.keys.append(key)
        self.values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, v.copy()))

    def put_texts(mut self, key: String, items: List[String]):
        """A TEXTS value (the C library's MOJOLEARN_VALUE_TEXTS): the items, and joined by the unit separator."""
        var joined = String("")
        for i in range(len(items)):  # small-loop(a few names)
            if i > 0:
                joined += chr(31)
            joined += items[i]
        var v = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, joined^)
        v.texts = items.copy()
        self.keys.append(key)
        self.values.append(v^)

    def put_none(mut self, key: String):
        self.keys.append(key)
        self.values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))

    def put_numbers(mut self, key: String, var v: List[Float64]):
        self.keys.append(key)
        self.values.append(SchemaValue(v^))

    def put_array(mut self, key: String, var v: List[Float64], cols: Int):
        """A float64 ARRAY value, row-major, `cols` columns (0: a vector)."""
        self.keys.append(key)
        self.values.append(SchemaValue(SCHEMA_VALUE_ARRAY, v^, cols, List[String]()))

    def put_dict(mut self, key: String, names: List[String], var numbers: List[Float64]):
        """A DICT value with text keys (core/member_schema_types.mojo SCHEMA_VALUE_DICT: `keys` the names, `numbers`
        the values in their order)."""
        self.keys.append(key)
        self.values.append(SchemaValue(SCHEMA_VALUE_DICT, numbers^, 0, names.copy()))

    def put_estimator(mut self, key: String, handle: Int) raises:
        """An ESTIMATOR value: a nested estimator made here, by its state handle (resolved as the C library resolves
        a caller's handle: core/member_host_params.mojo `member_host_estimator_value`)."""
        self.keys.append(key)
        self.values.append(member_host_estimator_value(handle))

    def put_estimators(mut self, key: String, names: List[String], handles: List[Int]) raises:
        """An ESTIMATOR_LIST value (VotingRegressor's / StackingRegressor's estimators=[(name, est), ...]): `names`
        the n names (empty: an unnamed list), `handles` the n state handles, each resolved as the C library does."""
        var words = List[Int64](capacity=len(handles))
        for i in range(len(handles)):  # small-loop(a few members)
            words.append(Int64(handles[i]))
        var v = SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, words^, names.copy())
        for i in range(len(handles)):  # small-loop(a few members)
            var entry = member_state_find(handles[i])
            v.nested.append(member_host_nested(entry[].plan, entry[].state, entry[].record, handles[i]))
        self.keys.append(key)
        self.values.append(v^)


def fl(*values: Float64) -> List[Float64]:
    """A float64 list of the given values (an expected answer written inline)."""
    var out = List[Float64](capacity=len(values))
    for i in range(len(values)):  # small-loop(a few literal values)
        out.append(values[i])
    return out^


def det(i: Int, seed: Int) -> Float64:
    """A fixed spread value in [-1, 1) for index `i` (a check's stand-in for a seeded normal draw: an integer hash,
    the same on every column)."""
    var h = (i * 7919 + seed * 104729 + 1013) % 2003
    return Float64(h) / 1001.5 - 1.0


def det_x(rows: Int, cols: Int, seed: Int) -> List[Float32]:
    """A rows x cols float32 fixture of `det` values (row-major)."""
    var x = List[Float32](capacity=rows * cols)
    for i in range(rows * cols):  # small-loop(a check's fixture)
        x.append(Float32(det(i, seed)))
    return x^


def has_words(text: String, words: String) -> Bool:
    return text.find(words) >= 0


def pb_new(name: String, kw: Kw) raises -> Int:
    """Schema estimator `name` made by name (the C library's mojolearn_estimator_new_named core step)."""
    var index = schema_find(name)
    require(index >= 0, "no estimator named " + name + " in the core schema")
    return member_state_new_named(index, kw.keys, kw.values)


def pb_new0(name: String) raises -> Int:
    return pb_new(name, Kw())


def pb_free(handle: Int):
    """Free a state made here (a refusal is dropped: a check's cleanup never hides its own error)."""
    try:
        member_state_free(member_state_find(handle)[].family, handle)
    except:
        pass


def pb_new_refusal(name: String, kw: Kw) raises -> String:
    """The construction's refusal words, "" when it was made (the state then freed)."""
    var handle = 0
    try:
        handle = pb_new(name, kw)
    except error:
        return String(error)
    pb_free(handle)
    return String("")


def _fit_call(handle: Int, x: List[Float32], rows: Int, cols: Int, y: MemberMatrix, classes: Int,
              weights: MemberMatrix, operation: Int, kw: Kw, steps: Int = 0) raises:
    _fit_call_at(handle, Int(x.unsafe_ptr()), MEMBER_F32, rows, cols, y, classes, weights, operation, kw, steps)
    _ = len(x)  # read through the fit's view (AGENTS.md part 6)


def _fit_call_at(handle: Int, x_at: Int, x_dtype: Int, rows: Int, cols: Int, y: MemberMatrix, classes: Int,
                 weights: MemberMatrix, operation: Int, kw: Kw, steps: Int = 0) raises:
    """The fit of an X at address `x_at` in dtype word `x_dtype` (float32 rows, or the uint8 bytes of packed
    fingerprints); the caller keeps X alive past the call."""
    var entry = member_state_find(handle)
    var call = MemberCall(entry[].plan.route, entry[].state)
    if rows > 0:
        call.x = MemberMatrix(x_at, rows, cols, x_dtype)
        call.x.steps = steps  # a rank-3 X's T (cols = T * F), as the C entry sets it; 0 a matrix
    else:
        call.x = MemberMatrix()
    call.y = y
    call.weights = weights
    call.classes = classes
    call.flags = 0
    call.fit_output = 0
    member_state_fit(entry, call, operation, rows, cols, kw.keys, kw.values)


def pb_fit_labels_i64(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Int64]) raises:
    """A fit on INTEGER labels as given (int64; the core keeps them in their own dtype, core/member_labels.mojo), as a
    Python fit on an int array hands them: classes_ and names read 0, 1, 2, never 0.0, 1.0, 2.0."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), rows, 1, MEMBER_I64)
    _fit_call(handle, x, rows, cols, ym, MEMBER_CLASSES_LABELS, MemberMatrix(), MEMBER_OP_FIT, Kw())
    _ = len(y)


def pb_fit_labels_u8(handle: Int, x: List[UInt8], rows: Int, cols: Int, y: List[Float32]) raises:
    """A classifier's fit on NUMERIC labels of a uint8 X (bit-packed fingerprint rows, numpy.packbits' form)."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), rows, 1, MEMBER_F32)
    _fit_call_at(handle, Int(x.unsafe_ptr()), MEMBER_U8, rows, cols, ym, MEMBER_CLASSES_LABELS, MemberMatrix(),
                 MEMBER_OP_FIT, Kw())
    _ = len(x)
    _ = len(y)


def pb_fit(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32]) raises:
    """Fit on X (rows x cols, float32) and, when `y` is not empty, float32 targets (one per row)."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), rows, 1, MEMBER_F32) if len(y) > 0 else MemberMatrix()
    _fit_call(handle, x, rows, cols, ym, 0, MemberMatrix(), MEMBER_OP_FIT, Kw())
    _ = len(y)


def pb_fit_y_rows_refusal(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32]) raises -> String:
    """A fit given a y of its OWN length (len(y) rows, which may differ from X's): the refusal words, "" when it
    fitted."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), len(y), 1, MEMBER_F32)
    try:
        _fit_call(handle, x, rows, cols, ym, 0, MemberMatrix(), MEMBER_OP_FIT, Kw())
    except error:
        _ = len(y)
        return String(error)
    _ = len(y)
    return String("")


def pb_fit_kw(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32], kw: Kw) raises:
    """A fit with its method's keywords (`kw`: event_observed=, sample arrays, ...). X may be absent (rows 0); y, when
    not empty, is a float32 column of len(y) rows."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), len(y), 1, MEMBER_F32) if len(y) > 0 else MemberMatrix()
    _fit_call(handle, x, rows, cols, ym, 0, MemberMatrix(), MEMBER_OP_FIT, kw)
    _ = len(y)


def pb_fit_kw_refusal(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32], kw: Kw) raises -> String:
    try:
        pb_fit_kw(handle, x, rows, cols, y, kw)
    except error:
        return String(error)
    return String("")


def pb_fit_y2(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32], targets: Int) raises:
    """Fit on X and a float32 y matrix of `targets` columns (row-major)."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), rows, targets, MEMBER_F32)
    _fit_call(handle, x, rows, cols, ym, 0, MemberMatrix(), MEMBER_OP_FIT, Kw())
    _ = len(y)


def pb_fit_codes(handle: Int, x: List[Float32], rows: Int, cols: Int, codes: List[Int32], classes: Int) raises:
    """A classifier's fit on int32 class codes 0 .. classes - 1 (the C smoke's labelled form)."""
    var ym = MemberMatrix(Int(codes.unsafe_ptr()), rows, 1, MEMBER_I32)
    _fit_call(handle, x, rows, cols, ym, classes, MemberMatrix(), MEMBER_OP_FIT, Kw())
    _ = len(codes)


def pb_fit_codes_weighted(handle: Int, x: List[Float32], rows: Int, cols: Int, codes: List[Int32], classes: Int,
                          w: List[Float32]) raises:
    var ym = MemberMatrix(Int(codes.unsafe_ptr()), rows, 1, MEMBER_I32)
    var wm = MemberMatrix(Int(w.unsafe_ptr()), rows, 1, MEMBER_F32)
    _fit_call(handle, x, rows, cols, ym, classes, wm, MEMBER_OP_FIT, Kw())
    _ = len(codes)
    _ = len(w)


def pb_fit_weighted(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32], w: List[Float32]) raises:
    var ym = MemberMatrix(Int(y.unsafe_ptr()), rows, 1, MEMBER_F32) if len(y) > 0 else MemberMatrix()
    var wm = MemberMatrix(Int(w.unsafe_ptr()), rows, 1, MEMBER_F32)
    _fit_call(handle, x, rows, cols, ym, 0, wm, MEMBER_OP_FIT, Kw())
    _ = len(y)
    _ = len(w)


def pb_fit_weighted_kw(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32], w: List[Float32],
                       kw: Kw) raises:
    """A fit with float32 targets, a sample_weight of len(w) rows and the fit's keywords."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), rows, 1, MEMBER_F32)
    var wm = MemberMatrix(Int(w.unsafe_ptr()), len(w), 1, MEMBER_F32)
    _fit_call(handle, x, rows, cols, ym, 0, wm, MEMBER_OP_FIT, kw)
    _ = len(y)
    _ = len(w)


def pb_partial_fit_codes(handle: Int, x: List[Float32], rows: Int, cols: Int, codes: List[Int32], classes: Int,
                         kw: Kw) raises:
    """partial_fit on int32 codes; `kw` the method's keywords (classes=)."""
    var ym = MemberMatrix(Int(codes.unsafe_ptr()), rows, 1, MEMBER_I32)
    _fit_call(handle, x, rows, cols, ym, classes, MemberMatrix(), MEMBER_OP_PARTIAL_FIT, kw)
    _ = len(codes)


def pb_fit_transform(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32],
                     out_cols: Int) raises -> List[Float64]:
    """fit_transform (a fit whose fit_output is TRANSFORM, written into a float32 dst of rows x out_cols, as the C
    fit with a fit output writes it): the dst's values."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), rows, 1, MEMBER_F32) if len(y) > 0 else MemberMatrix()
    var out = _fit_output(handle, x, rows, cols, ym, 0, out_cols)
    _ = len(y)
    return out^


def pb_fit_transform_codes(handle: Int, x: List[Float32], rows: Int, cols: Int, codes: List[Int32], classes: Int,
                           out_cols: Int) raises -> List[Float64]:
    """fit_transform of a classifier-shaped transformer (LDA) on int32 class codes."""
    var ym = MemberMatrix(Int(codes.unsafe_ptr()), rows, 1, MEMBER_I32)
    var out = _fit_output(handle, x, rows, cols, ym, classes, out_cols)
    _ = len(codes)
    return out^


def _fit_output(handle: Int, x: List[Float32], rows: Int, cols: Int, y: MemberMatrix, classes: Int,
                out_cols: Int) raises -> List[Float64]:
    var entry = member_state_find(handle)
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = MemberMatrix(Int(x.unsafe_ptr()), rows, cols, MEMBER_F32)
    call.y = y
    call.weights = MemberMatrix()
    call.classes = classes
    call.flags = 0
    call.fit_output = MEMBER_OP_TRANSFORM
    var dst = List[Float32](length=rows * out_cols, fill=Float32(0.0))
    call.dst = MemberMatrix(Int(dst.unsafe_ptr()), rows, out_cols, MEMBER_F32)
    member_state_fit(entry, call, MEMBER_OP_FIT, rows, cols, List[String](), List[SchemaValue]())
    _ = len(x)
    var out = List[Float64](capacity=rows * out_cols)
    for i in range(rows * out_cols):  # small-loop(a check's few output values)
        out.append(Float64(dst[i]))
    return out^


def pb_fit_transform_f64(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32],
                         out_cols: Int) raises -> List[Float64]:
    """fit_transform whose schema output is F64 (a stacking's member predictions): a float64 dst of rows x out_cols."""
    var entry = member_state_find(handle)
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = MemberMatrix(Int(x.unsafe_ptr()), rows, cols, MEMBER_F32)
    call.y = MemberMatrix(Int(y.unsafe_ptr()), rows, 1, MEMBER_F32) if len(y) > 0 else MemberMatrix()
    call.weights = MemberMatrix()
    call.classes = 0
    call.flags = 0
    call.fit_output = MEMBER_OP_TRANSFORM
    var dst = List[Float64](length=rows * out_cols, fill=0.0)
    call.dst = MemberMatrix(Int(dst.unsafe_ptr()), rows, out_cols, MEMBER_F64)
    member_state_fit(entry, call, MEMBER_OP_FIT, rows, cols, List[String](), List[SchemaValue]())
    _ = len(x)
    _ = len(y)
    return dst^


def pb_fit_predict(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32]) raises -> List[Float64]:
    """fit_predict whose schema output is I32[n] (cluster labels): a fit with fit_output PREDICT into an int32 dst."""
    var entry = member_state_find(handle)
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = MemberMatrix(Int(x.unsafe_ptr()), rows, cols, MEMBER_F32)
    call.y = MemberMatrix(Int(y.unsafe_ptr()), rows, 1, MEMBER_F32) if len(y) > 0 else MemberMatrix()
    call.weights = MemberMatrix()
    call.classes = 0
    call.flags = 0
    call.fit_output = MEMBER_OP_PREDICT
    var dst = List[Int32](length=rows, fill=Int32(0))
    call.dst = MemberMatrix(Int(dst.unsafe_ptr()), rows, 1, MEMBER_I32)
    member_state_fit(entry, call, MEMBER_OP_FIT, rows, cols, List[String](), List[SchemaValue]())
    _ = len(x)
    _ = len(y)
    var got = List[Float64](capacity=rows)
    for i in range(rows):  # small-loop(a check's labels)
        got.append(Float64(Int(dst[i])))
    return got^


def pb_fit_steps(handle: Int, x: List[Float32], rows: Int, steps: Int, features: Int, y: List[Float32]) raises:
    """A sequence fit on a rank-3 X (rows x steps x features, row-major) and float32 targets."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), rows, 1, MEMBER_F32)
    _fit_call(handle, x, rows, steps * features, ym, 0, MemberMatrix(), MEMBER_OP_FIT, Kw(), steps)
    _ = len(y)


def pb_fit_codes_steps(handle: Int, x: List[Float32], rows: Int, steps: Int, features: Int, codes: List[Int32],
                       classes: Int) raises:
    var ym = MemberMatrix(Int(codes.unsafe_ptr()), rows, 1, MEMBER_I32)
    _fit_call(handle, x, rows, steps * features, ym, classes, MemberMatrix(), MEMBER_OP_FIT, Kw(), steps)
    _ = len(codes)


def pb_call_steps(handle: Int, method: String, x: List[Float32], rows: Int, steps: Int,
                  features: Int) raises -> List[ResultArray]:
    return _call(handle, method, x, rows, steps * features, MemberMatrix(), Kw(), steps)


def pb_score_steps(handle: Int, x: List[Float32], rows: Int, steps: Int, features: Int, y: List[Float32],
                   y_rows: Int) raises -> Float64:
    """score on a rank-3 X with float32 targets of `y_rows` rows (fewer than `rows`: the short-y refusal)."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), y_rows, 1, MEMBER_F32)
    var got = _call(handle, String("score"), x, rows, steps * features, ym, Kw(), steps)
    _ = len(y)
    return f64s(got[0])[0]


def pb_score_codes_steps(handle: Int, x: List[Float32], rows: Int, steps: Int, features: Int, codes: List[Int32],
                         y_rows: Int) raises -> Float64:
    var ym = MemberMatrix(Int(codes.unsafe_ptr()), y_rows, 1, MEMBER_I32)
    var got = _call(handle, String("score"), x, rows, steps * features, ym, Kw(), steps)
    _ = len(codes)
    return f64s(got[0])[0]


def pb_fit_refusal(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32]) raises -> String:
    """The fit's refusal words, "" when it fitted."""
    try:
        pb_fit(handle, x, rows, cols, y)
    except error:
        return String(error)
    return String("")


def pb_made_fit_refusal(name: String, kw: Kw, x: List[Float32], rows: Int, cols: Int,
                        y: List[Float32]) raises -> String:
    """A value refused at construction OR at the fit (its schema stage decides which): the words, "" when both ran."""
    var handle = 0
    try:
        handle = pb_new(name, kw)
    except error:
        return String(error)
    var said = String("")
    try:
        pb_fit(handle, x, rows, cols, y)
    except error:
        said = String(error)
    pb_free(handle)
    return said^


def pb_made_fit_codes_refusal(name: String, kw: Kw, x: List[Float32], rows: Int, cols: Int, codes: List[Int32],
                              classes: Int) raises -> String:
    var handle = 0
    try:
        handle = pb_new(name, kw)
    except error:
        return String(error)
    var said = String("")
    try:
        pb_fit_codes(handle, x, rows, cols, codes, classes)
    except error:
        said = String(error)
    pb_free(handle)
    return said^


def pb_fit_codes_refusal(handle: Int, x: List[Float32], rows: Int, cols: Int, codes: List[Int32],
                         classes: Int) raises -> String:
    try:
        pb_fit_codes(handle, x, rows, cols, codes, classes)
    except error:
        return String(error)
    return String("")


def _call(handle: Int, method: String, x: List[Float32], rows: Int, cols: Int, y: MemberMatrix,
          kw: Kw, steps: Int = 0) raises -> List[ResultArray]:
    var kept = _call_at(handle, method, Int(x.unsafe_ptr()), MEMBER_F32, rows, cols, y, kw, steps)
    _ = len(x)  # read through the call's view (AGENTS.md part 6)
    return kept^


def pb_call_u8(handle: Int, method: String, x: List[UInt8], rows: Int, cols: Int) raises -> List[ResultArray]:
    """Method `method` on a uint8 X (bit-packed fingerprint rows)."""
    var kept = _call_at(handle, method, Int(x.unsafe_ptr()), MEMBER_U8, rows, cols, MemberMatrix(), Kw())
    _ = len(x)
    return kept^


def _call_at(handle: Int, method: String, x_at: Int, x_dtype: Int, rows: Int, cols: Int, y: MemberMatrix,
             kw: Kw, steps: Int = 0) raises -> List[ResultArray]:
    """Method `method` on an X at address `x_at` in dtype word `x_dtype`; the caller keeps X alive past the call."""
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var which = schema_method_find(e, method)
    require(which >= 0, e.name + " has no method " + method + " in the core schema")
    var op = e.methods[which].op
    var query = e.methods[which].query
    var call = MemberCall(entry[].plan.route, entry[].state)
    # a method that declares X in its ARRAY BLOCK (TreeExplainer.shap_values, schema "arrays": [{"name": "X"}]) takes
    # X there, as the C library's callers pass it (capi/mojolearn_core_capi.mojo `member_array_block`); every other
    # method takes it as call.x
    var block = MemberArrayBlock()
    var a_data: List[Int] = [x_at]
    var a_ranks: List[Int64] = [2]
    var a_extents: List[Int64] = [Int64(rows), Int64(cols)]
    var a_shapes: List[Int] = [Int(a_extents.unsafe_ptr())]
    var a_dtypes: List[Int64] = [Int64(x_dtype)]
    var in_block = rows > 0 and len(e.methods[which].arrays) > 0 and e.methods[which].arrays[0].name == "X"
    if in_block:
        call.x = MemberMatrix()
        block = member_array_block(e.methods[which], e.name, 1, 0, Int(a_data.unsafe_ptr()), Int(a_ranks.unsafe_ptr()),
                                   Int(a_shapes.unsafe_ptr()), Int(a_dtypes.unsafe_ptr()), False)
        member_array_block_into(block, call, 1, Int(a_data.unsafe_ptr()), Int(a_ranks.unsafe_ptr()),
                                Int(a_shapes.unsafe_ptr()), Int(a_dtypes.unsafe_ptr()))
    elif rows > 0:
        call.x = MemberMatrix(x_at, rows, cols, x_dtype)
        call.x.steps = steps
    else:
        call.x = MemberMatrix()
    call.y = y
    call.weights = MemberMatrix()
    call.flags = 0
    if query >= 0:
        call.flags = MEMBER_FAMILY_QUERY
        call.block = query
    var kept = List[ResultArray]()
    member_host_call_result(entry[].plan, entry[].record, op, call, kw.keys, kw.values, kept)
    _ = len(block.ptrs)  # the block's words (and its casts) read through call.arrays above
    _ = len(a_data)
    _ = len(a_ranks)
    _ = len(a_extents)
    _ = len(a_shapes)
    _ = len(a_dtypes)
    if len(kept) == 0:
        # a scalar answer the member left in call.value (a SCORE kept no field): kept as one float64 field
        var bytes = List[UInt8](length=8, fill=UInt8(0))
        _F64P(unsafe_from_address=Int(bytes.unsafe_ptr()))[] = call.value
        kept.append(ResultArray(String("value"), MEMBER_F64, 0, 1, 0, bytes^))
    return kept^


def pb_call(handle: Int, method: String, x: List[Float32], rows: Int, cols: Int) raises -> List[ResultArray]:
    """Method `method` (its schema name: predict, transform, predict_proba, decision_function, ...) on X."""
    return _call(handle, method, x, rows, cols, MemberMatrix(), Kw())


def pb_call_kw(handle: Int, method: String, x: List[Float32], rows: Int, cols: Int,
               kw: Kw) raises -> List[ResultArray]:
    return _call(handle, method, x, rows, cols, MemberMatrix(), kw)


def pb_call_refusal(handle: Int, method: String, x: List[Float32], rows: Int, cols: Int) raises -> String:
    """The call's refusal words, "" when it answered."""
    try:
        _ = pb_call(handle, method, x, rows, cols)
    except error:
        return String(error)
    return String("")


def pb_score(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32]) raises -> Float64:
    """score(X, y) on float32 targets: the core's one value."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), rows, 1, MEMBER_F32)
    var out = _call(handle, String("score"), x, rows, cols, ym, Kw())
    _ = len(y)
    return f64s(out[0])[0]


def pb_score_codes(handle: Int, x: List[Float32], rows: Int, cols: Int, codes: List[Int32]) raises -> Float64:
    """score(X, y) on int32 class codes."""
    var ym = MemberMatrix(Int(codes.unsafe_ptr()), rows, 1, MEMBER_I32)
    var out = _call(handle, String("score"), x, rows, cols, ym, Kw())
    _ = len(codes)
    return f64s(out[0])[0]


def pb_score_refusal(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32],
                     y_rows: Int) raises -> String:
    """score's refusal words for float32 targets of `y_rows` rows, "" when it answered."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), y_rows, 1, MEMBER_F32)
    try:
        _ = _call(handle, String("score"), x, rows, cols, ym, Kw())
    except error:
        _ = len(y)
        return String(error)
    _ = len(y)
    return String("")


def pb_call_rows0_refusal(handle: Int, method: String, cols: Int) raises -> String:
    """`method` on a SUPPLIED empty X of shape (0, cols) (the C library's `_x_view`: a non-NULL X of 0 rows keeps its
    width): the refusal words, "" when it answered."""
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var which = schema_method_find(e, method)
    require(which >= 0, e.name + " has no method " + method + " in the core schema")
    var op = e.methods[which].op
    var query = e.methods[which].query
    var cell = List[Float32](length=max(cols, 1), fill=Float32(0.0))  # a non-NULL address; no row is read
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = MemberMatrix(Int(cell.unsafe_ptr()), 0, cols, MEMBER_F32)
    call.y = MemberMatrix()
    call.weights = MemberMatrix()
    call.flags = 0
    if query >= 0:
        call.flags = MEMBER_FAMILY_QUERY
        call.block = query
    var kept = List[ResultArray]()
    var said = String("")
    try:
        member_host_call_result(entry[].plan, entry[].record, op, call, List[String](), List[SchemaValue](), kept)
    except error:
        said = String(error)
    _ = len(cell)  # read through the call's view (AGENTS.md part 6)
    return said^


def pb_call_y(handle: Int, method: String, x: List[Float32], rows: Int, cols: Int, y: List[Float32],
              kw: Kw) raises -> List[ResultArray]:
    """`method` on X with a float32 y column of len(y) rows (a call whose schema inputs take y)."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), len(y), 1, MEMBER_F32)
    var out = _call(handle, method, x, rows, cols, ym, kw)
    _ = len(y)
    return out^


struct Sparse(Movable):
    """A compressed X of a dense fixture (CSR: pointers per row, indices the columns; CSC: pointers per column,
    indices the rows), float32 values, int32 indices, int64 pointers: the arrays of the C library's twelve-word
    `mojolearn_sparse` descriptor (core/member_csr_input.mojo THE C FORM)."""
    var layout: Int
    var rows: Int
    var cols: Int
    var data: List[Float32]
    var indices: List[Int32]
    var pointers: List[Int64]
    var desc: List[Int64]

    def __init__(out self, x: List[Float32], rows: Int, cols: Int, csc: Bool):
        self.layout = 2 if csc else 1
        self.rows = rows
        self.cols = cols
        self.data = List[Float32]()
        self.indices = List[Int32]()
        self.pointers = List[Int64]()
        self.pointers.append(0)
        var outer = cols if csc else rows
        var inner = rows if csc else cols
        for a in range(outer):  # small-loop(a check's fixture)
            for b in range(inner):
                var v = x[b * cols + a] if csc else x[a * cols + b]
                if v != 0.0:
                    self.data.append(v)
                    self.indices.append(Int32(b))
            self.pointers.append(Int64(len(self.data)))
        self.desc = List[Int64](length=12, fill=Int64(0))

    def descriptor(mut self) -> Int:
        """The descriptor's address (filled now: the arrays do not move after this; keep `self` alive past the
        call that reads it)."""
        self.desc[0] = Int64(self.layout)
        self.desc[1] = Int64(self.rows)
        self.desc[2] = Int64(self.cols)
        self.desc[3] = Int64(len(self.data))
        self.desc[4] = Int64(Int(self.data.unsafe_ptr()))
        self.desc[5] = Int64(MEMBER_F32)
        self.desc[6] = Int64(Int(self.indices.unsafe_ptr()))
        self.desc[7] = Int64(MEMBER_I32)
        self.desc[8] = Int64(Int(self.pointers.unsafe_ptr()))
        self.desc[9] = Int64(MEMBER_I64)
        self.desc[10] = 0
        self.desc[11] = 0
        return Int(self.desc.unsafe_ptr())


def pb_fit_sparse(handle: Int, mut x: Sparse, y: List[Float32], codes: List[Int32], classes: Int) raises:
    """A fit on a sparse X (the C library's x_dtype MOJOLEARN_LAYOUT_SPARSE): float32 targets `y`, or int32 class
    `codes` when `classes` > 0, or none."""
    var entry = member_state_find(handle)
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = MemberMatrix(x.descriptor(), x.rows, x.cols, MEMBER_LAYOUT_SPARSE)
    if classes > 0:
        call.y = MemberMatrix(Int(codes.unsafe_ptr()), x.rows, 1, MEMBER_I32)
    elif len(y) > 0:
        call.y = MemberMatrix(Int(y.unsafe_ptr()), x.rows, 1, MEMBER_F32)
    else:
        call.y = MemberMatrix()
    call.weights = MemberMatrix()
    call.classes = classes
    call.flags = 0
    call.fit_output = 0
    member_state_fit(entry, call, MEMBER_OP_FIT, x.rows, x.cols, List[String](), List[SchemaValue]())
    _ = len(x.data)  # the descriptor's arrays read by the fit (AGENTS.md part 6)
    _ = len(x.desc)
    _ = len(y)
    _ = len(codes)


def pb_call_sparse(handle: Int, method: String, mut x: Sparse) raises -> List[ResultArray]:
    """`method` on a sparse X."""
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var which = schema_method_find(e, method)
    require(which >= 0, e.name + " has no method " + method + " in the core schema")
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = MemberMatrix(x.descriptor(), x.rows, x.cols, MEMBER_LAYOUT_SPARSE)
    call.y = MemberMatrix()
    call.weights = MemberMatrix()
    call.flags = 0
    if e.methods[which].query >= 0:
        call.flags = MEMBER_FAMILY_QUERY
        call.block = e.methods[which].query
    var kept = List[ResultArray]()
    member_host_call_result(entry[].plan, entry[].record, e.methods[which].op, call, List[String](),
                            List[SchemaValue](), kept)
    _ = len(x.data)
    _ = len(x.desc)
    return kept^


def pb_fit_ymat(handle: Int, y: List[Float32], rows: Int, cols: Int, kw: Kw) raises:
    """A fit on a y MATRIX alone (a forecaster's y:F32[s,o]: `rows` series of `cols` observations), no X."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), rows, cols, MEMBER_F32)
    _fit_call(handle, List[Float32](), 0, 0, ym, 0, MemberMatrix(), MEMBER_OP_FIT, kw)
    _ = len(y)


def pb_partial_fit_kw(handle: Int, kw: Kw) raises:
    """A PARTIAL_FIT with no input array and its keywords (AutoARIMA.search)."""
    _fit_call(handle, List[Float32](), 0, 0, MemberMatrix(), 0, MemberMatrix(), MEMBER_OP_PARTIAL_FIT, kw)


def pb_load_on(bytes: List[UInt8], cpu: Bool) raises -> Int:
    """A model file loaded on the CPU device (`cpu`) or the install's device: the core's form of "the fitted state
    answering on the other device" (core/member_meta_archive.mojo `meta_model_load` with a device word)."""
    var made = meta_model_load(Int(bytes.unsafe_ptr()) if len(bytes) > 0 else 0, len(bytes),
                               DEVICE_CPU if cpu else DEVICE_INSTALL)
    _ = len(bytes)
    return member_state_mint_made(made^)


def pb_call_y_codes(handle: Int, method: String, codes: List[Int32]) raises -> List[ResultArray]:
    """`method` on an int32 y alone (LabelEncoder.inverse_transform's codes: the schema's y:I32codes)."""
    var ym = MemberMatrix(Int(codes.unsafe_ptr()), len(codes), 1, MEMBER_I32)
    var got = _call(handle, method, List[Float32](), 0, 0, ym, Kw())
    _ = len(codes)
    return got^


def pb_partial_fit_labels(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32], kw: Kw) raises:
    """partial_fit on NUMERIC labels as given (MEMBER_CLASSES_LABELS); `kw` the method's keywords (classes=)."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), len(y), 1, MEMBER_F32)
    _fit_call(handle, x, rows, cols, ym, MEMBER_CLASSES_LABELS, MemberMatrix(), MEMBER_OP_PARTIAL_FIT, kw)
    _ = len(y)


def pb_fit_labels_kw(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32], kw: Kw) raises:
    """A fit on NUMERIC labels as given with the fit's keywords; X may be absent (rows 0: a y-only fit)."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), len(y), 1, MEMBER_F32)
    _fit_call(handle, x, rows, cols, ym, MEMBER_CLASSES_LABELS, MemberMatrix(), MEMBER_OP_FIT, kw)
    _ = len(y)


def pb_save(handle: Int) raises -> List[UInt8]:
    """The model file's bytes of a fitted state made by name (core/archive_member_entry.mojo `archive_model_save`, the
    C API's mojolearn_model_save)."""
    var entry = member_state_find(handle)
    return meta_model_file_bytes(entry[].plan, entry[].record, entry[].state)


def pb_load(bytes: List[UInt8]) raises -> Int:
    """A fitted state from a model file's bytes on the library's column (core/member_meta_archive.mojo
    `meta_model_load` with the install's device, then minted: the C API's mojolearn_model_load, META states
    included). Freed by `pb_free`."""
    var made = meta_model_load(Int(bytes.unsafe_ptr()) if len(bytes) > 0 else 0, len(bytes), DEVICE_INSTALL)
    _ = len(bytes)  # read by the load above (AGENTS.md part 6)
    return member_state_mint_made(made^)


#: the C API version word a state blob carries (capi/capi_abi.mojo CAPI_ABI_VERSION; the blob only carries it back)
comptime _STATE_ABI = 15


def pb_state_save(handle: Int) raises -> List[UInt8]:
    """THE STATE BLOB of a state made by name, fitted or not (core/member_meta_archive.mojo `meta_state_bytes`, the C
    API's mojolearn_state_save): what a Python pickle, copy or deepcopy carries (the old tests' pickle round trips),
    never the model file `pb_save` writes."""
    var entry = member_state_find(handle)
    return meta_state_bytes(entry[].plan, entry[].record, entry[].state, _STATE_ABI)


def pb_state_load(bytes: List[UInt8]) raises -> Int:
    """A state from a state blob made on the saved state's own device (`meta_state_load` with the default device, the
    C API's mojolearn_state_load as Python's unpickle calls it), then minted. Freed by `pb_free`."""
    var made = meta_state_load(Int(bytes.unsafe_ptr()) if len(bytes) > 0 else 0, len(bytes), ARCHIVE_DEVICE_DEFAULT,
                               String(""), _STATE_ABI)
    _ = len(bytes)  # read by the load above (AGENTS.md part 6)
    return member_state_mint_made(made^)


def pb_load_as_refusal(bytes: List[UInt8], expected: String) raises -> String:
    """mojolearn_model_load_as (`meta_model_load_as`): a model file of another class than `expected` refused; the
    words, "" when it loaded (the state then freed)."""
    var handle = 0
    try:
        var made = meta_model_load_as(Int(bytes.unsafe_ptr()) if len(bytes) > 0 else 0, len(bytes), DEVICE_INSTALL,
                                      expected)
        handle = member_state_mint_made(made^)
    except error:
        _ = len(bytes)
        return String(error)
    _ = len(bytes)
    pb_free(handle)
    return String("")


def pb_load_refusal(bytes: List[UInt8]) raises -> String:
    var handle = 0
    try:
        handle = pb_load(bytes)
    except error:
        return String(error)
    pb_free(handle)
    return String("")


def pb_clone(handle: Int) raises -> Int:
    """scikit-learn's clone (a new unfitted state with the same parameters: `member_state_clone`)."""
    var entry = member_state_find(handle)
    var family = entry[].family
    return member_state_clone(entry, family)


def pb_used(handle: Int) raises -> List[Int]:
    """[device, vendor, mode] the state runs on (core/member_used.mojo: device 1 cpu / 0 gpu; vendor 0 cpu / 1 metal
    / 2 cuda / 3 hip; mode 1 identical / 0 fast)."""
    var words = member_used(member_state_find(handle)[].plan.route)
    var out: List[Int] = [words.device, words.vendor, words.mode]
    return out^


def pb_field(results: List[ResultArray], name: String) raises -> List[Float64]:
    """The values of the result field named `name` (a multi-field answer: indptr / indices / distances, ...)."""
    for i in range(len(results)):  # small-loop(a few fields)
        if results[i].name == name:
            return f64s(results[i])
    var names = String("")
    for i in range(len(results)):  # small-loop(a few fields)
        names += " " + results[i].name
    raise Error("no result field " + name + " among" + names)


def count_of(r: ResultArray) -> Int:
    """The elements of a result field (rank 0: one; a zero-width matrix: none): the field's own `count()`
    (core/result_store.mojo, `is_zero_width()` from the shape; lane core-owed-f: was a second body over the mark)."""
    return r.count()


def _widen(data: Int, dtype: Int, n: Int) -> List[Float64]:
    var values = List[Float64](capacity=n)
    var word = dtype & 255
    for i in range(n):  # small-loop(a check's few output values)
        if word == MEMBER_F32:
            values.append(Float64(_F32P(unsafe_from_address=data)[i]))
        elif word == MEMBER_F64:
            values.append(_F64P(unsafe_from_address=data)[i])
        elif word == MEMBER_I32:
            values.append(Float64(Int(_I32P(unsafe_from_address=data)[i])))
        elif word == MEMBER_I64:
            values.append(Float64(Int(_I64P(unsafe_from_address=data)[i])))
        else:
            values.append(Float64(Int(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=data)[i])))
    return values^


def f64s(r: ResultArray) -> List[Float64]:
    """A result field's values widened to float64 (float32 / float64 / int32 / int64 / uint8 words), never past its
    bytes (w51-native: the linked copy, tests/native/parity_b_common.mojo, read a None field's one element through the
    empty list's null address, job 0105 parity_c_optim_check SIGSEGV; the same bound here)."""
    var size = result_item_bytes(r.dtype & 255)
    var unit = size if size > 0 else 1  # a word with no numeric form is read as its bytes (`_widen`)
    var n = count_of(r)
    if n * unit > len(r.data):
        n = len(r.data) // unit
    var out = _widen(Int(r.data.unsafe_ptr()), r.dtype, n)
    _ = len(r.data)  # read through its address above (AGENTS.md part 6)
    return out^


def texts_of(r: ResultArray) -> List[String]:
    """A TEXT field's values (each followed by a NUL byte, core/member_names.mojo's form)."""
    var out = List[String]()
    var current = List[UInt8]()
    for i in range(len(r.data)):  # small-loop(a few names' bytes)
        if r.data[i] == 0:
            out.append(String(StringSlice(unsafe_from_utf8=Span(current))))
            current.clear()
        else:
            current.append(r.data[i])
    return out^


def shown_texts(values: List[String]) -> String:
    var text = String("[")
    for i in range(len(values)):  # small-loop(a message's few names)
        if i > 0:
            text += ", "
        text += "'" + values[i] + "'"
    return text + "]"


def same_texts(a: List[String], b: List[String]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a few names)
        if a[i] != b[i]:
            return False
    return True


def pb_attr(handle: Int, name: String) raises -> List[Float64]:
    """Fitted attribute `name`, its values widened to float64 (copied as stored first)."""
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var which = schema_attribute_find(e, name)
    require(which >= 0, e.name + " has no attribute " + name + " in the core schema")
    var attr = schema_attribute_read(entry[].plan, entry[].record, entry[].state, e, which)
    if attr.held:
        return [Float64(Int(attr.value))]
    var nbytes = attr.bytes()
    var element = attr.element_bytes()
    if nbytes == 0 or element == 0:
        return List[Float64]()
    var buffer = List[UInt8](length=nbytes, fill=UInt8(0))
    schema_attribute_copy(attr, Int(buffer.unsafe_ptr()), nbytes, -1)
    var out = _widen(Int(buffer.unsafe_ptr()), attr.dtype, nbytes // element)
    _ = len(buffer)
    return out^


def pb_attr_item(handle: Int, name: String, item: Int) raises -> List[Float64]:
    """Item `item` of a LIST attribute (KBinsDiscretizer.bin_edges_: one array per feature), widened to float64
    (core/member_schema_run.mojo `schema_attribute_item`, the C API's mojolearn_estimator_attribute_item)."""
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var which = schema_attribute_find(e, name)
    require(which >= 0, e.name + " has no attribute " + name + " in the core schema")
    var attr = schema_attribute_item(entry[].plan, entry[].record, entry[].state, e, which, item)
    var nbytes = attr.bytes()
    var element = attr.element_bytes()
    if nbytes == 0 or element == 0:
        return List[Float64]()
    var buffer = List[UInt8](length=nbytes, fill=UInt8(0))
    schema_attribute_copy(attr, Int(buffer.unsafe_ptr()), nbytes, -1)
    var out = _widen(Int(buffer.unsafe_ptr()), attr.dtype, nbytes // element)
    _ = len(buffer)
    return out^


def pb_attr_texts(handle: Int, name: String) raises -> List[String]:
    """A TEXT fitted attribute (classes_ of a fit on text labels: each value followed by a NUL byte,
    core/member_labels.mojo TEXT LABELS), as its strings."""
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var which = schema_attribute_find(e, name)
    require(which >= 0, e.name + " has no attribute " + name + " in the core schema")
    var attr = schema_attribute_read(entry[].plan, entry[].record, entry[].state, e, which)
    var nbytes = attr.bytes()
    var buffer = List[UInt8](length=max(nbytes, 1), fill=UInt8(0))
    if nbytes > 0:
        schema_attribute_copy(attr, Int(buffer.unsafe_ptr()), nbytes, -1)
    var got = List[String]()
    var current = List[UInt8]()
    for i in range(nbytes):  # small-loop(a few names' bytes)
        if buffer[i] == 0:
            got.append(String(StringSlice(unsafe_from_utf8=Span(current))))
            current.clear()
        else:
            current.append(buffer[i])
    return got^


def text_labels(labels: List[String]) -> List[UInt8]:
    """A y of TEXT labels (core/member_labels.mojo MEMBER_LABELS_TEXT): each value's UTF-8 bytes then a NUL byte."""
    var packed = List[UInt8]()
    for i in range(len(labels)):  # small-loop(a check's labels)
        var bytes = labels[i].as_bytes()
        for j in range(len(bytes)):
            packed.append(bytes[j])
        packed.append(0)
    return packed^


def pb_fit_text_labels(handle: Int, x: List[Float32], rows: Int, cols: Int, labels: List[String]) raises:
    """A classifier's fit on TEXT labels (call.classes = MEMBER_CLASSES_LABELS: the core encodes them)."""
    var packed = text_labels(labels)
    var ym = MemberMatrix(Int(packed.unsafe_ptr()), rows, 1, MEMBER_LABELS_TEXT)
    _fit_call(handle, x, rows, cols, ym, MEMBER_CLASSES_LABELS, MemberMatrix(), MEMBER_OP_FIT, Kw())
    _ = len(packed)


def pb_fit_labels(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32], targets: Int) raises:
    """A classifier's fit on NUMERIC labels as given (float32, `targets` columns; call.classes =
    MEMBER_CLASSES_LABELS: the core encodes them once, core/member_labels.mojo)."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), rows, targets, MEMBER_F32)
    _fit_call(handle, x, rows, cols, ym, MEMBER_CLASSES_LABELS, MemberMatrix(), MEMBER_OP_FIT, Kw())
    _ = len(y)


def pb_fit_labels_weighted(handle: Int, x: List[Float32], rows: Int, cols: Int, labels: List[String],
                           w: List[Float32]) raises:
    var packed = text_labels(labels)
    var ym = MemberMatrix(Int(packed.unsafe_ptr()), rows, 1, MEMBER_LABELS_TEXT)
    var wm = MemberMatrix(Int(w.unsafe_ptr()), rows, 1, MEMBER_F32)
    _fit_call(handle, x, rows, cols, ym, MEMBER_CLASSES_LABELS, wm, MEMBER_OP_FIT, Kw())
    _ = len(packed)
    _ = len(w)


def pb_attr_state(handle: Int, name: String, item: Int) raises -> Int:
    """A HANDLE-VALUED fitted attribute (best_estimator_, estimators_[item]; `item` -1 for a single one): the new state
    the core makes for it (core/member_host_door.mojo `member_host_attribute_state`), minted; freed by `pb_free`."""
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var which = schema_attribute_find(e, name)
    require(which >= 0, e.name + " has no attribute " + name + " in the core schema")
    var made = member_host_attribute_state(entry[].plan, entry[].record, entry[].state, e, which, item)
    return member_state_mint_made(made^)


def pb_result(handle: Int, name: String) raises -> List[ResultArray]:
    """A META state's RESULT attribute (best_estimator_, estimators_, imputation_sequence_: the C API's
    mojolearn_estimator_result on a META state, core/seam_meta.mojo `seam_meta_admit_result`). A field holding state
    handles holds NEW states this caller owns (free each with `pb_free`)."""
    return seam_meta_admit_result(member_state_find(handle), name)


def pb_container(handle: Int, name: String) raises -> List[ResultArray]:
    """A CONTAINER fitted attribute (graph_: a csr container read as fields indptr / data / indices / shape; the C
    API's mojolearn_estimator_result on a container: core/member_container_result.mojo)."""
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var which = schema_attribute_find(e, name)
    require(which >= 0, e.name + " has no attribute " + name + " in the core schema")
    return member_container_result(entry[].plan, entry[].record, entry[].state, e, which)


def pb_grid(handle: Int, grid: Int, key: String, values: List[SchemaValue]) raises:
    """One entry of a search's param_grid (dict `grid`, key `key`, its candidates; the C API's
    mojolearn_estimator_grid: core/member_host_door.mojo `member_host_grid`), before the fit."""
    var entry = member_state_find(handle)
    member_host_grid(entry[].record, grid, key, values)


def text_value(v: String) -> SchemaValue:
    """A TEXT value without a name (a grid candidate)."""
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, v.copy())


def pb_attr_refusal(handle: Int, name: String) raises -> String:
    try:
        _ = pb_attr(handle, name)
    except error:
        return String(error)
    return String("")


def pb_param(handle: Int, key: String) raises -> SchemaValue:
    """get_params()[key] of the state."""
    var entry = member_state_find(handle)
    return member_host_param_value(entry[].record, key)


def pb_set_params(handle: Int, kw: Kw) raises:
    """set_params(**kw) of the state (the C entry's core steps)."""
    var entry = member_state_find(handle)
    member_host_set_params(entry[].plan, entry[].state, entry[].record, kw.keys, kw.values)
    member_state_hold_callers(entry)


def pb_set_params_refusal(handle: Int, kw: Kw) raises -> String:
    try:
        pb_set_params(handle, kw)
    except error:
        return String(error)
    return String("")


def close_to(a: Float64, b: Float64, tol: Float64) -> Bool:
    return abs(a - b) <= tol


def all_close(got: List[Float64], want: List[Float64], tol: Float64) -> Bool:
    if len(got) != len(want):
        return False
    for i in range(len(got)):  # small-loop(a check's few values)
        if not (abs(got[i] - want[i]) <= tol):
            return False
    return True


def same_values(a: List[Float64], b: List[Float64]) -> Bool:
    """Equal element for element (the words compared through their float64 widening: exact for float32 / int32)."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a check's few values)
        if a[i] != b[i]:
            return False
    return True


def shown(values: List[Float64]) -> String:
    var text = String("[")
    for i in range(len(values)):  # small-loop(a message's few values)
        if i > 0:
            text += ", "
        text += String(values[i])
    return text + "]"


struct Failures(Movable):
    """The failures of a family's `run_checks`: each body runs; every failing one is named in the one raised error."""
    var lines: List[String]
    var ran: Int

    def __init__(out self):
        self.lines = List[String]()
        self.ran = 0

    def note(mut self, name: String, error: Error):
        self.lines.append(name + ": " + String(error))

    def raise_if_any(self, family: String) raises:
        if len(self.lines) == 0:
            return
        var text = family + ": " + String(len(self.lines)) + " of " + String(self.ran) + " checks failed"
        for i in range(len(self.lines)):  # small-loop(the failing checks)
            text += "\n      " + self.lines[i]
        raise Error(text)
