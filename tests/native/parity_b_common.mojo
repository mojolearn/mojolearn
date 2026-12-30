# SPDX-License-Identifier: Apache-2.0
"""The shared steps of the parity_b_* checks, LINKED (lane w11-checks-capi, 2026-12-12; helper module, no `main`).

Was src/checks/native_tests/parity_b_common.mojo (lane checks-b, 2026-12-09), which drove the core's member code in
place (core/member_state_ops.mojo `member_state_new_named`, core/member_host_door.mojo `member_host_call_result`, ...),
so every parity_b program compiled most of the core and a change to a shared core file rebuilt all of them. Here the
same steps, under the same names and with the same arguments and answers, are the C library's entries reached through
the Mojo adapter (mojo_api/member.mojo `Member`, mojo_api/capi_pack.mojo), as every language reaches them: the program
LINKS the built library (src/mojo_api/LINKING.md, tools/ops/native_testsuite.sh "THE LINKED CHECKS") and imports nothing
of core/, capi/ or a family directory.

  make       mojolearn_estimator_new_with_handles (`Member(name, keys, values)`)
  fit        mojolearn_member_call_named with op FIT / PARTIAL_FIT (`Member.fit` / `partial_fit` / `fit_output`)
  call       a method found BY NAME (mojolearn_estimator_method: its op, query and input mask), then
             mojolearn_member_call_named with a RESULT (`Member.call_result`); a method that declares X in its ARRAY
             BLOCK (TreeExplainer.shap_values: no X in its input mask) takes X there under the key "X", as every C
             caller passes it (`Member.call_admit_arrays`)
  attribute  mojolearn_estimator_attribute* (`Member.attribute_stored`, `attribute_item_f64`, `attribute_texts`),
             widened here to float64 for the comparison
  params     mojolearn_estimator_get_param* / _set_params
  files      mojolearn_model_save / _load_as, mojolearn_state_save / _load, mojolearn_estimator_clone

A state is named by its table HANDLE (an Int, as before), owned by the check, which frees it with `pb_free`. Each step
adopts the handle into a `Member` for the call (its class read by mojolearn_estimator_class, its family by
mojolearn_estimator_describe) and gives it back un-freed (`_give_back`: the Member forgets the handle, on every path), so
nothing here frees a state the check still holds. Test-side cost only (two reads per step); no product path changes.

`ResultArray` is this module's own form of one answered field (name, dtype, rank, rows x cols, row-major bytes,
`shape` for rank > 2, `count()`), read from the call's RESULT by name (`NamedOutputs`): the fields the suites read
(`f64s`, `texts_of`, `count_of`, `pb_field`, `.name`, `.rows`, `.cols`) keep their meaning. A call that keeps no field
answers one float64 field "value" (its value: a SCORE's number), as the in-place helper did.

Refusal helpers answer the core's words ("" when the step succeeded). Every helper names its input lists again after
the call that read them through an address (AGENTS.md part 6). One step per call; serial by nature (a Mojo API call is
one call at a time per process: mojo_api/functions.mojo "THREADS").
"""
from checks.native_tests.testsuite_base import require
# lane w52-core: the type-free helpers, one body for this file and the in-place copy (re-exported from here)
from checks.native_tests.parity_pure import (
    fl, det, normals, det_x, has_words, close_to, all_close, same_values, shown, shown_texts, same_texts, Failures,
)
from mojo_api.member import Member, NamedOutputs, text_labels, text_matrix, _class_of, _family_of
from mojo_api.values import MemberMatrix, SchemaValue, dtype_bytes
from mojo_api.capi_extern import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_U32, MEMBER_U64, MEMBER_I8, MEMBER_I16,
    MEMBER_U16, MEMBER_F16, MEMBER_BF16, MEMBER_BOOL, MEMBER_BOOL32, MEMBER_ESTIMATOR, MEMBER_DATETIME_NS,
    MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_PREDICT, MEMBER_CLASSES_LABELS,
    MEMBER_LAYOUT_SPARSE, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
    SCHEMA_INPUT_X, CAPI_DEVICE_DEFAULT, DEVICE_CPU,
    mojolearn_estimator_method, mojolearn_model_load_as, mojolearn_estimator_attribute_form, mojolearn_estimator_grid,
    mojolearn_state_load,
)
from mojo_api.capi_pack import capi_check, capi_handshake, c_text, text_of, c_named

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F16P = MutPointer[Float16, MutUntrackedOrigin]
comptime _BF16P = MutPointer[BFloat16, MutUntrackedOrigin]
comptime _I8P = MutPointer[Int8, MutUntrackedOrigin]
comptime _I16P = MutPointer[Int16, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _U16P = MutPointer[UInt16, MutUntrackedOrigin]
comptime _U32P = MutPointer[UInt32, MutUntrackedOrigin]
comptime _U64P = MutPointer[UInt64, MutUntrackedOrigin]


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
        """A DICT value with text keys (`keys` the names, `numbers` the values in their order)."""
        self.keys.append(key)
        self.values.append(SchemaValue(SCHEMA_VALUE_DICT, numbers^, 0, names.copy()))

    def put_value(mut self, key: String, var v: SchemaValue):
        """Any value already made (a search's param_grid TREE: native.parity_a_public `grid_texts`)."""
        self.keys.append(key)
        self.values.append(v^)

    def put_estimator(mut self, key: String, handle: Int) raises:
        """An ESTIMATOR value: a nested estimator made here, by its state handle (the C entry resolves a caller's
        handle as it resolves every one: a holder sees its later set_params and fits)."""
        var handles: List[Int64] = [Int64(handle)]
        self.keys.append(key)
        self.values.append(SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]()))

    def put_estimators(mut self, key: String, names: List[String], handles: List[Int]) raises:
        """An ESTIMATOR_LIST value (VotingRegressor's / StackingRegressor's estimators=[(name, est), ...]): `names`
        the n names (empty: an unnamed list), `handles` the n state handles, each resolved by the C entry."""
        var words = List[Int64](capacity=len(handles))
        for i in range(len(handles)):  # small-loop(a few members)
            words.append(Int64(handles[i]))
        self.keys.append(key)
        self.values.append(SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, words^, names.copy()))


struct ResultArray(Copyable, Movable):
    """One answered field: its name, MOJOLEARN_DTYPE_* word, rank (0 scalar, 1 vector, 2 matrix, more: every extent in
    `shape`), `rows` x `cols` (`cols` 0: a vector or a scalar; rank > 2: rows the first extent, cols the product of the
    others) and its row-major bytes (a TEXT field: its NUL-ended values)."""
    var name: String
    var dtype: Int
    var rank: Int
    var rows: Int
    var cols: Int
    var data: List[UInt8]
    var shape: List[Int]

    def __init__(out self, var name: String, dtype: Int, rank: Int, rows: Int, cols: Int, var data: List[UInt8]):
        self.name = name^
        self.dtype = dtype
        self.rank = rank
        self.rows = rows
        self.cols = cols
        self.data = data^
        self.shape = List[Int]()

    def is_zero_width(self) -> Bool:
        """No element by its shape: rank 2 or more with trailing extents that multiply to 0."""
        return self.rank >= 2 and self.cols == 0

    def count(self) -> Int:
        """The field's element count (a TEXT field: its value count; a scalar: one)."""
        if self.cols > 0:
            return self.rows * self.cols
        return 0 if self.is_zero_width() else self.rows


def _field(name: String, dtype: Int, shape: List[Int], var data: List[UInt8]) -> ResultArray:
    """A field of extents `shape` (axis 0 first; [] a scalar) over `data`."""
    var rank = len(shape)
    if rank == 0:
        return ResultArray(name.copy(), dtype, 0, 1, 0, data^)
    if rank == 1:
        return ResultArray(name.copy(), dtype, 1, shape[0], 0, data^)
    var cols = 1
    for a in range(1, rank):  # small-loop(the field's axes: at most 8)
        cols *= shape[a]
    var out = ResultArray(name.copy(), dtype, rank, shape[0], cols, data^)
    if rank > 2:
        out.shape = shape.copy()
    return out^


def _fields(answer: NamedOutputs) raises -> List[ResultArray]:
    """Every public field of a call's RESULT in its order; none kept: one float64 field "value" (the call's value)."""
    var out = List[ResultArray]()
    var names = answer.names()
    for k in range(len(names)):  # small-loop(the answer's few fields)
        out.append(_field(names[k], answer.dtype_of(names[k]), answer.shape_of(names[k]), answer.bytes_of(names[k])))
    if len(out) == 0:
        var bytes = List[UInt8](length=8, fill=UInt8(0))
        _F64P(unsafe_from_address=Int(bytes.unsafe_ptr()))[] = answer.value
        out.append(ResultArray(String("value"), MEMBER_F64, 0, 1, 0, bytes^))
    return out^


# ---- a state by its handle


def _adopt(handle: Int) raises -> Member:
    """State `handle` as a Member for one step (its class and family read from the library); the step gives it back
    with `_give_back`, never freeing it."""
    var class_bytes = _class_of(handle)
    if len(class_bytes) == 0:
        raise Error("state " + String(handle) + " has no class: it was not made by name")
    var family = _family_of(text_of(class_bytes, len(class_bytes) - 1))
    return Member(family=family, minted=handle, class_bytes=class_bytes^)


@always_inline
def _give_back(mut m: Member):
    """The Member forgets its handle: its destructor frees nothing (the check owns the state)."""
    m.handle = 0


def _owned_handle(var m: Member) -> Int:
    """The handle of a NEW state the library made (a construction, a load, a clone, a handle-valued attribute), handed
    to the check, which frees it with `pb_free`."""
    var handle = m.handle
    _give_back(m)
    return handle


def pb_new(name: String, kw: Kw) raises -> Int:
    """Schema estimator `name` made by name (mojolearn_estimator_new_with_handles)."""
    return _owned_handle(Member(name, kw.keys.copy(), kw.values.copy()))


def pb_new0(name: String) raises -> Int:
    return pb_new(name, Kw())


def pb_free(handle: Int):
    """Free a state made here (mojolearn_member_free; a refusal is dropped: a check's cleanup never hides its own
    error)."""
    try:
        var m = _adopt(handle)
        _ = m.family()  # (the last use: the Member's destructor frees the state once)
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


# ---- fits


def _fit_call(handle: Int, x: List[Float32], rows: Int, cols: Int, y: MemberMatrix, classes: Int,
              weights: MemberMatrix, operation: Int, kw: Kw, steps: Int = 0) raises:
    _fit_call_at(handle, Int(x.unsafe_ptr()), MEMBER_F32, rows, cols, y, classes, weights, operation, kw, steps)
    _ = len(x)  # read through the fit's view (AGENTS.md part 6)


def _fit_call_at(handle: Int, x_at: Int, x_dtype: Int, rows: Int, cols: Int, y: MemberMatrix, classes: Int,
                 weights: MemberMatrix, operation: Int, kw: Kw, steps: Int = 0) raises:
    """The fit (or partial fit) of an X at address `x_at` in dtype word `x_dtype` (float32 rows, or the uint8 bytes
    of packed fingerprints; rows 0: no X); `classes` a class count with int32 codes, MEMBER_CLASSES_LABELS with labels
    the core encodes, else 0; the caller keeps X alive past the call."""
    var m = _adopt(handle)
    try:
        var xm = MemberMatrix()
        if rows > 0:
            xm = MemberMatrix(x_at, rows, cols, x_dtype)
            xm.steps = steps  # a rank-3 X's T (cols = T * F), as the C entry takes it; 0 a matrix
        if operation == MEMBER_OP_PARTIAL_FIT:
            m.partial_fit(xm, y, weights, classes, kw.keys, kw.values)
        else:
            m.fit(xm, y, weights, classes, kw.keys, kw.values)
    finally:
        _give_back(m)


def pb_fit_y_i64(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Int64]) raises:
    """A fit on an int64 y AS GIVEN, not marked as labels (a y whose role the estimator's own parameter decides:
    TargetEncoder's target_type='auto' reads it as targets and its integral test finds the classes), as an adapter
    hands a NumPy int64 y to such a fit."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), rows, 1, MEMBER_I64)
    _fit_call(handle, x, rows, cols, ym, 0, MemberMatrix(), MEMBER_OP_FIT, Kw())
    _ = len(y)


def pb_fit_labels_as(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[UInt8], y_dtype: Int) raises:
    """A classifier's fit on NUMERIC labels of dtype word `y_dtype` (int32, uint8, bool ...), `y` their bytes as the
    caller's array holds them (one value per row, little-endian): the core widens them once and keeps the dtype for
    classes_ and predict (core/member_present.mojo `member_present_label_dtype`)."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), rows, 1, y_dtype)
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


def pb_fit_y2_as(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[UInt8], targets: Int, y_dtype: Int) raises:
    """Fit on X and a y matrix of `targets` columns, `y` its bytes as the caller holds them and `y_dtype` its dtype word
    (MEMBER_LAYOUT_COLUMN_MAJOR for a matrix laid out column by column)."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), rows, targets, y_dtype)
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


def pb_partial_fit_x(handle: Int, x: List[Float32], rows: Int, cols: Int, kw: Kw) raises:
    """A PARTIAL_FIT on X alone (no y) with its keywords (IVFIndex.extend: its schema op PARTIAL_FIT)."""
    _fit_call(handle, x, rows, cols, MemberMatrix(), 0, MemberMatrix(), MEMBER_OP_PARTIAL_FIT, kw)


def _fit_into(handle: Int, x: List[Float32], rows: Int, cols: Int, y: MemberMatrix, classes: Int, fit_output: Int,
              dst: MemberMatrix, kw: Kw) raises:
    """A fit that also writes `fit_output`'s answer for the training rows into `dst` (fit_transform, fit_predict:
    mojolearn_member_call_named with the fit output in its flags, one dst and the fit's keywords)."""
    var m = _adopt(handle)
    try:
        m._fit(MemberMatrix(Int(x.unsafe_ptr()), rows, cols, MEMBER_F32), y, MemberMatrix(), classes, MEMBER_OP_FIT,
               fit_output, dst, kw.keys, kw.values)
    finally:
        _give_back(m)
    _ = len(x)


def pb_fit_transform_kw(handle: Int, x: List[Float32], rows: Int, cols: Int, out_cols: Int,
                        kw: Kw) raises -> List[Float64]:
    """fit_transform with the fit's keywords (NMF's W, H): a TRANSFORM fit output into a float32 rows x out_cols dst."""
    return _fit_output(handle, x, rows, cols, MemberMatrix(), 0, out_cols, kw)


def pb_fit_transform(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32],
                     out_cols: Int) raises -> List[Float64]:
    """fit_transform (a fit whose fit_output is TRANSFORM, written into a float32 dst of rows x out_cols, as the C
    fit with a fit output writes it): the dst's values."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), rows, 1, MEMBER_F32) if len(y) > 0 else MemberMatrix()
    var out = _fit_output(handle, x, rows, cols, ym, 0, out_cols, Kw())
    _ = len(y)
    return out^


def pb_fit_transform_codes(handle: Int, x: List[Float32], rows: Int, cols: Int, codes: List[Int32], classes: Int,
                           out_cols: Int) raises -> List[Float64]:
    """fit_transform of a classifier-shaped transformer (LDA) on int32 class codes."""
    var ym = MemberMatrix(Int(codes.unsafe_ptr()), rows, 1, MEMBER_I32)
    var out = _fit_output(handle, x, rows, cols, ym, classes, out_cols, Kw())
    _ = len(codes)
    return out^


def _fit_output(handle: Int, x: List[Float32], rows: Int, cols: Int, y: MemberMatrix, classes: Int,
                out_cols: Int, kw: Kw) raises -> List[Float64]:
    var dst = List[Float32](length=rows * out_cols, fill=Float32(0.0))
    _fit_into(handle, x, rows, cols, y, classes, MEMBER_OP_TRANSFORM,
              MemberMatrix(Int(dst.unsafe_ptr()), rows, out_cols, MEMBER_F32), kw)
    var out = List[Float64](capacity=rows * out_cols)
    for i in range(rows * out_cols):  # small-loop(a check's few output values)
        out.append(Float64(dst[i]))
    return out^


def pb_fit_transform_f64(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32],
                         out_cols: Int) raises -> List[Float64]:
    """fit_transform whose schema output is F64 (a stacking's member predictions): a float64 dst of rows x out_cols."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), rows, 1, MEMBER_F32) if len(y) > 0 else MemberMatrix()
    var dst = List[Float64](length=rows * out_cols, fill=0.0)
    _fit_into(handle, x, rows, cols, ym, 0, MEMBER_OP_TRANSFORM,
              MemberMatrix(Int(dst.unsafe_ptr()), rows, out_cols, MEMBER_F64), Kw())
    _ = len(y)
    return dst^


def pb_fit_predict(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32]) raises -> List[Float64]:
    """fit_predict whose schema output is I32[n] (cluster labels): a fit with fit_output PREDICT into an int32 dst."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), rows, 1, MEMBER_F32) if len(y) > 0 else MemberMatrix()
    var dst = List[Int32](length=rows, fill=Int32(0))
    _fit_into(handle, x, rows, cols, ym, 0, MEMBER_OP_PREDICT, MemberMatrix(Int(dst.unsafe_ptr()), rows, 1, MEMBER_I32),
              Kw())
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


# ---- calls by method name


def _method_words(m: Member, method: String) raises -> List[Int]:
    """[op, fit_output, query, inputs] of method `method` of the state's class (mojolearn_estimator_method; an unknown
    method refused in the core's AttributeError words)."""
    var words = Array[Int64, 4](fill=Int64(-1))
    var at = Int(words.unsafe_ptr())
    var cls_c = c_text(m.estimator())
    var name_c = c_text(method)
    capi_check(mojolearn_estimator_method(Int(cls_c.unsafe_ptr()), Int(name_c.unsafe_ptr()), -1, 0, 0, 0, at, at + 8,
                                          at + 24, 0, 0, 0, at + 16))
    _ = len(cls_c)
    _ = len(name_c)
    var out: List[Int] = [Int(words[0]), Int(words[1]), Int(words[2]), Int(words[3])]
    return out^


def _method_call(mut m: Member, method: String, x: MemberMatrix, y: MemberMatrix, kw: Kw) raises -> List[ResultArray]:
    """Method `method` by name on `x` (MemberMatrix(): none) with `y` and the call's keywords: every output sized by
    the core and read from the RESULT. A method with no X in its input mask that is given one (TreeExplainer's
    shap_values: X declared in its ARRAY BLOCK) takes it in the block under the key "X", as the C callers pass it."""
    var words = _method_words(m, method)
    var op = words[0]
    var query = words[2]
    if op == MEMBER_OP_FIT:
        return _fields(m.fit_result(x, y, MemberMatrix(), words[1], kw.keys, kw.values))
    if x.rows > 0 and x.dtype != MEMBER_LAYOUT_SPARSE and (words[3] & SCHEMA_INPUT_X) == 0:
        var datas: List[Int] = [x.data]
        var shapes = List[List[Int]]()
        var extents: List[Int] = [x.rows, x.cols]
        shapes.append(extents^)
        var dtypes: List[Int] = [x.dtype]
        var keys: List[String] = ["X"]
        var numbers = List[Int64]()
        var made = List[Int]()
        return _fields(m.call_admit_arrays(op, query, MemberMatrix(), y, MemberMatrix(), kw.keys, kw.values, datas,
                                           shapes, dtypes, keys, List[Bool](), List[String](), numbers, made))
    return _fields(m.call_result(op, query, x, y, MemberMatrix(), kw.keys, kw.values))


def _call(handle: Int, method: String, x: List[Float32], rows: Int, cols: Int, y: MemberMatrix,
          kw: Kw, steps: Int = 0) raises -> List[ResultArray]:
    var kept = _call_at(handle, method, Int(x.unsafe_ptr()), MEMBER_F32, rows, cols, y, kw, steps)
    _ = len(x)  # read through the call's view (AGENTS.md part 6)
    return kept^


def _call_at(handle: Int, method: String, x_at: Int, x_dtype: Int, rows: Int, cols: Int, y: MemberMatrix,
             kw: Kw, steps: Int = 0) raises -> List[ResultArray]:
    """Method `method` on an X at address `x_at` in dtype word `x_dtype` (rows 0: no X); the caller keeps X alive
    past the call."""
    var m = _adopt(handle)
    var kept = List[ResultArray]()
    try:
        var xm = MemberMatrix()
        if rows > 0:
            xm = MemberMatrix(x_at, rows, cols, x_dtype)
            xm.steps = steps
        kept = _method_call(m, method, xm, y, kw)
    finally:
        _give_back(m)
    return kept^


def pb_call_u8(handle: Int, method: String, x: List[UInt8], rows: Int, cols: Int) raises -> List[ResultArray]:
    """Method `method` on a uint8 X (bit-packed fingerprint rows)."""
    var kept = _call_at(handle, method, Int(x.unsafe_ptr()), MEMBER_U8, rows, cols, MemberMatrix(), Kw())
    _ = len(x)
    return kept^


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


def pb_score_y2(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32], targets: Int) raises -> Float64:
    """score(X, y) on a float32 y matrix of rows x `targets` (row-major; a multi-output regressor's, as `pb_fit_y2`
    fits it): the core's one value."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), rows, targets, MEMBER_F32)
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
    var cell = List[Float32](length=max(cols, 1), fill=Float32(0.0))  # a non-NULL address; no row is read
    var said = String("")
    var m = _adopt(handle)
    var words = List[Int]()
    try:
        # (w15-audit: an unknown method raises, as the in-place helper's `require` did; only the CALL's refusal is the
        # answer. Was inside the try below, so a misspelt method passed as "refused")
        words = _method_words(m, method)
    except error:
        _give_back(m)
        raise error^
    try:
        _ = m.call_result(words[0], words[2], MemberMatrix(Int(cell.unsafe_ptr()), 0, cols, MEMBER_F32),
                          MemberMatrix(), MemberMatrix(), List[String](), List[SchemaValue]())
    except error:
        said = String(error)
    _give_back(m)
    _ = len(cell)  # read through the call's view (AGENTS.md part 6)
    return said^


def pb_call_y(handle: Int, method: String, x: List[Float32], rows: Int, cols: Int, y: List[Float32],
              kw: Kw) raises -> List[ResultArray]:
    """`method` on X with a float32 y column of len(y) rows (a call whose schema inputs take y)."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), len(y), 1, MEMBER_F32)
    var out = _call(handle, method, x, rows, cols, ym, kw)
    _ = len(y)
    return out^


def pb_admit_xy(handle: Int, query: Int, x_name: String, x: List[Float32], rows: Int, cols: Int, y_name: String,
                y: List[Float32]) raises:
    """The method of query word `query` whose schema names its own arrays (SplitConformalRegressor.fit's X_train and
    y_train), on a float32 matrix and a float32 column; the answer (the estimator itself) is not read."""
    var m = _adopt(handle)
    try:
        var arrays: List[MemberMatrix] = [MemberMatrix(Int(x.unsafe_ptr()), rows, cols, MEMBER_F32),
                                          MemberMatrix(Int(y.unsafe_ptr()), len(y), 0, MEMBER_F32)]  # (0 columns: one-dimensional)
        var names: List[String] = [x_name, y_name]
        var flags: List[Bool] = [False]
        var words = List[Int64]()
        _ = m.call_admit_named(MEMBER_OP_PREDICT, query, List[String](), List[SchemaValue](), arrays, names, flags, words)
    finally:
        _give_back(m)
    _ = len(x)
    _ = len(y)


struct Sparse(Movable):
    """A compressed X of a dense fixture (CSR: pointers per row, indices the columns; CSC: pointers per column,
    indices the rows), float32 values, int32 indices, int64 pointers: the arrays of the C library's twelve-word
    `mojolearn_sparse` descriptor (capi/mojolearn_core.h; mojo_api/member.mojo SparseInput's layout)."""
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
    var ym = MemberMatrix()
    if classes > 0:
        ym = MemberMatrix(Int(codes.unsafe_ptr()), x.rows, 1, MEMBER_I32)
    elif len(y) > 0:
        ym = MemberMatrix(Int(y.unsafe_ptr()), x.rows, 1, MEMBER_F32)
    _fit_call_at(handle, x.descriptor(), MEMBER_LAYOUT_SPARSE, x.rows, x.cols, ym, classes, MemberMatrix(),
                 MEMBER_OP_FIT, Kw())
    _ = len(x.data)  # the descriptor's arrays read by the fit (AGENTS.md part 6)
    _ = len(x.desc)
    _ = len(y)
    _ = len(codes)


def pb_call_sparse(handle: Int, method: String, mut x: Sparse) raises -> List[ResultArray]:
    """`method` on a sparse X."""
    var kept = _call_at(handle, method, x.descriptor(), MEMBER_LAYOUT_SPARSE, x.rows, x.cols, MemberMatrix(), Kw())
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


def pb_fit_text_labels(handle: Int, x: List[Float32], rows: Int, cols: Int, labels: List[String]) raises:
    """A classifier's fit on TEXT labels (MOJOLEARN_DTYPE_TEXT, each label NUL-ended: the core encodes them)."""
    var packed = text_labels(labels)
    _fit_call(handle, x, rows, cols, text_matrix(packed, rows), MEMBER_CLASSES_LABELS, MemberMatrix(), MEMBER_OP_FIT,
              Kw())
    _ = len(packed.block)


def pb_fit_text_objects(handle: Int, x: List[Float32], rows: Int, cols: Int, labels: List[String]) raises:
    """`pb_fit_text_labels` with the labels given as OBJECTS (MOJOLEARN_TEXT_OBJECTS or-ed into y's TEXT dtype word:
    Python's object array; capi/mojolearn_core.h THE FORM OF TEXT LABELS)."""
    var packed = text_labels(labels)
    var ym = text_matrix(packed, rows)
    ym.dtype = ym.dtype | 32768  # MOJOLEARN_TEXT_OBJECTS
    _fit_call(handle, x, rows, cols, ym, MEMBER_CLASSES_LABELS, MemberMatrix(), MEMBER_OP_FIT, Kw())
    _ = len(packed.block)


def pb_classes_text_form(handle: Int) raises -> Int:
    """Word 3 of classes_' presented form (mojolearn_estimator_attribute_form): MOJOLEARN_TEXT_FIXED (1) for a fit on a
    fixed-width text array, the objects word (core/member_present.mojo `member_present_text_form`) otherwise."""
    var m = _adopt(handle)
    var form = Array[Int64, 6](fill=Int64(0))
    var key = c_text(String("classes_"))
    try:
        capi_check(mojolearn_estimator_attribute_form(m._named(String("classes_")), handle, Int(key.unsafe_ptr()),
                                                      Int(form.unsafe_ptr())))
    finally:
        _give_back(m)
    _ = len(key)
    return Int(form[3])


def pb_fit_labels(handle: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32], targets: Int) raises:
    """A classifier's fit on NUMERIC labels as given (float32, `targets` columns: the core encodes them once)."""
    var ym = MemberMatrix(Int(y.unsafe_ptr()), rows, targets, MEMBER_F32)
    _fit_call(handle, x, rows, cols, ym, MEMBER_CLASSES_LABELS, MemberMatrix(), MEMBER_OP_FIT, Kw())
    _ = len(y)


def pb_fit_labels_weighted(handle: Int, x: List[Float32], rows: Int, cols: Int, labels: List[String],
                           w: List[Float32]) raises:
    var packed = text_labels(labels)
    var wm = MemberMatrix(Int(w.unsafe_ptr()), rows, 1, MEMBER_F32)
    _fit_call(handle, x, rows, cols, text_matrix(packed, rows), MEMBER_CLASSES_LABELS, wm, MEMBER_OP_FIT, Kw())
    _ = len(packed.block)
    _ = len(w)


# ---- files, clones, the column


def pb_save(handle: Int) raises -> List[UInt8]:
    """The model file's bytes of a fitted state made by name (mojolearn_model_save)."""
    var m = _adopt(handle)
    var out = List[UInt8]()
    try:
        out = m.save()
    finally:
        _give_back(m)
    return out^


def pb_load(bytes: List[UInt8]) raises -> Int:
    """A fitted state from a model file's bytes on the library's column (mojolearn_model_load_as with no class, META
    states included). Freed by `pb_free`."""
    return _owned_handle(Member.load(bytes))


def pb_load_on(bytes: List[UInt8], cpu: Bool) raises -> Int:
    """A model file loaded on the CPU device (`cpu`: device word MOJOLEARN_DEVICE_CPU, served by the CPU column's
    library beside a GPU build) or the install's device (MOJOLEARN_DEVICE_DEFAULT): "the fitted state answering on the
    other device". Freed by `pb_free`."""
    capi_handshake()
    var name = c_text(String(""))
    var out = Array[Int64, 2](fill=Int64(0))
    var at = Int(out.unsafe_ptr())
    capi_check(mojolearn_model_load_as(Int(bytes.unsafe_ptr()) if len(bytes) > 0 else 0, len(bytes),
                                       DEVICE_CPU if cpu else CAPI_DEVICE_DEFAULT, Int(name.unsafe_ptr()), at, at + 8))
    _ = len(bytes)  # read by the load above (AGENTS.md part 6)
    _ = len(name)
    return Int(out[1])


def pb_state_save(handle: Int) raises -> List[UInt8]:
    """THE STATE BLOB of a state made by name, fitted or not (mojolearn_state_save): what a Python pickle, copy or
    deepcopy carries (the old tests' pickle round trips), never the model file `pb_save` writes."""
    var m = _adopt(handle)
    var out = List[UInt8]()
    try:
        out = m.state_save()
    finally:
        _give_back(m)
    return out^


def pb_state_load(bytes: List[UInt8]) raises -> Int:
    """A state from a state blob made on the saved state's own device (mojolearn_state_load with the default device, as
    Python's unpickle calls it). Freed by `pb_free`."""
    return _owned_handle(Member.state_load(bytes, String("")))


def pb_state_load_on(bytes: List[UInt8], cpu: Bool) raises -> Int:
    """A state from a state blob made on the CPU device (`cpu`: device word MOJOLEARN_DEVICE_CPU, served by the CPU
    column's library beside a GPU build) or the saved state's own device (MOJOLEARN_DEVICE_DEFAULT): `pb_load_on` for
    a class with no model file (AutoARIMA: core/member_meta_archive.mojo `meta_handover_bytes`, its fitted state
    travels as the state blob only). Freed by `pb_free`."""
    capi_handshake()
    var name = c_text(String(""))
    var out = Array[Int64, 2](fill=Int64(0))
    var at = Int(out.unsafe_ptr())
    capi_check(mojolearn_state_load(Int(bytes.unsafe_ptr()) if len(bytes) > 0 else 0, len(bytes),
                                    DEVICE_CPU if cpu else CAPI_DEVICE_DEFAULT, Int(name.unsafe_ptr()), at, at + 8))
    _ = len(bytes)  # read by the load above (AGENTS.md part 6)
    _ = len(name)
    return Int(out[1])


def pb_load_as_refusal(bytes: List[UInt8], expected: String) raises -> String:
    """mojolearn_model_load_as: a model file of another class than `expected` refused; the words, "" when it loaded
    (the state then freed)."""
    try:
        var made = Member.load_as(bytes, expected)
        _ = made.family()  # (the last use: freed here)
    except error:
        return String(error)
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
    """scikit-learn's clone (a new unfitted state with the same parameters: mojolearn_estimator_clone)."""
    var m = _adopt(handle)
    var made = 0
    try:
        made = _owned_handle(m.clone())
    finally:
        _give_back(m)
    return made


def pb_used(handle: Int) raises -> List[Int]:
    """[device, vendor, mode] the state runs on (mojolearn_member_used: device 1 cpu / 0 gpu; vendor 0 cpu / 1 metal /
    2 cuda / 3 hip; mode 1 identical / 0 fast)."""
    var m = _adopt(handle)
    var out = m.used()
    _give_back(m)
    return out^


# ---- answered fields


def pb_field(results: List[ResultArray], name: String) raises -> List[Float64]:
    """The values of the result field named `name` (a multi-field answer: indptr / indices / distances, ...)."""
    for i in range(len(results)):  # small-loop(a few fields)
        if results[i].name == name:
            return f64s(results[i])
    var names = String("")
    for i in range(len(results)):  # small-loop(a few fields)
        names += " " + results[i].name
    raise Error("no result field " + name + " among" + names)


def pb_test_rows(results: List[ResultArray]) raises -> List[Float64]:
    """The test rows of every split a splitter answered, split after split: a split's fields are "<split>.0" (its train
    rows) and "<split>.1" (its test rows)."""
    var rows = List[Float64]()
    var splits = 0
    while True:
        var name = String(splits) + ".1"
        var found = False
        for i in range(len(results)):  # small-loop(two fields a split)
            if results[i].name == name:
                rows.extend(f64s(results[i]))
                found = True
                break
        if not found:
            break
        splits += 1
    if splits == 0:
        return pb_field(results, String("0.1"))  # (raises, naming the fields there are)
    return rows^


def count_of(r: ResultArray) -> Int:
    """The elements of a result field (rank 0: one; a zero-width matrix: none)."""
    return r.count()


def _widen(data: Int, dtype: Int, n: Int) -> List[Float64]:
    """`n` elements of dtype word `dtype` at `data` widened to float64 (a word with no numeric form: its bytes)."""
    var values = List[Float64](capacity=n)
    var word = dtype & 255
    for i in range(n):  # small-loop(a check's few output values)
        if word == MEMBER_F32:
            values.append(Float64(_F32P(unsafe_from_address=data)[i]))
        elif word == MEMBER_F64:
            values.append(_F64P(unsafe_from_address=data)[i])
        elif word == MEMBER_I32:
            values.append(Float64(Int(_I32P(unsafe_from_address=data)[i])))
        elif word == MEMBER_I64 or word == MEMBER_ESTIMATOR or word == MEMBER_DATETIME_NS:
            values.append(Float64(Int(_I64P(unsafe_from_address=data)[i])))
        elif word == MEMBER_U32 or word == MEMBER_BOOL32:
            values.append(Float64(Int(_U32P(unsafe_from_address=data)[i])))
        elif word == MEMBER_U64:
            values.append(_U64P(unsafe_from_address=data)[i].cast[DType.float64]())
        elif word == MEMBER_I16:
            values.append(Float64(Int(_I16P(unsafe_from_address=data)[i])))
        elif word == MEMBER_U16:
            values.append(Float64(Int(_U16P(unsafe_from_address=data)[i])))
        elif word == MEMBER_I8:
            values.append(Float64(Int(_I8P(unsafe_from_address=data)[i])))
        elif word == MEMBER_F16:
            values.append(_F16P(unsafe_from_address=data)[i].cast[DType.float64]())
        elif word == MEMBER_BF16:
            values.append(_BF16P(unsafe_from_address=data)[i].cast[DType.float64]())
        else:
            values.append(Float64(Int(_U8P(unsafe_from_address=data)[i])))
    return values^


def _widen_bytes(bytes: List[UInt8], dtype: Int) -> List[Float64]:
    """Stored bytes of dtype word `dtype` as float64 values (their whole elements; none for Python's None)."""
    var size = dtype_bytes(dtype)
    if size == 0 or len(bytes) == 0:
        return List[Float64]()
    var out = _widen(Int(bytes.unsafe_ptr()), dtype, len(bytes) // size)
    _ = len(bytes)  # read through its address above (AGENTS.md part 6)
    return out^


def f64s(r: ResultArray) -> List[Float64]:
    """A result field's values widened to float64 (never past its bytes: a field the RESULT holds no bytes for, a
    None, gives none)."""
    # w51-native (job 0105 parity_c_optim_check test_schedules SIGSEGV in `_widen`): a word with no numeric form
    # (dtype_bytes 0) is read as its bytes, one per element, and was not bounded: a rank-0 field with no bytes (a
    # config() value of None) read one byte through the empty list's null address
    var size = dtype_bytes(r.dtype)
    var unit = size if size > 0 else 1
    var n = count_of(r)
    if n * unit > len(r.data):
        n = len(r.data) // unit
    var out = _widen(Int(r.data.unsafe_ptr()), r.dtype, n)
    _ = len(r.data)  # read through its address above (AGENTS.md part 6)
    return out^


def texts_of(r: ResultArray) -> List[String]:
    """A TEXT field's values (each followed by a NUL byte)."""
    var out = List[String]()
    var current = List[UInt8]()
    for i in range(len(r.data)):  # small-loop(a few names' bytes)
        if r.data[i] == 0:
            out.append(String(StringSlice(unsafe_from_utf8=Span(current))))
            current.clear()
        else:
            current.append(r.data[i])
    return out^


# ---- attributes


def pb_attr(handle: Int, name: String) raises -> List[Float64]:
    """Fitted attribute `name`, its values widened to float64 (copied as stored first: mojolearn_estimator_attribute)."""
    var m = _adopt(handle)
    var out = List[Float64]()
    try:
        var stored = m.attribute_stored(name)
        out = _widen_bytes(stored.bytes, stored.dtype)
    finally:
        _give_back(m)
    return out^


def pb_attr_item(handle: Int, name: String, item: Int) raises -> List[Float64]:
    """Item `item` of a LIST attribute (KBinsDiscretizer.bin_edges_: one array per feature) as float64
    (mojolearn_estimator_attribute_item)."""
    var m = _adopt(handle)
    var out = List[Float64]()
    try:
        out = m.attribute_item_f64(name, item)
    finally:
        _give_back(m)
    return out^


def pb_attr_texts(handle: Int, name: String) raises -> List[String]:
    """A TEXT fitted attribute (classes_ of a fit on text labels: each value followed by a NUL byte), as its strings."""
    var m = _adopt(handle)
    var out = List[String]()
    try:
        out = m.attribute_texts(name)
    finally:
        _give_back(m)
    return out^


def pb_attr_state(handle: Int, name: String, item: Int) raises -> Int:
    """A HANDLE-VALUED fitted attribute (best_estimator_, estimators_[item]; `item` -1 for a single one): the new state
    the core makes for it (mojolearn_estimator_result), handed to the check; freed by `pb_free`."""
    var m = _adopt(handle)
    var made = 0
    try:
        made = _owned_handle(m.attribute_state(name, item))
    finally:
        _give_back(m)
    return made


def pb_result(handle: Int, name: String) raises -> List[ResultArray]:
    """A META state's RESULT attribute (best_estimator_, estimators_, imputation_sequence_: mojolearn_estimator_result).
    A field holding state handles holds NEW states this caller owns (free each with `pb_free`)."""
    var m = _adopt(handle)
    var out = List[ResultArray]()
    try:
        out = _fields(m.attribute_result(name))
    finally:
        _give_back(m)
    return out^


def pb_container(handle: Int, name: String) raises -> List[ResultArray]:
    """A CONTAINER fitted attribute (graph_: a csr container read as fields indptr / data / indices / shape;
    mojolearn_estimator_result on a container)."""
    return pb_result(handle, name)


def pb_attr_refusal(handle: Int, name: String) raises -> String:
    try:
        _ = pb_attr(handle, name)
    except error:
        return String(error)
    return String("")


def _le_word(bytes: List[UInt8], at: Int) -> Int:
    """The little-endian int64 word at byte `at` (the caller checked `at + 8 <= len(bytes)`)."""
    var w = 0
    for b in range(8):  # small-loop(one int64's bytes)
        w |= Int(bytes[at + b]) << (8 * b)
    return w


def state_blob_fitted(blob: List[UInt8]) raises -> Bool:
    """The FITTED WORD of a state blob (lane w41-audit): the core record's `fitted`, which the in-place checks read as
    `record.fitted` and no other C entry answers. The blob's head (core/member_meta_archive.mojo `meta_state_bytes`):
    the 16-byte tag "mojolearn-state1", the version, length, checksum, C API version and the class's schema word, the class as
    TEXT (a byte-count word, the bytes, zero padding to 8), the count of the other classes inside and a TEXT and a word for
    each, then the fitted word (1 fitted, 0 not; 1 also for a held family or
    a class with no fit, neither of which these checks ask). Int64 words, little-endian. Refused in words when the
    bytes do not hold that head."""
    if len(blob) < 72 or blob[0] != UInt8(ord("m")):
        raise Error("not a state blob (" + String(len(blob)) + " bytes)")
    var n = _le_word(blob, 56)
    var at = 64 + ((n + 7) // 8) * 8
    if n < 0 or at + 8 > len(blob):
        raise Error("the state blob's class text runs past its " + String(len(blob)) + " bytes")
    var others = _le_word(blob, at)
    at += 8
    for _ in range(others):  # small-loop(the classes inside one state)
        if at + 8 > len(blob):
            break
        at += 16 + ((_le_word(blob, at) + 7) // 8) * 8
    if at < 0 or at + 8 > len(blob):
        raise Error("the state blob's classes run past its " + String(len(blob)) + " bytes")
    var word = _le_word(blob, at)
    if word != 0 and word != 1:
        raise Error("the state blob's fitted word is " + String(word) + ", not 0 or 1")
    return word == 1


def pb_fitted(handle: Int) raises -> Bool:
    """The state's fitted flag: the fitted word of its state blob (mojolearn_state_save, `state_blob_fitted`)."""
    var m = _adopt(handle)
    var blob = List[UInt8]()
    try:
        blob = m.state_save()
    finally:
        _give_back(m)
    return state_blob_fitted(blob)


def pb_param(handle: Int, key: String) raises -> SchemaValue:
    """get_params()[key] of the state (mojolearn_estimator_get_param)."""
    var m = _adopt(handle)
    var out = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    try:
        out = m.get_param(key)
    finally:
        _give_back(m)
    return out^


def pb_set_params(handle: Int, kw: Kw) raises:
    """set_params(**kw) of the state (mojolearn_estimator_set_params)."""
    var m = _adopt(handle)
    try:
        m.set_params(kw.keys, kw.values)
    finally:
        _give_back(m)


def pb_set_params_refusal(handle: Int, kw: Kw) raises -> String:
    try:
        pb_set_params(handle, kw)
    except error:
        return String(error)
    return String("")


def pb_grid(handle: Int, grid: Int, key: String, values: List[SchemaValue]) raises:
    """One entry of a search's param_grid (dict `grid`, key `key`, its candidates) before the fit:
    mojolearn_estimator_grid, as every C caller hands it (lane w40-heavy-import: was the in-place helper's
    core/member_host_door.mojo `member_host_grid`, the entry's body). The candidates go in the construction values' C
    form (`c_named`: one key per value, the entry reads the kinds, numbers, integers, texts, tuples and handles)."""
    var keys = List[String](length=len(values), fill=key.copy())
    var c = c_named(keys, values)
    var name = c_text(key)
    capi_check(mojolearn_estimator_grid(handle, grid, Int(name.unsafe_ptr()), c.n, c.kinds_at(), c.numbers_at(),
                                        c.integers_at(), c.texts_at(), c.tuples_at(), c.handles_at()))
    _ = len(name)  # read through their addresses during the call (AGENTS.md part 6)
    _ = len(values)
    _ = len(keys)
    _ = c.n


# ---- values and comparisons: checks/native_tests/parity_pure.mojo (fl, det, normals, det_x, has_words, close_to,
# all_close, same_values, shown, shown_texts, same_texts, Failures), imported above and re-exported from here
