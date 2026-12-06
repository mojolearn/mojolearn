# SPDX-License-Identifier: Apache-2.0
"""THE LIBRARY ROOT OF THE CORE'S C API (lane CAPI, 2026-12-05): the `@export ... abi("C")` functions of
capi/mojolearn_core.h. No Python import, no module of bindings/ (tools/ops/check_python_only_in_adapter.py
--adapter-imports); built as a shared library by tools/ops/capi_build.sh:

    pixi run mojo build --emit shared-lib -D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU=1 -I . \
        -o build/capi/libmojolearn_core.dylib capi/mojolearn_core_capi.mojo

Each function takes plain words (pointers arrive as Int addresses, as `mojolearn_resolve<binding>` takes
its words, core/native_resolve.mojo), builds the member's `MemberCall` INSIDE Mojo on its own frame from
them (core/member_abi.mojo), resolves the family's host route in core (core/member_route_resolve.mojo
`member_route_host`: the compiled-in kernel tables, no publication, no image) and calls the family's member
entry, exactly as core/tests/core_member_smoke.mojo does. A refusal (the member's raised words, or this
file's own argument check) is kept as the calling thread's last error (capi/capi_error.mojo) and returns
nonzero; nothing raises across the C boundary.

Lifetime (the header's rules): every caller buffer is read or written during the call only. After a FIT,
a kind with MEMBER_BORROWS_FIT (its state would read the fit buffers later) is sent MEMBER_EXPORT_OWN once,
so it copies them and the caller may free its arrays at once (core/member_abi.mojo THE LIFETIME RULE,
`member_own`). The state handle is the family store's own (generation-checked) word.

The route is re-derived per call from the family (compile-time entry names; KMeans asks its host entry one
metadata word): one public call, one resolution, no loop. Serial by nature: each export is one member
operation; the member's own RUN is parallel inside as the family is.
"""
from std.memory import unsafe_memcpy
from core.device_route import DEVICE_CPU
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, member_call,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION, MEMBER_OP_SCORE, MEMBER_OP_OUTPUTS, MEMBER_OP_TRANSFORM,
    MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_PREDICT_STD, MEMBER_OP_SCORE_SAMPLES, MEMBER_OP_EXPORT,
    MEMBER_BORROWS_FIT, MEMBER_EXPORT_OWN, MEMBER_BLOCK_BY_INDEX, MEMBER_F32, MEMBER_OP_IMPORT,
    MEMBER_IMPORT_DONE, MEMBER_F64, MEMBER_I32, MEMBER_I64,
)
from core.member_host_surface import member_host_defaults, member_host_shape
from core.member_host_door import member_host_fit, member_host_apply, member_host_fit_named, member_host_new_named
from capi.capi_named import capi_named_put, capi_named_get, capi_named_drop
from core.member_route_resolve import member_route_host, member_route_refusal
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.member_schema import schema_find
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_INT
from core.member_schema_run import (
    schema_method_find, schema_attribute_find, schema_attribute_read, schema_attribute_copy,
)
from core.member_schema_table import SCHEMA_ESTIMATOR_COUNT, SCHEMA_HASH, schema_estimator, schema_estimator_name
from capi.capi_abi import CAPI_ABI_VERSION, CAPI_OK, CAPI_REFUSED, CAPI_ARGUMENTS, CAPI_LAYOUT_COLUMN_MAJOR
from core.admitted_input import admitted_cast_f32
from core.cast_in import CAST_KIND_SIGNED, CAST_KIND_FLOAT
from capi.capi_error import capi_error_set, capi_error_get


# ---- helpers (not exported)


def _plan(family: Int, device: Int) raises -> MemberPlan:
    """The family's host plan (core/member_route_resolve.mojo), this binary's mode, vendor 0."""
    return member_route_host(family, device, Int(GLOBAL_NUMERIC_MODE), 0)


def _refused(var text: String) -> Int:
    capi_error_set(text^)
    return CAPI_REFUSED


def _arguments(text: String) -> Int:
    capi_error_set("ValueError: mojolearn core C API: " + text)
    return CAPI_ARGUMENTS


def _put(address: Int, value: Int):
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[] = Int64(value)


def _view(data: Int, rows: Int, cols: Int, dtype: Int) -> MemberMatrix:
    """A dense row-major host view; not given (rows 0) when the address is 0 or rows is 0."""
    if data == 0 or rows <= 0:
        return MemberMatrix()
    return MemberMatrix(data, rows, cols, dtype)


def _cast_view(data: Int, rows: Int, cols: Int, dtype_word: Int, ints: Bool, mut held: List[Float32]) raises -> MemberMatrix:
    """A caller's matrix as the members take it (dense row-major float32). A float32 row-major matrix is viewed as
    it is (no copy, as before). A float64 matrix (and, with `ints`, an int32 / int64 one), or a column-major one
    (`dtype_word | CAPI_LAYOUT_COLUMN_MAJOR`), is cast ONCE into `held` by the core's admission cast
    (core/admitted_input.mojo `admitted_cast_f32`: the Python door's classical float32 words and its float64
    overflow refusal, row tasks across the host's cores), so no adapter copies it (R, Julia: column-major
    doubles). Without `ints` an int32 view is kept as it is (a classifier's class codes). Once per public call.
    The caller names `held` again after the member call (it is read through the view)."""
    var dtype = dtype_word & (CAPI_LAYOUT_COLUMN_MAJOR - 1)
    var column_major = (dtype_word & CAPI_LAYOUT_COLUMN_MAJOR) != 0
    if data == 0 or rows <= 0:
        return MemberMatrix()
    if dtype == MEMBER_F32 and not column_major:
        return MemberMatrix(data, rows, cols, MEMBER_F32)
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
    elif not column_major or cols == 1:
        return MemberMatrix(data, rows, cols, dtype)  # passed through: the member takes it or refuses it in its words
    else:
        raise Error("ValueError: mojolearn core C API: a column-major matrix of dtype " + String(dtype)
            + " is not cast by the library (float32, float64, int32 and int64 are)")
    held = List[Float32](length=rows * cols, fill=0.0)
    var s0 = item if column_major else cols * item
    var s1 = rows * item if column_major else item
    _ = admitted_cast_f32(data, s0, s1, rows, cols, item, kind,
                          MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(held.unsafe_ptr())))
    return MemberMatrix(Int(held.unsafe_ptr()), rows, cols, MEMBER_F32)


def _bad_matrix(name: String, data: Int, rows: Int, cols: Int) -> String:
    """The argument refusal of a view, "" when it is well formed (NULL with 0 rows is "not given")."""
    if rows < 0 or cols < 0:
        return name + ": negative shape (" + String(rows) + ", " + String(cols) + ")"
    if rows > 0 and data == 0:
        return name + " is NULL with " + String(rows) + " rows"
    return String("")


# ---- info


@export
def mojolearn_core_abi_version() abi("C") -> Int:
    return CAPI_ABI_VERSION


@export
def mojolearn_core_schema_hash() abi("C") -> Int:
    return SCHEMA_HASH


@export
def mojolearn_core_last_error(buf: Int, cap: Int) abi("C") -> Int:
    return capi_error_get(buf, cap)


@export
def mojolearn_member_route_check(family: Int, device: Int) abi("C") -> Int:
    var refusal = member_route_refusal(family, device, Int(GLOBAL_NUMERIC_MODE), 0)
    if refusal.byte_length() > 0:
        return _refused(refusal^)
    return CAPI_OK


# ---- the member surface


@export
def mojolearn_member_new(family: Int, params: Int, n_params: Int, device: Int, state: Int) abi("C") -> Int:
    if state == 0:
        return _arguments("mojolearn_member_new: state is NULL")
    if n_params < 0 or (n_params > 0 and params == 0):
        return _arguments("mojolearn_member_new: params is NULL with " + String(n_params) + " words")
    try:
        var plan = _plan(family, device)
        var call = MemberCall(plan.route)
        call.params = params
        call.param_count = n_params
        _ = member_call(plan.member, MEMBER_OP_NEW, call)
        _put(state, call.state)
        return CAPI_OK
    except error:
        return _refused(String(error))


@export
def mojolearn_member_free(family: Int, state: Int) abi("C") -> Int:
    if state == 0:
        return CAPI_OK
    try:
        var plan = _plan(family, DEVICE_CPU)
        var call = MemberCall(plan.route, state)
        _ = member_call(plan.member, MEMBER_OP_FREE, call)
        capi_named_drop(family, state)
        return CAPI_OK
    except error:
        return _refused(String(error))


@export
def mojolearn_member_capabilities(family: Int, state: Int, mask: Int) abi("C") -> Int:
    if mask == 0:
        return _arguments("mojolearn_member_capabilities: mask is NULL")
    try:
        var plan = _plan(family, DEVICE_CPU)
        var call = MemberCall(plan.route, state)
        _put(mask, member_call(plan.member, MEMBER_OP_CAPABILITIES, call))
        return CAPI_OK
    except error:
        return _refused(String(error))


@export
def mojolearn_member_fit(family: Int, state: Int, x: Int, rows: Int, cols: Int, x_dtype: Int,
                         y: Int, y_rows: Int, y_cols: Int, y_dtype: Int, weights: Int, weights_len: Int,
                         classes: Int, flags: Int, fit_output: Int, dst: Int, dst_rows: Int, dst_cols: Int,
                         dst_dtype: Int) abi("C") -> Int:
    if state == 0:
        return _arguments("mojolearn_member_fit: state is 0 (make one with mojolearn_member_new)")
    var bad = _bad_matrix("x", x, rows, cols)
    if bad.byte_length() == 0:
        bad = _bad_matrix("y", y, y_rows, y_cols)
    if bad.byte_length() == 0:
        bad = _bad_matrix("weights", weights, weights_len, 1)
    if bad.byte_length() == 0:
        bad = _bad_matrix("dst", dst, dst_rows, dst_cols)
    if bad.byte_length() > 0:
        return _arguments("mojolearn_member_fit: " + bad)
    if fit_output != 0 and dst == 0:
        return _arguments("mojolearn_member_fit: fit_output " + String(fit_output) + " needs dst")
    try:
        var plan = _plan(family, DEVICE_CPU)
        var call = MemberCall(plan.route, state)
        var x_held = List[Float32]()
        var y_held = List[Float32]()
        call.x = _cast_view(x, rows, cols, x_dtype, True, x_held)
        call.y = _cast_view(y, y_rows, y_cols, y_dtype, False, y_held)
        call.weights = _view(weights, weights_len, 1, MEMBER_F32)
        call.classes = classes
        call.flags = flags
        call.fit_output = fit_output
        if fit_output != 0:
            call.dst = _view(dst, dst_rows, dst_cols, dst_dtype)
        # Admission (the estimator named by the kind's mask), FIT, then THE LIFETIME RULE: the caller's arrays
        # are borrowed for this call only, so a kind whose fitted state still reads them copies them now. One
        # copy of these steps, shared with the Mojo adapter (core/member_host_door.mojo, lane MOJOAPI).
        # A state made BY NAME checks its fit stages here, where the Python fit raises them (one lookup per fit).
        var named = capi_named_get(family, state)
        if len(named) > 0:
            member_host_fit_named(plan, call, named[0].index, named[0].keys, named[0].values)
        else:
            member_host_fit(plan, call)
        _ = len(x_held)  # the cast X and y are read through the views: keep them alive past the fit
        _ = len(y_held)
        return CAPI_OK
    except error:
        return _refused(String(error))


@export
def mojolearn_member_call(family: Int, state: Int, op: Int, x: Int, rows: Int, cols: Int, x_dtype: Int,
                          y: Int, y_rows: Int, y_cols: Int, y_dtype: Int, dst: Int, dst_rows: Int,
                          dst_cols: Int, dst_dtype: Int, flags: Int, value: Int) abi("C") -> Int:
    if (op != MEMBER_OP_PREDICT and op != MEMBER_OP_PREDICT_PROBA and op != MEMBER_OP_DECISION
            and op != MEMBER_OP_SCORE and op != MEMBER_OP_TRANSFORM and op != MEMBER_OP_INVERSE_TRANSFORM
            and op != MEMBER_OP_PREDICT_STD and op != MEMBER_OP_SCORE_SAMPLES):
        return _arguments("mojolearn_member_call: operation " + String(op)
            + " is not PREDICT, PREDICT_PROBA, DECISION, SCORE, TRANSFORM, INVERSE_TRANSFORM, PREDICT_STD"
            + " or SCORE_SAMPLES (NEW, FREE, FIT, OUTPUTS and EXPORT have their own functions)")
    if state == 0:
        return _arguments("mojolearn_member_call: state is 0 (make one with mojolearn_member_new)")
    if op == MEMBER_OP_SCORE and value == 0:
        return _arguments("mojolearn_member_call: SCORE needs value (a double*)")
    var bad = _bad_matrix("x", x, rows, cols)
    if bad.byte_length() == 0:
        bad = _bad_matrix("y", y, y_rows, y_cols)
    if bad.byte_length() == 0:
        bad = _bad_matrix("dst", dst, dst_rows, dst_cols)
    if bad.byte_length() > 0:
        return _arguments("mojolearn_member_call: " + bad)
    try:
        var plan = _plan(family, DEVICE_CPU)
        var call = MemberCall(plan.route, state)
        var x_held = List[Float32]()
        var y_held = List[Float32]()
        call.x = _cast_view(x, rows, cols, x_dtype, True, x_held)
        call.y = _cast_view(y, y_rows, y_cols, y_dtype, False, y_held)
        call.dst = _view(dst, dst_rows, dst_cols, dst_dtype)
        call.flags = flags
        member_host_apply(plan, op, call)
        _ = len(x_held)  # read through the views: keep them alive past the call
        _ = len(y_held)
        if value != 0:
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=value)[] = call.value
        return CAPI_OK
    except error:
        return _refused(String(error))


@export
def mojolearn_member_outputs(family: Int, state: Int, op: Int, features: Int, targets: Int, out_cols: Int,
                             out_dtype: Int) abi("C") -> Int:
    if out_cols == 0:
        return _arguments("mojolearn_member_outputs: out_cols is NULL")
    if state == 0:
        return _arguments("mojolearn_member_outputs: state is 0 (ask a state made by mojolearn_member_new)")
    try:
        var plan = _plan(family, DEVICE_CPU)
        var call = MemberCall(plan.route, state)
        call.flags = op
        call.x.cols = features
        call.y.cols = targets
        _ = member_call(plan.member, MEMBER_OP_OUTPUTS, call)
        _put(out_cols, call.out_cols)
        if out_dtype != 0:
            _put(out_dtype, call.out_dtype)
        return CAPI_OK
    except error:
        return _refused(String(error))


@export
def mojolearn_member_export(family: Int, state: Int, block: Int, flags: Int, dst: Int, dst_bytes: Int,
                            rows: Int, cols: Int, dtype: Int, name: Int, count: Int) abi("C") -> Int:
    if rows == 0 or cols == 0 or dtype == 0:
        return _arguments("mojolearn_member_export: rows, cols and dtype must not be NULL")
    if flags != 0 and flags != MEMBER_BLOCK_BY_INDEX:
        return _arguments("mojolearn_member_export: flags is 0 or MOJOLEARN_BLOCK_BY_INDEX, got " + String(flags))
    if state == 0:
        return _arguments("mojolearn_member_export: state is 0 (make one with mojolearn_member_new)")
    try:
        var plan = _plan(family, DEVICE_CPU)
        var call = MemberCall(plan.route, state)
        call.block = block
        call.flags = flags
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var view = call.dst
        _put(rows, view.rows)
        _put(cols, view.cols)
        _put(dtype, view.dtype)
        if name != 0:
            _put(name, call.block)
        if count != 0:
            _put(count, call.out_cols)
        if dst == 0:
            return CAPI_OK
        if view.stride != view.cols or view.offset != 0:
            return _refused("RuntimeError: mojolearn core C API: block " + String(block)
                + " is not a dense row-major view (stride " + String(view.stride) + ")")
        var need = view.rows * view.cols * view.element_bytes()
        if dst_bytes < need:
            return _arguments("mojolearn_member_export: block " + String(block) + " needs " + String(need)
                + " bytes, dst holds " + String(dst_bytes))
        if need > 0:
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst),
                src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=view.data), count=need)
        return CAPI_OK
    except error:
        return _refused(String(error))


@export
def mojolearn_member_import(family: Int, state: Int, block: Int, flags: Int, src: Int, rows: Int, cols: Int,
                            dtype: Int, classes: Int) abi("C") -> Int:
    if flags != 0 and flags != MEMBER_IMPORT_DONE:
        return _arguments("mojolearn_member_import: flags is 0 or MOJOLEARN_IMPORT_DONE, got " + String(flags))
    if state == 0:
        return _arguments("mojolearn_member_import: state is 0 (make one with mojolearn_member_new)")
    var bad = _bad_matrix("src", src, rows, cols)
    if bad.byte_length() > 0:
        return _arguments("mojolearn_member_import: " + bad)
    try:
        var plan = _plan(family, DEVICE_CPU)
        var call = MemberCall(plan.route, state)
        call.block = block
        call.flags = flags
        call.classes = classes
        # A block of 0 rows (an empty seen row, a 1 x 0 count block) keeps its width: the member reads the shape.
        call.x = MemberMatrix(src, rows, cols, dtype)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        return CAPI_OK
    except error:
        return _refused(String(error))


@export
def mojolearn_member_defaults(family: Int, kind: Int, dst: Int, cap: Int, n: Int) abi("C") -> Int:
    if n == 0:
        return _arguments("mojolearn_member_defaults: n is NULL")
    try:
        var words = member_host_defaults(family, kind)
        _put(n, len(words))
        if dst == 0:
            return CAPI_OK
        if cap < len(words):
            return _arguments("mojolearn_member_defaults: " + String(len(words)) + " words, dst holds " + String(cap))
        var out = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst)
        for i in range(len(words)):  # small-loop(about 61 parameter words, once per model)
            out[i] = words[i]
        return CAPI_OK
    except error:
        return _refused(String(error))


@export
def mojolearn_member_shape(family: Int, state: Int, features: Int, outputs: Int, classes: Int) abi("C") -> Int:
    if features == 0 or outputs == 0 or classes == 0:
        return _arguments("mojolearn_member_shape: features, outputs and classes must not be NULL")
    if state == 0:
        return _arguments("mojolearn_member_shape: state is 0 (make one with mojolearn_member_new)")
    try:
        var plan = _plan(family, DEVICE_CPU)
        var probe = MemberCall(plan.route, state)
        var mask = member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)
        var shape = member_host_shape(plan, state, mask)
        _put(features, shape[0])
        _put(outputs, shape[1])
        _put(classes, shape[2])
        return CAPI_OK
    except error:
        return _refused(String(error))


# ---- estimators by name (core/member_schema.mojo; ABI 3)


def _c_text(address: Int) -> String:
    """The NUL-terminated UTF-8 text at `address` (a caller's const char*), copied once."""
    var bytes = List[UInt8]()
    if address == 0:
        return String("")
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
    var i = 0
    while src[i] != 0:  # small-loop(the bytes of one parameter name or value, once per construction)
        bytes.append(src[i])
        i += 1
    var result = String(StringSlice(unsafe_from_utf8=Span(bytes)))
    _ = len(bytes)
    return result


def _copy_text(text: String, buf: Int, cap: Int):
    """At most cap - 1 bytes of `text` and a NUL into `buf` (nothing when buf is 0 or cap <= 0)."""
    if buf == 0 or cap <= 0:
        return
    var dst = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=buf)
    var bytes = text.as_bytes()
    var n = len(bytes) if len(bytes) < cap - 1 else cap - 1
    for k in range(n):  # small-loop(the bytes of one name, read once)
        dst[k] = bytes[k]
    dst[n] = 0


def _estimator_index(name: Int) raises -> Int:
    var text = _c_text(name)
    var index = schema_find(text)
    if index < 0:
        raise Error("ValueError: mojolearn core: no estimator named '" + text + "' (mojolearn_estimator_name lists "
            + String(SCHEMA_ESTIMATOR_COUNT) + ")")
    return index


@export
def mojolearn_estimator_count() abi("C") -> Int:
    return SCHEMA_ESTIMATOR_COUNT


@export
def mojolearn_estimator_name(index: Int, buf: Int, cap: Int, length: Int) abi("C") -> Int:
    if index < 0 or index >= SCHEMA_ESTIMATOR_COUNT:
        return _arguments("mojolearn_estimator_name: index " + String(index) + " is not in 0 .. "
            + String(SCHEMA_ESTIMATOR_COUNT - 1))
    var name = schema_estimator_name(index)
    _copy_text(name, buf, cap)
    if length != 0:
        _put(length, name.byte_length())
    return CAPI_OK


@export
def mojolearn_estimator_describe(name: Int, family: Int, kind: Int, n_params: Int) abi("C") -> Int:
    if family == 0 or kind == 0 or n_params == 0:
        return _arguments("mojolearn_estimator_describe: family, kind and n_params must not be NULL")
    try:
        var e = schema_estimator(_estimator_index(name))
        _put(family, e.family)
        _put(kind, e.kind)
        _put(n_params, len(e.params))
        return CAPI_OK
    except error:
        return _refused(String(error))


@export
def mojolearn_estimator_param(name: Int, index: Int, name_buf: Int, name_cap: Int, reads: Int, default_kind: Int,
                              default_number: Int, text_buf: Int, text_cap: Int) abi("C") -> Int:
    try:
        var e = schema_estimator(_estimator_index(name))
        if index < 0 or index >= len(e.params):
            return _arguments("mojolearn_estimator_param: index " + String(index) + " is not in 0 .. "
                + String(len(e.params) - 1))
        _copy_text(e.params[index].name, name_buf, name_cap)
        if reads != 0:
            _put(reads, e.params[index].reads)
        if default_kind != 0:
            _put(default_kind, e.params[index].default_value.kind)
        if default_number != 0:
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=default_number)[] = e.params[index].default_value.number
        _copy_text(e.params[index].default_value.text, text_buf, text_cap)
        return CAPI_OK
    except error:
        return _refused(String(error))


@export
def mojolearn_estimator_new_named(name: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int,
                                  family: Int, state: Int) abi("C") -> Int:
    if family == 0 or state == 0:
        return _arguments("mojolearn_estimator_new_named: family and state must not be NULL")
    if n < 0 or (n > 0 and (keys == 0 or kinds == 0 or numbers == 0)):
        return _arguments("mojolearn_estimator_new_named: keys, kinds and numbers must hold n = " + String(n)
            + " values")
    try:
        var index = _estimator_index(name)
        var key_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=keys)
        var kind_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=kinds)
        var number_words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=numbers)
        var integer_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=integers)
        var named = List[String](capacity=n)
        var values = List[SchemaValue](capacity=n)
        for i in range(n):  # small-loop(the caller's named parameters, once per construction)
            named.append(_c_text(key_words[i]))
            var kind = Int(kind_words[i])
            var text = String("")
            if kind == SCHEMA_VALUE_TEXT:
                if texts == 0 or MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)[i] == 0:
                    return _arguments("mojolearn_estimator_new_named: " + named[i] + " is TEXT with no text")
                text = _c_text(MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)[i])
            if kind == SCHEMA_VALUE_INT and integers != 0:
                # INTEGERS STAY INTEGERS (ABI 5): the exact int64, never its float64 view
                values.append(SchemaValue(kind, 0.0, integer_words[i], text^))
            else:
                values.append(SchemaValue(kind, number_words[i], text^))
        # ONE TIMING: only the construct stage refuses here (an unknown name, the constructor's checks); the
        # words are packed without refusing; the fit stages are checked by mojolearn_member_fit. One copy of these
        # steps, shared with the Mojo adapter (core/member_host_door.mojo `member_host_new_named`).
        var made = member_host_new_named(index, named, values)
        var e = schema_estimator(index)
        capi_named_put(e.family, made.state, index, named, values)
        _put(family, e.family)
        _put(state, made.state)
        return CAPI_OK
    except error:
        return _refused(String(error))


# ---- methods and attributes by name (core/member_schema_run.mojo; lane ADAPTER-GEN)


def _put_or_skip(address: Int, value: Int):
    if address != 0:
        _put(address, value)


@export
def mojolearn_estimator_method(estimator: Int, method: Int, index: Int, name_buf: Int, name_cap: Int, count: Int,
                               op: Int, fit_output: Int, inputs: Int, output: Int, output_dtype: Int,
                               role: Int) abi("C") -> Int:
    try:
        var e = schema_estimator(_estimator_index(estimator))
        _put_or_skip(count, len(e.methods))
        var which = index
        if method != 0:
            var wanted = _c_text(method)
            which = schema_method_find(e, wanted)
            if which < 0:
                raise Error("AttributeError: '" + e.name + "' object has no attribute '" + wanted + "'")
        elif index == -1 and count != 0:
            return CAPI_OK  # the count alone
        elif index < 0 or index >= len(e.methods):
            return _arguments("mojolearn_estimator_method: index " + String(index) + " is not in 0 .. "
                + String(len(e.methods) - 1))
        var m = e.methods[which].copy()
        _copy_text(m.name, name_buf, name_cap)
        _put_or_skip(op, m.op)
        _put_or_skip(fit_output, m.fit_output)
        _put_or_skip(inputs, m.inputs)
        _put_or_skip(output, m.output)
        _put_or_skip(output_dtype, m.output_dtype)
        _put_or_skip(role, m.role)
        return CAPI_OK
    except error:
        return _refused(String(error))


@export
def mojolearn_estimator_attribute_info(estimator: Int, attribute: Int, index: Int, name_buf: Int, name_cap: Int,
                                       count: Int, rank: Int, dtype: Int) abi("C") -> Int:
    try:
        var e = schema_estimator(_estimator_index(estimator))
        _put_or_skip(count, len(e.attributes))
        var which = index
        if attribute != 0:
            var wanted = _c_text(attribute)
            which = schema_attribute_find(e, wanted)
            if which < 0:
                raise Error("AttributeError: '" + e.name + "' object has no attribute '" + wanted + "'")
        elif index == -1 and count != 0:
            return CAPI_OK  # the count alone
        elif index < 0 or index >= len(e.attributes):
            return _arguments("mojolearn_estimator_attribute_info: index " + String(index) + " is not in 0 .. "
                + String(len(e.attributes) - 1))
        var a = e.attributes[which].copy()
        _copy_text(a.name, name_buf, name_cap)
        _put_or_skip(rank, a.rank)
        _put_or_skip(dtype, a.dtype)
        return CAPI_OK
    except error:
        return _refused(String(error))


@export
def mojolearn_estimator_attribute(estimator: Int, state: Int, attribute: Int, dst: Int, dst_bytes: Int, rows: Int,
                                  cols: Int, dtype: Int) abi("C") -> Int:
    if rows == 0 or cols == 0 or dtype == 0:
        return _arguments("mojolearn_estimator_attribute: rows, cols and dtype must not be NULL")
    if state == 0:
        return _arguments("mojolearn_estimator_attribute: state is 0 (make one with mojolearn_estimator_new_named)")
    if attribute == 0:
        return _arguments("mojolearn_estimator_attribute: attribute is NULL")
    try:
        var e = schema_estimator(_estimator_index(estimator))
        var wanted = _c_text(attribute)
        var which = schema_attribute_find(e, wanted)
        if which < 0:
            raise Error("AttributeError: '" + e.name + "' object has no attribute '" + wanted + "'")
        var plan = _plan(e.family, DEVICE_CPU)
        var read = schema_attribute_read(plan, state, e, which)
        _put(rows, read.rows)
        _put(cols, read.cols)
        _put(dtype, read.dtype)
        if dst != 0:
            schema_attribute_copy(read, dst, dst_bytes)
        return CAPI_OK
    except error:
        return _refused(String(error))
