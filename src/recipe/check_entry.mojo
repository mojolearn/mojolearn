# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CHECK DRIVER IN CORE (lane misc-b, 2026-12-07; Andrew: everything behind the C interface; spec Q5's
recommendation: the core loads the other column's library by its C ABI): `mojolearn.check(estimator, X, ...)` of the
old package (bindings/mojolearn/_verify_check.py `check`, bindings/mojolearn/_check_both.py `check_estimator`), one
body for every adapter, through the generic C function call (core/function_call.mojo), routed by
core/function_rows_misc_b.mojo. Python-free; no call into any language.

WHAT IT DOES (the fitted-model form, `_check_both.check_estimator`'s default): the state named by its C handle answers
`method` on X in THIS library (this side: "gpu" in a GPU column's library, "cpu" in the CPU column's); its model file
(core/member_meta_archive.mojo `meta_model_save_into`, the bytes mojolearn_model_save gives) is loaded into the OTHER
column's library (mojolearn_model_load of that library, opened by path: the `library` argument, else
$MOJOLEARN_LIB_DIR/libmojolearn_core.<so|dylib>, else the libmojolearn_core beside this library: the CPU column;
core/package_version_read.mojo `cpu_library_path`) and answers the same method on the same X; the two
answers are compared by THE ONE VERDICT BODY (core/runtime_fn_entry.mojo `runtime_check_verdict_of`, Python's
`compare`). Each side's record is Python's `run_side` record: side, wall_s, digest (`outputs_digest`), outputs
(`describe_output`), activity (the process-wide activity record, core/launch_log.mojo: a shared slot, so the other
library's launches are counted too), and the side's version, mode and column.
  - `fit` (Python's tuple of fit arguments: the ARRAY LIST X[, y]) fits the state here first; the fit is not part of
    the compared call (Python's order).
  - The CPU column's library given no other library is Python's install without a GPU: the CPU side runs and is
    reported, `gpu_side` "not applicable", `ran` false with Python's reason (nothing is compared).
  - A fast library, or a state set to numeric_mode='fast', is refused as Python refuses it (`refuse_fast`).
  - `fit_both` (lane misc-b2; Python's fit-both form): the state's SETTINGS hand-over (core/member_meta_archive.mojo
    `meta_settings_save`: its class and settings, nested estimators included) is made by name, unfitted, in the other
    library (its mojolearn_model_load) on the other side's device; the same fit arguments, cut to their first
    `max_rows` rows as Python's `_cap_rows` cuts them, fit this state here and that state there (mojolearn_member_fit),
    and each side answers from its own fit. The result carries fit_rows, fit_rows_given and the large-fit warning in
    Python's words; each side record its fit_wall_s.
  - The answer's shape is Python's: a rank-1 output of one column is (n,), a rank-2 one keeps its column (the
    schema's out_ranks; lane misc-b2, was (n,) for every one-column answer).
The answer is ONE JSON text (Python's dict, its keys and order), as the runtime functions' (U8, "json").

THE REQUEST (CHECK_ADDRESSES 5, CHECK_INTS 11, CHECK_FLOATS 0; every word borrowed until return):
  addresses 0 the output bytes, 1 X, 2 method (a lent TEXT; 0: None), 3 library (a lent TEXT; 0: None),
            4 fit (core/function_call.mojo's ARRAY LIST table: n, then per item address, cols, dtype, shape block;
            0: None)
  ints      0 the output capacity, 1 X's rows, 2 X's columns, 3 X's dtype word, 4 X's rank, 5 method's length,
            6 library's length, 7 the estimator's state handle, 8 fit_both, 9 max_rows (CHECK_NONE: None), 10 the form (0 an
            estimator; CHECK_FORM_RESULT_OBJECT a result object: addresses 3 / ints 6 its class name, `check_result_object_text`)

CARE: a verification tool, once per check: one sizing, one output buffer and one call per side, the model file built
once, the other library opened once per check (closed at return), each side's bytes hashed once. Nothing here runs in
a loop of the product; the compare walks the elements to the first differing byte, as Python's does. No state is kept.
"""
from std.ffi import OwnedDLHandle
from std.os import getenv
from std.sys.info import CompilationTarget
from std.memory import unsafe_memcpy
from std.time import perf_counter_ns
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_string import unsafe_string_from_utf8_cstr, library_last_error
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION,
    MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_PREDICT_STD, MEMBER_OP_SCORE_SAMPLES,
    MEMBER_FAMILY_QUERY, member_dtype_bytes,
)
from core.member_abi import MEMBER_OP_FIT, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_DTYPE_MASK  # r2 F7
from core.member_labels import MEMBER_CLASSES_LABELS
from core.member_host_door import member_host_apply, member_host_outputs_sized, member_host_call
from core.member_host_door import member_host_call_result  # r2 F7: the fitted-state form's fitting call
from core.result_store import ResultArray
from core.member_state_entry import member_state_find, MEMBER_STATE_LIBRARY
from core.member_state_ops import member_state_fit, member_state_new_named, member_state_free
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_method_find
from core.member_schema_run import schema_attribute_read, schema_attribute_copy  # r2 F7: the compared fields
from core.member_schema_types import SchemaValue, SchemaMethod, SCHEMA_ESTIMATOR_CLASSIFIER, SCHEMA_VALUE_TEXT
from core.member_schema_types import SCHEMA_VALUE_ARRAY  # r2 F7: a fit argument given as a number_list keyword
from core.member_meta_archive import meta_handover_save_into  # lane lack-a2: every class made by name has a hand-over
from core.member_meta_archive import meta_settings_save  # lane misc-b2: fit_both's settings hand-over
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.member_used import member_used_mode_name, member_used_vendor_name
from core.package_version_read import package_version  # audit changed-only D1: the version, read at run time
from core.package_version_read import cpu_library_path  # the other library: library=, the variable, or beside
from core.launch_log import activity_begin, activity_end
from core.numeric_profile_table import np_json_text
from core.py_str_repr import py_str_repr  # lane core-admission: the result object's "has no method %r"
from core.runtime_fn_entry import (
    RuntimeSide, runtime_outputs_digest, runtime_describe_output, runtime_check_verdict_of, runtime_activity_json,
)

comptime CHECK_ABI = "mojolearn.check.v1"
comptime CHECK_OP_CHECK = 0
comptime CHECK_OPERATION_COUNT = 1
comptime CHECK_ADDRESSES = 5
comptime CHECK_INTS = 11
comptime CHECK_FLOATS = 0
#: max_rows=None (the schema's "none" word)
comptime CHECK_NONE = -9223372036854775808
#: ints[10] (was reserved, 0: the estimator form): a RESULT OBJECT's check (lane core-admission, row 23): addresses[3] /
#: ints[6] then carry the result object's CLASS NAME (no other library is opened for it), addresses[2] / ints[5] the
#: method as before; X, fit and the state handle are not read
comptime CHECK_FORM_RESULT_OBJECT = 1
#: The operation list a later tool reads (code, public name, the float word's parameter).
comptime CHECK_OPERATIONS_TEXT = "0 check -"

#: _check_both.py FORMAT, NOT_APPLICABLE, NO_GPU (the words of Python's report)
comptime CHECK_FORMAT = "mojolearn.check-both.v1"
comptime CHECK_NOT_APPLICABLE = "not applicable (no GPU in this installation)"
comptime CHECK_NO_GPU = "no GPU in this installation, so there is no second piece of hardware to compare against: the CPU side ran and is reported, the GPU side is not applicable. This is not a pass and not a failure: nothing was compared."
#: C ABI words of the other library (capi/mojolearn_core.h)
comptime _DEVICE_GPU = 0
comptime _DEVICE_CPU = 1
comptime _DEVICE_DEFAULT = 2
#: _check_both.py FIT_BOTH_WARN_ROWS
comptime CHECK_FIT_BOTH_WARN_ROWS = 100000
#: core/member_families.mojo NN_SEQUENTIAL (WIRE_WAVE1_CONTRACT.md A1)
comptime CHECK_FAMILY_NN_SEQUENTIAL = 63
#: _check_both.py FITTED_STATE: the method a check of a class whose answer is its fit reports (lane old-python-core r2 F7)
comptime CHECK_FITTED_STATE = "fitted state"
#: capi/mojolearn_core.h MOJOLEARN_DTYPE_NONE (an attribute that reads as None: rows 0, cols 0, nothing copied)
comptime _DTYPE_NONE = 14
#: capi/mojolearn_core.h MOJOLEARN_VALUE_ARRAY (a float64 vector or matrix keyword: integers[i] its count, numbers[i]
#: its columns, 0 a vector, tuples[i] its elements)
comptime _VALUE_ARRAY = 6

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]




def _text_at(address: Int, length: Int) -> String:
    """A lent TEXT's bytes as a String (copied once; the caller's bytes are not NUL-ended)."""
    var bytes = List[UInt8](length=length + 1, fill=0)
    var src = _U8P(unsafe_from_address=address)
    for i in range(length):  # small-loop(the bytes of one method name or library path, once per check)
        bytes[i] = src[unsafe_offset=i]
    var text = unsafe_string_from_utf8_cstr(bytes.unsafe_ptr())
    _ = bytes
    return text^


def _seconds(start: Int, stop: Int) -> String:
    """Python's round(wall, 6) of a perf_counter difference, as JSON."""
    var micros = (stop - start) // 1000
    var whole = micros // 1000000
    var frac = String(micros % 1000000)
    while frac.byte_length() < 6:  # small-loop(at most six digits)
        frac = "0" + frac
    return String(whole) + "." + frac


def _single_output(op: Int) -> Bool:
    """The member operations that answer ONE array for X (mojolearn_member_call's, SCORE aside)."""
    return (op == MEMBER_OP_PREDICT or op == MEMBER_OP_PREDICT_PROBA or op == MEMBER_OP_DECISION
            or op == MEMBER_OP_TRANSFORM or op == MEMBER_OP_INVERSE_TRANSFORM or op == MEMBER_OP_PREDICT_STD
            or op == MEMBER_OP_SCORE_SAMPLES)


def _shape(rows: Int, cols: Int, rank: Int) -> List[Int]:
    """The answer's shape as Python's array has it (lane misc-b2): a rank-1 output (the schema's `out_ranks`: predict's
    labels or values) of one column is (n,); a rank-2 output keeps its column ((n, 1) for a one-component transform,
    as numpy reports it); several columns are (n, k). The core's ResultArray rule (core/member_host_door.mojo
    `member_host_call_result`), one rule for both sides. Was (n,) for every one-column answer."""
    var dims = List[Int]()
    dims.append(rows)
    if cols != 1 or rank >= 2:
        dims.append(cols)
    return dims^


def _out_rank(m: SchemaMethod, cols: Int) -> Int:
    """The method's first output's rank (its schema `out_ranks`), else 1 for one column and 2 for several."""
    if len(m.out_ranks) > 0:
        return m.out_ranks[0]
    return 1 if cols == 1 else 2


def _thousands(n: Int) -> String:
    """Python's f"{n:,}"."""
    var digits = String(n if n >= 0 else -n)
    var out = String("")
    var count = digits.byte_length()
    var b = digits.as_bytes()
    for i in range(count):  # small-loop(the digits of one row count)
        if i > 0 and (count - i) % 3 == 0:
            out += ","
        out += chr(Int(b[i]))
    return ("-" + out) if n < 0 else out


# _library_path: the other library is found by core/package_version_read.mojo `cpu_library_path` (one body for the
# check, the cross-check and the recipe run; it also looks beside the loaded library when no variable is set).


def _side_json(side: String, wall: String, view: RuntimeSide, activity: String, version: String, mode: String,
               column: String, fit_wall: String) raises -> String:
    """Python's `run_side` record plus `side_environment`'s version, mode and column words. `fit_wall` ("" none):
    the side's fit time, `fit_wall_s` after the activity as Python's `gpu["fit_wall_s"]` (lane misc-b2: it was a
    top-level key, which Python's result does not have)."""
    var out = String("{\"side\": ") + np_json_text(side) + ", \"wall_s\": " + wall
    out += ", \"digest\": " + np_json_text(runtime_outputs_digest(view))
    var described = String("[")
    for k in range(len(view.address)):  # small-loop(one side's outputs: one)
        described += (", " if k > 0 else "") + runtime_describe_output(view, k)
    out += ", \"outputs\": " + described + "], \"activity\": " + activity
    if fit_wall.byte_length() > 0:
        out += ", \"fit_wall_s\": " + fit_wall
    out += ", \"version\": " + np_json_text(version) + ", \"mode\": " + np_json_text(mode)
    out += ", \"column\": " + np_json_text(column) + "}"
    return out^


def _view_of(address: Int, dtype: Int, rows: Int, cols: Int, rank: Int) -> RuntimeSide:
    var view = RuntimeSide()
    view.address.append(address)
    view.dtype.append(dtype)
    view.shape.append(_shape(rows, cols, rank))
    return view^


# _other_error: deleted by lane dedup-core (2026-12-10); the one body is core/native_string.mojo `library_last_error`.


def _fit_both_twin(handle: Int) raises -> Int:
    """fit_both's estimator on THIS side (audit-misc, misc-b2's doubt "fit_both fits the caller's state in place"):
    Python fits the caller's object itself only as the GPU side of a class with no device parameter
    (bindings/mojolearn/_check_both.py:907-909: `gpu_est = ... else est`); every other side is a NEW estimator of the
    same class and parameters (`rebuilt(est, "cpu")`, `on_device(est, device, fitted=False)`), the caller's left as it
    was. So on the CPU column, or for a class that takes device=, this side fits a twin made by name with the state's
    values (`member_state_new_named`, the C construction's steps), freed after the check: its handle, 0 for the
    caller's own state (or when no twin can be made: the steps below then report why in their words)."""
    var entry = member_state_find(handle)
    if entry[].library != MEMBER_STATE_LIBRARY or entry[].record.index < 0:
        return 0
    if entry[].family == CHECK_FAMILY_NN_SEQUENTIAL:
        return 0
    ref record = entry[].record
    var device = False
    for i in range(len(record.keys)):  # small-loop(the state's named values, once per check)
        device = device or record.keys[i] == "device"
    if not device and not MEMBER_ROUTE_COLUMN_HOST:
        return 0
    try:
        return member_state_new_named(record.index, record.keys, record.values)
    except:
        return 0


def _check(a: _IntP, q: _IntP) raises -> String:
    """The check of state q[7] (module note); fit_both on a twin where Python fits one (`_fit_both_twin`)."""
    # (a fast library refuses before any fit: no twin is made for it)
    var twin = _fit_both_twin(q[unsafe_offset=7]) if q[unsafe_offset=8] != 0 and a[unsafe_offset=4] != 0 and MEMBER_ROUTE_MODE == 1 else 0
    if twin == 0:
        return _check_on(a, q, q[unsafe_offset=7])
    try:
        var text = _check_on(a, q, twin)
        _free_twin(twin)
        return text^
    except problem:
        _free_twin(twin)
        raise problem^


def check_state_text(a: _IntP, q: _IntP) raises -> String:
    """`_check` for another entry that lays out THE REQUEST itself (recipe/check_model_entry.mojo: verify --check
    MODEL, the state it loaded at q[7] and the rows it read at a[1]); the same body, nothing added. Once per check."""
    return _check(a, q)


def _free_twin(handle: Int):
    try:
        member_state_free(member_state_find(handle)[].family, handle)
    except:
        pass


def _check_on(a: _IntP, q: _IntP, handle: Int) raises -> String:
    # ---- the state, its class and the method (Python's order: refuse_fast, the method, then the sides)
    var entry = member_state_find(handle)
    if entry[].library != MEMBER_STATE_LIBRARY:
        raise Error("ValueError: check: the estimator was made by another Mojolearn library in this process; check it"
                    + " through the library that made it")
    var name = entry[].record.name.copy()
    if entry[].record.index < 0:
        raise Error("TypeError: check: the estimator must be a Mojolearn estimator made by name (a state of"
                    + " mojolearn_estimator_new_named, a loaded model or a clone)")
    var given_method = a[unsafe_offset=2] != 0
    var method = _text_at(a[unsafe_offset=2], q[unsafe_offset=5]) if given_method else String("")
    var fit_given = a[unsafe_offset=4] != 0
    var fit_both = q[unsafe_offset=8] != 0
    var head = String("{\"format\": ") + np_json_text(String(CHECK_FORMAT)) + ", \"ran\": false, \"estimator\": " + (
        np_json_text(name))
    var form = String("fit-both") if fit_both else String("fitted-model")
    # refuse_fast: this library's mode, then the estimator's own numeric_mode
    if MEMBER_ROUTE_MODE != 1:
        return (head + ", \"method\": " + (np_json_text(method) if given_method else String("null")) + ", \"form\": "
            + np_json_text(form) + ", \"refused\": \"fast\", \"reason\": " + np_json_text(
                "this process loaded the 'fast' binaries, which make no promise about bits; the check runs in "
                + "identical mode only") + "}")
    ref record = entry[].record
    for i in range(len(record.keys)):  # small-loop(the state's named values, once per check)
        if record.keys[i] == "numeric_mode" and record.values[i].text == "fast":
            return (head + ", \"method\": " + (np_json_text(method) if given_method else String("null"))
                + ", \"form\": " + np_json_text(form) + ", \"refused\": \"fast\", \"reason\": " + np_json_text(
                    name + " is set to numeric_mode='fast', which makes no promise about bits; the check runs in "
                    + "identical mode only") + "}")
    ref e = schema_estimator_ref(record.index)[]
    if not given_method and e.check_fit_method >= 0:
        # lane old-python-core r2 F7 (_check_both.py:862-882 `_mojolearn_check_fit`): a class whose answer IS its fit
        # (IPWEstimator, NearestNeighborMatch) is checked in the fit-both form on its fitted fields (`_check_fitted`),
        # before the default methods. Python builds each side's estimator anew from the parameters (`on_device(est,
        # device, fitted=False)`, `rebuilt`): the twin of `_check`, made here when fit_both was not asked (when it was,
        # `_check` made it). CARE: one compare for every other class, once per check
        var twin = _fit_both_twin(handle) if q[unsafe_offset=8] == 0 and a[unsafe_offset=4] != 0 else 0
        if twin == 0:
            return _check_fitted(a, q, handle, head)
        try:
            var text = _check_fitted(a, q, twin, head)
            _free_twin(twin)
            return text^
        except problem:
            _free_twin(twin)
            raise problem^
    var which = -1
    if given_method:
        which = schema_method_find(e, method)
    else:
        var defaults: List[String] = ["predict", "transform", "forward"]
        for candidate in defaults:  # small-loop(Python's DEFAULT_METHODS)
            which = schema_method_find(e, String(candidate))
            if which >= 0:
                method = String(candidate)
                break
    var method_json = np_json_text(method) if method.byte_length() > 0 else String("null")
    head += ", \"method\": " + method_json + ", \"form\": " + np_json_text(form)
    if which < 0:
        var why = (name + " has no method '" + method + "'") if given_method else (
            name + " has none of predict, transform, forward; name the method to check")
        return head + ", \"reason\": " + np_json_text(why) + "}"
    ref m = e.methods[which]
    if m.c_pending.byte_length() > 0:
        raise Error(m.c_pending)
    if not _single_output(m.op):
        return head + ", \"reason\": " + np_json_text(name + "." + method + " answers no single array for X: the "
            + "check compares predict, predict_proba, decision_function, transform, inverse_transform, predict_std "
            + "and score_samples answers") + "}"
    if m.admit:
        # (leftovers2: CausalLM.check) a method of the C59 admit form over ONE input array (CausalLM.forward(ids), as
        # Python's CausalLM.check(ids) is mojolearn.check(self, ids)): X is that array; each side answers through its
        # library's admit call (here member_host_call, there mojolearn_member_call_named), the state handed over by
        # its settings (a CausalLM.load: its source path; `_check_admit`)
        if len(m.arrays) != 1:
            return head + ", \"reason\": " + np_json_text(name + "." + method + " takes " + String(len(m.arrays))
                + " arrays; check gives it one, X") + "}"
        if fit_given or fit_both:
            return head + ", \"reason\": " + np_json_text(name + " has no fit: check compares its loaded model's "
                + method + " on X") + "}"
        return _check_admit(a, q, handle, m.op, m.query, m.arrays[0].name, head, name, method_json, form)
    if fit_both and not fit_given:
        return head + ", \"reason\": \"fit_both needs the fit arguments: there is nothing to fit on each side\"}"
    if fit_both and entry[].family == CHECK_FAMILY_NN_SEQUENTIAL:
        # Python's `rebuilt`: a Sequential's layers are added by its methods, not given as parameters, so its settings
        # alone do not build the same model (Python: "Sequential has no get_params, so the same estimator cannot be
        # built on device='cpu'")
        return head + ", \"reason\": " + np_json_text(name + " has no get_params, so the same estimator cannot be "
            + "built on device='" + (String("gpu") if MEMBER_ROUTE_COLUMN_HOST else String("cpu")) + "'") + "}"
    var rows = q[unsafe_offset=1]
    var cols = q[unsafe_offset=2] if q[unsafe_offset=4] >= 2 else 1
    var x_dtype = q[unsafe_offset=3]
    var flags = (m.query + 1) if m.query >= 0 else 0
    var rank0 = _out_rank(m, cols)
    # ---- the fit arguments (Python's tuple of fit arguments: X[, y]), read once
    var fx_address = 0
    var fx_rows = 0
    var fx_cols = 1
    var fx_dtype = 0
    var fy_address = 0
    var fy_rows = 0
    var fy_cols = 1
    var fy_dtype = 0
    if fit_given:
        var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=4])
        var items = Int(w[unsafe_offset=0])
        if items < 1 or items > 2:
            raise Error("TypeError: check: fit holds the arguments of fit: (X,) or (X, y), got " + String(items)
                        + " arrays")
        var fx_block = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(w[unsafe_offset=4]))
        fx_address = Int(w[unsafe_offset=1])
        fx_rows = Int(fx_block[unsafe_offset=1]) if Int(fx_block[unsafe_offset=0]) >= 1 else 0
        fx_cols = Int(w[unsafe_offset=2]) if Int(fx_block[unsafe_offset=0]) >= 2 else 1
        fx_dtype = Int(w[unsafe_offset=3])
        if items == 2:
            var fy_block = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(w[unsafe_offset=8]))
            fy_address = Int(w[unsafe_offset=5])
            fy_rows = Int(fy_block[unsafe_offset=1]) if Int(fy_block[unsafe_offset=0]) >= 1 else 0
            fy_cols = Int(w[unsafe_offset=6]) if Int(fy_block[unsafe_offset=0]) >= 2 else 1
            fy_dtype = Int(w[unsafe_offset=7])
    var classes = MEMBER_CLASSES_LABELS if record.role == SCHEMA_ESTIMATOR_CLASSIFIER else 0
    # ---- fit_both (lane misc-b2; Python's `_cap_rows`, `rebuilt` / `on_device(fitted=False)`): both sides fit the
    # first max_rows rows (None or 0: all of them; Python's a[:max_rows] of every argument with X's row count), each
    # on an estimator of the same class and settings: this state here, and its settings hand-over made by name in the
    # other library (core/member_meta_archive.mojo `meta_settings_save`, built once, before this side's fit)
    var settings = List[UInt8]()
    var fit_keys = String("")
    if fit_both:
        var given_rows = fx_rows
        var used = fx_rows
        var reported = fx_rows
        if q[unsafe_offset=9] != CHECK_NONE and q[unsafe_offset=9] != 0 and fx_rows > q[unsafe_offset=9]:
            reported = q[unsafe_offset=9]
            used = q[unsafe_offset=9] if q[unsafe_offset=9] > 0 else max(fx_rows + q[unsafe_offset=9], 0)  # Python's slice of a negative max_rows
        if fy_rows == fx_rows:
            fy_rows = used
        fx_rows = used
        fit_keys = ", \"fit_rows\": " + String(reported) + ", \"fit_rows_given\": " + String(given_rows)
        if reported > CHECK_FIT_BOTH_WARN_ROWS:
            fit_keys += ", \"warning\": " + np_json_text("fitting " + _thousands(reported) + " rows on the CPU as "
                + "well; this can take long. max_rows (--fit-rows) fits both sides on the first rows only")
        head += fit_keys
        try:
            settings = meta_settings_save(entry[].plan, entry[].record, entry[].state)
        except problem:
            return head + ", \"reason\": " + np_json_text(name + " cannot be built in the other library: "
                + String(problem)) + "}"
    # ---- the fit, when asked for (not part of the compared call; Python fits first, then both sides answer)
    var fit_wall = String("")
    if fit_given:
        var fit = MemberCall(entry[].plan.route, entry[].state)
        fit.x = MemberMatrix(fx_address, fx_rows, fx_cols, fx_dtype)
        if fy_address != 0:
            fit.y = MemberMatrix(fy_address, fy_rows, fy_cols, fy_dtype)
            fit.classes = classes  # a classifier's y: the caller's labels, encoded by the core
        fit.flags = 0
        fit.fit_output = 0
        var started = perf_counter_ns()
        member_state_fit(entry, fit, 0, fx_rows, fx_cols, List[String](), List[SchemaValue]())
        fit_wall = _seconds(started, perf_counter_ns())
    # ---- this side
    var this_side = String("cpu") if MEMBER_ROUTE_COLUMN_HOST else String("gpu")
    var other_side = String("gpu") if MEMBER_ROUTE_COLUMN_HOST else String("cpu")
    var this_column = member_used_vendor_name(MEMBER_ROUTE_VENDOR) + " " + member_used_mode_name(MEMBER_ROUTE_MODE)
    var sized = member_host_outputs_sized(entry[].plan, entry[].record, entry[].state, m.op, m.query, rows, cols, 0)
    var out_rows = sized[0]
    var out_cols = max(sized[1], 0)  # parity-api: MEMBER_COLS_ZERO_WIDTH (-2) writes nothing: no negative size
    var out_dtype = sized[2] if sized[2] >= 0 else MEMBER_F32
    var here = List[UInt8](length=max(out_rows * out_cols * member_dtype_bytes(out_dtype), 8), fill=0)
    activity_begin()
    var t0 = perf_counter_ns()
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = MemberMatrix(a[unsafe_offset=1], rows, cols, x_dtype)
    call.dst = MemberMatrix(Int(here.unsafe_ptr()), out_rows, out_cols, out_dtype)
    call.flags = 0
    if m.query >= 0:
        call.flags = MEMBER_FAMILY_QUERY
        call.block = m.query
    try:
        member_host_apply(entry[].plan, entry[].record, m.op, call)
    except problem:
        _ = activity_end()
        raise problem^
    var t1 = perf_counter_ns()
    var here_activity = runtime_activity_json(activity_end())
    var here_view = _view_of(Int(here.unsafe_ptr()), out_dtype, out_rows, out_cols, rank0)
    # the fit's time on the side that ran it (Python: gpu["fit_wall_s"], or the CPU side's on an install without a GPU)
    var here_json = _side_json(this_side, _seconds(t0, t1), here_view, here_activity, package_version(),
                               member_used_mode_name(MEMBER_ROUTE_MODE), this_column, fit_wall)
    var fitted_here = String("true") if fit_given else String("false")
    # ---- the other library
    var path = cpu_library_path(_text_at(a[unsafe_offset=3], q[unsafe_offset=6]) if a[unsafe_offset=3] != 0 else String(""))
    if path.byte_length() == 0:
        _ = here
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            # Python's install without a GPU: the CPU side alone, nothing compared
            return (head + ", \"reason\": " + np_json_text(String(CHECK_NO_GPU)) + ", \"gpu_side\": " + np_json_text(
                String(CHECK_NOT_APPLICABLE)) + ", \"fitted_here\": " + fitted_here + ", \"sides\": {\"cpu\": "
                + here_json + "}}")
        else:
            return head + ", \"reason\": " + np_json_text(String("the CPU column's library was not found: pass "
                + "library=<path of libmojolearn_core>, set MOJOLEARN_LIB_DIR to its directory, or keep it beside "
                + "this library")) + "}"
    var library = OwnedDLHandle(path, flags=2)
    var symbols: List[String] = ["mojolearn_model_load", "mojolearn_member_outputs", "mojolearn_member_call",
                                 "mojolearn_member_free", "mojolearn_core_column", "mojolearn_core_last_error",
                                 "mojolearn_core_version", "mojolearn_member_fit"]
    for symbol in symbols:  # small-loop(eight symbols, once per check)
        if not library.check_symbol(symbol):
            return head + ", \"reason\": " + np_json_text(path + " is not a Mojolearn core library (no "
                + String(symbol) + ")") + "}"
    var words = List[Int](length=3, fill=0)
    _ = library.get_function[Int]("mojolearn_core_column")(Int(words.unsafe_ptr()), Int(words.unsafe_ptr()) + 8,
                                                         Int(words.unsafe_ptr()) + 16)
    var other_cpu = words[0] == _DEVICE_CPU
    var other_mode = words[2]
    _ = words
    if other_cpu == Bool(MEMBER_ROUTE_COLUMN_HOST):
        return head + ", \"reason\": " + np_json_text(path + " is the same column as this library (" + this_column
            + "); the check compares the GPU with the CPU: name the " + other_side + " column's library") + "}"
    if other_mode != 1:
        return head + ", \"refused\": \"fast\", \"reason\": " + np_json_text(path + " is a fast library, which makes "
            + "no promise about bits; the check runs in identical mode only") + "}"
    var version_len = List[Int](length=1, fill=0)
    _ = library.get_function[Int]("mojolearn_core_version")(0, 0, Int(version_len.unsafe_ptr()))
    var version_buf = List[UInt8](length=version_len[0] + 1, fill=0)
    _ = library.get_function[Int]("mojolearn_core_version")(Int(version_buf.unsafe_ptr()), version_len[0] + 1,
                                                          Int(version_len.unsafe_ptr()))
    _ = version_len^
    var other_version = unsafe_string_from_utf8_cstr(version_buf.unsafe_ptr())
    _ = version_buf
    # the hand-over of this state: fitted-model, its model file, else the state itself in the mojolearn-meta-1 form (lane
    # lack-a2), built once (the sizing call keeps the bytes for the copy call); fit_both, its settings hand-over (built
    # above, before this side's fit), made by name unfitted on the other side's device and fitted there
    var model = List[UInt8]()
    var n = 0
    var device = _DEVICE_DEFAULT
    if fit_both:
        swap(model, settings)
        n = len(model)
        for i in range(len(record.keys)):  # small-loop(the state's named values, once per check)
            if record.keys[i] == "device" and record.values[i].kind == SCHEMA_VALUE_TEXT:
                # a device named for this column is the other side's there (Python builds each side on its device)
                device = _DEVICE_CPU if other_side == "cpu" else _DEVICE_GPU
    else:
        n = meta_handover_save_into(entry[].plan, entry[].record, entry[].state, 0, 0)
        model = List[UInt8](length=max(n, 1), fill=0)
        _ = meta_handover_save_into(entry[].plan, entry[].record, entry[].state, Int(model.unsafe_ptr()), n)
    var handles = List[Int](length=2, fill=0)  # the other library's (family, state)
    var hp = Int(handles.unsafe_ptr())
    if library.get_function[Int]("mojolearn_model_load")(Int(model.unsafe_ptr()), n, device, hp, hp + 8) != 0:
        var why = library_last_error(library)
        _ = model
        return head + ", \"reason\": " + np_json_text("the " + other_side + " library could not "
            + ("build " + name + " from its settings: " if fit_both else "load this model: ") + why) + "}"
    _ = model
    var family = handles[0]
    var state = handles[1]
    var shape = List[Int](length=3, fill=0)
    var sp = Int(shape.unsafe_ptr())
    var there = List[UInt8]()
    var there_json = String("")
    var there_view = RuntimeSide()
    var refused = String("")
    var there_fit = String("")
    try:
        if fit_both:
            # the same fit on the other side: mojolearn_member_fit over the same lent arrays and rows (no keywords,
            # no weights, no fit output: Python's est.fit(*fit))
            var f0 = perf_counter_ns()
            var rc_fit = library.get_function[Int]("mojolearn_member_fit")(
                family, state, fx_address, fx_rows, fx_cols, fx_dtype, fy_address, fy_rows if fy_address != 0 else 0,
                fy_cols, fy_dtype, 0, 0, 0, classes if fy_address != 0 else 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            there_fit = _seconds(f0, perf_counter_ns())
            if rc_fit != 0:
                refused = library_last_error(library)
        if refused.byte_length() > 0:
            pass
        elif library.get_function[Int]("mojolearn_member_outputs")(family, state, m.op, flags, rows, cols, 0, sp,
                                                                   sp + 8, sp + 16) != 0:
            refused = library_last_error(library)
        else:
            var o_dtype = shape[2] if shape[2] >= 0 else MEMBER_F32
            # parity-api audit: the other library's MOJOLEARN_COLS_ZERO_WIDTH (-2) is rows x 0, as this side's (above):
            # no negative size, nothing written (was: a dst of -2 columns, refused, so the check reported the other side
            # refused an (n, 0) transform this side answered)
            shape[1] = max(shape[1], 0)
            there = List[UInt8](length=max(shape[0] * shape[1] * member_dtype_bytes(o_dtype), 8), fill=0)
            activity_begin()
            var u0 = perf_counter_ns()
            var rc = library.get_function[Int]("mojolearn_member_call")(
                family, state, m.op, a[unsafe_offset=1], rows, cols, x_dtype, 0, 0, 0, 0, 0, 0, 0,
                Int(there.unsafe_ptr()), shape[0], shape[1], o_dtype, flags, 0)
            var u1 = perf_counter_ns()
            var there_activity = runtime_activity_json(activity_end())
            if rc != 0:
                refused = library_last_error(library)
            else:
                there_view = _view_of(Int(there.unsafe_ptr()), o_dtype, shape[0], shape[1], rank0)
                there_json = _side_json(other_side, _seconds(u0, u1), there_view, there_activity, other_version,
                                        String("identical"), other_side + " identical (" + path + ")", there_fit)
    finally:
        _ = library.get_function[Int]("mojolearn_member_free")(family, state)
    _ = shape
    _ = handles
    if refused.byte_length() > 0:
        _ = here
        return head + ", \"reason\": " + np_json_text("the " + other_side + " side refused: " + refused) + "}"
    var gpu_json = there_json if MEMBER_ROUTE_COLUMN_HOST else here_json
    var cpu_json = here_json if MEMBER_ROUTE_COLUMN_HOST else there_json
    var verdict = String("")
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        verdict = runtime_check_verdict_of(there_view, here_view)
    else:
        verdict = runtime_check_verdict_of(here_view, there_view)
    _ = here  # the views read these bytes up to here
    _ = there
    var out = String("{\"format\": ") + np_json_text(String(CHECK_FORMAT)) + ", \"ran\": true, \"estimator\": "
    out += np_json_text(name) + ", \"method\": " + method_json + ", \"form\": " + np_json_text(form) + fit_keys
    out += ", \"fitted_here\": " + fitted_here
    out += ", \"sides\": {\"gpu\": " + gpu_json + ", \"cpu\": " + cpu_json + "}, \"verdict\": " + verdict + "}"
    _ = library^
    return out^


def _doubles_of(address: Int, count: Int, dtype: Int) -> List[Float64]:
    """A fit argument given for a number_list keyword (IPWEstimator's treatment and p, NearestNeighborMatch's
    treatment) as the float64 values the core reads (a C ARRAY value's elements), read once per check from the caller's
    lent array in its own dtype (the fit list's F32 / F64 / I32 / I64)."""
    var values = List[Float64](capacity=max(count, 0))
    var code = dtype & MEMBER_DTYPE_MASK
    if code == MEMBER_F64:
        var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)
        for i in range(count):  # small-loop(one fit keyword's elements, once per check)
            values.append(src[unsafe_offset=i])
    elif code == MEMBER_I64:
        var src = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)
        for i in range(count):  # small-loop(one fit keyword's elements, once per check)
            values.append(Float64(src[unsafe_offset=i]))
    elif code == MEMBER_I32:
        var src = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)
        for i in range(count):  # small-loop(one fit keyword's elements, once per check)
            values.append(Float64(src[unsafe_offset=i]))
    else:
        var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)
        for i in range(count):  # small-loop(one fit keyword's elements, once per check)
            values.append(Float64(src[unsafe_offset=i]))
    return values^


def _field_shape(rank: Int, rows: Int, cols: Int, none: Bool) -> List[Int]:
    """A compared field's shape as Python's getattr answers it: a scalar (), a vector (n,), a matrix (r, c); None (an
    attribute the fit left unset) as an empty vector (0,)."""
    var dims = List[Int]()
    if none:
        dims.append(0)
    elif rank == 1:
        dims.append(rows * cols)
    elif rank >= 2:
        dims.append(rows)
        dims.append(cols)
    return dims^


def _check_fitted(a: _IntP, q: _IntP, handle: Int, head0: String) raises -> String:
    """THE FITTED-STATE CHECK (lane old-python-core r2 F7; bindings/mojolearn/_check_both.py:862-882, the old
    package's `_mojolearn_check_fit` of bindings/mojolearn/causal.py:376 and :667): a class whose answer IS its fit
    (the schema's "check_fit": SchemaEstimator.check_fit_method / _arguments / _fields) is checked by running that fit
    once on each side, each on an estimator of the same class and settings (this state, and its settings hand-over made
    by name in the other library, as the fit-both form), and comparing the named fitted fields, in their order, by THE
    ONE VERDICT BODY. `fit` is the tuple of the method's positional arguments (IPWEstimator.fit's (X, treatment, y[,
    p]), NearestNeighborMatch.estimate_att's (y, X, treatment)): X and y are its inputs, every other argument its
    number_list keyword (a C ARRAY value on the other side). Without fit nothing is compared: Python's reason. The
    rows are cut by max_rows as `_cap_rows` cuts them. Python's words and keys: method "fitted state", form
    "fit-both". CARE: a verification tool, once per check: one fit and one read of each field per side."""
    var entry = member_state_find(handle)
    var name = entry[].record.name.copy()
    var classes = MEMBER_CLASSES_LABELS if entry[].record.role == SCHEMA_ESTIMATOR_CLASSIFIER else 0
    ref e = schema_estimator_ref(entry[].record.index)[]
    ref m = e.methods[e.check_fit_method]
    var method_json = np_json_text(String(CHECK_FITTED_STATE))
    var head = head0 + ", \"method\": " + method_json + ", \"form\": \"fit-both\""
    if a[unsafe_offset=4] == 0:
        return head + ", \"reason\": " + np_json_text(name + " answers from its fit: pass fit=(the arguments of "
            + name + "." + m.name + ") and the fit runs on each side") + "}"
    # ---- the fit tuple (core/function_call.mojo's ARRAY LIST table: n, then per item address, cols, dtype, shape)
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=4])
    var items = Int(w[unsafe_offset=0])
    var n_args = len(e.check_fit_arguments)
    if items < 1 or items > n_args:
        var listed = String("")
        for k in range(n_args):  # small-loop(the fit method's positional arguments)
            listed += (", " if k > 0 else "") + e.check_fit_arguments[k]
        raise Error("TypeError: check: fit holds the arguments of " + name + "." + m.name + ": (" + listed
                    + "), got " + String(items) + " arrays")
    var at = List[Int]()
    var rows_of = List[Int]()
    var cols_of = List[Int]()
    var dtype_of = List[Int]()
    var rank_of = List[Int]()
    for i in range(items):  # small-loop(the fit's arguments, once per check)
        var block = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(w[unsafe_offset=4 + 4 * i]))
        var rank = Int(block[unsafe_offset=0])
        at.append(Int(w[unsafe_offset=1 + 4 * i]))
        rank_of.append(rank)
        rows_of.append(Int(block[unsafe_offset=1]) if rank >= 1 else 1)
        cols_of.append(Int(w[unsafe_offset=2 + 4 * i]) if rank >= 2 else 1)
        dtype_of.append(Int(w[unsafe_offset=3 + 4 * i]))
    # Python's `_cap_rows`: every argument with the first argument's row count cut to its first max_rows rows
    var given_rows = rows_of[0]
    var used = given_rows
    var reported = given_rows
    if q[unsafe_offset=9] != CHECK_NONE and q[unsafe_offset=9] != 0 and given_rows > q[unsafe_offset=9]:
        reported = q[unsafe_offset=9]
        used = q[unsafe_offset=9] if q[unsafe_offset=9] > 0 else max(given_rows + q[unsafe_offset=9], 0)  # Python's slice of a negative max_rows
    for i in range(items):  # small-loop(the fit's arguments, once per check)
        if rank_of[i] >= 1 and rows_of[i] == given_rows:
            rows_of[i] = used
    var fit_keys = ", \"fit_rows\": " + String(reported) + ", \"fit_rows_given\": " + String(given_rows)
    if reported > CHECK_FIT_BOTH_WARN_ROWS:
        fit_keys += ", \"warning\": " + np_json_text("fitting " + _thousands(reported) + " rows on the CPU as well; "
            + "this can take long. max_rows (--fit-rows) fits both sides on the first rows only")
    head += fit_keys
    # X and y are the method's inputs; every other argument its number_list keyword, as float64 values
    var x_at = -1
    var y_at = -1
    var keys = List[String]()
    var values = List[SchemaValue]()
    for i in range(items):  # small-loop(the fit's arguments, once per check)
        var arg = e.check_fit_arguments[i].copy()
        if arg == "X":
            x_at = i
        elif arg == "y":
            y_at = i
        else:
            values.append(SchemaValue(SCHEMA_VALUE_ARRAY, _doubles_of(at[i], rows_of[i] * cols_of[i], dtype_of[i]),
                                      cols_of[i] if rank_of[i] >= 2 else 0, List[String]()))
            keys.append(arg^)
    var xa = at[x_at] if x_at >= 0 else 0
    var xr = rows_of[x_at] if x_at >= 0 else 0
    var xc = cols_of[x_at] if x_at >= 0 else 1
    var xd = dtype_of[x_at] if x_at >= 0 else 0
    var ya = at[y_at] if y_at >= 0 else 0
    var yr = rows_of[y_at] if y_at >= 0 else 0
    var yc = cols_of[y_at] if y_at >= 0 else 1
    var yd = dtype_of[y_at] if y_at >= 0 else 0
    # ---- the other side's estimator: this state's settings hand-over, built before this side's fit
    var settings = List[UInt8]()
    try:
        settings = meta_settings_save(entry[].plan, entry[].record, entry[].state)
    except problem:
        return head + ", \"reason\": " + np_json_text(name + " cannot be built in the other library: "
            + String(problem)) + "}"
    var this_side = String("cpu") if MEMBER_ROUTE_COLUMN_HOST else String("gpu")
    var other_side = String("gpu") if MEMBER_ROUTE_COLUMN_HOST else String("cpu")
    var this_column = member_used_vendor_name(MEMBER_ROUTE_VENDOR) + " " + member_used_mode_name(MEMBER_ROUTE_MODE)
    var device = _DEVICE_DEFAULT
    for i in range(len(entry[].record.keys)):  # small-loop(the state's named values, once per check)
        if entry[].record.keys[i] == "device" and entry[].record.values[i].kind == SCHEMA_VALUE_TEXT:
            # a device named for this column is the other side's there (Python builds each side on its device)
            device = _DEVICE_CPU if other_side == "cpu" else _DEVICE_GPU
    # ---- this side: the fit (or the call that fits: estimate_att), then its fields (Python's run_side of
    # `_timed_fit_and_call`: the activity record spans both)
    var kept = List[ResultArray]()
    var here_held = List[List[UInt8]]()
    var here_view = RuntimeSide()
    activity_begin()
    var f0 = perf_counter_ns()
    var f1 = f0
    try:
        var call = MemberCall(entry[].plan.route, entry[].state)
        if xa != 0:
            call.x = MemberMatrix(xa, xr, xc, xd)
        if ya != 0:
            call.y = MemberMatrix(ya, yr, yc, yd)
            call.classes = classes
        call.flags = 0
        call.fit_output = 0
        if m.op == MEMBER_OP_FIT:
            member_state_fit(entry, call, 0, xr, xc, keys, values)
        else:
            if m.query >= 0:
                call.flags = MEMBER_FAMILY_QUERY
                call.block = m.query
            member_host_call_result(entry[].plan, entry[].record, m.op, call, keys, values, kept)
        f1 = perf_counter_ns()
        for k in range(len(e.check_fit_fields)):  # small-loop(the compared fields, once per check)
            var which = e.check_fit_fields[k]
            var attr = schema_attribute_read(entry[].plan, entry[].record, entry[].state, e, which)
            var size = 0 if attr.none else attr.bytes()
            var bytes = List[UInt8](length=max(size, 8), fill=0)
            if not attr.none:
                schema_attribute_copy(attr, Int(bytes.unsafe_ptr()), len(bytes), -1)
            here_held.append(bytes^)
            here_view.address.append(Int(here_held[k].unsafe_ptr()))
            here_view.dtype.append(MEMBER_F64 if attr.none else attr.dtype)
            here_view.shape.append(_field_shape(e.attributes[which].rank, attr.rows, attr.cols, attr.none))
    except problem:
        _ = activity_end()
        raise problem^
    var f2 = perf_counter_ns()
    var here_activity = runtime_activity_json(activity_end())
    _ = kept  # the fitting call's own outputs (estimate_att's att, stderr): not compared, the fields are
    var here_json = _side_json(this_side, _seconds(f1, f2), here_view, here_activity, package_version(),
                               member_used_mode_name(MEMBER_ROUTE_MODE), this_column, _seconds(f0, f1))
    # ---- the other library (the same opening, column and mode checks as the plain form)
    var path = cpu_library_path(_text_at(a[unsafe_offset=3], q[unsafe_offset=6]) if a[unsafe_offset=3] != 0 else String(""))
    if path.byte_length() == 0:
        _ = here_held
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return (head + ", \"reason\": " + np_json_text(String(CHECK_NO_GPU)) + ", \"gpu_side\": " + np_json_text(
                String(CHECK_NOT_APPLICABLE)) + ", \"fitted_here\": true, \"sides\": {\"cpu\": " + here_json + "}}")
        else:
            return head + ", \"reason\": " + np_json_text(String("the CPU column's library was not found: pass "
                + "library=<path of libmojolearn_core>, set MOJOLEARN_LIB_DIR to its directory, or keep it beside "
                + "this library")) + "}"
    var library = OwnedDLHandle(path, flags=2)
    var symbols: List[String] = ["mojolearn_model_load", "mojolearn_member_fit", "mojolearn_member_call_named",
                                 "mojolearn_result_free", "mojolearn_estimator_attribute", "mojolearn_member_free",
                                 "mojolearn_core_column", "mojolearn_core_last_error", "mojolearn_core_version"]
    for symbol in symbols:  # small-loop(nine symbols, once per check)
        if not library.check_symbol(symbol):
            return head + ", \"reason\": " + np_json_text(path + " is not a Mojolearn core library (no "
                + String(symbol) + ")") + "}"
    var words = List[Int](length=3, fill=0)
    _ = library.get_function[Int]("mojolearn_core_column")(Int(words.unsafe_ptr()), Int(words.unsafe_ptr()) + 8,
                                                         Int(words.unsafe_ptr()) + 16)
    var other_cpu = words[0] == _DEVICE_CPU
    var other_mode = words[2]
    _ = words
    if other_cpu == Bool(MEMBER_ROUTE_COLUMN_HOST):
        return head + ", \"reason\": " + np_json_text(path + " is the same column as this library (" + this_column
            + "); the check compares the GPU with the CPU: name the " + other_side + " column's library") + "}"
    if other_mode != 1:
        return head + ", \"refused\": \"fast\", \"reason\": " + np_json_text(path + " is a fast library, which makes "
            + "no promise about bits; the check runs in identical mode only") + "}"
    var version_len = List[Int](length=1, fill=0)
    _ = library.get_function[Int]("mojolearn_core_version")(0, 0, Int(version_len.unsafe_ptr()))
    var version_buf = List[UInt8](length=version_len[0] + 1, fill=0)
    _ = library.get_function[Int]("mojolearn_core_version")(Int(version_buf.unsafe_ptr()), version_len[0] + 1,
                                                          Int(version_len.unsafe_ptr()))
    _ = version_len^
    var other_version = unsafe_string_from_utf8_cstr(version_buf.unsafe_ptr())
    _ = version_buf
    var handles = List[Int](length=2, fill=0)  # the other library's (family, state)
    var hp = Int(handles.unsafe_ptr())
    if library.get_function[Int]("mojolearn_model_load")(Int(settings.unsafe_ptr()), len(settings), device, hp,
                                                         hp + 8) != 0:
        var why = library_last_error(library)
        _ = settings
        return head + ", \"reason\": " + np_json_text("the " + other_side + " library could not build " + name
            + " from its settings: " + why) + "}"
    _ = settings
    var family = handles[0]
    var state = handles[1]
    # the keywords as C values (MOJOLEARN_VALUE_ARRAY: integers[i] the count, numbers[i] the columns, tuples[i] the
    # elements), borrowed from `values` for the one call
    var key_bytes = List[List[UInt8]]()
    var key_ptrs = List[Int]()
    var kinds = List[Int64]()
    var numbers = List[Float64]()
    var integers = List[Int64]()
    var tuples = List[Int]()
    for k in range(len(keys)):  # small-loop(the fit's keywords, once per check)
        key_bytes.append(_c_text(keys[k]))
        key_ptrs.append(Int(key_bytes[k].unsafe_ptr()))
        kinds.append(Int64(_VALUE_ARRAY))
        numbers.append(Float64(values[k].cols))
        integers.append(Int64(len(values[k].numbers)))
        tuples.append(Int(values[k].numbers.unsafe_ptr()))
    var nk = len(keys)
    var kp = Int(key_ptrs.unsafe_ptr()) if nk > 0 else 0
    var kindp = Int(kinds.unsafe_ptr()) if nk > 0 else 0
    var nump = Int(numbers.unsafe_ptr()) if nk > 0 else 0
    var intp = Int(integers.unsafe_ptr()) if nk > 0 else 0
    var tupp = Int(tuples.unsafe_ptr()) if nk > 0 else 0
    var class_name = _c_text(name)
    var result = List[Int](length=1, fill=0)
    var there_held = List[List[UInt8]]()
    var there_view = RuntimeSide()
    var there_json = String("")
    var refused = String("")
    try:
        activity_begin()
        var u0 = perf_counter_ns()
        var rc = 0
        if m.op == MEMBER_OP_FIT:
            # the same fit on the other side: mojolearn_member_fit with the same lent arrays, rows and keywords
            rc = library.get_function[Int]("mojolearn_member_fit")(
                family, state, xa, xr, xc, xd, ya, yr if ya != 0 else 0, yc, yd, 0, 0, 0, classes if ya != 0 else 0,
                0, 0, 0, 0, 0, 0, nk, kp, kindp, nump, intp, 0, tupp)
        else:
            # the call that fits (estimate_att): mojolearn_member_call_named, its outputs in a RESULT freed below
            rc = library.get_function[Int]("mojolearn_member_call_named")(
                family, state, m.op, xa, xr, xc, xd, ya, yr if ya != 0 else 0, yc, yd, 0, 0, 0,
                nk, kp, kindp, nump, intp, 0, tupp, 0,
                0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, (m.query + 1) if m.query >= 0 else 0, 0, Int(result.unsafe_ptr()))
        var u1 = perf_counter_ns()
        if rc != 0:
            refused = library_last_error(library)
        else:
            var dims = List[Int](length=3, fill=0)  # rows, cols, dtype of one field
            var dp = Int(dims.unsafe_ptr())
            for k in range(len(e.check_fit_fields)):  # small-loop(the compared fields, once per check)
                var which = e.check_fit_fields[k]
                var field = _c_text(e.attributes[which].name)
                # the sizing call (dst NULL), then the copy as stored (dst_dtype -1), as this side's read
                if library.get_function[Int]("mojolearn_estimator_attribute")(
                        Int(class_name.unsafe_ptr()), state, Int(field.unsafe_ptr()), 0, 0, -1, dp, dp + 8,
                        dp + 16) != 0:
                    refused = library_last_error(library)
                    break
                var none = dims[2] == _DTYPE_NONE
                var size = 0 if none else dims[0] * dims[1] * member_dtype_bytes(dims[2])
                var bytes = List[UInt8](length=max(size, 8), fill=0)
                if not none:
                    if library.get_function[Int]("mojolearn_estimator_attribute")(
                            Int(class_name.unsafe_ptr()), state, Int(field.unsafe_ptr()), Int(bytes.unsafe_ptr()),
                            len(bytes), -1, dp, dp + 8, dp + 16) != 0:
                        refused = library_last_error(library)
                        break
                _ = field
                there_held.append(bytes^)
                there_view.address.append(Int(there_held[k].unsafe_ptr()))
                there_view.dtype.append(MEMBER_F64 if none else dims[2])
                there_view.shape.append(_field_shape(e.attributes[which].rank, dims[0], dims[1], none))
            _ = dims
        var u2 = perf_counter_ns()
        var there_activity = runtime_activity_json(activity_end())
        if refused.byte_length() == 0:
            there_json = _side_json(other_side, _seconds(u1, u2), there_view, there_activity, other_version,
                                    String("identical"), other_side + " identical (" + path + ")", _seconds(u0, u1))
    finally:
        if result[0] != 0:
            _ = library.get_function[Int]("mojolearn_result_free")(result[0])
        _ = library.get_function[Int]("mojolearn_member_free")(family, state)
    _ = handles
    _ = result
    _ = class_name
    _ = key_bytes
    _ = key_ptrs
    _ = kinds
    _ = numbers
    _ = integers
    _ = tuples
    _ = values  # the keywords' elements, read by both fits
    if refused.byte_length() > 0:
        _ = here_held
        return head + ", \"reason\": " + np_json_text("the " + other_side + " side refused: " + refused) + "}"
    var gpu_json = there_json if MEMBER_ROUTE_COLUMN_HOST else here_json
    var cpu_json = here_json if MEMBER_ROUTE_COLUMN_HOST else there_json
    var verdict = String("")
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        verdict = runtime_check_verdict_of(there_view, here_view)
    else:
        verdict = runtime_check_verdict_of(here_view, there_view)
    _ = here_held  # the views read these bytes up to here
    _ = there_held
    var out = String("{\"format\": ") + np_json_text(String(CHECK_FORMAT)) + ", \"ran\": true, \"estimator\": "
    out += np_json_text(name) + ", \"method\": " + method_json + ", \"form\": \"fit-both\"" + fit_keys
    out += ", \"fitted_here\": true"
    out += ", \"sides\": {\"gpu\": " + gpu_json + ", \"cpu\": " + cpu_json + "}, \"verdict\": " + verdict + "}"
    _ = library^
    return out^


def _c_text(text: String) -> List[UInt8]:
    """`text` as NUL-ended bytes (a C string the other library reads during one call)."""
    var bytes = List[UInt8](capacity=text.byte_length() + 1)
    var span = text.as_bytes()
    for i in range(len(span)):  # small-loop(the bytes of one name, once per check)
        bytes.append(span[i])
    bytes.append(UInt8(0))
    return bytes^


def _result_view(r: ResultArray) -> RuntimeSide:
    """One ResultArray as a side's output (its bytes in place; rank 3 .. 8 by its extents)."""
    var view = RuntimeSide()
    view.address.append(Int(r.data.unsafe_ptr()))
    view.dtype.append(r.dtype)
    if len(r.shape) > 0:
        view.shape.append(r.shape.copy())
    elif r.rank == 0:
        view.shape.append(List[Int]())
    elif r.rank == 1:
        view.shape.append([r.rows])
    else:
        view.shape.append([r.rows, r.cols])
    return view^


def _check_admit(a: _IntP, q: _IntP, handle: Int, op: Int, query: Int, array_name: String, head: String,
                 name: String, method_json: String, form: String) raises -> String:
    """THE CHECK OF AN ADMIT METHOD (leftovers2, 2026-12-07; FOLLOWUPS misc-b2 / lm3c "CausalLM.check"): X is the
    method's one array (CausalLM.forward's ids), lent as given (its dtype word, rank q[4]); this side answers through
    the core's admit call (`member_host_call`: the member writes its outputs into the RESULT list), the other side
    through its library's mojolearn_member_call_named (the same array block, n_dst 0, the outputs in a RESULT read
    back with mojolearn_result_shape / _get). The state goes over as its hand-over (`meta_handover_save_into`: a class
    whose fit is its construction, CausalLM.load, is its settings, so the other library loads the model from its
    SOURCE PATH on its own device; a CausalLM built from a plan and weights has no source and is refused in words).
    The first output of each side is compared by THE ONE VERDICT BODY. Once per check: one call per side."""
    var entry = member_state_find(handle)
    ref record = entry[].record
    # (lane audit-move-a) refused by what the hand-over needs, its SOURCE PATH, never by the class name alone: a state
    # CausalLM.load made may carry the name of the class it constructs, and the old test then refused every model
    var has_path = False
    for k in range(len(record.keys)):  # small-loop(the state's named values, once per check)
        has_path = has_path or record.keys[k] == "path"
    if not has_path and record.name == "CausalLM":  # (lane w540-p4: the retired layer-placed causal LM class is CausalLM's devices now)
        return head + ", \"reason\": " + np_json_text(name + " was built from a plan and its weights, which the "
            + "other library cannot read: check hands a model over by its source path; load it with "
            + record.name + ".load(path)") + "}"
    var rows = q[unsafe_offset=1]
    var rank = q[unsafe_offset=4]
    var cols = q[unsafe_offset=2] if rank >= 2 else 1
    var x_dtype = q[unsafe_offset=3]
    # the one array, lent as given (no copy): its address, rank, extents and dtype, in the C array-block form
    var ptrs: List[Int] = [a[unsafe_offset=1]]
    var dims = List[Int64]()
    dims.append(Int64(rows))
    if rank >= 2:
        dims.append(Int64(cols))
    var shapes: List[Int] = [Int(dims.unsafe_ptr())]
    var ranks: List[Int64] = [Int64(len(dims))]
    var dtypes: List[Int64] = [Int64(x_dtype)]
    var key = _c_text(array_name)
    var keys: List[Int] = [Int(key.unsafe_ptr())]
    # ---- this side
    var this_side = String("cpu") if MEMBER_ROUTE_COLUMN_HOST else String("gpu")
    var other_side = String("gpu") if MEMBER_ROUTE_COLUMN_HOST else String("cpu")
    var this_column = member_used_vendor_name(MEMBER_ROUTE_VENDOR) + " " + member_used_mode_name(MEMBER_ROUTE_MODE)
    var kept = List[ResultArray]()
    activity_begin()
    var t0 = perf_counter_ns()
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.arrays = Int(ptrs.unsafe_ptr())
    call.array_count = 1
    call.array_ranks = Int(ranks.unsafe_ptr())
    call.array_shapes = Int(shapes.unsafe_ptr())
    call.array_dtypes = Int(dtypes.unsafe_ptr())
    call.array_keys = 0
    call.dst_count = 0
    call.flags = MEMBER_FAMILY_QUERY
    call.block = query
    try:
        member_host_call(entry[].plan, record, op, call, List[String](), List[SchemaValue](), MemberMatrix(), kept)
    except problem:
        _ = activity_end()
        raise problem^
    var t1 = perf_counter_ns()
    var here_activity = runtime_activity_json(activity_end())
    if len(kept) == 0:
        return head + ", \"reason\": " + np_json_text(name + " answered no array to compare") + "}"
    var out_name = kept[0].name.copy()
    var here_view = _result_view(kept[0])
    var here_json = _side_json(this_side, _seconds(t0, t1), here_view, here_activity, package_version(),
                               member_used_mode_name(MEMBER_ROUTE_MODE), this_column, String(""))
    # ---- the other library (the same opening, column and mode checks as the plain form)
    var path = cpu_library_path(_text_at(a[unsafe_offset=3], q[unsafe_offset=6]) if a[unsafe_offset=3] != 0 else String(""))
    if path.byte_length() == 0:
        _ = kept
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return (head + ", \"reason\": " + np_json_text(String(CHECK_NO_GPU)) + ", \"gpu_side\": " + np_json_text(
                String(CHECK_NOT_APPLICABLE)) + ", \"fitted_here\": false, \"sides\": {\"cpu\": " + here_json + "}}")
        else:
            return head + ", \"reason\": " + np_json_text(String("the CPU column's library was not found: pass "
                + "library=<path of libmojolearn_core>, set MOJOLEARN_LIB_DIR to its directory, or keep it beside "
                + "this library")) + "}"
    var library = OwnedDLHandle(path, flags=2)
    var symbols: List[String] = ["mojolearn_model_load", "mojolearn_member_call_named", "mojolearn_result_shape",
                                 "mojolearn_result_get", "mojolearn_result_free", "mojolearn_member_free",
                                 "mojolearn_core_column", "mojolearn_core_last_error", "mojolearn_core_version"]
    for symbol in symbols:  # small-loop(nine symbols, once per check)
        if not library.check_symbol(symbol):
            return head + ", \"reason\": " + np_json_text(path + " is not a Mojolearn core library (no "
                + String(symbol) + ")") + "}"
    var words = List[Int](length=3, fill=0)
    _ = library.get_function[Int]("mojolearn_core_column")(Int(words.unsafe_ptr()), Int(words.unsafe_ptr()) + 8,
                                                         Int(words.unsafe_ptr()) + 16)
    var other_cpu = words[0] == _DEVICE_CPU
    var other_mode = words[2]
    _ = words
    if other_cpu == Bool(MEMBER_ROUTE_COLUMN_HOST):
        return head + ", \"reason\": " + np_json_text(path + " is the same column as this library (" + this_column
            + "); the check compares the GPU with the CPU: name the " + other_side + " column's library") + "}"
    if other_mode != 1:
        return head + ", \"refused\": \"fast\", \"reason\": " + np_json_text(path + " is a fast library, which makes "
            + "no promise about bits; the check runs in identical mode only") + "}"
    var version_len = List[Int](length=1, fill=0)
    _ = library.get_function[Int]("mojolearn_core_version")(0, 0, Int(version_len.unsafe_ptr()))
    var version_buf = List[UInt8](length=version_len[0] + 1, fill=0)
    _ = library.get_function[Int]("mojolearn_core_version")(Int(version_buf.unsafe_ptr()), version_len[0] + 1,
                                                          Int(version_len.unsafe_ptr()))
    _ = version_len^
    var other_version = unsafe_string_from_utf8_cstr(version_buf.unsafe_ptr())
    _ = version_buf
    var n = meta_handover_save_into(entry[].plan, entry[].record, entry[].state, 0, 0)
    var model = List[UInt8](length=max(n, 1), fill=0)
    _ = meta_handover_save_into(entry[].plan, entry[].record, entry[].state, Int(model.unsafe_ptr()), n)
    var handles = List[Int](length=2, fill=0)
    var hp = Int(handles.unsafe_ptr())
    # the device of the other side's column (a device named for this column is the other side's there)
    var device = _DEVICE_CPU if other_side == "cpu" else _DEVICE_GPU
    if library.get_function[Int]("mojolearn_model_load")(Int(model.unsafe_ptr()), n, device, hp, hp + 8) != 0:
        var why = library_last_error(library)
        _ = model
        return head + ", \"reason\": " + np_json_text("the " + other_side + " library could not load this model: "
            + why) + "}"
    _ = model
    var family = handles[0]
    var state = handles[1]
    var refused = String("")
    var there = List[UInt8]()
    var there_view = RuntimeSide()
    var there_json = String("")
    var result = List[Int](length=1, fill=0)
    var out_key = _c_text(out_name)
    try:
        activity_begin()
        var u0 = perf_counter_ns()
        var rc = library.get_function[Int]("mojolearn_member_call_named")(
            family, state, op, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
            1, Int(keys.unsafe_ptr()), Int(ptrs.unsafe_ptr()), Int(ranks.unsafe_ptr()), Int(shapes.unsafe_ptr()),
            Int(dtypes.unsafe_ptr()),
            0, 0, 0, 0, 0, query + 1, 0, Int(result.unsafe_ptr()))
        var u1 = perf_counter_ns()
        var there_activity = runtime_activity_json(activity_end())
        if rc != 0:
            refused = library_last_error(library)
        elif result[0] == 0:
            refused = String("it answered no RESULT")
        else:
            var extents = List[Int64](length=9, fill=0)
            if library.get_function[Int]("mojolearn_result_shape")(result[0], Int(out_key.unsafe_ptr()),
                                                                  Int(extents.unsafe_ptr()) + 64,
                                                                  Int(extents.unsafe_ptr())) != 0:
                refused = library_last_error(library)
            else:
                var out_rank = Int(extents[8])
                var dims_there = List[Int]()
                var count = 1
                for k in range(out_rank):  # small-loop(the output's extents: at most eight)
                    dims_there.append(Int(extents[k]))
                    count *= Int(extents[k])
                var o_dtype = kept[0].dtype
                there = List[UInt8](length=max(count * member_dtype_bytes(o_dtype), 8), fill=0)
                var got = List[Int](length=3, fill=0)
                var gp = Int(got.unsafe_ptr())
                if library.get_function[Int]("mojolearn_result_get")(result[0], Int(out_key.unsafe_ptr()),
                                                                    Int(there.unsafe_ptr()), len(there), o_dtype,
                                                                    gp, gp + 8, gp + 16) != 0:
                    refused = library_last_error(library)
                else:
                    there_view.address.append(Int(there.unsafe_ptr()))
                    there_view.dtype.append(o_dtype)
                    there_view.shape.append(dims_there^)
                    there_json = _side_json(other_side, _seconds(u0, u1), there_view, there_activity, other_version,
                                            String("identical"), other_side + " identical (" + path + ")", String(""))
                _ = got
            _ = extents
    finally:
        if result[0] != 0:
            _ = library.get_function[Int]("mojolearn_result_free")(result[0])
        _ = library.get_function[Int]("mojolearn_member_free")(family, state)
    _ = handles
    _ = out_key
    _ = key
    _ = keys
    _ = ptrs
    _ = dims
    _ = shapes
    _ = ranks
    _ = dtypes
    if refused.byte_length() > 0:
        _ = kept
        return head + ", \"reason\": " + np_json_text("the " + other_side + " side refused: " + refused) + "}"
    var gpu_json = there_json if MEMBER_ROUTE_COLUMN_HOST else here_json
    var cpu_json = here_json if MEMBER_ROUTE_COLUMN_HOST else there_json
    var verdict = String("")
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        verdict = runtime_check_verdict_of(there_view, here_view)
    else:
        verdict = runtime_check_verdict_of(here_view, there_view)
    _ = kept  # the views read these bytes up to here
    _ = there
    var out = String("{\"format\": ") + np_json_text(String(CHECK_FORMAT)) + ", \"ran\": true, \"estimator\": "
    out += np_json_text(name) + ", \"method\": " + method_json + ", \"form\": " + np_json_text(form)
    out += ", \"fitted_here\": false"
    out += ", \"sides\": {\"gpu\": " + gpu_json + ", \"cpu\": " + cpu_json + "}, \"verdict\": " + verdict + "}"
    _ = library^
    return out^


def check_result_object_text(class_name: String, given_method: Bool, method: String) -> String:
    """THE CHECK OF A RESULT OBJECT (lane core-admission, NOT_IN_CORE row 23; python_capi `_Record.check`, moved: one
    answer for every adapter, none made up in an adapter). The old package's result objects (OptimizeResult, QPResult,
    QPInfo, OverlapResult: bindings/mojolearn/_mode.py CheckMixin.check -> _check_both.py `check_estimator`) answer
    from no fitted model and have none of predict, transform or forward, so nothing is compared: the answer is that
    check's report with "ran" false and its reason, in Python's words and key order (json.dumps' ", " / ": "). Once
    per check; no computation."""
    var reason = String("")
    if given_method:
        reason = class_name + " has no method " + py_str_repr(method)
    else:
        reason = class_name + " has none of predict, transform, forward; name the method to check"
    var out = String("{\"format\": ") + np_json_text(String(CHECK_FORMAT)) + ", \"ran\": false, \"estimator\": "
    out += np_json_text(class_name) + ", \"method\": " + (np_json_text(method) if given_method else String("null"))
    out += ", \"form\": \"fitted-model\", \"reason\": " + np_json_text(reason) + "}"
    return out^


def check_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != CHECK_ADDRESSES or np != CHECK_INTS or nf != CHECK_FLOATS or not aa or not pp or not result):
            raise Error("RuntimeError: check entry: the request layout differs")
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        if operation != CHECK_OP_CHECK:
            raise Error("RuntimeError: unknown check operation " + String(operation))
        if q[unsafe_offset=1] > 0 and not a[unsafe_offset=1]:
            raise Error("RuntimeError: check entry: X is not lent")
        var text: String
        if q[unsafe_offset=10] == CHECK_FORM_RESULT_OBJECT:
            text = check_result_object_text(_text_at(a[unsafe_offset=3], q[unsafe_offset=6]), a[unsafe_offset=2] != 0, _text_at(a[unsafe_offset=2], q[unsafe_offset=5]))
        elif q[unsafe_offset=7] == 0:
            # lane wire6 (genfix3 G3-4): check(None, X): the old package answered the ran-false report of a "NoneType"
            # (no method to call on None), never a refusal of the missing state
            text = check_result_object_text(String("NoneType"), a[unsafe_offset=2] != 0, _text_at(a[unsafe_offset=2], q[unsafe_offset=5]))
        else:
            text = _check(a, q)
        var bytes = text.as_bytes()
        var length = len(bytes)
        if not a[unsafe_offset=0] or q[unsafe_offset=0] < length:
            raise Error("RuntimeError: check entry: the answer has " + String(length) + " bytes, the buffer holds "
                + String(q[unsafe_offset=0]))
        var dst = _U8P(unsafe_from_address=a[unsafe_offset=0])
        var src = _U8P(unsafe_from_address=Int(bytes.unsafe_ptr()))
        unsafe_memcpy(dest=dst, src=src, count=length)
        _ = bytes
        _ = text
        _IntP(unsafe_from_address=result)[] = length
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
