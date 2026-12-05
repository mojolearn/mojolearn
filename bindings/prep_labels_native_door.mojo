# SPDX-License-Identifier: Apache-2.0
# The native owner of LabelEncoder, LabelBinarizer and MultiLabelBinarizer
# (dispatched by bindings/prep_owner_native.mojo). Each public fit,
# fit_transform, transform and inverse_transform is one call here, which
# builds the x_prep programs the Python `_Prog` built (the same stages,
# operands and allocation order, so the same bits): a numeric label buffer
# crosses as its raw words (`_label_buffer`: lab_load, the device sort and a
# chunked run scan, or the small-integer presence route when the binding
# exports x_prep_label_present), str labels take the native str-label lookup,
# other Python label objects the explicit label input step. The fitted
# attributes keep the names, types and dtypes the Python set (`_classes`,
# `_cats`, `classes_`, `y_type_`, `numeric_mode_`, `_given`) and the refusals
# keep their classes and wording.
#
# Door split (lane dw-prep-encode, 2026-11-21): every program is UNPACK here
# (the fields, the route's image and capabilities, the caller's labels: a
# buffer becomes an owner of the door's `EncProg`, list labels become float
# words or codes through the label table and the typed forms), RUN in
# bindings/prep_labels_prog_run.mojo (typed requests, the stages on the typed
# `EncProgram`, no Python object) and the typed run, then PACK here (arena
# words to the result). No builder reads a field while it stages. The
# list-route fit of numeric labels runs the Prep member kind 18's category
# fit over the label words read in place (`_fit_label_words`).
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from bindings.native_array_storage_door import native_array_zeros, native_array_empty, native_array_from_bytes, native_array_unfilled
from bindings.py_balanced import py_call, py_type, py_get, py_fields, py_setitem, py_contains, py_setattr
from bindings.optimizer_public_words_unpack import stash_python_error
from bindings.classical_arrays_door import classical_address, classical_wrap_array
from bindings.classical_labels_door import (
    labels_address, labels_label_kind, labels_cast,
    labels_reduce_stat, _numeric_label_view, _flatten_labels, _sorted_classes)
from bindings.admitted_input_unpack import admitted_array, admitted_vector, admit_c_view, admitted_dtype
from bindings.scaler_lifecycle_native_door import scaler_entries
from bindings.prep_entry_cache_unpack import prep_entry_word
from bindings.prep_owner_route_unpack import prep_context_numeric_mode_used
from bindings.x_prep_native_owner_door import xprep_values, xprep_address
from bindings.prep_encode_native_door import (
    EncProg, NONE, _take1, _word, _iword, _default_mode)
from bindings.prep_encode_words_unpack import enc_caps, _truth
from bindings.prep_encode_prog_run import OUT_MARK
from bindings.prep_labels_prog_run import (
    LabelWords, LabelCats, LabelCodes, LabelUnbinarize, LAB_CODES_BUFFER, LAB_CODES_WORDS, LAB_CODES_LOOKUP,
    LAB_Y_MULTILABEL, LAB_Y_MULTICLASS, LAB_Y_BINARY,
    lab_fit_stage, lab_indicator_stage,
    lab_binarize_buffer_stage, lab_binarize_codes_stage, lab_unbinarize_stage, lab_row_ones_stage,
    lab_scatter_ones_stage)
from bindings.x_prep_native_owner_run import XprepCaps
from bindings.scaler_door_unpack import _input
from bindings.str_labels_native_door import str_lookup, _read, str_unique_into, str_codes_into
from bindings.str_labels_native_run import StrTable, str_classes
from bindings.boundary_read_door import text_buffer_view, read_text_rows_into, pack_ucs4_str, admitted_buffer_view
from core.boundary_layout import BOUNDARY_KIND_UCS4, BOUNDARY_KIND_UINT, gather_i64
from bindings.classical_pandas_door import classical_admit_value
from bindings.label_admission_native_unpack import LabelTypeKinds
from bindings.user_objects_native_door import _Env, _f32_exact, _indicator, _new_list, _list_put
from bindings.py_cpython_table import cpython_table
from bindings.p3_labels_metrics_native_door import p3_item, p3_type_word, p3_dict_codes, p3_decode_list
from core.label_words_impl import label_codes_i32_to_f64
from bindings.prep_keys_unpack import (
    prep_keys,
    PREP_OPN_FIT, PREP_OPN_FIT_TRANSFORM, PREP_OPN_INVERSE_TRANSFORM, PREP_OPN_TRANSFORM,
)
from bindings.py_balanced import py_item
from bindings.py_scalars import builtin_types
# Lane pyout-w6-L6e: LabelEncoder on the Prep member kind 18 (the section "LabelEncoder on the Prep member").
from std.memory import unsafe_memcpy
from std.python._cpython import GILReleased
from bindings.member_owner_unpack import MemberOwner
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import (
    member_held_object_keep, member_held_view_identify, member_held_object_view, member_held_key,
    member_held_route_plan, member_route_keep, member_route_plan,
)
from bindings.member_view_array_pack import member_view_array
from bindings.x_prep_native_owner_door import xprep_storage, _scope_word
from bindings.member_scope_door import member_pin_take, member_pin_return
from core.prep_x_record import PREP_ROUTE_RANGES
from bindings.x_prep_native_owner_run import xprep_r3
from bindings.prep_encode_cats_unpack import _fast_unique, _cls2_cat
from bindings.prep_encode_cats_run import CAT_FIT_UNIQUE, CAT_FIT_SCAN, CAT_FIT_PACK_SORT, CAT_FIT_PACK_PRESENT
from providers.python.member_held_field_unpack import held_field_address
from providers.python.member_prep_route_unpack import prep_route_admit, prep_member_resolve
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_new, member_free,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_DST_ARENA, MEMBER_BLOCK_SCALARS, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_IMPORT_DONE,
    MEMBER_SCOPE_NONE, member_pin_settle, member_y_pin_settle,
)
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_member import (
    PREP_KIND_LABEL, PREP_LABEL_PARAM_COUNT, PREP_LABEL_PRESENT, PREP_LABEL_INTS, PREP_LABEL_WORDS, PREP_LABEL_TEXT,
    PREP_LABEL_OBJECT, PREP_LABEL_TABLE_LAYOUT, PREP_BLOCK_CENTER, PREP_BLOCK_SCALE, PREP_BLOCK_EXTRA, PREP_BLOCK_ANCHOR,
    prep_label_fit_layout, prep_label_transform_layout, prep_label_inverse_layout, prep_label_list_layout,
    PREP_LABEL_BINARIZE, PREP_LABEL_INDICATOR, PREP_LABEL_CODES, PREP_LABEL_UNBINARIZE, PREP_LABEL_GATHER,
    prep_label_binarize_layout, prep_label_unbinarize_layout, PREP_LABEL_ROWS, PREP_LABEL_SCATTER,
    prep_label_mlb_layout,
)
from providers.python.prep_binarizer_public_door import prep_record_x

comptime F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime I64P = MutPointer[Int64, MutUntrackedOrigin]

# The stage codes and the presence route's table size are the typed
# builders' (bindings/prep_labels_prog_run.mojo).
# A label buffer of more int32 words takes the label input step.
comptime LABEL_WORDS_MAX = 1073741824
# `_take_words`: a mapped program output of at least this many words is
# returned as a view of the mapping, a smaller one is copied (0.8.55's
# _VIEW_MIN_WORDS = 2^20: a view retains the whole arena mapping, so a small
# result never pins a large arena). The arena is a lazily mapped anonymous
# mapping and the inputs of 2^20+ words go up direct from the caller's buffer
# (never touching it), so the pages a view retains are mostly the downloaded
# output itself.
# TOMBSTONE: MOJOLEARN_PREP_FAST_TAKE_VIEW_ALL (NOISE: views from 16384 words, 12 cells median 1.00, 0.92..1.04; A/B nvc-ab-20261124T095727Z-92fd9f NVIDIA L40S) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at ba83d4655f.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_PREP_FAST_TAKE_VIEW_ALL.ab-outcome-2.patch; record in docs/TOMBSTONES.md.
comptime TAKE_VIEW_MIN_WORDS = 1048576

comptime MULTILABEL = "multilabel-indicator"
comptime REFUSE_MULTIOUTPUT = "mojolearn: Multioutput target data is not supported with label binarization"
comptime UNSEEN = "mojolearn: y contains previously unseen labels"


# ---------------------------------------------------------------- shared
def _builtins() raises -> PythonObject:
    return native_loaded_module("builtins")


def _raise_python(cls: PythonObject, message: String) raises:
    # A Python exception of exactly `cls` (OverflowError, IndexError), which
    # the door restores as it is.
    var text = message
    ref cpy = Python().cpython()
    cpy.PyErr_SetString(cls._obj_ptr, text.as_c_string_slice().unsafe_ptr().as_unsafe_any_origin())
    var failure = stash_python_error()
    raise failure^


def _check_fitted(fields: PythonObject, name: String) raises:
    var nk = prep_keys()
    # `_check_fitted`: hasattr(self, "_classes").
    if not py_contains(fields, nk[].k__classes):
        raise Error("RuntimeError: mojolearn: this " + name + " instance is not fitted yet")


def _text(value: PythonObject) raises -> String:
    return String(py_call(_builtins().str, value))


def _out(context: PythonObject) raises -> PythonObject:
    var nk = prep_keys()
    return py_item(context, nk[].k_output_context)


def _take_words(ran: PythonObject, offset: Int, count: Int, shape: PythonObject, code: String, typestr: String,
                width: Int, context: PythonObject) raises -> PythonObject:
    """`_Prog.get_i32(off, shape)` (code "i", 4-byte words) and `_class_words`
    (code "q" / "d", 8-byte words): a copy of the program's words at
    `offset` (the output region at OUT_MARK) as an Array of `typestr`."""
    var nk = prep_keys()
    if count == 0:
        return classical_wrap_array(native_array_empty(code), shape, typestr, "C", _out(context))
    var b = _builtins()
    var store = ran[0][0]
    var start = offset
    if offset == OUT_MARK:
        store = ran[1][0]
        start = 0
    var words = count * width // 4
    var part = py_call(b.memoryview, store)[py_call(b.slice, start, start + words)]
    # TOMBSTONE: MOJOLEARN_XPREP_R3_OFF=view (label owner door; LOSER: the copy 1.24-1.67x slower on 6 of 8 binarizer cells, NV L40S 2026-11-18) deleted 2026-11-18 by lane/fx-verdicts; code recoverable at 0c65d61fed.
    # Restore: git apply experiments/removed/MOJOLEARN_XPREP_R3_OFF-view-labels.patch; record in docs/TOMBSTONES.md.
    if py_type(store) is b.memoryview and words >= TAKE_VIEW_MIN_WORDS:
        # fb-metrics (2026-11-17; full board d95f805cce vs 0.8.55: LabelBinarizer
        # and MultiLabelBinarizer fit/transform 1.6-2.2x): a large mapped
        # output is returned as a view that retains its slice and mapping, as
        # 0.8.55's _Prog._take and the encoder owner's xprep_take
        # (bindings/x_prep_native_owner_door.mojo) do, not copied word by
        # word into a fresh store (a full n x K copy and its first touch per
        # call). Same bytes. VERDICT 2026-11-18 (A/B ab2, owed row
        # xprep-r3-off-view-binarizers, NVIDIA L40S host c6dd9ebea3e3, wheel
        # d652a4b0a1, base and arm back to back, one run per arm): the copy
        # (MOJOLEARN_XPREP_R3_OFF=view) was slower on every cell, arm/base
        # geomean 1.40: label-binarizer taxi fit 815 -> 1362 ms (1.67), infer
        # 78.3 -> 129 (1.65), istella fit 56.3 -> 92.4 (1.64), istella infer
        # 1.06; multilabel-binarizer taxi fit 430 -> 665 (1.55), infer 38.7 ->
        # 59.0 (1.53), istella fit 220 -> 274 (1.24), istella infer 1.07.
        # Digests and quality equal on all 8 cells. The view is the one form
        # here and the switch read is gone (one getenv per take); the
        # encoder owner's `view` choice (xprep_take) was not on these rows
        # and stays. Limits: NVIDIA only (AGENTS.md part 8).
        var typed = py_call(py_call(part.cast, "B").cast, code)
        var ndim = Int(py=py_call(b.len, shape))
        var result = py_call(b.object.__new__, py_item(context, nk[].k_array_class))
        py_setattr(result, "_store", PythonObject(None))
        py_setattr(result, "_base", store)
        py_setattr(result, "_pin", PythonObject(None))
        py_setattr(result, "_mv", typed)
        py_setattr(result, "_addr", PythonObject(xprep_address(typed)))
        py_setattr(result, "_readonly", PythonObject(False))
        py_setattr(result, "shape", shape)
        py_setattr(result, "dtype", PythonObject(typestr))
        py_setattr(result, "ndim", PythonObject(ndim))
        py_setattr(result, "size", PythonObject(count))
        py_setattr(result, "nbytes", PythonObject(count * width))
        py_setattr(result, "itemsize", PythonObject(width))
        py_setattr(result, "strides", Python.tuple(width) if ndim == 1 else Python.tuple(Int(py=shape[1]) * width, width))
        py_setattr(result, "order", PythonObject("C"))
        return result
    var data = native_array_from_bytes(code, py_call(part.cast, "B"))
    return classical_wrap_array(data, shape, typestr, "C", _out(context))


def _take_i32(ran: PythonObject, offset: Int, rows: Int, cols: Int, context: PythonObject) raises -> PythonObject:
    # `_Prog.get_i32(off, rows)` (cols < 0) or `get_i32(off, (rows, cols))`.
    if cols < 0:
        return _take_words(ran, offset, rows, Python.tuple(rows), "i", "<i4", 4, context)
    return _take_words(ran, offset, rows * cols, Python.tuple(rows, cols), "i", "<i4", 4, context)


def _classes_array(classes: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_classes_array`: int classes an int64 Array, real classes a float64
    Array (`Array.from_list`), anything else a list."""
    var b = _builtins()
    var kind = labels_label_kind(classes, context)
    var k = len(classes)
    if kind == "int":
        var out = admitted_vector(k, "<i8", _out(context))
        var dest = I64P(unsafe_from_address=labels_address(out))
        _ = out  # keep the Python object alive through the native call above
        for i in range(k):  # driver-loop: over the distinct classes
            dest[i] = Int64(Int(py=py_call(b.int, classes[i])))
            _ = out  # keep the Python object alive through the native call above
        return out
    if kind == "float":
        var out = admitted_vector(k, "<f8", _out(context))
        var dest = F64P(unsafe_from_address=labels_address(out))
        _ = out  # keep the Python object alive through the native call above
        for i in range(k):  # driver-loop: over the distinct classes
            dest[i] = Float64(py=py_call(b.float, classes[i]))
            _ = out  # keep the Python object alive through the native call above
        return out
    return py_call(b.list, classes)


def _range_classes(k: Int) raises -> PythonObject:
    # list(range(k)): a multilabel indicator's column indices.
    var out = Python.list()
    for j in range(k):  # driver-loop: over the indicator's columns
        _ = py_call(out.append, PythonObject(j))
    return out


# ---------------------------------------------------------------- label buffers
@fieldwise_init
struct LabelBuf(Copyable, Movable):
    """`_LabelBuf`: a numeric label vector (its bytes read as `nw` raw int32
    words: the caller's admitted view, or the flat MultiLabelBinarizer words),
    its lab_load kind, its label count, its word count and whether it is a
    float dtype."""
    var kind: Int
    var words: PythonObject
    var n: Int
    var nw: Int
    var is_float: Bool


def _lab_spec(typestr: String) -> Tuple[Int, Int]:
    # `_LABEL_KIND`: (lab_load kind, words per label), or (-1, 0).
    if typestr == "<f4":
        return (0, 1)
    if typestr == "<i4":
        return (1, 1)
    if typestr == "<u4":
        return (2, 1)
    if typestr == "<i8":
        return (3, 2)
    if typestr == "<f8":
        return (4, 2)
    return (-1, 0)


def _label_buffer(y: PythonObject, context: PythonObject) raises -> Optional[LabelBuf]:
    """`_label_buffer(y)`: a numeric label vector (a buffer exporter or an
    Array, not a list, str, bool or pandas object) of a lab_load dtype as its
    raw int32 words, or None (the label input step)."""
    var bool_source = False
    var found = _numeric_label_view(y, context, bool_source)
    if not found or bool_source:
        return None
    var view = found.value()
    var spec = _lab_spec(admitted_dtype(view, context))
    var n = Int(py=view.size)
    if spec[0] < 0 or n == 0:
        return None
    var nw = n * spec[1]
    if nw > LABEL_WORDS_MAX:
        return None
    # fb12-rows (2026-11-17): the admitted C-order view itself is the input
    # record (its bytes read as nw int32 words), as 0.8.55's `_label_buffer`
    # (a no-copy int32 view of the label buffer). The x_prep run reads a host
    # record's extent from the record's word count (nw), not `view.size`
    # (bindings/x_prep_native_owner_door.mojo `xprep_run_records`), so an
    # 8-byte view is safe. Was: a fresh nw-word store and a memcpy of the
    # labels per fit, transform and inverse call.
    return LabelBuf(spec[0], view, n, nw, spec[0] == 0 or spec[0] == 4)


# Lane L6f: the door's own label programs and their helpers are deleted with their last callers (the three label
# classes run on the Prep member kind 18): `_own_labels`, `_no_cats`, `_own_cats`, `LabelFit`, `_label_classes_of`,
# `_fit_array`, `_label_fit_run`, `_label_fit_device`, `_label_classes`, `_list_codes`, `_text_codes`, `_set_fit`,
# `_fit_labels`, `_text_fit` (whole-repo rg: no other caller; recoverable at 774fab9e82).


def _label_present_enabled(mode: PythonObject, entries: PythonObject) raises -> Bool:
    # `_label_present_enabled`: the binding's x_prep_label_present export is the switch.
    var m = String(mode)
    if m != "fast" and m != "identical":
        return False
    return prep_entry_word(entries, "x_prep_label_present") != 0  # read once per binding


# ---------------------------------------------------------------- the label input step
def _numeric_label_words(values: PythonObject, mut words: List[Float64], mut all_ints: Bool,
                         count_ints: Bool, context: PythonObject) raises -> Bool:
    """`_numeric_labels` (user_objects f32_exact) in one pass that keeps the
    words: True when every label is a real number, not a bool, that float32
    holds exactly and none is NaN, with `words` the labels' float values
    (what float(v) returns, the value the codes are looked up by). With
    `count_ints`, `all_ints` tells whether every label is integral. This
    replaces the Python float list f32_exact built and the one or two further
    walks over the labels that read it back."""
    var nk = prep_keys()
    var env = _Env()
    var integral = py_item(context, nk[].k_labels_integral_type) if count_ints else PythonObject(None)
    # Exact int and float labels (the common case) are read by type pointer
    # and PyFloat_AsDouble (the same double float(v) returns, the same
    # OverflowError for an int too large); an exact int is integral, an
    # exact float is not. Other classes keep the ABC checks (p3-prep).
    var int_type = env.b.int
    var float_type = env.b.float
    all_ints = count_ints
    var n = len(values)
    words.reserve(n)
    # Lane p2-labels-lists-arrays: an exact list or tuple is read borrowed
    # from its C storage and an exact int / float converted by
    # PyFloat_AsDouble (no subscript, no PythonObject per label).
    var exact = py_type(values) is env.b.list or py_type(values) is env.b.tuple
    var is_tuple = py_type(values) is env.b.tuple
    var int_word = Int(int_type._obj_ptr)
    var float_word = Int(float_type._obj_ptr)
    ref cpy = Python().cpython()
    var t = cpython_table()
    # One pass over the caller's label objects (Python objects a kernel file
    # cannot read): main's recorded input-step debt
    # (tools/hooks/compute_in_shells_baseline.txt), its body made native
    # for exact int / float labels by lane P2.
    for i in range(n):  # list-input: one borrowed read per label of the flattened Python label list (one pass; 'U' vectors take _text_labels)
        var x: Float64
        var is_int: Bool
        if exact:
            var raw = p3_item(values, i, is_tuple)
            var word = p3_type_word(raw)
            if word == int_word or word == float_word:
                x = t[].PyFloat_AsDouble(raw)
                if x == -1.0:
                    if t[].PyErr_Occurred():
                        raise cpy.unsafe_get_error()
                if x != x or Float64(Float32(x)) != x:
                    return False
                words.append(x)
                if all_ints and word != int_word:
                    all_ints = False
                continue
        var v = values[i]
        var cls = py_type(v)
        if cls is int_type:
            x = Float64(py=v)
            is_int = True
        elif cls is float_type:
            x = Float64(py=v)
            is_int = False
        else:
            if env.isinstance(v, env.b.bool) or not env.isinstance(v, env.real):
                return False
            x = Float64(py=py_call(env.b.float, v))
            is_int = all_ints and Bool(py=py_call(env.b.isinstance, v, integral))
        if x != x or Float64(Float32(x)) != x:
            return False
        words.append(x)
        if all_ints and not is_int:
            all_ints = False
    return True


def _object_index(classes: PythonObject) raises -> PythonObject:
    # {c: i for i, c in enumerate(classes)}: a duplicated class keeps its last index.
    var index = Python.dict()
    for i in range(len(classes)):  # driver-loop: over the fitted classes (one dict entry each)
        py_setitem(index, classes[i], PythonObject(i))
    return index


def _object_code_words(classes: PythonObject, values: PythonObject) raises -> List[Float64]:
    # UNPACK of object labels: [index.get(v, -1) for v in values] as float
    # code words. Lane p2-labels-lists-arrays: one borrowed read and one C
    # dict probe per label (p3_dict_codes) into int32 words, widened
    # natively; no Python `index.get` call per label.
    var index = _object_index(classes)
    var listed = values
    if py_type(listed) is not _builtins().list and py_type(listed) is not _builtins().tuple:
        listed = py_call(_builtins().list, values)
    var n = len(listed)
    var words = List[Int32](unsafe_uninit_length=n)
    p3_dict_codes(index, listed, Int(words.unsafe_ptr()), -1)
    var codes = label_codes_i32_to_f64(Int(words.unsafe_ptr()), n)
    _ = words^  # keep the code words alive through the widening above
    return codes^


def _str_codes(classes: PythonObject, values: PythonObject, as_float: Bool, context: PythonObject) raises -> PythonObject:
    """`_labels.str_labels("lookup", list(classes), values, as_float)`: (codes
    Array, first missing labels, missing count), or None when a class is not a str."""
    var native = str_lookup(py_call(_builtins().list, classes), values, as_float)
    if native is None:
        return native
    var n = len(values)
    var codes = classical_wrap_array(native[0], Python.tuple(n), "<f4" if as_float else "<i4", "C", _out(context))
    return Python.tuple(codes, native[1], native[2])


def _class_words(ran: PythonObject, offset: Int, n: Int, ints: Bool, context: PythonObject) raises -> PythonObject:
    # `_class_words`: the n 64-bit class words as an int64 or float64 Array.
    if ints:
        return _take_words(ran, offset, n, Python.tuple(n), "q", "<i8", 8, context)
    return _take_words(ran, offset, n, Python.tuple(n), "d", "<f8", 8, context)


def _int64_codes(values: PythonObject) raises -> List[Int]:
    """`_user_objects.call("ints", values)`: int(v) of each value, refused
    with OverflowError outside int64."""
    var b = _builtins()
    # Lane list-input-loops (2026-11-12): an exact list or tuple is read
    # borrowed, an exact int by one PyLong_AsLongLongAndOverflow (the int64
    # range check the two Python `<` comparisons made); any other class is
    # int()-converted first, as before.
    var t = cpython_table()
    ref cpy = Python().cpython()
    var cls = py_type(values)
    var is_tuple = cls is b.tuple
    var exact = is_tuple or cls is b.list
    var int_word = Int(b.int._obj_ptr)
    var int_fn = b.int
    var overflow = List[Int32](length=1, fill=0)
    var n = len(values)
    var out = List[Int](capacity=n)
    for i in range(n):  # list-input: one borrowed read per entry of the caller's Python code list (an integer code array takes _code_buffer)
        var v = PythonObject(from_borrowed=p3_item(values, i, is_tuple)) if exact else values[i]
        var x = v if p3_type_word(v._obj_ptr) == int_word else py_call(int_fn, v)
        overflow[0] = 0
        var word = t[].PyLong_AsLongLongAndOverflow(x._obj_ptr, Int(overflow.unsafe_ptr()))
        if overflow[0] != 0:
            _raise_python(b.OverflowError, "Python int too large to convert to C long")
        if word == -1 and t[].PyErr_Occurred():
            var pending = cpy.unsafe_get_error()
            raise pending^
        out.append(Int(word))
    _ = overflow
    return out^


def _class_seq(classes: PythonObject, list_only: Bool) raises -> PythonObject:
    """The fitted classes as an exact list (a tuple too unless `list_only`),
    for the native readers that index an exact list or tuple. `_classes` is a
    list from `_set_fit`; a state restored from an archive may hold another
    sequence (an Array), which the former `_take_classes` indexed as is: one
    `list()` of the k classes, once per call."""
    var b = _builtins()
    var cls = py_type(classes)
    if cls is b.list or (not list_only and cls is b.tuple):
        return classes
    return py_call(b.list, classes)


def _class_list(fitted: PythonObject, codes: List[Int], context: PythonObject) raises -> PythonObject:
    """`_classes_array([classes[i] for i in codes])` with no Python call per
    label: the codes range-checked natively (a negative index from the end,
    IndexError out of range, as the list indexing did), the result kind
    (`labels_label_kind` of the taken labels) read from the USED classes,
    each class read once; int / real classes gathered as int64 / float64
    words into ONE Array, any other class objects placed by ONE presized
    list (`p3_decode_list`, new references filled in C). Classes that are
    not an exact list or tuple (an Array restored from an archive) are
    listed once (`_class_seq`), as the former `_take_classes` indexed them."""
    var b = _builtins()
    # round2-fixes-2: a restored non-list `_classes` was refused here with
    # "TypeError: class labels require an exact native list or tuple"
    # (perf audit 2-b, refusal 6).
    var classes = _class_seq(fitted, False)
    var k = len(classes)
    var n = len(codes)
    var is_tuple = py_type(classes) is b.tuple
    var slots = List[Int64](length=n, fill=0)
    var used = List[Bool](length=k, fill=False)
    for t in range(n):  # native data loop (not a driver loop): native range check of the code words (no CPython call)
        var i = codes[t]
        var j = i + k if i < 0 else i
        if j < 0 or j >= k:
            _raise_python(b.IndexError, "list index out of range")
        slots[t] = Int64(j)
        used[j] = True
    var all_int = True
    var all_real = True
    var kinds = LabelTypeKinds()
    for j in range(k):  # driver-loop: over the fitted classes (one kind read each)
        if used[j]:
            var kind = kinds.admit_raw(p3_item(classes, j, is_tuple), context)
            all_int = all_int and kind == 3
            all_real = all_real and (kind == 3 or kind == 4)
    _ = kinds^
    if all_int:
        var words = List[Int64](length=k, fill=0)
        for j in range(k):  # driver-loop: over the fitted classes (int(c) of each used one)
            if used[j]:
                words[j] = Int64(Int(py=py_call(b.int, classes[j])))
        var out = admitted_vector(n, "<i8", _out(context))
        var dest = I64P(unsafe_from_address=labels_address(out))
        for t in range(n):  # native data loop (not a driver loop): native gather of the class words (no CPython call)
            dest[t] = words[Int(slots[t])]
        _ = out  # keep the Python object alive through the native writes above
        return out
    if all_real:
        var reals = List[Float64](length=k, fill=0.0)
        for j in range(k):  # driver-loop: over the fitted classes (float(c) of each used one)
            if used[j]:
                reals[j] = Float64(py=py_call(b.float, classes[j]))
        var out = admitted_vector(n, "<f8", _out(context))
        var dest = F64P(unsafe_from_address=labels_address(out))
        for t in range(n):  # native data loop (not a driver loop): native gather of the class words (no CPython call)
            dest[t] = reals[Int(slots[t])]
        _ = out  # keep the Python object alive through the native writes above
        return out
    var placed = p3_decode_list(classes, Int(slots.unsafe_ptr()), 8, n)
    _ = slots  # read by the native fill above
    return placed


# ---------------------------------------------------------------- 'U' label vectors
# A NumPy str label vector crosses as ONE buffer export (bindings/
# boundary_read.mojo `text_buffer_view`): its code points are read natively
# and only the distinct classes (fit) or the first five unseen labels (a
# refusal) become Python str objects. `tolist()` made one str per row and the
# lookups then read each back.


def _text_labels(y: PythonObject, context: PythonObject, mut table: StrTable) raises -> Bool:
    """A one-dimensional, non-empty NumPy 'U' label vector read ONCE into
    `table` (every label's code points, trailing NULs dropped, which is the
    str `tolist()` gives). False for anything else (a list, another dtype, an
    empty or multi-dimensional array), which keeps the label input step."""
    var nk = prep_keys()
    var ndarray = py_get(context, nk[].k_ndarray)
    if ndarray is None or not (py_type(y) is ndarray):
        return False
    if String(py=y.dtype.kind) != "U" or Int(py=y.ndim) != 1 or Int(py=y.size) == 0:
        return False
    if String(py=y.dtype.byteorder) == ">":
        return False  # big-endian UCS4: the label input step reads it
    # The label input step's admission of y, before its read.
    classical_admit_value(y, context)
    var view = text_buffer_view(y)
    if view.kind != BOUNDARY_KIND_UCS4:
        return False
    _ = read_text_rows_into(view, table.points, table.starts, table.lengths)
    view.release()
    return True


# Lane L6f: `_text_fit` deleted with its last caller (`_fit_labels`); its native work runs in kind 18's TEXT fit
# (core/prep_member.mojo `_fit_label_text`); recoverable at 774fab9e82.


def _code_buffer(y: PythonObject, context: PythonObject, mut codes: List[Int]) raises -> Bool:
    """An integer or bool NumPy code array (any rank, C order) read ONCE
    into `codes` (the `int(v)` of each entry `_int64_codes` read from its
    `tolist()`). False for anything else, including uint64 storage (whose
    words past int64 the list path refuses with OverflowError)."""
    var nk = prep_keys()
    var ndarray = py_get(context, nk[].k_ndarray)
    if ndarray is None or not (py_type(y) is ndarray):
        return False
    var kind = String(py=y.dtype.kind)
    if kind != "i" and kind != "u" and kind != "b":
        return False
    if String(py=y.dtype.byteorder) == ">" or Int(py=y.ndim) == 0:
        return False  # big-endian words or a 0-d array: the list path reads (or refuses) them
    classical_admit_value(y, context)
    var view = admitted_buffer_view(y)
    if view.kind == BOUNDARY_KIND_UINT and view.itemsize == 8:
        return False
    var n = view.count()
    # PERF FIX (perf-audit-3, 2026-11-11): gathered straight into `codes`
    # (one memcpy for C-order int64, one widening pass otherwise), not
    # `as_i64_c` + a zero-filled list + memcpy (up to three data passes).
    codes = List[Int](unsafe_uninit_length=n)
    gather_i64(view.layout, view.kind, Int(codes.unsafe_ptr()))
    view.release()
    return True


# ---------------------------------------------------------------- multilabel indicators
def _multilabel_buffer(y: PythonObject, shape: PythonObject, context: PythonObject) raises -> Optional[PythonObject]:
    """`_multilabel_buffer`: a 2-D buffer of finite integral values with at
    most two distinct values as a float32 C-order (n, K) Array; None for an
    empty or one-column y; the multioutput refusal otherwise."""
    var nk = prep_keys()
    var b = _builtins()
    if Int(py=shape[0]) == 0 or Int(py=shape[1]) < 2:
        return None
    var dtype = py_call(b.getattr, y, "dtype", "")
    var ndarray = py_get(context, nk[].k_ndarray)
    if ndarray is not None and Bool(py=py_call(b.isinstance, y, ndarray)):
        # An ndarray's dtype kind is a C attribute: str(dtype) ran NumPy's
        # Python _dtype.__str__ / _name_get / issubdtype chain, 7 frames per
        # call (census d95f805cce, LabelBinarizer fit 14, transform 161).
        if String(py=dtype.kind) == "b":
            raise Error(REFUSE_MULTIOUTPUT)
    elif "bool" in _text(dtype):
        raise Error(REFUSE_MULTIOUTPUT)
    # y in its own dtype, C order (admit_c_view; lane a1b: was labels_view,
    # whose storage-order read of an F-ordered y needed a transpose below).
    var view = admit_c_view(y, "y", context)
    var size = Int(py=view.size)
    var rows = Int(py=view.shape[0])
    var cols = Int(py=view.shape[1])
    # `as_f64_c(y, ndim=2)`: float64 in C order
    var wide = admitted_vector(size, "<f8", _out(context))
    labels_cast(Int(py=classical_address(view)), admitted_dtype(view, context), labels_address(wide), "<f8", size,
                context)
    _ = view  # keep the Python object alive through the native call above
    var addr = labels_address(wide)
    if labels_reduce_stat(context, addr, 1, size, 4).i == 0:
        raise Error(REFUSE_MULTIOUTPUT)
    var lo = labels_reduce_stat(context, addr, 1, size, 0).f
    var hi = labels_reduce_stat(context, addr, 1, size, 1).f
    var src = F64P(unsafe_from_address=addr)
    var hits = 0
    for i in range(size):  # driver-loop: over the indicator's values (the native equality counts)
        if src[i] == lo:
            hits += 1
        if hi != lo and src[i] == hi:
            hits += 1
        _ = wide  # keep the Python object alive through the native call above
    if hits != size:
        raise Error(REFUSE_MULTIOUTPUT)
    # `_x2d(Y.astype("<f4"), "y")`: float32 in C order
    var out = admitted_array(Python.tuple(rows, cols), "<f4", _out(context))
    # The words are in C order (admit_c_view): one narrowing, no transpose.
    # TOMBSTONE: prep_labels _multilabel_buffer py_call into the base binding's transpose_f32 (the F-order y arm) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
    labels_cast(addr, "<f8", labels_address(out), "<f4", size, context)
    _ = view
    _ = wide  # keep the Python object alive through the native call above
    return out


def _multilabel_indicator(y: PythonObject, context: PythonObject) raises -> Optional[PythonObject]:
    """`_multilabel_indicator`: y as a float32 (n, K) Array when it is a
    multilabel indicator (2-D, more than one column, at most two distinct
    integral values); None otherwise; refuses a multioutput y."""
    var b = _builtins()
    var shape = py_call(b.getattr, y, "shape", PythonObject(None))
    if shape is not None:
        if len(shape) != 2:
            return None
        return _multilabel_buffer(y, shape, context)
    if not Bool(py=py_call(b.isinstance, y, Python.tuple(b.list, b.tuple))) or len(y) == 0:
        return None
    var seq = Python.tuple(b.list, b.tuple)
    # Exact list / tuple rows by class word, read borrowed from an exact y;
    # any other row class takes isinstance (lane list-input-loops).
    var list_word = Int(b.list._obj_ptr)
    var tuple_word = Int(b.tuple._obj_ptr)
    var y_word = p3_type_word(y._obj_ptr)
    var y_exact = y_word == list_word or y_word == tuple_word
    for i in range(len(y)):  # list-input: one borrowed row read and class-word check per row of the caller's Python list-of-lists y (no buffer form)
        var row = PythonObject(from_borrowed=p3_item(y, i, y_word == tuple_word)) if y_exact else y[i]
        var w = p3_type_word(row._obj_ptr)
        if w != list_word and w != tuple_word and not Bool(py=py_call(b.isinstance, row, seq)):
            return None
    if len(y[0]) < 2:
        return None
    var env = _Env()
    var got = _indicator(env, y)
    var status = Int(py=got[0])
    if status == 1:
        raise Error("mojolearn: y rows have different lengths")
    if status == 2:
        raise Error(REFUSE_MULTIOUTPUT)
    return classical_wrap_array(got[1], Python.tuple(len(y), Int(py=got[2])), "<f4", "C", _out(context))


# ---------------------------------------------------------------- LabelEncoder
# Lane L6f: `_fit_labels` deleted with its last caller (LabelBinarizer's fit, now `_le_fit_state` on kind 18; rg:
# no other caller); recoverable at 774fab9e82.


# ---------------------------------------------------------------- LabelEncoder on the Prep member (kind 18)
# Lane pyout-w6-L6e: LabelEncoder's fit, fit_transform, transform and inverse_transform are UNPACK -> member_call
# -> PACK over the Prep member kind 18 (core/prep_member.mojo `_fit_label` / `_transform_label` / `_inverse_label`),
# the one implementation of its label programs and str tables. This door keeps the label reads (the buffer view
# `_label_buffer`, the 'U' table `_text_labels`, a Python list's words `_numeric_label_words`), the Python steps the
# standing decision leaves at the boundary (the ORDER RULE of other classes `_sorted_classes`, the per-call dict of
# object labels, `_str_codes` of a Python list of str, the inverse's `_class_list`), the refusals and the PACK, in
# the door's order. Routes, door (before this lane) beside member:
#   fit buffer   `_label_fit_device` :380 / `_label_fit_run` :355  -> FIT buffer (presence, then the sort)
#   fit 'U'      `_text_fit` :696                                   -> FIT TEXT (the class table kept)
#   fit list     `_label_classes` :467 numeric (`_fit_category_words`) -> FIT WORDS; other classes: ORDER RULE here,
#                then FIT OBJECT (their table when every class is a str)
#   transform    `_le_transform_device` :938 -> TRANSFORM buffer; `_text_codes` :718 -> TRANSFORM TEXT (held table);
#                list program :1021-1031 -> TRANSFORM WORDS; `_str_codes` / object dict: here, unchanged
#   inverse      `_le_inverse_device` :1034 -> INVERSE buffer; code lists and `_class_list`: here, unchanged
# THE HOLD (the object form): keys `_cats` (data address, identity; None: 0) and `_classes` (identity: the list
# object, pinned), words [len(_classes)]; plan key the estimator's `scaler_entries`, context the door's context. A
# MISS (no live owner) builds the state ONCE from the fields (`_le_state`: `_cats` through `_input`, as the door's
# `_own_cats` :286 read it per call, else the classes' str table when every class is a str, `_read`, as
# `_text_codes` :735 read them per call) and re-points `_cats` at the state's view.


#: Kind 18's None (`call.value` after a buffer FIT or TRANSFORM: the door's fall-through). Never a codes word: those
#: are >= 0 in the arena or OUT_MARK (negative) in the output region.
comptime _LE_NONE = Float64(-1.0)
#: The `cols` word of a `StrTable` handed to kind 18 by address: this image's size of the struct, which the member
#: compares with its own (`PREP_LABEL_TABLE_LAYOUT`, evaluated in the member's image), as the member ABI compares
#: MemberCall's layout word (audit L6f: a struct passed between two binaries).
comptime _LE_TABLE_LAYOUT = PREP_LABEL_TABLE_LAYOUT


@fieldwise_init
struct LeHeld(Copyable, Movable):
    """The held (or, loose, freshly built) state of a LabelEncoder transform or inverse."""
    var plan: MemberPlan
    var state: Int
    var keeper: PythonObject
    var loose: Bool


def _le_words(mode: PythonObject, entries: PythonObject, fitting: Bool) raises -> List[Float64]:
    # Kind 18's words: [18, the work region word, the packed category route + 1 (0: none), the fallback route]: the
    # encode door's `_cat_fit` :323 reads of the image (`_fast_unique`, `_cls2_cat`), once per fit (a miss builds
    # no category program and reads none).
    var words = List[Float64](length=PREP_LABEL_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_LABEL)
    words[1] = 1.0 if xprep_r3("work") else 0.0
    if fitting:
        var fast = _fast_unique(mode, entries)
        var cls2 = _cls2_cat(mode, entries)
        if (cls2 & 1) != 0 and fast:
            words[2] = Float64((CAT_FIT_PACK_PRESENT if (cls2 & 2) != 0 else CAT_FIT_PACK_SORT) + 1)
        words[3] = Float64(CAT_FIT_SCAN if fast else CAT_FIT_UNIQUE)
    return words^


def _le_plan(model: PythonObject, entries: PythonObject, context: PythonObject, var words: List[Float64],
    serving: Bool) raises -> MemberPlan:
    """The plan of this estimator's route: the held state's resolved member and route when it was made on this
    selection and context (a refit resolves nothing), else the scaler route the door's programs ran on
    (`scaler_entries`, `enc_caps`) admitted and resolved ONCE here."""
    var prior = member_held_route_plan(model, entries, context)
    if prior.published:
        var plan = MemberPlan()
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        plan.params = words^
        return plan^
    var owner = MemberOwner()
    owner.serving = serving
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = PREP_KIND_LABEL
    prep_route_admit(model, entries, context, owner, enc_caps(model, entries), True)
    owner.plan.params = words^
    owner.plan.member = prep_member_resolve(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


def _le_run(plan: MemberPlan, mut call: MemberCall, operation: Int, pin_object: PythonObject,
    context: PythonObject, scoped: Bool = True) raises:
    """RUN: one member operation with the GIL released (kind 18 is MEMBER_GIL_DOOR), inside the thread's resident
    scope as the door's EncProg run read it (`xprep_run_records` :361 at f2ed0dbf1e: on a range-runner image, once
    per run): the state's class words then stay on the device for the scope (core/prep_member.mojo THE STATE'S
    DEVICE COPY) and the caller's label buffer `pin_object` (None: none) is offered as `call.pin`, kept resident at
    or above the scope's floor as the door kept `_own_labels`' record pinning its object (`_second_pinned`). Audit
    lane L6f, class A: the runs never read the scope, so inside `resident()` both were re-sent on every call.
    `scoped` False: a run the door made with no program over an owned record (the 'U' and object fits and the 'U'
    transform: native reads; the list fit: program-owned words only), so it read no scope: none is read here."""
    _le_run_pins(plan, call, operation, pin_object, PythonObject(None), context, scoped)


def _le_run_pins(plan: MemberPlan, mut call: MemberCall, operation: Int, pin_object: PythonObject,
    y_object: PythonObject, context: PythonObject, scoped: Bool) raises:
    # `_le_run` with `call.y`'s object (None: none) offered too, as `call.y_pin` (MultiLabelBinarizer's row offsets,
    # which the door's `_mlb_transform_flat` owned; lane L6f).
    call.scope = MEMBER_SCOPE_NONE
    call.pin = 0
    call.y_pin = 0
    var token = 0
    var y_token = 0
    if scoped and (plan.route.flags & PREP_ROUTE_RANGES) != 0:
        var scope = _scope_word(context)
        if scope >= 0:
            call.scope = scope
            if pin_object is not None:
                token = member_pin_take(pin_object, 1)
                call.pin = token
            if y_object is not None:
                y_token = member_pin_take(y_object, 1)
                call.y_pin = y_token
    try:
        with GILReleased(Python()):
            _ = member_call(plan.member, operation, call)
    finally:
        if token != 0:
            member_pin_return(token, 1 - member_pin_settle(call))
        if y_token != 0:
            member_pin_return(y_token, 1 - member_y_pin_settle(call))


def _le_ran(arena: PythonObject, store: PythonObject) raises -> PythonObject:
    # The door's `ran` (arena, output store) its `_take_words` PACK reads: the store stands first when the output
    # went to the image's output region (the member's own arena then held the host words; never read here).
    return Python.tuple(store if arena is None else arena, store)


def _le_buffer_run(plan: MemberPlan, mut call: MemberCall, operation: Int, lb: LabelBuf, spec: Int, host: Int,
    region: Int, context: PythonObject) raises -> PythonObject:
    """One kind-18 program over the label buffer `lb` (the door's `_own_labels` :276: its admitted view read as
    raw words): in this door's arena (`xprep_storage`, as `EncProg.run_caps`) under MEMBER_DST_ARENA, or with the
    output in the image's output region in this door's output store. Returns the door's `ran`."""
    call.x = MemberMatrix(Int(py=classical_address(lb.words)), lb.n, lb.nw // lb.n)
    call.value = Float64(spec)
    var arena = PythonObject(None)
    var store = PythonObject(None)
    if region > 0:
        store = xprep_storage(region, context)
        call.dst = MemberMatrix(Int(py=store[1]), 1, region)
        call.flags = 0
    else:
        arena = xprep_storage(host, context)
        call.dst = MemberMatrix(Int(py=arena[1]), 1, host)
        call.flags = MEMBER_DST_ARENA
    _le_run(plan, call, operation, lb.words, context)
    _ = lb.words  # the label buffer lives past the RUN
    return _le_ran(arena, store)


def _le_block(plan: MemberPlan, state: Int, block: Int) raises -> MemberMatrix:
    # One EXPORT view of the state's block.
    var call = MemberCall(plan.route, state)
    call.flags = 0
    call.block = block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _le_table_classes(plan: MemberPlan, state: Int, k: Int) raises -> PythonObject:
    # The str classes from the state's CLASS TABLE, one str each (the door's `_text_fit` :711-713 packs, over the
    # same code points).
    var points = _le_block(plan, state, PREP_BLOCK_EXTRA)
    var starts = I32P(unsafe_from_address=_le_block(plan, state, PREP_BLOCK_SCALE).data)
    var lengths = I32P(unsafe_from_address=_le_block(plan, state, PREP_BLOCK_ANCHOR).data)
    var classes = Python.list()
    for c in range(k):  # driver-loop: over the distinct classes (one str each)
        _ = py_call(classes.append, pack_ucs4_str(points.data + Int(starts[c]) * 4, Int(lengths[c])))
    return classes


def _le_fit_state(model: PythonObject, fields: PythonObject, mode: PythonObject, y: PythonObject, want_codes: Bool,
    context: PythonObject) raises -> PythonObject:
    """The fit (the door's `_fit_labels` :881 order: a numeric buffer, a 'U' vector, the label input step) on kind
    18, then its PACK (`_classes`, `_cats`, classes_, in the door's order) and the hold. Returns the codes the
    buffer or 'U' route computed with `want_codes` (fit_transform), else None."""
    return _label_fit_state(model, fields, mode, y, want_codes, context, False, Optional[LabelBuf](None))


def _mlb_values(y: PythonObject) raises -> PythonObject:
    # The door's `_mlb_fit` flat list: `_rows_lists(y)`, each row's labels extended in order.
    var rows = _rows_lists(y)
    var flat = Python.list()
    var extend_fn = flat.extend
    for i in range(len(rows)):  # list-input: one borrowed row read and one list.extend per row of the caller's ragged label sets (no buffer form)
        _ = py_call(extend_fn, PythonObject(from_borrowed=p3_item(rows, i, False)))
    return flat


def _label_fit_state(model: PythonObject, fields: PythonObject, mode: PythonObject, y: PythonObject,
    want_codes: Bool, context: PythonObject, mlb: Bool, mlb_lb: Optional[LabelBuf]) raises -> PythonObject:
    """`_le_fit_state`, and with `mlb` MultiLabelBinarizer's fit (the door's `_mlb_fit` after its given-classes
    branch, lane L6f): the flat label buffer `mlb_lb` (`_mlb_flat`, None: not that form) by the buffer route
    (`_fit_flat`), no 'U' route, else the rows' flat labels (`_mlb_values`) by the list route (none at all: no
    class, no ORDER RULE call); PACK `_classes`, `_cats`, `_given` False, classes_ from the class list."""
    var nk = prep_keys()
    # Audit L6g (item d): the door selected the mode's x_prep image only on the routes that ran a program (a label
    # buffer, numeric list labels); its 'U' and object fits ran none and needed no binding. When the mode's selection
    # refuses, those routes run on the identical set's Prep member (host forms only) and the program routes raise
    # the door's refusal at the door's point (`host_only`).
    var entries = PythonObject(None)
    var host_only = False
    try:
        entries = scaler_entries(model, mode, context)
    except error:
        var fallback = _le_identical(model, mode, context)
        if fallback is None:
            raise error^
        entries = fallback
        host_only = True
    var plan = _le_plan(model, entries, context,
                        _le_words(PythonObject("identical") if host_only else mode, entries, True), False)
    var call = member_new(plan)
    var codes = PythonObject(None)
    var route = 0  # 1 buffer, 2 'U', 3 list words, 4 other classes
    var is_float = False
    var all_ints = False
    var classes = PythonObject(None)
    try:
        var lb = Optional[LabelBuf](None)
        if mlb:
            if mlb_lb:
                lb = Optional[LabelBuf](mlb_lb.value().copy())
        else:
            lb = _label_buffer(y, context)
        if lb:
            if host_only:
                _ = scaler_entries(model, mode, context)  # the door's `_label_fit_device` refusal, at its point
            var b = lb.value().copy()
            var per = b.nw // b.n
            var work_on = plan.params[1] != 0.0
            call.fit_output = MEMBER_OP_TRANSFORM if want_codes else 0
            if _label_present_enabled(mode, entries):
                var lay = prep_label_fit_layout(b.kind, b.n, per, True, want_codes, work_on, plan.route.flags)
                var ran = _le_buffer_run(plan, call, MEMBER_OP_FIT, b, b.kind + PREP_LABEL_PRESENT, lay[0], lay[1],
                                         context)
                # The member's None is exactly -1 (`_LE_NONE`): a codes word in the output region is OUT_MARK
                # (negative), a route that held (audit L6f: `>= 0` took it for None and re-ran the fit).
                if call.value != _LE_NONE:
                    route = 1
                    if want_codes:
                        codes = _take_i32(ran, Int(call.value), b.n, -1, context)
            if route == 0:
                var lay = prep_label_fit_layout(b.kind, b.n, per, False, want_codes, work_on, plan.route.flags)
                var ran = _le_buffer_run(plan, call, MEMBER_OP_FIT, b, b.kind, lay[0], lay[1], context)
                if call.value != _LE_NONE:
                    route = 1
                    if want_codes:
                        codes = _take_i32(ran, Int(call.value), b.n, -1, context)
            is_float = b.is_float
            call.fit_output = 0
            call.flags = 0
        if route == 0 and not mlb:
            var text = StrTable()
            if _text_labels(y, context, text):
                var n = len(text.starts)
                # lane fix-output-zero-fill (2026-11-14): unfilled; the member writes every label's code.
                var written = classical_wrap_array(native_array_unfilled("i", n), Python.tuple(n), "<i4", "C",
                                                   _out(context))
                call.x = MemberMatrix(Int(UnsafePointer(to=text)), n, _LE_TABLE_LAYOUT)
                call.dst = MemberMatrix(Int(py=classical_address(written)), n, 1, MEMBER_I32)
                call.value = Float64(PREP_LABEL_TEXT)
                _le_run(plan, call, MEMBER_OP_FIT, PythonObject(None), context, False)
                _ = text.points  # the labels' table is read in place by the member
                _ = written
                codes = written
                route = 2
        if route == 0:
            var values = _mlb_values(y) if mlb else _flatten_labels(y, context)
            var words = List[Float64]()
            if mlb and len(values) == 0:
                # the door's `_mlb_fit` with no label: `_classes` [] and `_cats` None (no program, no ORDER RULE)
                classes = Python.list()
                call.out_cols = 0
                call.value = Float64(PREP_LABEL_OBJECT)
                call.x = MemberMatrix()
                _le_run(plan, call, MEMBER_OP_FIT, PythonObject(None), context, False)
                route = 4
            elif _numeric_label_words(values, words, all_ints, True, context) and len(words) > 0:
                if host_only:
                    _ = scaler_entries(model, mode, context)  # the door's `_label_classes` refusal, at its point
                call.x = MemberMatrix(Int(words.unsafe_ptr()), len(words), 1, MEMBER_F64)
                call.value = Float64(PREP_LABEL_WORDS + (PREP_LABEL_INTS if all_ints else 0))
                call.dst = MemberMatrix()
                _le_run(plan, call, MEMBER_OP_FIT, PythonObject(None), context, False)
                _ = words^  # read in place by the member
                route = 3
            else:
                var ordered = _sorted_classes(values, context)
                classes = ordered.classes
                var k = len(classes)
                var table = StrTable()
                var text_ok = _read(_class_seq(classes, True), table)
                call.out_cols = k
                call.value = Float64(PREP_LABEL_OBJECT + (PREP_LABEL_TEXT if text_ok else 0))
                call.x = MemberMatrix(Int(UnsafePointer(to=table)), k, _LE_TABLE_LAYOUT) if text_ok else MemberMatrix()
                _le_run(plan, call, MEMBER_OP_FIT, PythonObject(None), context, False)
                _ = table.points  # read in place by the member
                route = 4
    except error:
        member_free(plan, call)
        raise error^
    # PACK, in the door's order (`_set_fit`: `_classes`, `_cats`; then classes_).
    var cats = PythonObject(None)
    var array = PythonObject(None)
    var owner = PythonObject(None)
    try:
        var k = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=_le_block(plan, call.state,
                                                                                           MEMBER_BLOCK_SCALARS).data)[0])
        var center = MemberMatrix()
        if route == 1 or route == 3:
            center = _le_block(plan, call.state, PREP_BLOCK_CENTER)
            var words = F32P(unsafe_from_address=center.data)
            classes = Python.list()
            if route == 1:
                # the door's `_label_classes_of` :306: the classes and classes_ from the same class words
                array = admitted_vector(k, "<f8" if is_float else "<i8", _out(context))
                var dest = labels_address(array)
                for i in range(k):  # driver-loop: over the distinct class values the device found
                    if is_float:
                        F64P(unsafe_from_address=dest)[i] = Float64(words[i])
                        _ = py_call(classes.append, PythonObject(Float64(words[i])))
                    else:
                        I64P(unsafe_from_address=dest)[i] = Int64(Int(words[i]))
                        _ = py_call(classes.append, PythonObject(Int(words[i])))
            else:
                # the door's `_label_classes` :483-489
                for i in range(k):  # driver-loop: over the distinct class values the device found
                    if all_ints:
                        _ = py_call(classes.append, PythonObject(Int(words[i])))
                    else:
                        _ = py_call(classes.append, PythonObject(Float64(words[i])))
        elif route == 2:
            classes = _le_table_classes(plan, call.state, k)
        if member_held_type_ready():
            # The owner pins the plan key and the `_classes` list (its identity is a key: never reused while held), and
            # with no numeric classes their objects too (`_le_pins`: the text route's per-class keys).
            var hold_words: List[Float64] = [Float64(k)]
            # (`_cats` is set below for the numeric routes: they pin no class objects, their routes read `_cats`)
            var numeric = PythonObject(True) if (route == 1 or route == 3) else PythonObject(None)
            owner = member_held_object_keep(model, entries, context, _le_pins(entries, numeric, classes), plan,
                                            call.state, hold_words^)
        if route == 1 or route == 3:
            if owner is not None:
                cats = member_view_array(owner, center.data, k, 0, "<f4", _out(context))
            else:
                # the loose rule: a copy (the door's `_take1` copied below 2^20 words), the state freed below
                cats = classical_wrap_array(native_array_zeros(String("f"), k), Python.tuple(k), "<f4", "C", _out(context))
                if k > 0:
                    unsafe_memcpy(dest=F32P(unsafe_from_address=Int(py=classical_address(cats))),
                                  src=F32P(unsafe_from_address=center.data), count=k)
        py_setitem(fields, nk[].k__classes, classes)
        py_setitem(fields, nk[].k__cats, cats)
        if mlb:
            # the door's `_mlb_fit`: `_given` False, then classes_ from the class list (`_classes_array`)
            py_setitem(fields, nk[].k__given, PythonObject(False))
            py_setitem(fields, nk[].k_classes_, _classes_array(classes, context))
        else:
            py_setitem(fields, nk[].k_classes_, array if array is not None else _classes_array(classes, context))
        if owner is not None:
            var keys = List[Int](capacity=4)
            member_held_key(keys, cats, held_field_address(cats))
            member_held_key(keys, classes, 0)
            _le_class_keys(keys, cats, classes)
            member_held_view_identify(owner, keys, List[Int]())
    except error:
        # THE SAFETY RULES 4 (wave 7 round 3, R3-PREP): a raise of the PACK before the keep (the block exports, the
        # class list, classes_) or of the copying PACK (no owner type) frees the state; from the keep on the owner
        # frees it.
        if owner is None:
            member_free(plan, call)
        raise error^
    if owner is None:
        member_free(plan, call)
    _ = entries
    if mlb:
        return PythonObject(route)  # MultiLabelBinarizer: which route fitted (1: the flat label buffer)
    return codes


def _le_fit(model: PythonObject, y: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = prep_keys()
    var fields = py_fields(model)
    var mode = _default_mode(context)
    py_setitem(fields, nk[].k_numeric_mode_, mode)
    _ = _le_fit_state(model, fields, mode, y, False, context)
    return model


def _le_fit_transform(model: PythonObject, y: PythonObject, context: PythonObject) raises -> PythonObject:
    # A numeric buffer or a 'U' vector: the classes and the codes from ONE program or read (the door's :911-933);
    # else the fit, then the transform.
    var nk = prep_keys()
    var fields = py_fields(model)
    var mode = _default_mode(context)
    py_setitem(fields, nk[].k_numeric_mode_, mode)
    var codes = _le_fit_state(model, fields, mode, y, True, context)
    if codes is not None:
        return codes
    return _le_transform(model, y, context)


def _le_state(plan: MemberPlan, cats: PythonObject, classes: PythonObject, context: PythonObject) raises -> Int:
    """A MISS's state, built ONCE from the fields: `_cats` through `_input` (the door's `_own_cats` :289 per-call
    read) imported as the class words; else (no numeric classes) the class count, with the classes' str table when
    every class is a str (`_read`, the door's `_text_codes` :735 per-call read). The caller keeps or frees it."""
    var call = member_new(plan)
    try:
        if cats is not None:
            var flat = _input(cats, 1, False, context)
            var k = Int(py=flat.size)
            call.flags = 0
            call.block = PREP_BLOCK_CENTER
            call.x = MemberMatrix(Int(py=classical_address(flat)), 1, k)
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
            var scalars: List[Float64] = [Float64(k), 0.0]
            call.block = MEMBER_BLOCK_SCALARS
            call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
            call.flags = MEMBER_IMPORT_DONE
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
            _ = len(scalars)
            _ = flat  # the converted words live past the imports
        else:
            var k = len(classes)
            var table = StrTable()
            var text_ok = _read(_class_seq(classes, True), table)
            call.out_cols = k
            call.value = Float64(PREP_LABEL_OBJECT + (PREP_LABEL_TEXT if text_ok else 0))
            call.x = MemberMatrix(Int(UnsafePointer(to=table)), k, _LE_TABLE_LAYOUT) if text_ok else MemberMatrix()
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
            _ = table.points  # read in place by the member
    except error:
        member_free(plan, call)
        raise error^
    return call.state


def _le_hold(model: PythonObject, fields: PythonObject, mode: PythonObject, cats: PythonObject, classes: PythonObject,
    context: PythonObject) raises -> LeHeld:
    """THE HOLD of a transform or inverse (section note): a hit is one record read and the key compares; a MISS
    builds the state once (`_le_state`), keeps it and re-points `_cats` at the state's view."""
    return _le_hold_on(model, fields, mode, cats, classes, context, False)


def _le_identical(model: PythonObject, mode: PythonObject, context: PythonObject) raises -> PythonObject:
    """Audit L6g (item d): the identical set's image selection for a label route the door ran with NO x_prep
    binding (the 'U' and object fits, LabelEncoder's 'U' transform: host reads, no program), used when the mode's
    own selection refused (a mode set that ships no x_prep image; MOJOLEARN_NUMERIC_MODE=fast on a CPU-only
    install, whose 'fast' entry is the refusal text `_FAST_ON_CPU`). Kind 18's TEXT and OBJECT forms compute the
    same on any route. None when the mode is identical or the identical selection refuses too (the caller raises
    the mode's refusal)."""
    if String(mode) == "identical":
        return PythonObject(None)
    try:
        return scaler_entries(model, PythonObject("identical"), context)
    except:
        return PythonObject(None)


def _le_unkeyed(classes: PythonObject) raises -> Bool:
    # `_classes` neither an exact list nor a tuple (an archive's or a user's sequence): no per-class keys can tell an
    # in-place change, so its text route builds its state per call (`_le_hold_on`).
    var bt = builtin_types()
    return py_type(classes) is not bt[].t_list and py_type(classes) is not bt[].t_tuple


def _le_hold_on(model: PythonObject, fields: PythonObject, mode: PythonObject, cats: PythonObject,
    classes: PythonObject, context: PythonObject, host: Bool) raises -> LeHeld:
    """`_le_hold`. `host`: LabelEncoder's 'U' transform, which the door ran with no x_prep binding: the selection
    falls back to the identical set's (`_le_identical`, audit L6g item d). With no numeric classes and a `_classes`
    that is neither a list nor a tuple (`_le_unkeyed`), the state is LOOSE, built for this call from the classes
    and freed after it: the door re-read `list(_classes)` on every such call (`_text_codes` :735 at f2ed0dbf1e), so
    an in-place change of that sequence is seen (audit L6g item d, the author's doubt 1); per call the route's
    plan (a record read) and the state's build, the door's per-call `_read` of every class."""
    var nk = prep_keys()
    var entries = PythonObject(None)
    if host:
        try:
            entries = scaler_entries(model, mode, context)
        except error:
            var fallback = _le_identical(model, mode, context)
            if fallback is None:
                raise error^
            entries = fallback
    else:
        entries = scaler_entries(model, mode, context)
    if cats is None and _le_unkeyed(classes):
        # Audit lane A6g (class A): the route is resolved once per estimator and selection, not per call. A model
        # with no held state (one restored from an archive, whose `_classes` is an Array) missed `_le_plan`'s held
        # plan on every call and re-ran the route admission (the scaler table read and its direct-answer call) and
        # the member resolution (a table read and a capability call) per transform, which the door never paid (it
        # re-read the classes only). Now the plan is kept on the model's route record (`member_route_keep`, dropped by
        # set_params with the rest) and read back with one record read and two identity compares.
        var routed = member_route_plan(model, entries, context)
        var loose_plan: MemberPlan
        if routed.published:
            loose_plan = MemberPlan()
            swap(loose_plan, routed.plan)  # moved out of the view: no second copy (SHR-B)
            loose_plan.params = _le_words(mode, entries, False)
        else:
            loose_plan = _le_plan(model, entries, context, _le_words(mode, entries, False), True)
            member_route_keep(model, entries, context, entries, loose_plan)
        var loose_state = _le_state(loose_plan, cats, classes, context)
        _ = routed^
        return LeHeld(loose_plan^, loose_state, PythonObject(None), True)
    var keys = List[Int](capacity=4)
    member_held_key(keys, cats, held_field_address(cats))
    member_held_key(keys, classes, 0)
    _le_class_keys(keys, cats, classes)
    var words: List[Float64] = [Float64(len(classes))]
    var held = member_held_object_view(model, entries, context, keys, words)
    if held.published:
        var hit = MemberPlan()
        swap(hit, held.plan)  # moved out of the view: no second copy per call (SHR-B)
        return LeHeld(hit^, held.state, held.keeper, False)
    var plan = _le_plan(model, entries, context, _le_words(mode, entries, False), True)
    # The owner's pins and the hold word built before the import (wave 7 round 3, R3-PREP; THE SAFETY RULES 4: no
    # Python call between the new state and its keep).
    var ready = member_held_type_ready()
    var pins = _le_pins(entries, cats, classes) if ready else PythonObject(None)
    var hold_words: List[Float64] = [Float64(len(classes))]
    var state = _le_state(plan, cats, classes, context)
    if not ready:
        return LeHeld(plan^, state, PythonObject(None), True)
    var keeper = member_held_object_keep(model, entries, context, pins, plan, state, hold_words^)
    var repointed = List[Int](capacity=4)
    if cats is not None:
        var center = _le_block(plan, state, PREP_BLOCK_CENTER)
        var view = member_view_array(keeper, center.data, center.rows * center.cols, 0, "<f4", _out(context))
        py_setitem(fields, nk[].k__cats, view)
        member_held_key(repointed, view, center.data)
    else:
        member_held_key(repointed, cats, 0)
    member_held_key(repointed, classes, 0)
    _le_class_keys(repointed, cats, classes)
    member_held_view_identify(keeper, repointed, List[Int]())
    _ = entries
    return LeHeld(plan^, state, keeper, False)


def _le_class_keys(mut keys: List[Int], cats: PythonObject, classes: PythonObject) raises:
    """With no numeric classes (`_cats` None: the text route reads the held CLASS TABLE), one key per class of an
    exact-list `_classes`: (0, the class object's identity), in order, so an in-place change of the list (an item
    assigned, a sort, a reverse: same length, same list) misses and the next call rebuilds the table from the list,
    as the door's `_text_codes` :735 re-read every class on each call (audit L6f, orchestrator item 2b). The owner
    pins those class objects (`_le_pins`), so a replaced class's identity is never reused while held. Cost per call:
    k borrowed reads and compares, below the door's per-call `_read` of every class's code points. Numeric classes
    (`_cats` set): nothing (their routes read `_cats`, never the list's classes, as the door's did). A tuple:
    nothing (it cannot change). Any other sequence (an archive's Array) never reaches here: its state is LOOSE,
    rebuilt per call (`_le_hold_on`, audit L6g). Classes whose first is an exact int or float (a multilabel
    indicator's column indices, numbers the ORDER RULE ordered): nothing (audit L6g, class A: no CLASS TABLE can
    be built from them, `_read` refuses at the first class, so no in-place change can make the state stale: every
    route over such a state reads `_classes` per call as the door did; the door's indicator route read no class per
    call, and the k keys were an added loop on every LabelBinarizer indicator transform)."""
    if not _le_per_class(cats, classes):
        return
    for i in range(len(classes)):  # driver-loop: over the fitted classes (one identity each, no Python call)
        keys.append(0)
        keys.append(Int(p3_item(classes, i, False)))


def _le_per_class(cats: PythonObject, classes: PythonObject) raises -> Bool:
    # Whether the hold keys each class (`_le_class_keys`): no numeric classes, an exact-list `_classes`, and a first
    # class that is not an exact int or float (one borrowed read and two compares).
    var bt = builtin_types()
    if cats is not None or py_type(classes) is not bt[].t_list or len(classes) == 0:
        return False
    var first = p3_type_word(p3_item(classes, 0, False))
    return first != Int(bt[].t_int._obj_ptr) and first != Int(bt[].t_float._obj_ptr)


def _le_pins(entries: PythonObject, cats: PythonObject, classes: PythonObject) raises -> PythonObject:
    # The owner's pins: the plan key and the `_classes` list; with per-class keys (`_le_class_keys`) also a tuple of
    # the class objects, once per fit or miss.
    if _le_per_class(cats, classes):
        return Python.tuple(entries, classes, py_call(_builtins().tuple, classes))
    return Python.tuple(entries, classes)


def _le_free(held: LeHeld):
    # The loose rule: a state built for one call is freed after it.
    if held.loose:
        var free_call = MemberCall(held.plan.route, held.state)
        member_free(held.plan, free_call)


def _le_transform(model: PythonObject, y: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = prep_keys()
    var fields = py_fields(model)
    _check_fitted(fields, "LabelEncoder")
    var cats = py_item(fields, nk[].k__cats)
    var classes = py_item(fields, nk[].k__classes)
    var mode = py_item(fields, nk[].k_numeric_mode_)
    # The door's `_le_transform` :960 routes, in order. THE HOLD is read only by the routes that run kind 18 (the
    # buffer, the 'U' table, the numeric list): the Python-list routes (`_str_codes`, the object dict) read
    # `_classes` per call as the door did and pay no hold (audit L6f, orchestrator item 2c).
    if cats is not None:
        var lb = _label_buffer(y, context)
        if lb:
            # the door's `_le_transform_device` :938 on kind 18 (the class count is `_cats`' size, as `_own_cats` read)
            var b = lb.value().copy()
            var held = _le_hold(model, fields, mode, cats, classes, context)
            var done = PythonObject(None)
            try:
                done = _le_buffer_codes(b, Int(py=cats.size), held, context)
            finally:
                _le_free(held)
            if done is not None:
                return done
            # an unknown label: the label input step names the refusal
    if cats is None:
        var text = StrTable()
        if _text_labels(y, context, text):
            # the door's `_text_codes` :718 on kind 18's held class table (no x_prep binding needed: `host`)
            var held = _le_hold_on(model, fields, mode, cats, classes, context, True)
            var done = PythonObject(None)
            try:
                done = _le_text_codes(text, held, context)
            finally:
                _le_free(held)
            _ = text.points
            if done is not None:
                return done
    var values = _flatten_labels(y, context)
    var n = len(values)
    if n == 0:
        return classical_wrap_array(native_array_empty("i"), Python.tuple(0), "<i4", "C", _out(context))
    var words = List[Float64]()
    var unused_ints = False
    if cats is None or not _numeric_label_words(values, words, unused_ints, False, context):
        var native = _str_codes(classes, values, False, context)
        if native is not None:
            if Int(py=native[2]) != 0:
                raise Error(String(UNSEEN) + ": " + _text(native[1]))
            return native[0]
        # One borrowed read and one C dict probe per label into the result
        # (p3_dict_codes, as `_object_codes`), -1 for an unseen label; the
        # refusal names the first five unseen labels in label order. No
        # Python `in` / subscript call per label.
        var index = _object_index(classes)
        # lane fix-output-zero-fill (2026-11-14): unfilled; p3_dict_codes writes every label's code (-1 unseen).
        var store = native_array_unfilled("i", n)
        var codes = classical_wrap_array(store, Python.tuple(n), "<i4", "C", _out(context))
        var address = Int(py=classical_address(codes))
        p3_dict_codes(index, values, address, -1)
        var dest = I32P(unsafe_from_address=address)
        var unseen = List[Int](length=5, fill=0)
        var count = 0
        for i in range(n):  # native data loop (not a driver loop): native scan for unseen labels (no CPython call)
            if dest[i] < 0:
                if count < 5:
                    unseen[count] = i
                count += 1
        _ = codes  # keep the Python object alive through the native reads above
        if count > 0:
            var first = Python.list()
            for u in range(min(count, 5)):  # driver-loop: over the first five unseen labels
                _ = py_call(first.append, values[unseen[u]])
            raise Error(String(UNSEEN) + ": " + _text(first))
        return codes
    # Numeric labels from a Python list among numeric classes: the label words read above (`words`) handed in place
    # to kind 18's list program over the held class words (the door's EncProg run, its `_own_cats` read gone).
    var k = Int(py=cats.size)
    var held = _le_hold(model, fields, mode, cats, classes, context)
    var codes = PythonObject(None)
    try:
        var host = prep_label_list_layout(n, k, held.plan.params[1] != 0.0, held.plan.route.flags)
        var arena = xprep_storage(host, context)
        var call = member_call_of(held.plan, held.state)
        call.x = MemberMatrix(Int(words.unsafe_ptr()), n, 1, MEMBER_F64)
        call.dst = MemberMatrix(Int(py=arena[1]), 1, host)
        call.flags = MEMBER_DST_ARENA
        call.value = Float64(PREP_LABEL_WORDS)
        _le_run(held.plan, call, MEMBER_OP_TRANSFORM, PythonObject(None), context)
        codes = _take_i32(_le_ran(arena, PythonObject(None)), Int(call.value), n, -1, context)
    finally:
        _le_free(held)
    _ = words^  # read in place by the member
    return codes


def _le_buffer_codes(b: LabelBuf, k: Int, held: LeHeld, context: PythonObject) raises -> PythonObject:
    """The buffer route's run on the held state (the door's `_le_transform_device` :938): the codes, or None for an
    unknown label (the label input step names the refusal)."""
    var lay = prep_label_transform_layout(b.kind, b.n, b.nw // b.n, k, held.plan.params[1] != 0.0,
                                          held.plan.route.flags)
    var call = member_call_of(held.plan, held.state)
    var ran = _le_buffer_run(held.plan, call, MEMBER_OP_TRANSFORM, b, b.kind, lay[0], lay[1], context)
    if call.value == _LE_NONE:  # OUT_MARK (codes in the output region) is negative and not None
        return PythonObject(None)
    return _take_i32(ran, Int(call.value), b.n, -1, context)


def _le_text_codes(text: StrTable, held: LeHeld, context: PythonObject) raises -> PythonObject:
    """The 'U' route's run on the held CLASS TABLE (the door's `_text_codes` :718): the codes, the unseen refusal
    in the door's words, or None when the classes are not all str (the label input step answers)."""
    var n = len(text.starts)
    # lane fix-output-zero-fill (2026-11-14): unfilled; the member writes every label's index (-1 unseen).
    var written = classical_wrap_array(native_array_unfilled("i", n), Python.tuple(n), "<i4", "C", _out(context))
    var rows = List[Int](length=5, fill=0)
    var call = member_call_of(held.plan, held.state)
    call.x = MemberMatrix(Int(UnsafePointer(to=text)), n, _LE_TABLE_LAYOUT)
    call.dst = MemberMatrix(Int(py=classical_address(written)), n, 1, MEMBER_I32)
    call.y = MemberMatrix(Int(rows.unsafe_ptr()), 5, 1, MEMBER_I64)
    call.value = Float64(PREP_LABEL_TEXT)
    _le_run(held.plan, call, MEMBER_OP_TRANSFORM, PythonObject(None), context, False)
    _ = len(rows)  # written by the member's RUN above
    if call.value < 0.0:
        return PythonObject(None)
    var count = Int(call.value)
    if count != 0:
        var first = Python.list()
        var base = Int(text.points.unsafe_ptr())
        for u in range(min(count, 5)):  # driver-loop: over the first five unseen labels
            var row = rows[u]
            _ = py_call(first.append, pack_ucs4_str(base + text.starts[row] * 4, text.lengths[row]))
        raise Error(String(UNSEEN) + ": " + _text(first))
    return written


def _le_inverse(model: PythonObject, y: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = prep_keys()
    var fields = py_fields(model)
    _check_fitted(fields, "LabelEncoder")
    var cats = py_item(fields, nk[].k__cats)
    var classes = py_item(fields, nk[].k__classes)
    if cats is not None:
        # the door's `_le_inverse_device` :1034 on kind 18: an integer or float code buffer over numeric classes
        var lb = _label_buffer(y, context)
        if lb:
            var b = lb.value().copy()
            # the door's order: the class kind read, then the fitted classes admitted (a miss: `_le_state`'s `_input`)
            var ints = labels_label_kind(classes, context) == "int"
            var held = _le_hold(model, fields, py_item(fields, nk[].k_numeric_mode_), cats, classes, context)
            try:
                var host = prep_label_inverse_layout(b.kind, b.n, b.nw // b.n, Int(py=cats.size), ints,
                                                     held.plan.params[1] != 0.0, held.plan.route.flags)
                var call = member_call_of(held.plan, held.state)
                var ran = _le_buffer_run(held.plan, call, MEMBER_OP_INVERSE_TRANSFORM, b,
                                         b.kind + (PREP_LABEL_INTS if ints else 0), host, 0, context)
                return _class_words(ran, Int(call.value), b.n, ints, context)
            finally:
                _le_free(held)
    # str classes or a Python code list: the codes read once, range-checked
    # (an integer code array by ONE buffer read, a list by the label input step)
    var codes = List[Int]()
    if not _code_buffer(y, context, codes):
        codes = _int64_codes(_flatten_labels(y, context))
    var k = len(classes)
    for i in range(len(codes)):  # native data loop (not a driver loop): native range check of the code words (no CPython call)
        if codes[i] < 0 or codes[i] >= k:
            raise Error(UNSEEN)
    return _class_list(classes, codes, context)


# ---------------------------------------------------------------- LabelBinarizer
def _lb_fit(model: PythonObject, y: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = prep_keys()
    var b = _builtins()
    var fields = py_fields(model)
    if _truth(py_item(fields, nk[].k_sparse_output)):
        raise Error("NotImplementedError: mojolearn: LabelBinarizer(sparse_output=True) is not implemented")
    var integral = py_item(context, nk[].k_labels_integral_type)
    var neg = py_item(fields, nk[].k_neg_label)
    var pos = py_item(fields, nk[].k_pos_label)
    if not (Bool(py=py_call(b.isinstance, neg, integral)) and Bool(py=py_call(b.isinstance, pos, integral))
            and _truth(py_call(native_loaded_module("operator").lt, neg, pos))):
        raise Error("mojolearn: neg_label must be an integer below pos_label")
    var mode = _default_mode(context)
    py_setitem(fields, nk[].k_numeric_mode_, mode)
    var ind = _multilabel_indicator(y, context)
    if ind:
        var columns = _range_classes(Int(py=ind.value().shape[1]))
        py_setitem(fields, nk[].k__classes, columns)
        py_setitem(fields, nk[].k__cats, PythonObject(None))
        py_setitem(fields, nk[].k_classes_, _classes_array(columns, context))
        py_setitem(fields, nk[].k_y_type_, PythonObject(MULTILABEL))
        return model
    # The door's `_fit_labels` then classes_ (lane L6f: LabelEncoder's fit on kind 18, `_le_fit_state`: `_classes`,
    # `_cats`, classes_ in that order, and the hold). A multilabel fit (above) makes no state: the first transform's
    # hold builds it once (`_le_state`), as for a reloaded model.
    _ = _le_fit_state(model, fields, mode, y, False, context)
    var classes = py_item(fields, nk[].k__classes)
    py_setitem(fields, nk[].k_y_type_, PythonObject("binary" if len(classes) <= 2 else "multiclass"))
    return model


# Lane L6f: LabelBinarizer's fit, transform and inverse_transform run on the Prep member kind 18 (core/prep_member.mojo
# `_binarize_label`, `_unbinarize_label`; its fit is LabelEncoder's `_le_fit_state`), held by THE HOLD of the
# LabelEncoder section (`_le_hold`: the same fitted fields `_cats`, `_classes`). Routes, door (774fab9e82) beside
# member: `_lb_transform_indicator` :1526 -> PREP_LABEL_INDICATOR; `_lb_transform_device` :1545 -> the buffer form;
# `_text_codes(as_float)` + `_lb_binarize_run` :1598 -> PREP_LABEL_TEXT over the held table; `_list_codes` :546 ->
# WORDS (lookup), CODES (`_str_codes`' buffer) or CODES + WORDS (`_object_code_words`); `_lb_inverse` :1628 ->
# PREP_LABEL_UNBINARIZE. The Python reads (`_multilabel_indicator`, `_text_labels`, `_flatten_labels`,
# `_numeric_label_words`, `_str_codes`, `_object_code_words`), refusals and PACK stay here in the door's order.


def _lb_bin_run(held: LeHeld, form: Int, x: MemberMatrix, n: Int, per: Int, kc: Int, K: Int, W: Int, neg: Int,
    pos: Int, pin_object: PythonObject, context: PythonObject) raises -> PythonObject:
    """One LabelBinarizer transform program on kind 18 (`form`, the caller's `x`), in this door's arena or, with
    the output in the image's output region, its output store (as `_le_buffer_run`): the (n, W) int32 output the
    door's `_take_i32` took, or None (the 'U' route with classes not all str: the door's fall-through)."""
    var lay = prep_label_binarize_layout(form, n, per, kc, K, W, held.plan.params[1] != 0.0, held.plan.route.flags)
    var words = held.plan.params.copy()
    words.append(Float64(K))
    words.append(Float64(W))
    words.append(Float64(neg))
    words.append(Float64(pos))
    var call = member_call_of(held.plan, held.state)
    call.params = Int(words.unsafe_ptr())
    call.param_count = len(words)
    call.x = x
    call.value = Float64(form)
    var arena = PythonObject(None)
    var store = PythonObject(None)
    if lay[1] > 0:
        store = xprep_storage(lay[1], context)
        call.dst = MemberMatrix(Int(py=store[1]), 1, lay[1])
        call.flags = 0
    else:
        arena = xprep_storage(lay[0], context)
        call.dst = MemberMatrix(Int(py=arena[1]), 1, lay[0])
        call.flags = MEMBER_DST_ARENA
    _le_run(held.plan, call, MEMBER_OP_TRANSFORM, pin_object, context)
    _ = len(words)  # read by the member's RUN above
    if call.value == _LE_NONE:
        return PythonObject(None)
    return _take_i32(_le_ran(arena, store), Int(call.value), n, W, context)


def _lb_held_bin(model: PythonObject, fields: PythonObject, mode: PythonObject, cats: PythonObject,
    classes: PythonObject, form: Int, x: MemberMatrix, n: Int, per: Int, K: Int, W: Int, neg: Int, pos: Int,
    pin_object: PythonObject, context: PythonObject) raises -> PythonObject:
    # THE HOLD, then one `_lb_bin_run`, a loose state freed after it.
    var held = _le_hold(model, fields, mode, cats, classes, context)
    var done = PythonObject(None)
    try:
        done = _lb_bin_run(held, form, x, n, per, Int(py=cats.size) if cats is not None else 0, K, W, neg, pos,
                           pin_object, context)
    finally:
        _le_free(held)
    return done


def _lb_transform(model: PythonObject, y: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = prep_keys()
    var b = _builtins()
    # UNPACK: the fitted state and the parameters, read once.
    var fields = py_fields(model)
    _check_fitted(fields, "LabelBinarizer")
    var classes = py_item(fields, nk[].k__classes)
    var cats = py_item(fields, nk[].k__cats)
    var mode = py_item(fields, nk[].k_numeric_mode_)
    var y_type = String(py_item(fields, nk[].k_y_type_))
    var neg = Int(py=py_call(b.int, py_item(fields, nk[].k_neg_label)))
    var pos = Int(py=py_call(b.int, py_item(fields, nk[].k_pos_label)))
    var ind = _multilabel_indicator(y, context)
    if ind or y_type == MULTILABEL:
        if y_type != MULTILABEL:
            raise Error("mojolearn: The object was not fitted with multilabel input.")
        if not ind:
            raise Error("mojolearn: y is not a multilabel indicator; the binarizer was fitted with one")
        # A multilabel indicator (the door's `_lb_transform_indicator` :1526): each nonzero entry pos_label.
        var arr = ind.value()
        var rows = Int(py=arr.shape[0])
        var cols = Int(py=arr.shape[1])
        if cols != len(classes):
            raise Error("mojolearn: classes " + _text(classes) + " mismatch with the " + String(cols)
                        + " label columns in y")
        var matrix = MemberMatrix(Int(py=classical_address(arr)), rows, cols)
        var got = _lb_held_bin(model, fields, mode, cats, classes, PREP_LABEL_INDICATOR, matrix, rows, cols, cols, cols,
                               neg, pos, arr, context)
        _ = arr  # read by the RUN above
        return got
    var K = len(classes)
    var binary = K <= 2
    var W = 1 if binary else K
    if cats is not None and K > 1:
        var lb = _label_buffer(y, context)
        if lb:
            # the door's `_lb_transform_device` :1545: the raw words up, the codes and the dense output on the device
            var b = lb.value().copy()
            var per = b.nw // b.n
            var got = _lb_held_bin(model, fields, mode, cats, classes, PREP_LABEL_BINARIZE + b.kind,
                                   MemberMatrix(Int(py=classical_address(b.words)), b.n, per), b.n, per, K, W, neg,
                                   pos, b.words, context)
            _ = b.words  # read by the RUN above
            return got
    # str, object or list labels: their float codes made here or by the member (the door's :1588-1607 order).
    if cats is None:
        var text = StrTable()
        if _text_labels(y, context, text):
            # A 'U' label vector: the float codes over the held class table (the door's `_text_codes`, as_float).
            var tn = len(text.starts)
            var got = _lb_held_bin(model, fields, mode, cats, classes, PREP_LABEL_BINARIZE + PREP_LABEL_TEXT,
                                   MemberMatrix(Int(UnsafePointer(to=text)), tn, _LE_TABLE_LAYOUT), tn, 1, K, W, neg,
                                   pos, PythonObject(None), context)
            _ = text.points  # read by the RUN above
            if got is not None:
                return got
    var values = _flatten_labels(y, context)
    var n = len(values)
    # the door's `_list_codes` :546, in its order
    var words = List[Float64]()
    var unused_ints = False
    if cats is not None and _numeric_label_words(values, words, unused_ints, False, context):
        var got = _lb_held_bin(model, fields, mode, cats, classes, PREP_LABEL_BINARIZE + PREP_LABEL_WORDS,
                               MemberMatrix(Int(words.unsafe_ptr()), n, 1, MEMBER_F64), n, 1, K, W, neg, pos,
                               PythonObject(None), context)
        _ = words^  # read in place by the member
        return got
    var native = _str_codes(classes, values, True, context) if n > 0 else PythonObject(None)
    if native is not None:
        var codes = native[0]
        var got = _lb_held_bin(model, fields, mode, cats, classes, PREP_LABEL_BINARIZE + PREP_LABEL_CODES,
                               MemberMatrix(Int(py=classical_address(codes)), n, 1), n, 1, K, W, neg, pos, codes,
                               context)
        _ = codes  # read by the RUN above
        return got
    var object_words = _object_code_words(classes, values)
    var got = _lb_held_bin(model, fields, mode, cats, classes,
                           PREP_LABEL_BINARIZE + PREP_LABEL_CODES + PREP_LABEL_WORDS,
                           MemberMatrix(Int(object_words.unsafe_ptr()), n, 1, MEMBER_F64), n, 1, K, W, neg, pos,
                           PythonObject(None), context)
    _ = object_words^  # read in place by the member
    return got


def _threshold(fields: PythonObject, threshold: PythonObject) raises -> Float64:
    var nk = prep_keys()
    # threshold, or halfway between neg_label and pos_label.
    if threshold is None:
        var b = _builtins()
        return Float64(Int(py=py_call(b.int, py_item(fields, nk[].k_pos_label))) + Int(py=py_call(b.int, py_item(fields, nk[].k_neg_label)))) / 2.0
    return Float64(py=py_call(_builtins().float, threshold))


def _lb_inverse(model: PythonObject, y: PythonObject, threshold: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = prep_keys()
    # UNPACK: the fitted state, Y, the target kind, the threshold and (for
    # numeric classes) the class words, read once into the typed request.
    var fields = py_fields(model)
    _check_fitted(fields, "LabelBinarizer")
    var classes = py_item(fields, nk[].k__classes)
    var cats = py_item(fields, nk[].k__cats)
    var entries = scaler_entries(model, py_item(fields, nk[].k_numeric_mode_), context)
    var values = xprep_values(y, entries, context)
    var n = Int(py=values[3])
    var W = Int(py=values[4])
    var K = len(classes)
    var y_type = String(py_item(fields, nk[].k_y_type_))
    var target = LAB_Y_BINARY
    var t = 0.0
    if y_type == MULTILABEL:
        target = LAB_Y_MULTILABEL
        if W != K:
            raise Error("mojolearn: Y has " + String(W) + " columns, expected " + String(K))
        t = _threshold(fields, threshold)
    elif y_type == "multiclass":
        target = LAB_Y_MULTICLASS
        if W != K:
            raise Error("mojolearn: Y has " + String(W) + " columns, expected " + String(K))
    else:
        if W > 2:
            raise Error("mojolearn: output_type='binary', but y.shape = (" + String(n) + ", " + String(W) + ")")
        # the last column against the threshold, one code per row (c2_bin_code)
        t = _threshold(fields, threshold)
    # numeric classes: each code's class gathered on the device (kind 18 doubles the class words for one class, as
    # this door's table did); lane L6f: the program runs on the held state (`_unbinarize_label`).
    var gather = target != LAB_Y_MULTILABEL and cats is not None
    var ints = False
    if gather:
        ints = labels_label_kind(classes, context) == "int"
    # X's record read before the hold (wave 7 round 3, R3-PREP; THE SAFETY RULES 4: nothing that can raise between
    # a loose state's import and the try that frees it).
    var x = prep_record_x(values)
    var held = _le_hold(model, fields, py_item(fields, nk[].k_numeric_mode_), cats, classes, context)
    var ran = PythonObject(None)
    var result_word = 0
    try:
        var kc = Int(py=cats.size) if gather else 0  # the class words the door's table held (`_own_cats`)
        var host = prep_label_unbinarize_layout(target, n, W, K, kc, gather, ints, held.plan.params[1] != 0.0,
                                                held.plan.route.flags)
        var words = held.plan.params.copy()
        words.append(Float64(target))
        words.append(Float64(K))
        words.append(Float64(W))
        words.append(t)
        var call = member_call_of(held.plan, held.state)
        call.params = Int(words.unsafe_ptr())
        call.param_count = len(words)
        call.x = x.x
        call.row_index = x.row_index
        call.value = Float64(PREP_LABEL_UNBINARIZE + (PREP_LABEL_GATHER if gather else 0)
                             + (PREP_LABEL_INTS if ints else 0))
        var arena = xprep_storage(host, context)
        call.dst = MemberMatrix(Int(py=arena[1]), 1, host)
        call.flags = MEMBER_DST_ARENA
        _le_run(held.plan, call, MEMBER_OP_INVERSE_TRANSFORM, x.record[1], context)
        _ = len(words)  # read by the member's RUN above
        result_word = Int(call.value)
        ran = _le_ran(arena, PythonObject(None))
    finally:
        _le_free(held)
    _ = x^  # X's record (its words and fold rows) lives past the RUN
    # PACK
    if target == LAB_Y_MULTILABEL:
        return _take_i32(ran, result_word, n, W, context)
    if not gather:
        # str classes: the codes come back for the explicit object-label
        # decode. The code words read natively from the program's float32
        # result (its address read once, not one `ran[0][1]` lookup per row).
        var idx = List[Int](length=n, fill=0)
        if K != 1:
            var words = F32P(unsafe_from_address=Int(py=ran[0][1]))
            for i in range(n):  # native data loop (not a driver loop): native read of one code per row (no CPython call)
                idx[i] = Int(words[result_word + i])
            _ = ran  # keep the result alive through the native reads above
        return _class_list(classes, idx, context)
    return _class_words(ran, result_word, n, ints, context)


# ---------------------------------------------------------------- MultiLabelBinarizer
@fieldwise_init
struct MLBFlat(Copyable, Movable):
    """`_MLBFlat`: the label sets as one int64 label buffer and int32 row offsets."""
    var n: Int
    var lb: LabelBuf
    var offs: PythonObject


def _mlb_flat(y: PythonObject, context: PythonObject) raises -> Optional[MLBFlat]:
    """`_mlb_flat(y)`: list or tuple rows that are lists, tuples or sets of
    plain ints as one int64 label buffer and the row offsets; None (the label
    input step) for anything else, an int outside int64 or no label at all."""
    var b = _builtins()
    if not Bool(py=py_call(b.isinstance, y, Python.tuple(b.list, b.tuple))):
        return None
    var nrows = len(y)
    if nrows == 0:
        return None
    # Lane list-input-loops (2026-11-12): the rows are held natively (a set
    # row listed once) with their kind, every label read borrowed from the
    # row's C storage and its class compared by word: no Python list of
    # rows, no boxed subscript, no PythonObject per label.
    var list_word = Int(b.list._obj_ptr)
    var tuple_word = Int(b.tuple._obj_ptr)
    var set_word = Int(b.set._obj_ptr)
    var frozenset_word = Int(b.frozenset._obj_ptr)
    var int_word = Int(b.int._obj_ptr)
    var y_word = p3_type_word(y._obj_ptr)
    var y_exact = y_word == list_word or y_word == tuple_word
    # fb-metrics (2026-11-17; MultiLabelBinarizer fit 2.0-2.2x vs 0.8.55):
    # a set row is walked by its C iterator in both passes (0.8.55 chained
    # the rows in C), not copied into a fresh Python list per row first.
    ref cpy = Python().cpython()
    var table = cpython_table()
    var rows = List[PythonObject](capacity=nrows)
    var row_kind = List[Int](capacity=nrows)  # 0 list, 1 tuple, 2 set or frozenset
    for i in range(nrows):  # list-input: one borrowed read per row of the caller's Python label rows (ragged, no buffer form)
        var row = PythonObject(from_borrowed=p3_item(y, i, y_word == tuple_word)) if y_exact else y[i]
        var w = p3_type_word(row._obj_ptr)
        if w == list_word or w == tuple_word:
            rows.append(row)
            row_kind.append(1 if w == tuple_word else 0)
        elif w == set_word or w == frozenset_word:
            rows.append(row)
            row_kind.append(2)
        else:
            return None
    var total = 0
    for i in range(nrows):  # list-input: one read per row of the caller's Python label rows (ragged, no buffer form)
        var m = len(rows[i])
        if row_kind[i] == 2:
            var raw_it = table[].PyObject_GetIter(rows[i]._obj_ptr)
            if not raw_it:
                raise cpy.unsafe_get_error()
            var it = PythonObject(from_owned=raw_it)
            for _ in range(m):  # list-input: one class-word check per label of a Python label set, by its C iterator
                var raw = table[].PyIter_Next(it._obj_ptr)
                if not raw:
                    if cpy.PyErr_Occurred():
                        raise cpy.unsafe_get_error()
                    raise Error("RuntimeError: a label set changed size during iteration")
                var label = PythonObject(from_owned=raw)
                if p3_type_word(label._obj_ptr) != int_word:
                    return None
        else:
            for j in range(m):  # list-input: one borrowed class-word check per label of a ragged Python label set
                if p3_type_word(p3_item(rows[i], j, row_kind[i] == 1)) != int_word:
                    return None
        total += m
    if total == 0 or total > LABEL_WORDS_MAX or 2 * total > LABEL_WORDS_MAX:
        return None
    # Each exact int is read with PyLong_AsLongLong (an int outside int64
    # sets OverflowError, which is cleared and takes the label input step):
    # no Python rich comparison or Int conversion per label (p3-prep).
    var nw = 2 * total
    var words = classical_wrap_array(native_array_zeros("i", nw), Python.tuple(nw), "<i4", "C", _out(context))
    var dest = I64P(unsafe_from_address=Int(py=classical_address(words)))
    var offs = classical_wrap_array(native_array_zeros("i", nrows + 1), Python.tuple(nrows + 1), "<i4", "C", _out(context))
    var od = I32P(unsafe_from_address=Int(py=classical_address(offs)))
    _ = words  # keep the Python object alive through the native call above
    _ = offs  # keep the Python object alive through the native call above
    var at = 0
    for i in range(nrows):  # list-input: one read per row of the caller's Python label rows (ragged, no buffer form)
        var m = len(rows[i])
        if at + m > total:
            raise Error("RuntimeError: a label row changed size during iteration")
        if row_kind[i] == 2:
            # the same unmodified set iterates in the same order as the check pass
            var raw_it = table[].PyObject_GetIter(rows[i]._obj_ptr)
            if not raw_it:
                raise cpy.unsafe_get_error()
            var it = PythonObject(from_owned=raw_it)
            for _ in range(m):  # list-input: one PyLong_AsLongLong per label of a Python label set, by its C iterator
                var raw = table[].PyIter_Next(it._obj_ptr)
                if not raw:
                    if cpy.PyErr_Occurred():
                        raise cpy.unsafe_get_error()
                    raise Error("RuntimeError: a label set changed size during iteration")
                var label = PythonObject(from_owned=raw)
                var word = table[].PyLong_AsLongLong(label._obj_ptr)
                if word == -1 and cpy.PyErr_Occurred():
                    cpython_table()[].PyErr_Clear()
                    return None
                dest[at] = word
                _ = words  # keep the Python object alive through the native call above
                at += 1
        else:
            for j in range(m):  # list-input: one borrowed PyLong_AsLongLong per label of a ragged Python label set
                var word = table[].PyLong_AsLongLong(p3_item(rows[i], j, row_kind[i] == 1))
                if word == -1 and cpy.PyErr_Occurred():
                    cpython_table()[].PyErr_Clear()
                    return None
                dest[at] = word
                _ = words  # keep the Python object alive through the native call above
                at += 1
        od[i + 1] = Int32(at)
        _ = offs  # keep the Python object alive through the native call above
    _ = len(rows)  # keep the rows alive through the borrowed label reads above
    return MLBFlat(nrows, LabelBuf(3, words, total, nw, False), offs)


# Lane L6f: MultiLabelBinarizer's fit and transform run on the Prep member kind 18 (core/prep_member.mojo
# `_mlb_label`; its fit is `_label_fit_state` with `mlb`), held by THE HOLD of the LabelEncoder section. Routes,
# door (774fab9e82) beside member: `_fit_flat` :1894 (`_label_fit_device` of the flat buffer) -> the buffer FIT;
# the rows' flat list (`_label_classes`) -> the WORDS or OBJECT FIT; `_mlb_transform_flat` :1874 -> PREP_LABEL_ROWS;
# the ragged route :1973-1998 (`_list_codes` + `lab_scatter_ones_stage`) -> PREP_LABEL_SCATTER. The Python reads
# (`_mlb_flat`, `_rows_lists`, the flat list and each label's row), the given-classes branch and the inverse
# (Python objects per picked class) stay here in the door's order.


def _mlb_run(held: LeHeld, form: Int, x: MemberMatrix, y: MemberMatrix, m: Int, per: Int, kc: Int, K: Int,
    rows: Int, pin_object: PythonObject, y_object: PythonObject, context: PythonObject) raises -> PythonObject:
    """One MultiLabelBinarizer transform program on kind 18 (`_mlb_program`), in this door's arena or its output
    store (as `_lb_bin_run`): the (rows, K) int32 indicator the door's `_take_i32` took."""
    var lay = prep_label_mlb_layout(form, m, per, kc, K, rows, held.plan.params[1] != 0.0, held.plan.route.flags)
    var words = held.plan.params.copy()
    words.append(Float64(K))
    words.append(Float64(rows))
    var call = member_call_of(held.plan, held.state)
    call.params = Int(words.unsafe_ptr())
    call.param_count = len(words)
    call.x = x
    call.y = y
    call.value = Float64(form)
    var arena = PythonObject(None)
    var store = PythonObject(None)
    if lay[1] > 0:
        store = xprep_storage(lay[1], context)
        call.dst = MemberMatrix(Int(py=store[1]), 1, lay[1])
        call.flags = 0
    else:
        arena = xprep_storage(lay[0], context)
        call.dst = MemberMatrix(Int(py=arena[1]), 1, lay[0])
        call.flags = MEMBER_DST_ARENA
    _le_run_pins(held.plan, call, MEMBER_OP_TRANSFORM, pin_object, y_object, context, True)
    _ = len(words)  # read by the member's RUN above
    return _take_i32(_le_ran(arena, store), Int(call.value), rows, K, context)


def _mlb_held_run(model: PythonObject, fields: PythonObject, cats: PythonObject, classes: PythonObject, form: Int,
    x: MemberMatrix, y: MemberMatrix, m: Int, per: Int, rows: Int, pin_object: PythonObject, y_object: PythonObject,
    context: PythonObject) raises -> PythonObject:
    # THE HOLD, then one `_mlb_run`, a loose state freed after it.
    var nk = prep_keys()
    var held = _le_hold(model, fields, py_item(fields, nk[].k_numeric_mode_), cats, classes, context)
    var done = PythonObject(None)
    try:
        done = _mlb_run(held, form, x, y, m, per, Int(py=cats.size) if cats is not None else 0, len(classes), rows,
                        pin_object, y_object, context)
    finally:
        _le_free(held)
    return done


def _mlb_transform_flat(model: PythonObject, fl: MLBFlat, context: PythonObject) raises -> PythonObject:
    var nk = prep_keys()
    # `_transform_flat` (the door's :1874): the int32 indicator from one program on kind 18 (PREP_LABEL_ROWS), the
    # flat labels and the row offsets offered as their pins (the door owned both).
    var fields = py_fields(model)
    var cats = py_item(fields, nk[].k__cats)
    var classes = py_item(fields, nk[].k__classes)
    var lb = fl.lb.copy()
    var per = lb.nw // lb.n
    var got = _mlb_held_run(model, fields, cats, classes, PREP_LABEL_ROWS + lb.kind,
                            MemberMatrix(Int(py=classical_address(lb.words)), lb.n, per),
                            MemberMatrix(Int(py=classical_address(fl.offs)), fl.n + 1, 1, MEMBER_I32), lb.n, per, fl.n,
                            lb.words, fl.offs, context)
    _ = lb.words  # read by the RUN above
    _ = fl.offs
    return got


def _rows_lists(y: PythonObject) raises -> PythonObject:
    # [list(row) for row in y]
    var b = _builtins()
    var rows = py_call(b.list, y)
    var n = len(rows)
    var list_fn = b.list
    var result = _new_list(n)
    for i in range(n):  # list-input: one borrowed row read and one list() per row of the caller's ragged label sets (no buffer form), presized result
        _list_put(result, i, py_call(list_fn, PythonObject(from_borrowed=p3_item(rows, i, False))))
    return result


def _mlb_fit(model: PythonObject, y: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = prep_keys()
    var b = _builtins()
    var fields = py_fields(model)
    if _truth(py_item(fields, nk[].k_sparse_output)):
        raise Error("NotImplementedError: mojolearn: MultiLabelBinarizer(sparse_output=True) is not implemented")
    var mode = _default_mode(context)
    py_setitem(fields, nk[].k_numeric_mode_, mode)
    if py_item(fields, nk[].k_classes) is not None:
        py_setitem(fields, nk[].k__classes, py_call(b.list, py_item(fields, nk[].k_classes)))
        py_setitem(fields, nk[].k__given, PythonObject(True))
        py_setitem(fields, nk[].k__cats, PythonObject(None))
    else:
        # The door's `_fit_flat(_mlb_flat(y))`, else the rows' flat list (`_label_classes`), on kind 18 with its PACK
        # (`_classes`, `_cats`, `_given`, classes_) and the hold (lane L6f).
        var fl = _mlb_flat(y, context)
        _ = _label_fit_state(model, fields, mode, y, False, context, True,
                             Optional[LabelBuf](fl.value().lb.copy()) if fl else Optional[LabelBuf](None))
        return model
    py_setitem(fields, nk[].k_classes_, _classes_array(py_item(fields, nk[].k__classes), context))
    return model


def _mlb_fit_transform(model: PythonObject, y: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = prep_keys()
    var fields = py_fields(model)
    if py_item(fields, nk[].k_classes) is None and not _truth(py_item(fields, nk[].k_sparse_output)):
        var fl = _mlb_flat(y, context)
        if fl:
            var mode = _default_mode(context)
            py_setitem(fields, nk[].k_numeric_mode_, mode)
            # The fit on kind 18 (lane L6f): the flat buffer first, else the rows' list, as the door's `_mlb_fit`
            # would refit them (it ran `_fit_flat` again on the rows and failed the same way); then the transform.
            var route = _label_fit_state(model, fields, mode, y, False, context, True,
                                         Optional[LabelBuf](fl.value().lb.copy()))
            if Int(py=route) == 1:
                return _mlb_transform_flat(model, fl.value(), context)
            return _mlb_transform(model, _rows_lists(y), context)
    var rows = _rows_lists(y)
    _ = _mlb_fit(model, rows, context)
    return _mlb_transform(model, rows, context)


def _mlb_transform(model: PythonObject, y: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = prep_keys()
    var fields = py_fields(model)
    _check_fitted(fields, "MultiLabelBinarizer")
    var classes = py_item(fields, nk[].k__classes)
    var cats = py_item(fields, nk[].k__cats)
    if cats is not None and len(classes) > 0:
        var fl = _mlb_flat(y, context)
        if fl:
            return _mlb_transform_flat(model, fl.value(), context)
    var rows = _rows_lists(y)
    var n = len(rows)
    var K = len(classes)
    var flat = Python.list()
    var owner = List[Float64]()
    var extend_fn = flat.extend
    for i in range(n):  # list-input: one borrowed row read and one list.extend per row of the caller's ragged label sets (no buffer form), not one append per label
        var row = PythonObject(from_borrowed=p3_item(rows, i, False))
        var m = len(row)
        _ = py_call(extend_fn, row)
        for _ in range(m):  # native data loop (not a driver loop): the row's owner words (no CPython call)
            owner.append(Float64(i))
    # UNPACK: the labels' float codes in the door's `_list_codes` :546 order (none when no row holds a label) and
    # each label's row; RUN on kind 18 (PREP_LABEL_SCATTER, lane L6f), the words read in place.
    var m = len(flat)
    var rows_of = MemberMatrix(Int(owner.unsafe_ptr()), m, 1, MEMBER_F64)
    var got = PythonObject(None)
    if m == 0:
        got = _mlb_held_run(model, fields, cats, classes, PREP_LABEL_SCATTER, MemberMatrix(), rows_of, 0, 1, n,
                            PythonObject(None), PythonObject(None), context)
    else:
        var words = List[Float64]()
        var unused_ints = False
        if cats is not None and _numeric_label_words(flat, words, unused_ints, False, context):
            got = _mlb_held_run(model, fields, cats, classes, PREP_LABEL_SCATTER + PREP_LABEL_WORDS,
                                MemberMatrix(Int(words.unsafe_ptr()), m, 1, MEMBER_F64), rows_of, m, 1, n,
                                PythonObject(None), PythonObject(None), context)
        else:
            var native = _str_codes(classes, flat, True, context)
            if native is not None:
                var codes = native[0]
                got = _mlb_held_run(model, fields, cats, classes, PREP_LABEL_SCATTER + PREP_LABEL_CODES,
                                    MemberMatrix(Int(py=classical_address(codes)), m, 1), rows_of, m, 1, n, codes,
                                    PythonObject(None), context)
                _ = codes  # read by the RUN above
            else:
                var object_words = _object_code_words(classes, flat)
                got = _mlb_held_run(model, fields, cats, classes, PREP_LABEL_SCATTER + PREP_LABEL_CODES
                                    + PREP_LABEL_WORDS, MemberMatrix(Int(object_words.unsafe_ptr()), m, 1, MEMBER_F64),
                                    rows_of, m, 1, n, PythonObject(None), PythonObject(None), context)
                _ = object_words^  # read in place by the member
        _ = words^  # read in place by the member
    _ = owner^  # each label's row, read in place by the member
    return got


def _mlb_inverse_direct(classes: PythonObject, k: Int, yt: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_mlb_inverse` of a C-ordered 2-D numeric indicator (a mojolearn Array
    or an ndarray, int32 / int64 / float32 / float64, (n, k) wide): the set
    cells are found by one native scan of the buffer and only the picked
    classes and the row tuples become Python objects (p3-prep). None for any
    other input (the general walk below). A nonzero or NaN cell is set, as
    the Python truth test reads it."""
    var nk = prep_keys()
    var b = _builtins()
    var ndarray = py_get(context, nk[].k_ndarray)
    var is_array = py_type(yt) is py_item(context, nk[].k_array_class)
    if not is_array and (ndarray is None or py_type(yt) is not ndarray):
        return None
    if Int(py=yt.ndim) != 2 or Int(py=yt.shape[1]) != k:
        return None
    var dtype = String(yt.dtype) if is_array else String(yt.dtype.str)
    var c_order = (String(yt.order) == "C") if is_array else Bool(py=yt.flags.c_contiguous)
    if not c_order:
        return None
    var code = 0
    if dtype == "<i4":
        code = 1
    elif dtype == "<i8":
        code = 2
    elif dtype == "<f4":
        code = 3
    elif dtype == "<f8":
        code = 4
    else:
        return None
    var n = Int(py=yt.shape[0])
    var address = Int(py=classical_address(yt))
    var out = Python.list()
    for i in range(n):  # list-output: one tuple per row of the public list-of-tuples result
        var picked = Python.list()
        for j in range(k):  # list-output: one native read per indicator cell; Python objects only for the hits
            var at = i * k + j
            var hit: Bool
            if code == 1:
                hit = I32P(unsafe_from_address=address)[at] != 0
            elif code == 2:
                hit = I64P(unsafe_from_address=address)[at] != 0
            elif code == 3:
                hit = F32P(unsafe_from_address=address)[at] != 0
            else:
                hit = F64P(unsafe_from_address=address)[at] != 0
            if hit:
                _ = py_call(picked.append, classes[j])
        _ = yt  # keep the Python object alive through the native reads above
        _ = py_call(out.append, py_call(b.tuple, picked))
    return out


def _mlb_inverse(model: PythonObject, yt: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = prep_keys()
    # One tuple of labels per row: the user list of Python label tuples.
    var b = _builtins()
    var fields = py_fields(model)
    _check_fitted(fields, "MultiLabelBinarizer")
    var classes = py_item(fields, nk[].k__classes)
    var k = len(classes)
    var direct = _mlb_inverse_direct(classes, k, yt, context)
    if direct is not None:
        return direct
    var rows = py_call(yt.tolist) if Bool(py=py_call(b.hasattr, yt, "tolist")) else py_call(b.list, yt)
    var out = Python.list()
    for i in range(len(rows)):  # list-output: one tuple per row of the public list-of-tuples result
        var row = py_call(b.list, rows[i])
        var picked = Python.list()
        for j in range(len(row)):  # list-output: one tuple per row of the public list-of-tuples result
            if _truth(row[j]):
                if j >= k:
                    _raise_python(b.IndexError, "list index out of range")
                _ = py_call(picked.append, classes[j])
        _ = py_call(out.append, py_call(b.tuple, picked))
    return out


# ---------------------------------------------------------------- the dispatch
def prep_labels_call(model: PythonObject, kind: String, op: Int, operation: String, args: PythonObject,
                     context: PythonObject) raises -> PythonObject:
    """LabelEncoder / LabelBinarizer / MultiLabelBinarizer fit(y),
    fit_transform(y), transform(y), inverse_transform(y) (LabelBinarizer:
    inverse_transform(Y, threshold))."""
    if kind == "label_encoder":
        if op == PREP_OPN_FIT:
            return _le_fit(model, args[0], context)
        if op == PREP_OPN_FIT_TRANSFORM:
            return _le_fit_transform(model, args[0], context)
        if op == PREP_OPN_TRANSFORM:
            return _le_transform(model, args[0], context)
        if op == PREP_OPN_INVERSE_TRANSFORM:
            return _le_inverse(model, args[0], context)
    elif kind == "label_binarizer":
        if op == PREP_OPN_FIT:
            return _lb_fit(model, args[0], context)
        if op == PREP_OPN_FIT_TRANSFORM:
            _ = _lb_fit(model, args[0], context)
            return _lb_transform(model, args[0], context)
        if op == PREP_OPN_TRANSFORM:
            return _lb_transform(model, args[0], context)
        if op == PREP_OPN_INVERSE_TRANSFORM:
            return _lb_inverse(model, args[0], args[1], context)
    elif kind == "multilabel_binarizer":
        if op == PREP_OPN_FIT:
            return _mlb_fit(model, args[0], context)
        if op == PREP_OPN_FIT_TRANSFORM:
            return _mlb_fit_transform(model, args[0], context)
        if op == PREP_OPN_TRANSFORM:
            return _mlb_transform(model, args[0], context)
        if op == PREP_OPN_INVERSE_TRANSFORM:
            return _mlb_inverse(model, args[0], context)
    if operation == "numeric_mode_used":
        # `numeric_mode_used()` (lane mode-readback-2): the tier word of the
        # x_prep image of this estimator's route (`context` is the route's
        # context the owner door resolved), the image `vendor_used` reads.
        # Reached only after every data operation returned above.
        return prep_context_numeric_mode_used(model, context, context["prep_builtins"].str)
    raise Error("TypeError: the native label owner does not serve " + operation)
