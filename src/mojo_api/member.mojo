# SPDX-License-Identifier: Apache-2.0
"""THE MOJO ADAPTER'S ONE GENERIC OWNER (lane MOJOAPI, 2026-12-05; OVER THE C ENTRIES since lane mojo-over-c,
2026-12-09): `Member`, a state of the core's state table, owned by a Mojo value and freed exactly once by its
destructor.

THE MOJO API IS AN ADAPTER OVER THE C INTERFACE, like the other eight (AGENTS.md part 2 "The core is Mojo only"). Every
operation of a Member, of a function call (mojo_api/functions.mojo) and of the verify (mojo_api/verify_generated.mojo)
is ONE CALL of the exported C function of the same name of the built library libmojolearn_core (capi/mojolearn_core.h;
the wrappers of mojo_api/capi_extern.mojo, linked as every other language links it: src/mojo_api/LINKING.md; lane
mojo-link-c, 2026-12-11). So a Mojo caller gets exactly what every language gets: the entry's admission, refusal
words, the core's process lock (taken at the entries) and THE CPU COLUMN BESIDE A GPU LIBRARY (device='cpu' asked of
a GPU library is served by the CPU library beside it, and every later call of that state is forwarded by the state's
library word, inside the entry). The values become the C words in ONE packer (mojo_api/capi_pack.mojo); a refused
entry raises the core's text whole (`capi_check`). This file imports nothing of the core: the header's words come
from mojo_api/capi_extern.mojo, the value forms (MemberMatrix, SchemaValue) from mojo_api/values.mojo (the parked-pin
sweep's liveness read is the C entry mojolearn_member_held: module note of `_ParkedPins`).

  construction  mojolearn_estimator_new_with_handles (by name), mojolearn_member_new (a family's NEW words),
                mojolearn_estimator_new_with_block (a construction with its array block: Member.with_block),
                mojolearn_model_load_as / mojolearn_state_load (a file, a blob), mojolearn_estimator_clone
  fit           mojolearn_member_call_named with op FIT / PARTIAL_FIT (lane behind-c-b, E1: every fit, partial fit, fit
                output, TEXT labels, a fit's keyword arrays, a fit whose outputs are a RESULT)
  call          mojolearn_member_call_named (E1: predict, transform, score, a query method, keywords, two outputs, a
                RESULT, an admit method's array and dst blocks, the list form in place)
  sizing        mojolearn_member_outputs (THE TWO-CALL PROTOCOL), mojolearn_member_call_form (E2: a fit output's
                presented form), mojolearn_member_list_counts
  attributes    mojolearn_estimator_attribute / _items / _item / _shape_n / _form / _result (by name, the class read
                once per state: `class_bytes`)
  parameters    mojolearn_estimator_get_param / _get_param_items / _get_param_times, mojolearn_estimator_set_params
  state         mojolearn_member_digest / _training_digest / _used / _shape / _export, mojolearn_model_save /
                mojolearn_state_save, mojolearn_estimator_notice, mojolearn_member_free

THREADS (capi/mojolearn_core.h "THREADS"; decided item 5, 2026-12-09): one Member is used from one thread at a time
(Movable, not Copyable: its owner's). THE CORE takes the one process-wide lock itself at its entries, which every
Member method calls: this file holds no lock of its own and starts no thread.

Ownership: `Member` is Movable and not Copyable, so exactly one value owns a state; its `__del__` frees its table
handle once (mojolearn_member_free: a state another state holds is freed by its last holder; a refusal there is
dropped: a destructor cannot raise). Buffers lent to the state (`lend_f32`) are pinned by this value and its clones,
for the STATE's life (the header's LENT rule): a state another state still holds after this value goes keeps them
parked until its last holder's free has run (`_ParkedPins`, lane thin5-g3). A view a fit or a call reads is the
caller's for that call only (the lifetime rule copies what a fitted state would read later).

Errors: every refusal raises an `Error` whose text is the core's (the entry's words, class word first); an argument
error of this file starts "ValueError: mojolearn Mojo API: ".

One member operation per call (serial by nature); the member's RUN is parallel inside as its family is.
"""
from std.memory import unsafe_memcpy, ArcPointer
from std.collections import Optional
from std.ffi import _Global
from std.sys.info import size_of  # fix-csmoke audit: `fit_output_list`'s byte count
# lane mojo-link-c: the adapter's own values and word tables (mojo_api/values.mojo; were core/member_abi.mojo,
# core/member_schema_types.mojo, core/member_lent.mojo, core/member_notice_text.mojo, core/shared_slot.mojo)
from mojo_api.values import (
    MemberMatrix, SchemaValue, SCHEMA_INTEGERS_BOOLS, lent_view_f32, dtype_bytes,
    slot_lock, slot_unlock, slot_word,
)
from mojo_api.values import WritableMatrix  # lane w682c: an array the core writes in place, lent from a `mut` borrow
# lane mojo-link-c: the header's words and the library's entries (mojo_api/capi_extern.mojo, generated from the
# headers; were the core's modules and the C root itself, called in process)
from mojo_api.capi_extern import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_DATETIME_NS, MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT,
    MEMBER_BOOL, MEMBER_I8, MEMBER_I16, MEMBER_U8, MEMBER_U16, MEMBER_U32, MEMBER_U64,  # a shaped value's element types
    # lane predict-cache: the ops of a PLAIN call (`_plain_op`) and the core's own dst check of a kept size
    MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION, MEMBER_OP_SCORE, MEMBER_OP_TRANSFORM,
    MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_PREDICT_STD, MEMBER_OP_SCORE_SAMPLES, SCHEMA_OP_NAMES,
    CAPI_CALL_KEEP_FORM, MEMBER_CLASSES_GIVEN,
    SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_BYTES, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ESTIMATOR,
    SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_VALUE_DATETIMES,
    SCHEMA_VALUE_TREE, TREE_LIST, TREE_TUPLE, TREE_DICT, TREE_ARRAY, TREE_BYTES, TREE_BIGINT, TREE_RECORD, TREE_OTHER,
    TREE_TENSOR,
    MEMBER_LAYOUT_SPARSE,
    # lane forms-c (capi/mojolearn_core.h "A TABLE X"): the words of THE TABLE X this file lays out (the core admits it
    # at the entry)
    TABLE_X, TABLE_WORDS, TABLE_COLUMN_WORDS, TABLE_COLUMN_NUMBERS, TABLE_COLUMN_CELLS, TABLE_COLUMN_CODES,
    TABLE_CELL_NONE, TABLE_CELL_TEXT,
    ADMIT_STRIDED_WORDS, MEMBER_LAYOUT_STRIDED, CAPI_SIZE_FIT_OUTPUT, CAPI_ITEMS_REFUSE, CAPI_PRESENT_NONE, CAPI_TEXT_NA,
    CAPI_DTYPE_TEXT, CAPI_DTYPE_NONE_WORD, CAPI_COLS_ZERO_WIDTH, CAPI_DEVICE_DEFAULT, CAPI_STEPS_SHIFT,
    mojolearn_member_new, mojolearn_member_free,
    mojolearn_member_call_named, mojolearn_member_outputs, mojolearn_member_list_counts,
    mojolearn_member_export, mojolearn_member_shape, mojolearn_member_digest, mojolearn_member_training_digest,
    mojolearn_member_used, mojolearn_model_save, mojolearn_model_load_as, mojolearn_model_format, mojolearn_state_save,
    mojolearn_state_load, mojolearn_estimator_new_with_handles, mojolearn_estimator_new_with_block,
    mojolearn_estimator_describe, mojolearn_estimator_attribute, mojolearn_estimator_attribute_items,
    mojolearn_estimator_attribute_item, mojolearn_estimator_attribute_shape_n, mojolearn_estimator_attribute_form,
    mojolearn_estimator_result, mojolearn_estimator_clone, mojolearn_estimator_class, mojolearn_estimator_model_format,
    mojolearn_estimator_set_params, mojolearn_estimator_get_param, mojolearn_estimator_get_param_items,
    mojolearn_estimator_method_for, mojolearn_estimator_get_param_times, mojolearn_estimator_notice, mojolearn_result_get, mojolearn_member_held,
    mojolearn_estimator_get_param_tree, mojolearn_estimator_set_attribute, mojolearn_estimator_new_framework,
    # lane adopt-rust-mojo (core-forms B1, B4, R13, R15): the class a state blob holds
    mojolearn_state_class,
    # lane behind-c-b (E2, E3): the form of the coming call (`fit_output_form`) and a get_param value's sizes
    mojolearn_member_call_form, mojolearn_estimator_get_param_sizes,
    # the answer-and-read entries of `present` and `get_params`
    mojolearn_estimator_present_read, mojolearn_estimator_get_params_read,
)
from mojo_api.capi_pack import (
    CNamed, CArrays, c_named, c_text, text_of, capi_check, capi_handshake, result_has, result_size,
    result_rank, result_shape, result_f64, result_i64, result_text_bytes, result_names, result_free, TextBuffer,
    notices_into,
)
# lane fields-form: a RESULT's one read (`ResultDir`), its element count rule and first capacity
from mojo_api.capi_pack import ResultDir, RESULT_FIELD_WORDS, RESULT_READ_FIELDS, RESULT_READ_NAMES
# the manifest's operations that change no state (generated)
from mojo_api.words_generated import op_keeps_state, category_word
from mojo_api.capi_pack import dir_has, dir_size, dir_f64, dir_i64, dir_bytes, dir_text_bytes

comptime _ARGS = "ValueError: mojolearn Mojo API: "
#: capi/mojolearn_core.h MOJOLEARN_PRESENT_NONE (an attribute whose value is Python's None)
comptime _PRESENT_NONE = CAPI_PRESENT_NONE
#: the core's INTERNAL explicit-folds splitter (core/schema/split.json, marked "internal": no public name); `FoldPairs`
#: makes its one state by this name (audit w513a)
comptime _FOLDS_SPLITTER = "_IterableCV"


def mojo_api_error(text: String) -> Error:
    """An argument refusal of the Mojo adapter itself (not the core's)."""
    return Error(_ARGS + text)


def _check_array_names(arrays: List[MemberMatrix], array_keys: List[String]) raises:
    """A named array block's names: none (the declared order) or one per array (audit matlab-mojo: the C entry reads
    one name per array of the block, so a shorter list was read past its end; once per call, before the block is laid
    out)."""
    if len(array_keys) != 0 and len(array_keys) != len(arrays):
        raise mojo_api_error(String(len(array_keys)) + " array names for " + String(len(arrays))
                             + " arrays: give one name per array, or none for the declared order")


def host_matrix(data: Int, rows: Int, cols: Int, dtype: Int = MEMBER_F32) raises -> MemberMatrix:
    """A dense row-major host view of `rows` x `cols` elements of `dtype` at address `data` (no copy): the
    zero-copy door for a caller holding its own memory (a pointer from a MAX host buffer, an UnsafePointer). Rows
    0 is a view of no rows (the admission refuses an empty X in the Python door's words)."""
    if rows < 0 or cols < 0:
        raise mojo_api_error("negative shape (" + String(rows) + ", " + String(cols) + ")")
    if rows > 0 and cols > 0 and data == 0:
        raise mojo_api_error("a NULL address with shape (" + String(rows) + ", " + String(cols) + ")")
    return MemberMatrix(data, rows, cols, dtype)


def f32_matrix(x: List[Float32], rows: Int, cols: Int, name: String) raises -> MemberMatrix:
    """`x` (row-major, `rows` x `cols`) as a host view, for the duration of the caller's call."""
    if rows < 0 or cols < 0:
        raise mojo_api_error(name + ": negative shape (" + String(rows) + ", " + String(cols) + ")")
    if len(x) != rows * cols:
        raise mojo_api_error(name + " holds " + String(len(x)) + " values; shape (" + String(rows) + ", "
            + String(cols) + ") needs " + String(rows * cols))
    # A GIVEN empty list is a non-NULL address of no elements (the list value's own, never read): the core reads a
    # NULL y as a MISSING argument and a pointer of 0 rows as GIVEN-but-EMPTY (core/member_host_door.mojo decision
    # (o): Python's y=[] reaches "Found array with 0 sample(s)"). Was NULL, so fit(X of (0, 2), y=[]) was refused
    # "missing 1 required positional argument: 'y'" (box run 0090, parity_a inputs row 1).
    return MemberMatrix(Int(x.unsafe_ptr()) if len(x) > 0 else Int(UnsafePointer(to=x)), rows, cols, MEMBER_F32)


def f32_vector(x: List[Float32]) -> MemberMatrix:
    """`x` as a ONE-DIMENSIONAL host view (rank 1: `cols` 0), for the duration of the caller's call: NumPy's shape
    (n,). `f32_matrix(x, n, 1, ...)` is the two-dimensional (n, 1), which a method declaring a vector refuses as NumPy
    code does ("must be one-dimensional"). f32_matrix's given-empty rule."""
    return MemberMatrix(Int(x.unsafe_ptr()) if len(x) > 0 else Int(UnsafePointer(to=x)), len(x), 0, MEMBER_F32)


def writable_f32(mut x: List[Float32], rows: Int, cols: Int, name: String) raises -> WritableMatrix:
    """`x` (row-major, `rows` x `cols`) lent to an array the core WRITES in place (lane w682c; mojo_api/values.mojo
    `WritableMatrix`: an optimizer's params and grads), under the caller's MUTABLE borrow; read back from `x` after
    the call. `f32_matrix`'s checks and given-empty rule."""
    return WritableMatrix(lent_mutably=f32_matrix(x, rows, cols, name))


def writable_vector(mut x: List[Float32]) -> WritableMatrix:
    """`x` as a one-dimensional array the core WRITES in place (lane w682c; `f32_vector`'s rank-1 view), under the
    caller's MUTABLE borrow."""
    return WritableMatrix(lent_mutably=f32_vector(x))


def writable_views(written: List[WritableMatrix]) -> List[MemberMatrix]:
    """The MemberMatrix views of arrays lent writable (`writable_f32`), in order, for a call's array block or a
    Member's held arrays (lane w682c). Once per such block per call."""
    var views = List[MemberMatrix](capacity=len(written))
    for k in range(len(written)):  # small-loop(the arrays of one block)
        views.append(written[k].view)
    return views^


def f32_steps(x: List[Float32], rows: Int, steps: Int, features: Int, name: String) raises -> MemberMatrix:
    """`x` of RANK 3 (row-major, `rows` x `steps` x `features`: a sequence estimator's (n, t, f), a spatial filter's
    (n_epochs, n_channels, n_times)) as a host view for the caller's call: `rows` x (`steps` * `features`) with the
    step count in the view's `steps` (capi/mojolearn_core.h MOJOLEARN_X_STEPS, sent in the call's flags by `_flags`).
    Lane w620c: the generated methods of a rank-3 X call this (the Mojo API had no rank-3 form, so CSP, SPoC, Xdawn
    and the recurrent estimators were reached only through `Member` by hand). f32_matrix's checks and given-empty
    rule; one view, no copy."""
    if steps < 1 or features < 0:
        raise mojo_api_error(name + ": a rank-3 X needs steps >= 1 and features >= 0, got (" + String(rows) + ", "
            + String(steps) + ", " + String(features) + ")")
    var view = f32_matrix(x, rows, steps * features, name)
    view.steps = steps
    return view


def i32_matrix(y: List[Int32], rows: Int, name: String) raises -> MemberMatrix:
    """`y` (one int32 class code a row) as a host column view."""
    if len(y) != rows:
        raise mojo_api_error(name + " holds " + String(len(y)) + " values; " + String(rows) + " rows need "
            + String(rows))
    return MemberMatrix(Int(y.unsafe_ptr()) if len(y) > 0 else Int(UnsafePointer(to=y)), rows, 1, MEMBER_I32)  # f32_matrix's given-empty rule


def labels_matrix(y: List[Float64], rows: Int, name: String) raises -> MemberMatrix:
    """`y` (one NUMERIC class label a row, float64) as a host column view: the core encodes the labels (fit with
    `classes` MEMBER_CLASSES_LABELS or MEMBER_CLASSES_GIVEN; core/member_labels.mojo), predicts and scores them back."""
    if len(y) != rows:
        raise mojo_api_error(name + " holds " + String(len(y)) + " values; " + String(rows) + " rows need "
            + String(rows))
    return MemberMatrix(Int(y.unsafe_ptr()) if len(y) > 0 else Int(UnsafePointer(to=y)), rows, 1, MEMBER_F64)  # f32_matrix's given-empty rule


#: the dtype word of packed texts: MOJOLEARN_LAYOUT_STRIDED | MOJOLEARN_DTYPE_TEXT (capi/mojolearn_core.h "DESCRIBED TEXTS")
comptime TEXT_WORD = MEMBER_LAYOUT_STRIDED | CAPI_DTYPE_TEXT


struct PackedTexts(Copyable, Movable):
    """Texts packed for the core in ONE block: the 22 words of their `mojolearn_strided` (capi/mojolearn_core.h
    "DESCRIBED TEXTS": TEXT, rank 1 and the value count, or rank 2 and the rows and outputs of several outputs' labels,
    with the byte count), then their NUL-ended UTF-8 bytes. The data word
    names this value's own bytes: a move keeps the block where it is, a copy names its own (lane w712a: was a list whose
    data word was written through a pointer to an argument given as read-only, at every call)."""
    var block: List[Int64]

    def __init__(out self):
        """No texts (nothing allocated)."""
        self.block = List[Int64]()

    def __init__(out self, values: Int, total: Int, outputs: Int = 1):
        """Room for `values` texts of `total` bytes, their NULs included, every byte zero; `outputs` of them a row."""
        self.block = List[Int64](length=ADMIT_STRIDED_WORDS + (total + 7) // 8, fill=0)
        self.block[0] = Int64(self.bytes_at())
        self.block[1] = Int64(CAPI_DTYPE_TEXT)
        self.block[5] = Int64(total)
        if outputs > 1:
            self.block[2] = 2
            self.block[6] = Int64(values // outputs)
            self.block[7] = Int64(outputs)
        else:
            self.block[2] = 1
            self.block[6] = Int64(values)

    def __init__(out self, *, copy: Self):
        self.block = copy.block.copy()
        if len(self.block) > 0:
            self.block[0] = Int64(self.bytes_at())

    def address(self) -> Int:
        """The descriptor's address, given with the dtype word TEXT_WORD while this value lives."""
        return Int(self.block.unsafe_ptr())

    def bytes_at(self) -> Int:
        """The address of the first text's first byte."""
        return Int(self.block.unsafe_ptr()) + ADMIT_STRIDED_WORDS * 8


def text_labels(y: List[String], outputs: Int = 1) raises -> PackedTexts:
    """`y` (one TEXT class label a row) packed ONCE into one buffer of the values' UTF-8 bytes, each followed by a NUL:
    the core's TEXT form (capi/mojolearn_core.h "THE LABELS RULE": y of MOJOLEARN_DTYPE_TEXT), after the words that
    describe it with its byte count, by which the core refuses a label holding a NUL (lane w712; deleted: the read of
    every byte for one and this adapter's own words). The caller keeps the buffer alive past the call that reads it
    (`text_matrix`). `outputs` above 1: the labels of several outputs, `outputs` a row, row by row."""
    if outputs < 1 or len(y) % outputs != 0:
        raise mojo_api_error("y holds " + String(len(y)) + " labels, not a whole number of rows of " + String(outputs)
            + " outputs")
    var total = 0
    for i in range(len(y)):  # the labels' lengths (the one pass that sizes the buffer)
        total += y[i].byte_length() + 1
    var packed = PackedTexts(len(y), total, outputs)  # the NULs are the fill
    var base = packed.bytes_at()
    var at = 0
    for i in range(len(y)):  # the one copy of each label's bytes
        var view = y[i].as_bytes()
        var n = len(view)
        if n > 0:
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=base + at),
                          src=view.unsafe_ptr(),
                          count=n)
        at += n + 1
    return packed^


def text_labels(y: List[Optional[String]]) raises -> PackedTexts:
    """`text_labels` of labels some of which are MISSING (Python's None; lane thin9-g3, core9 MOJOLEARN_TEXT_NA): a
    missing label packed as the one byte 255 and its NUL (capi/mojolearn_core.h MOJOLEARN_TEXT_NA), which the core
    refuses or admits in scikit-learn's words; every other label as `text_labels` packs it. One copy, as there."""
    var total = 0
    for i in range(len(y)):  # the labels' lengths (the one pass that sizes the buffer)
        total += (y[i].value().byte_length() if y[i] else 1) + 1
    var packed = PackedTexts(len(y), total)  # the NULs are the fill
    var base = packed.bytes_at()
    var at = 0
    for i in range(len(y)):  # the one copy of each label's bytes
        if not y[i]:
            MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=base + at)[] = UInt8(CAPI_TEXT_NA)
            at += 2
            continue
        var view = y[i].value().as_bytes()
        var n = len(view)
        if n > 0:
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=base + at),
                          src=view.unsafe_ptr(),
                          count=n)
        at += n + 1
    return packed^


def text_matrix(packed: PackedTexts, rows: Int, outputs: Int = 1) -> MemberMatrix:
    """A `text_labels` block of `rows` x `outputs` values as y's view (described texts). An empty list of texts is GIVEN
    and empty: its descriptor's address is never NULL (f32_matrix's given-empty rule; lane w675, item 3)."""
    return MemberMatrix(packed.address(), rows, outputs, TEXT_WORD)


def text_values(bytes: List[UInt8]) raises -> List[String]:
    """NUL-ended UTF-8 values packed one after the other (a TEXT attribute or RESULT field as the core copies it) as
    Strings, split at the NULs. A missing text (CAPI_TEXT_NA: a missing category of an encoder's column of texts) stays a
    String of that one byte, which is no valid UTF-8 and so equals no text. Once per read."""
    var out = List[String]()
    var start = 0
    for i in range(len(bytes)):  # small-loop(the bytes of one TEXT value, once per read)
        if bytes[i] == 0:
            # the value's bytes up to its NUL, copied once (lane mojo-link-c: a slice of the bytes this loop found the
            # NUL in; was core/native_string.mojo's C-string reader, which scanned them again)
            out.append(String(StringSlice(unsafe_from_utf8=Span(bytes)[start:i])))
            start = i + 1
    if start != len(bytes):
        raise mojo_api_error("a TEXT attribute does not end with a NUL")
    return out^


def weights_matrix(w: List[Float32], rows: Int) raises -> MemberMatrix:
    """sample_weight: empty = not given, else one float32 a row, described by its own length: the core refuses a length
    other than X's rows in scikit-learn's words (lane last-g3: was this adapter's own check, in its own words; `rows`
    stays in the signature for the generated callers)."""
    _ = rows
    if len(w) == 0:
        return MemberMatrix()
    return MemberMatrix(Int(w.unsafe_ptr()), len(w), 1, MEMBER_F32)


def out_matrix(dst: List[Float32], rows: Int, cols: Int, dtype: Int) -> MemberMatrix:
    """A caller's output List as the dst view (written during the call; the caller names it again after)."""
    return MemberMatrix(Int(dst.unsafe_ptr()) if len(dst) > 0 else 0, rows, cols, dtype)


def out_matrix(dst: List[Int32], rows: Int, cols: Int, dtype: Int) -> MemberMatrix:
    return MemberMatrix(Int(dst.unsafe_ptr()) if len(dst) > 0 else 0, rows, cols, dtype)


def out_matrix(dst: List[Float64], rows: Int, cols: Int, dtype: Int) -> MemberMatrix:
    return MemberMatrix(Int(dst.unsafe_ptr()) if len(dst) > 0 else 0, rows, cols, dtype)


# ---- named values (the generated wrappers turn each typed argument into one; mojo_api/capi_pack.mojo `CNamed` lays
# each out in its C form)


def named_bool(value: Bool) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if value else 0.0, String(""))


def named_int(value: Int) -> SchemaValue:
    """An int, exact (an int64 travels whole: core/member_schema_types.mojo SchemaValue.integer)."""
    return SchemaValue(SCHEMA_VALUE_INT, Float64(value), Int64(value), String(""))


def named_float(value: Float64) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_FLOAT, value, String(""))


def named_text(value: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, value.copy())


def named_none() -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def named_numbers(values: List[Float64]) -> SchemaValue:
    """A tuple of numbers (MinMaxScaler's feature_range; C MOJOLEARN_VALUE_NUMBERS)."""
    return SchemaValue(values.copy())


def named_array(values: List[Float64], cols: Int) -> SchemaValue:
    """An ARRAY (C MOJOLEARN_VALUE_ARRAY): `values` row-major, `cols` its columns (0: a vector; KMeans' init centres)."""
    return SchemaValue(SCHEMA_VALUE_ARRAY, values.copy(), cols, List[String]())


def named_dict(keys: List[String], values: List[Float64]) -> SchemaValue:
    """A DICT with text keys (C MOJOLEARN_VALUE_DICT): `values[k]` of `keys[k]` (KernelDensity's metric_params)."""
    return SchemaValue(SCHEMA_VALUE_DICT, values.copy(), 0, keys.copy())


def named_dict(keys: List[Float64], values: List[Float64]) -> SchemaValue:
    """A DICT with numeric keys (class_weight {label: weight}): the keys then the values."""
    var both = keys.copy()
    for k in range(len(values)):  # small-loop(the entries of one dict value)
        both.append(values[k])
    return SchemaValue(SCHEMA_VALUE_DICT, both^, 0, List[String]())


def named_integers(values: List[Int64], cols: Int) raises -> SchemaValue:
    """An EXACT int64 list (C MOJOLEARN_VALUE_INTEGERS): a vector (`cols` 0) or a matrix of `cols` columns row-major,
    its int64 elements themselves (`exact`). (Lane w712a, deleted: a float64 copy of each, which nothing read.)"""
    if cols < 0 or (cols > 0 and len(values) % cols != 0):
        raise mojo_api_error("an integers value of " + String(len(values)) + " elements in " + String(cols) + " columns")
    var whole: SchemaValue
    if cols == 0:
        whole = SchemaValue(List[Float64]())
    else:
        whole = SchemaValue(SCHEMA_VALUE_ARRAY, List[Float64](), cols, List[String]())
    whole.exact = values.copy()
    return whole^


def _element_dtype[T: DType]() -> Int:
    """The MOJOLEARN_DTYPE_* word of a Mojo element type, -1 for one a shaped value does not hold."""
    comptime if T == DType.float64:
        return MEMBER_F64
    elif T == DType.float32:
        return MEMBER_F32
    elif T == DType.int64:
        return MEMBER_I64
    elif T == DType.int32:
        return MEMBER_I32
    elif T == DType.int16:
        return MEMBER_I16
    elif T == DType.int8:
        return MEMBER_I8
    elif T == DType.uint64:
        return MEMBER_U64
    elif T == DType.uint32:
        return MEMBER_U32
    elif T == DType.uint16:
        return MEMBER_U16
    elif T == DType.uint8:
        return MEMBER_U8
    else:
        return -1


def _described_value(address: Int, count: Int, shape: List[Int], dtype: Int) -> SchemaValue:
    """An ARRAY value of any shape whose elements are the `count` elements of `dtype` at `address`, their bytes copied once
    into `exact` (its words are storage, not integers: the packer describes them, mojo_api/capi_pack.mojo `CNamed.add`)."""
    var whole = SchemaValue(SCHEMA_VALUE_ARRAY, List[Float64](), shape[len(shape) - 1] if len(shape) >= 2 else 0,
                            List[String]())
    var nbytes = count * dtype_bytes(dtype)
    whole.exact = List[Int64](length=(nbytes + 7) // 8, fill=0)
    if nbytes > 0:
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(whole.exact.unsafe_ptr())),
                      src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address),
                      count=nbytes)
    whole.shape = shape.copy()
    whole.elem_dtype = dtype
    return whole^


def named_shaped[T: DType](values: List[Scalar[T]], shape: List[Int]) raises -> SchemaValue:
    """AN ARRAY OF ANY SHAPE AND ELEMENT TYPE (lane w560-array-params): `values` in C (row-major) order, `shape` its
    extents (rank 1 .. 8, product len(values)), T float64, float32 or an integer type. DESCRIBED to the core as a
    caller's array is, so its true shape and element type reach the parameter: one that reads them takes any rank
    (RandomStream's array parameters broadcast as NumPy's; choice answers in a's own element type), any other refuses a
    rank above 2 in its words. The value holds one copy of the elements' bytes (lane w712: the list's own element type
    is the array's; was float64 values converted here to a stated dtype, element by element, twice)."""
    var count = 1
    for k in range(len(shape)):  # small-loop(the axes of one value: at most eight)
        count *= shape[k]
    comptime DTYPE = _element_dtype[T]()
    if len(shape) < 1 or len(shape) > 8 or count != len(values) or DTYPE < 0:
        raise mojo_api_error("a shaped value of " + String(len(values)) + " elements, " + String(len(shape))
            + " extents holding " + String(count) + " (rank 1 .. 8, a float32, float64 or integer element type)")
    var whole = _described_value(Int(values.unsafe_ptr()), count, shape, DTYPE)
    _ = len(values)  # read through its address above
    return whole^


def named_bools(values: List[Bool]) raises -> SchemaValue:
    """A BOOLEAN MASK (C MOJOLEARN_VALUE_INTEGERS | MOJOLEARN_VALUE_BOOLS): its bools, one byte each, described as they
    are and marked as a boolean array's (mojo_api/values.mojo SCHEMA_INTEGERS_BOOLS): TotalCountNormalizer's columns
    reads a mask (lane w712: each bool was made an int64 and a float64 here)."""
    var shape: List[Int] = [len(values)]
    var whole = _described_value(Int(values.unsafe_ptr()), len(values), shape, MEMBER_BOOL)
    _ = len(values)  # read through its address above
    whole.integer = Int64(SCHEMA_INTEGERS_BOOLS)
    return whole^


def named_texts(values: List[String]) raises -> SchemaValue:
    """A LIST OF TEXTS (C MOJOLEARN_VALUE_TEXTS: Harmony's reference values, a categories list, a partial_fit's text
    classes, a tokenizer's encode_batch texts), held as its items: the packer sends them as ONE TEXT COLUMN, their bytes
    and offsets (mojo_api/capi_pack.mojo `CNamed.add`), so a text holding a NUL byte is kept whole; the core takes it
    where it can (a tokenizer's texts) and refuses it in its own words elsewhere. (Lane w712a, deleted: a second copy of
    the items joined at the unit separator, which nothing read.)"""
    var listed = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String(""))
    listed.texts = values.copy()
    return listed^


def named_tuple_texts(tuples: List[List[String]]) raises -> SchemaValue:
    """A keyword whose Python value is a list of tuples (nn1b W4; an int field as its decimal text): ONE TREE, a list of
    tuples of texts, which the core reads (lane w712, deleted: each tuple's fields joined by a separator here)."""
    var tree = TreeValue()
    tree.list(len(tuples))
    for k in range(len(tuples)):  # small-loop(the tuples of one parameter value, once per value)
        tree.tuple(len(tuples[k]))
        for j in range(len(tuples[k])):  # small-loop(one tuple's two or three fields)
            tree.text_value(tuples[k][j])
    return tree.value()


def named_tensors(ids: List[Int64]) -> SchemaValue:
    """A list of session tensor ids (C MOJOLEARN_VALUE_TENSORS): its exact ids (`exact`) beside their float64 views,
    the core's decoded form (sent as INTEGERS, decoded the same way). One id alone is `named_int`."""
    var views = List[Float64](capacity=len(ids))
    for k in range(len(ids)):  # small-loop(the ids of one parameter value, once per value)
        views.append(Float64(ids[k]))
    var listed = SchemaValue(views^)
    listed.exact = ids.copy()
    return listed^


def named_bytes(items: List[List[UInt8]]) -> SchemaValue:
    """Byte strings that may hold NUL (C MOJOLEARN_VALUE_BYTES): `texts` each item's raw bytes, `exact` their lengths.
    Read only by a param that takes bytes; any other refuses it."""
    var value = SchemaValue(SCHEMA_VALUE_BYTES, Float64(len(items)), Int64(len(items)), String(""))
    for k in range(len(items)):  # small-loop(the items of one parameter value, once per value)
        var raw = items[k].copy()
        value.exact.append(Int64(len(raw)))
        value.texts.append(String(StringSlice(unsafe_from_utf8=Span(raw))))
        _ = len(raw)
    return value^


def named_integer_lists(lists: List[List[Int64]]) -> SchemaValue:
    """A LIST OF LISTS OF WHOLE NUMBERS (Python's list of lists of int: a tokenizer's decode_batch id sequences, each
    its own length): ONE TREE, a list of lists of INT leaves, every id exact (as Python and the other adapters send it)."""
    var tree = TreeValue()
    tree.list(len(lists))
    for k in range(len(lists)):  # small-loop(the lists of one parameter value, once per call)
        tree.list(len(lists[k]))
        for j in range(len(lists[k])):  # small-loop(the ids of one list)
            tree.integer(Int(lists[k][j]))
    return tree.value()


struct SparseInput(Movable):
    """A SPARSE X (capi/mojolearn_core.h `mojolearn_sparse`): the twelve int64 words of the header's descriptor, held
    here, pointing at the CALLER's arrays (no copy: the caller keeps them alive past every call that reads `matrix()`).
    layout MOJOLEARN_SPARSE_CSR 1 / _CSC 2 / _COO 3; `data` 0 for a pattern matrix (every stored value 1); dtypes
    MEMBER_F32 / _F64 / _I32 / _I64; flags MOJOLEARN_SPARSE_ONE_BASED 1, _CANONICAL 2. The core takes it where the
    method's X may be sparse and refuses it in words elsewhere."""

    var words: List[Int64]

    def __init__(out self, layout: Int, rows: Int, cols: Int, nnz: Int, data: Int, data_dtype: Int, indices: Int,
                 index_dtype: Int, pointers: Int, pointer_dtype: Int, flags: Int):
        self.words = [Int64(layout), Int64(rows), Int64(cols), Int64(nnz), Int64(data), Int64(data_dtype),
                      Int64(indices), Int64(index_dtype), Int64(pointers), Int64(pointer_dtype), Int64(flags),
                      Int64(0)]

    @staticmethod
    def counted(layout: Int, rows: Int, cols: Int, nnz: Int, data: Int, data_dtype: Int, indices: Int,
                index_dtype: Int, pointers: Int, pointer_dtype: Int, flags: Int, pointer_count: Int, index_count: Int,
                data_count: Int) -> SparseInput:
        """The descriptor with its arrays' element counts (MOJOLEARN_SPARSE_COUNTED 8: three words after the twelve), so
        the core refuses a part shorter than the shape and nnz say, in words, before reading it."""
        var made = SparseInput(layout, rows, cols, nnz, data, data_dtype, indices, index_dtype, pointers, pointer_dtype,
                               flags | _SPARSE_COUNTED)
        made.words.append(Int64(pointer_count))
        made.words.append(Int64(index_count))
        made.words.append(Int64(data_count))
        return made^

    def matrix(self) -> MemberMatrix:
        """X's view: the descriptor's address with the layout word (the entry passes it to the core's admission)."""
        return MemberMatrix(Int(self.words.unsafe_ptr()), Int(self.words[1]), Int(self.words[2]), MEMBER_LAYOUT_SPARSE)


#: capi/mojolearn_core.h MOJOLEARN_SPARSE_COUNTED: the descriptor is fifteen words, its arrays' counts after the twelve
comptime _SPARSE_COUNTED = 8


# ---- lane forms-c: THE TABLE X (capi/mojolearn_core.h "A TABLE X"; tools/ops/adapter_templates/plan.py TABLE_FORM)

comptime _TABLE_F32 = 0     # a column of numbers held as List[Float32]
comptime _TABLE_F64 = 1     # ... List[Float64]
comptime _TABLE_I64 = 2     # ... List[Int64]
comptime _TABLE_TEXT = 3    # text cells, laid out once (a CELLS piece)
comptime _TABLE_CODES = 4   # int32 codes (0-based, -1 missing) and a CELLS piece of their categories


struct Table(Movable):
    """THE TABLE X (capi/mojolearn_core.h "A TABLE X"): an X whose columns are not all numbers, as the typed columns a
    Mojo program holds, in feature order: numbers (`add_numbers`: MOVED in and lent to the core by pointer as a rank-1
    strided descriptor, no copy), texts with missing values (`add_texts`: laid out ONCE as one CELLS piece) and
    categoricals (`add_codes`: int32 codes counting from 0, -1 missing, with their categories as one CELLS piece).
    `matrix()` is the X view every Member call and every generated method takes where its X may be a table
    (MemberMatrix with the TABLE_X word; the entry admits it once: capi `_strided_in`). Nothing is encoded, sorted,
    hashed or parsed here. LIFETIME: the view points into this Table: keep it alive and unchanged until the call that
    reads it returns."""

    var n_rows: Int
    var kinds: List[Int]        # per feature: _TABLE_*
    var slots: List[Int]        # per feature: its index in its kind's storage
    var cats: List[Int]         # per feature: a codes column's categories (a cells slot); -1 otherwise
    var f32: List[List[Float32]]
    var f64: List[List[Float64]]
    var i64: List[List[Int64]]
    var codes: List[List[Int32]]
    var cell_rows: List[Int]
    var cell_tags: List[List[UInt8]]
    var cell_words: List[List[Int64]]
    var cell_text: List[List[UInt8]]
    var cell_offsets: List[List[Int64]]
    var desc: List[Int64]       # the descriptor words `matrix()` lays out (table, pieces, category pieces, strided)

    def __init__(out self):
        self.n_rows = -1
        self.kinds = List[Int]()
        self.slots = List[Int]()
        self.cats = List[Int]()
        self.f32 = List[List[Float32]]()
        self.f64 = List[List[Float64]]()
        self.i64 = List[List[Int64]]()
        self.codes = List[List[Int32]]()
        self.cell_rows = List[Int]()
        self.cell_tags = List[List[UInt8]]()
        self.cell_words = List[List[Int64]]()
        self.cell_text = List[List[UInt8]]()
        self.cell_offsets = List[List[Int64]]()
        self.desc = List[Int64]()

    def rows(self) -> Int:
        return self.n_rows if self.n_rows > 0 else 0

    def cols(self) -> Int:
        return len(self.kinds)

    def _rows_of(mut self, n: Int) raises:
        """Every column holds the table's rows (the first column says how many)."""
        if self.n_rows < 0:
            self.n_rows = n
        elif n != self.n_rows:
            raise mojo_api_error("table column " + String(len(self.kinds)) + " holds " + String(n) + " rows; the table has "
                + String(self.n_rows))

    def add_numbers(mut self, var values: List[Float32]) raises:
        """A column of numbers (float32), moved into this Table and lent by pointer."""
        self._rows_of(len(values))
        self.kinds.append(_TABLE_F32)
        self.slots.append(len(self.f32))
        self.cats.append(-1)
        self.f32.append(values^)

    def add_numbers(mut self, var values: List[Float64]) raises:
        """A column of numbers (float64; NaN missing), moved into this Table and lent by pointer."""
        self._rows_of(len(values))
        self.kinds.append(_TABLE_F64)
        self.slots.append(len(self.f64))
        self.cats.append(-1)
        self.f64.append(values^)

    def add_numbers(mut self, var values: List[Int64]) raises:
        """A column of numbers (int64), moved into this Table and lent by pointer."""
        self._rows_of(len(values))
        self.kinds.append(_TABLE_I64)
        self.slots.append(len(self.i64))
        self.cats.append(-1)
        self.i64.append(values^)

    def add_texts(mut self, values: List[Optional[String]]) raises:
        """A column of texts, None missing: its cells laid out ONCE (`_cells`)."""
        self._rows_of(len(values))
        self.kinds.append(_TABLE_TEXT)
        self.slots.append(self._cells(values))
        self.cats.append(-1)

    def add_codes(mut self, var codes: List[Int32], categories: List[String]) raises:
        """A categorical column: `codes[r]` the 0-based index of row r's category in `categories`, -1 (any negative
        code) missing; the codes moved in and lent by pointer, the categories laid out once as text cells. Nothing is
        checked or shifted here: the core reads the codes and refuses one outside the categories in words."""
        self._rows_of(len(codes))
        var names = List[Optional[String]](capacity=len(categories))
        for k in range(len(categories)):  # small-loop(the column's categories, once per column)
            names.append(Optional[String](categories[k].copy()))
        self.kinds.append(_TABLE_CODES)
        self.slots.append(len(self.codes))
        self.cats.append(self._cells(names))
        self.codes.append(codes^)

    def _cells(mut self, values: List[Optional[String]]) -> Int:
        """`values` laid out ONCE as a CELLS piece's buffers (capi/mojolearn_core.h MOJOLEARN_COLUMN_CELLS): a uint8 tag
        per row (TEXT, or NONE for a missing value), an int64 word per row (0 for these tags), the texts' UTF-8 bytes
        back to back and rows + 1 int64 offsets; their slot. Serial by nature: one String at a time, each copied once."""
        var n = len(values)
        var total = 0
        for r in range(n):  # the texts' lengths (the one pass that sizes the buffer)
            if values[r]:
                total += values[r].value().byte_length()
        var tags = List[UInt8](length=n if n > 0 else 1, fill=UInt8(TABLE_CELL_NONE))
        var words = List[Int64](length=n if n > 0 else 1, fill=0)
        var offsets = List[Int64](length=n + 1, fill=0)
        var text = List[UInt8](length=total if total > 0 else 1, fill=0)
        var base = Int(text.unsafe_ptr())
        var at = 0
        for r in range(n):  # one cell: its tag and its bytes, copied once
            if values[r]:
                var view = values[r].value().as_bytes()
                var k = len(view)
                if k > 0:
                    unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=base + at),
                                  src=view.unsafe_ptr(),
                                  count=k)
                at += k
                tags[r] = UInt8(TABLE_CELL_TEXT)
            offsets[r + 1] = Int64(at)
        var slot = len(self.cell_tags)
        self.cell_rows.append(n)
        self.cell_tags.append(tags^)
        self.cell_words.append(words^)
        self.cell_text.append(text^)
        self.cell_offsets.append(offsets^)
        return slot

    def _cells_piece(mut self, at: Int, feature: Int, slot: Int):
        """The twelve words of the CELLS piece of cells `slot` at word `at` of `desc`."""
        self.desc[at] = Int64(TABLE_COLUMN_CELLS)
        self.desc[at + 1] = Int64(feature)
        self.desc[at + 2] = Int64(self.cell_rows[slot])
        self.desc[at + 4] = Int64(Int(self.cell_tags[slot].unsafe_ptr()))
        self.desc[at + 5] = Int64(Int(self.cell_words[slot].unsafe_ptr()))
        self.desc[at + 6] = Int64(Int(self.cell_text[slot].unsafe_ptr()))
        self.desc[at + 7] = Int64(Int(self.cell_offsets[slot].unsafe_ptr()))

    def matrix(mut self) raises -> MemberMatrix:
        """X's view: the mojolearn_table words laid out in `desc` (the table, a piece per column, a codes column's
        category piece, a rank-1 strided descriptor per numbers or codes column), its address with the TABLE_X word.
        Laid out per call to this method (a few words a column); the columns' buffers are lent, never copied."""
        var n = len(self.kinds)
        if n == 0:
            raise mojo_api_error("a table X has at least one column")
        var n_codes = len(self.codes)
        var n_strided = 0
        for j in range(n):  # driver-loop: over the table's columns
            if self.kinds[j] != _TABLE_TEXT:
                n_strided += 1
        var at_pieces = TABLE_WORDS
        var at_cats = at_pieces + TABLE_COLUMN_WORDS * n
        var at_strided = at_cats + TABLE_COLUMN_WORDS * n_codes
        # sized once (no growth after the addresses below are taken)
        self.desc = List[Int64](length=at_strided + ADMIT_STRIDED_WORDS * n_strided, fill=0)
        var base = Int(self.desc.unsafe_ptr())
        var rows = self.rows()
        self.desc[0] = Int64(rows)
        self.desc[1] = Int64(n)
        self.desc[2] = Int64(n)
        self.desc[3] = Int64(base + 8 * at_pieces)
        var s = 0
        var c = 0
        for j in range(n):  # driver-loop: over the table's columns
            var p = at_pieces + TABLE_COLUMN_WORDS * j
            var kind = self.kinds[j]
            var slot = self.slots[j]
            if kind == _TABLE_TEXT:
                self._cells_piece(p, j, slot)
                continue
            var data: Int = 0
            var dtype: Int = MEMBER_F32
            var elem: Int = 4
            if kind == _TABLE_F32:
                data = Int(self.f32[slot].unsafe_ptr())
            elif kind == _TABLE_F64:
                data = Int(self.f64[slot].unsafe_ptr())
                dtype = MEMBER_F64
                elem = 8
            elif kind == _TABLE_I64:
                data = Int(self.i64[slot].unsafe_ptr())
                dtype = MEMBER_I64
                elem = 8
            else:
                data = Int(self.codes[slot].unsafe_ptr())
                dtype = MEMBER_I32
            var d = at_strided + ADMIT_STRIDED_WORDS * s
            s += 1
            self.desc[d] = Int64(data if rows > 0 else base)
            self.desc[d + 1] = Int64(dtype)
            self.desc[d + 2] = 1           # rank
            self.desc[d + 6] = Int64(rows)  # extent 0
            self.desc[d + 14] = Int64(elem)  # stride 0, in bytes
            self.desc[p] = Int64(TABLE_COLUMN_CODES) if kind == _TABLE_CODES else Int64(TABLE_COLUMN_NUMBERS)
            self.desc[p + 1] = Int64(j)
            self.desc[p + 2] = Int64(rows)
            self.desc[p + 4] = Int64(base + 8 * d)
            if kind == _TABLE_CODES:
                var q = at_cats + TABLE_COLUMN_WORDS * c
                c += 1
                self._cells_piece(q, j, self.cats[j])
                self.desc[p + 5] = Int64(base + 8 * q)  # aux: the category piece
                self.desc[p + 10] = 1                   # count: one category piece
        return MemberMatrix(base, rows, n, TABLE_X)


# (Deleted, lane mojo-over-c: `table_x_in`, the in-process call of the core's table admission
# (core/admission_table.mojo `table_call_in`). A TABLE X reaches the core through the entries, which admit it once
# (capi `_strided_in`), as for every other language.)


# ---- lane forms-c (item 2): the state's warnings, in the Mojo form (no warnings module: read, never raised)


def notice_category_name(category: Int) -> String:
    """The Python warning class of a notice category (MOJOLEARN_NOTICE_CATEGORY_*): 1 UserWarning, 2 RuntimeWarning, 3
    UndefinedMetricWarning, 4 DataConversionWarning, 5 DeprecationWarning, 6 ComplexWarning, 7
    NumericProfileSpeedWarning, 8 FitFailedWarning, 9 OptimizeWarning; any other "Warning". The manifest's notice_categories
    (mojo_api/words_generated.mojo `category_word`, read from core/member_notice_text.mojo's one table): was a copy of
    that table in mojo_api/values.mojo."""
    return category_word(category)


struct Notices(Movable):
    """The warnings a state holds, in Python's order (`Member.notices`): `texts[k]` in the Python door's words,
    `categories[k]` its MOJOLEARN_NOTICE_CATEGORY_* (`notice_category_name`)."""

    var texts: List[String]
    var categories: List[Int]

    def __init__(out self):
        self.texts = List[String]()
        self.categories = List[Int]()

    def count(self) -> Int:
        return len(self.texts)


def result_nested_count(d: ResultDir, result: Int, path: String) raises -> Int:
    """THE NESTING OF A DOTTED RESULT (capi/mojolearn_core.h MOJOLEARN_NESTING_*; core/result_store.mojo, the one grammar
    every adapter reads): the item count of `path` when the RESULT's "@nesting" lists it (a LIST / TUPLE: its items
    "<path>.0" ..; "" the root), else -1. Lane fields-form: the two form fields from the RESULT's one read `d` (no
    call; was four reads by name)."""
    if result == 0 or not dir_has(d, result, String("@nesting")) or not dir_has(d, result, String("@nesting_counts")):
        return -1
    var paths = text_values(dir_text_bytes(d, result, String("@nesting")))
    var counts = dir_i64(d, result, String("@nesting_counts"))
    for k in range(min(len(paths), len(counts))):  # small-loop(the nested paths)
        if paths[k] == path:
            return Int(counts[k])
    return -1


def result_field_f64(d: ResultDir, result: Int, name: String) raises -> List[Float64]:
    """Field `name`'s elements as float64 row-major (from the RESULT's one read `d` when stored so, else one copy by
    the core), empty when the RESULT has no such field (a nested item with no field) and for a datetime64[ns] field,
    whose int64 nanoseconds have no float64 form (read them exact with `dir_i64`; wave2 w2-mojo: was a float64 read the
    core refused, "not dtype 15", resample's datetime item). The field's index is looked up once."""
    var k = d.at(result, name)
    if k >= 0:
        # (w5-glcm: a TEXT item too, read as its texts by its own name (`FunctionOutputs.text`, every_field): was refused
        # 'is text: read it with texts()', resample.resample of a text column, X record 3654)
        if d.word(k, 1) == MEMBER_DATETIME_NS or d.word(k, 1) == CAPI_DTYPE_TEXT:
            return List[Float64]()
    elif not dir_has(d, result, name):
        return List[Float64]()
    elif dir_size(d, result, name)[2] == CAPI_DTYPE_TEXT:
        return List[Float64]()
    return dir_f64(d, result, name)


def _dir_or_empty(result: Int) -> ResultDir:
    """RESULT `result`'s one read (lane fields-form), or the empty directory when it cannot be read: every reader of
    NamedOutputs then reads by name, refused in the core's words as before. Once per RESULT."""
    try:
        return ResultDir.read(result)
    except:
        return ResultDir()


struct NamedOutputs(Movable):
    """What one `Member.call_named` answers: the call's value (a score-like method's number) and the RESULT the call
    kept (`result`: its data-sized or text outputs: get_feature_names_out's names, a splitter's train / test,
    radius_neighbors' rows), read by name; 0 when the method kept none. Owns the RESULT: freed once when this value
    goes (mojolearn_result_free). Lane mojo-over-c: was a list of the core's result fields read in place."""

    var value: Float64
    var result: Int
    # lane fields-form: the RESULT's ONE read (mojolearn_result_read: form words, names, every field's directory words
    # and stored bytes' address), made when this value is made; every reader below answers from it and reads by name
    # only a field it does not list or one the core must convert (was 2 to 3 calls per field read and a count call and
    # two name calls per name list)
    var dir: ResultDir

    def __init__(out self, value: Float64, result: Int):
        self.value = value
        self.result = result
        self.dir = _dir_or_empty(result)

    def __init__(out self, value: Float64, result: Int, var dir: ResultDir):
        """A RESULT whose read was made with the call that answered it (mojolearn_estimator_present_read /
        _get_params_read: the answer and its read in one call)."""
        self.value = value
        self.result = result
        self.dir = dir^

    def __del__(deinit self):
        result_free(self.result)

    def _at(self, name: String) -> Int:
        """Field `name`'s index in the directory (public or form field), -1 when it lists none."""
        return self.dir.at(self.result, name)

    def names(self) raises -> List[String]:
        """The RESULT's public field names in its order (none: an empty list)."""
        if self.result == 0:
            return List[String]()
        if self.dir.result == self.result:
            return self.dir.public_names()
        return result_names(self.result)

    def index(self, name: String) -> Int:
        """The position of public field `name`, -1 when there is none (a scan of the few names, once per read). Never
        raises (lane mojo-audit: the old form's signature, which the native checks call from non-raising helpers; a
        RESULT the entries cannot read answers -1)."""
        if self.result == 0:
            return -1
        if self.dir.result == self.result:
            var k = self.dir.index(name)
            return k if k < Int(self.dir.form[1]) else -1
        try:
            var all = self.names()
            for k in range(len(all)):  # small-loop(the result's fields)
                if all[k] == name:
                    return k
        except:
            return -1
        return -1

    # ---- one field's form, by name (lane mojo-audit: what the old `fields[k]` ResultArray answered in place)

    def field_count(self) raises -> Int:
        """The RESULT's public field count (0: none kept)."""
        if self.result == 0:
            return 0
        if self.dir.result == self.result:
            return Int(self.dir.form[1])
        return len(self.names())

    def name_at(self, k: Int) raises -> String:
        """Public field `k`'s name, in the RESULT's order."""
        if self.result != 0 and self.dir.result == self.result:
            var n = Int(self.dir.form[1])
            if k < 0 or k >= n:
                raise mojo_api_error("field " + String(k) + " of a result of " + String(n) + " fields")
            return self.dir.names[k].copy()
        var all = self.names()
        if k < 0 or k >= len(all):
            raise mojo_api_error("field " + String(k) + " of a result of " + String(len(all)) + " fields")
        return all[k].copy()

    def _size(self, name: String) raises -> List[Int]:
        """[rows, cols, dtype] of field `name`: from the directory (no call), else the sizing read by name."""
        return dir_size(self.dir, self.result, name)

    def dtype_of(self, name: String) raises -> Int:
        """Field `name`'s MOJOLEARN_DTYPE_* as stored (the directory's; else mojolearn_result_get's sizing read)."""
        self._need(name)
        return self._size(name)[2]

    def shape_of(self, name: String) raises -> List[Int]:
        """Field `name`'s extents, axis 0 first (rank of them: [] a rank-0 value; the directory's, else
        mojolearn_result_shape)."""
        self._need(name)
        var k = self._at(name)
        if k >= 0:
            return self.dir.shape(k)
        return result_shape(self.result, name)

    def count_of(self, name: String) raises -> Int:
        """Field `name`'s element count (the product of its extents; 1 for a rank-0 value)."""
        var shape = self.shape_of(name)
        var n = 1
        for a in range(len(shape)):  # small-loop(the field's axes: at most 8)
            n *= shape[a]
        return n

    def bytes_of(self, name: String) raises -> List[UInt8]:
        """Field `name`'s bytes as stored (a TEXT field its NUL-ended values), copied once by the core."""
        self._need(name)
        var size = self._size(name)
        var k = self._at(name)
        if size[2] == CAPI_DTYPE_TEXT:
            return self._text_bytes(name)
        var n = self.count_of(name) * dtype_bytes(size[2])
        var out = List[UInt8](length=n, fill=0)
        if n > 0 and not (k >= 0 and self.dir.copy_into(k, Int(out.unsafe_ptr()), n)):
            var key = c_text(name)
            capi_check(mojolearn_result_get(self.result, Int(key.unsafe_ptr()), Int(out.unsafe_ptr()), n, -1, 0, 0, 0))
            _ = len(key)
        return out^

    def _text_bytes(self, name: String) raises -> List[UInt8]:
        """A TEXT field's bytes as stored: copied from the directory (no call), else read by name."""
        return dir_text_bytes(self.dir, self.result, name)

    def has(self, name: String) -> Bool:
        """Field `name` (public or '@') is in the RESULT (the directory lists every public and form field: no call;
        without one, one sizing read)."""
        return dir_has(self.dir, self.result, name)

    def _need(self, name: String) raises:
        if not self.has(name):
            raise mojo_api_error("no field named '" + name + "' in this call's result")

    def f64(self, name: String) raises -> List[Float64]:
        """Field `name`'s elements as float64, row-major (int64 indices and counts exact below 2**53): a float64 field
        copied from its stored bytes (no call), any other copied once by the core."""
        self._need(name)
        return dir_f64(self.dir, self.result, name)

    def into[dt: DType](self, name: String, dtype_word: Int) raises -> List[Scalar[dt]]:
        """Field `name`'s elements as `dtype_word` (MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64: the element type of
        `dt`), row-major: copied from its stored bytes when it is stored so (no call), else converted ONCE by the core
        (mojolearn_result_get with that dst dtype). Lane w660 (a keyworded method's answer, `Member.call_keyworded`):
        one copy per read, nothing per element here; a TEXT field is refused in words."""
        self._need(name)
        var size = self._size(name)
        if size[2] == CAPI_DTYPE_TEXT:
            raise mojo_api_error("field '" + name + "' is text: read it with texts()")
        var n = 0 if size[1] == CAPI_COLS_ZERO_WIDTH else size[0] * (size[1] if size[1] > 0 else 1)
        var out = List[Scalar[dt]](length=n, fill=Scalar[dt](0))
        var nbytes = n * dtype_bytes(dtype_word)
        var k = self._at(name)
        if n > 0 and not (k >= 0 and size[2] == dtype_word and self.dir.copy_into(k, Int(out.unsafe_ptr()), nbytes)):
            var key = c_text(name)
            capi_check(mojolearn_result_get(self.result, Int(key.unsafe_ptr()), Int(out.unsafe_ptr()), nbytes,
                                            dtype_word, 0, 0, 0))
            _ = len(key)
        _ = len(out)  # (written through its pointer above: named after the call, AGENTS.md part 6)
        return out^

    def _i64(self, name: String) raises -> List[Int64]:
        """Field `name`'s elements as int64: an int64 field copied from its stored bytes (no call), any other copied
        once by the core."""
        return dir_i64(self.dir, self.result, name)

    def ints(self, name: String) raises -> List[Int]:
        """Field `name`'s elements as Python's ints, copied once as int64 (exact)."""
        self._need(name)
        var words = self._i64(name)
        var out = List[Int](capacity=len(words))
        for i in range(len(words)):  # small-loop(the field's elements, once per read)
            out.append(Int(words[i]))
        return out^

    def texts(self, name: String) raises -> List[String]:
        """A TEXT field (get_feature_names_out's names) as Strings, split at its NULs."""
        self._need(name)
        return text_values(self._text_bytes(name))

    def text(self, name: String) raises -> String:
        """A TEXT field the core declares of rank 0 (Sequential.layers' layer name) as ONE String; a field of any other
        rank is refused (read it with texts())."""
        self._need(name)
        var size = self._size(name)
        var k = self._at(name)
        var rank = self.dir.word(k, 2) if k >= 0 else result_rank(self.result, name)
        if size[2] != CAPI_DTYPE_TEXT or rank != 0:
            raise mojo_api_error("field '" + name + "' is not one text: read it with texts() or f64()")
        # ONE value: its bytes up to the one NUL that ends it, a NUL inside kept (a decoded text may hold one: split at
        # the first NUL it was cut there in silence)
        var raw = self._text_bytes(name)
        var n = len(raw) - 1 if len(raw) > 0 and raw[len(raw) - 1] == 0 else len(raw)
        var text = String(StringSlice(unsafe_from_utf8=Span(raw)[:n]))
        _ = len(raw)
        return text^

    # ---- the core's NESTED RESULT read by name (a typed wrapper's fixed types)

    def count(self, path: String) raises -> Int:
        """The item count of `path` ("" the root) when the core lists it as a LIST / TUPLE in "@nesting", else -1."""
        return result_nested_count(self.dir, self.result, path)

    def int_at(self, name: String) raises -> Int:
        """A rank-0 field (an item the core wrote in its stated type "int") as an Int, exact (int64)."""
        var v = self.ints(name)
        if len(v) != 1:
            raise mojo_api_error("field '" + name + "' holds " + String(len(v)) + " values, not one")
        return v[0]

    def f64_at(self, name: String) raises -> Float64:
        """A rank-0 field (an item of type "float") as a Float64."""
        var v = self.f64(name)
        if len(v) != 1:
            raise mojo_api_error("field '" + name + "' holds " + String(len(v)) + " values, not one")
        return v[0]

    def bool_at(self, name: String) raises -> Bool:
        """A rank-0 field (an item of type "bool") as a Bool."""
        return self.f64_at(name) != 0.0


struct NestedItem(Movable):
    """ITEM i OF A LIST ANSWER (lane w664a, the manifest's "sequence_of": Sequential's `model[i]`, the generated
    `__getitem__`): the call's RESULT, owned, and the item's path "<i>" in the core's nesting (core/result_store.mojo:
    the root "" a LIST, each item "<i>" a TUPLE of its fields "<i>.0", "<i>.1", ...). Its fields are read by their place
    in the item; nothing is copied until a field is read, and each read is the NamedOutputs read of that one field."""

    var answer: NamedOutputs
    var path: String

    def __init__(out self, var answer: NamedOutputs, path: String):
        self.answer = answer^
        self.path = path.copy()

    def field(self, k: Int) -> String:
        """The RESULT name of the item's field `k` ("<i>.<k>")."""
        return self.path + "." + String(k)

    def count(self) raises -> Int:
        """The item's field count (its TUPLE's length in "@nesting"), -1 when the core does not list it."""
        return self.answer.count(self.path)

    def text(self, k: Int) raises -> String:
        """Field `k` as one text (a layer's name)."""
        return self.answer.text(self.field(k))

    def ints(self, k: Int) raises -> List[Int]:
        """Field `k`'s elements as Int (a layer's integer arguments)."""
        return self.answer.ints(self.field(k))

    def f64(self, k: Int) raises -> List[Float64]:
        """Field `k`'s elements as Float64 (a layer's float argument)."""
        return self.answer.f64(self.field(k))


struct CSRAnswer(Movable):
    """A method's answer for a SparseInput X, in CSR form (C60 "output" "same" / "csr"), over the call's RESULT fields:
    `data`, and `indices` / `indptr` / `shape` where the core gives them (none: the answer keeps X's own structure,
    `same_structure`, its data in X's stored order). Each read is one copy out (`f64`)."""

    var fields: NamedOutputs

    def __init__(out self, var fields: NamedOutputs):
        self.fields = fields^

    def same_structure(self) -> Bool:
        return not self.fields.has(String("indices"))

    def data(self) raises -> List[Float64]:
        return self.fields.f64("data")

    def indices(self) raises -> List[Float64]:
        return self.fields.f64("indices")

    def indptr(self) raises -> List[Float64]:
        return self.fields.f64("indptr")

    def shape(self) raises -> List[Float64]:
        return self.fields.f64("shape")


def csr_answer(var fields: NamedOutputs) raises -> CSRAnswer:
    """The CSR parts of a call whose answer the model's settings make a sparse matrix (the generated `<method>_csr`
    forms); a dense answer is refused in words."""
    if not fields.has(String("indptr")):
        raise Error("TypeError: mojolearn Mojo API: this estimator answers a dense matrix here: call the method without"
            + " _csr")
    return CSRAnswer(fields^)


@always_inline
def put(mut keys: List[String], mut values: List[SchemaValue], key: StaticString, var value: SchemaValue):
    """One named value of a construction (the generated constructors make one call per parameter,
    `put(keys, values, "n_clusters", named_int(n_clusters))`)."""
    keys.append(String(key))
    values.append(value^)


def named_opt_int(value: Optional[Int]) -> SchemaValue:
    if value:
        return named_int(value.value())
    return named_none()


def named_opt_float(value: Optional[Float64]) -> SchemaValue:
    if value:
        return named_float(value.value())
    return named_none()


def named_opt_text(value: Optional[String]) -> SchemaValue:
    if value:
        return named_text(value.value())
    return named_none()


struct Value(Copyable, Movable):
    """A parameter value of more than one type (RandomForest's max_features: a name, a count, a fraction or None):
    `Value.text("sqrt")`, `Value.integer(3)`, `Value.number(0.5)`, `Value.boolean(True)`, `Value.none()`,
    `Value.numbers([0.0, 1.0])`."""

    var held: SchemaValue

    def __init__(out self, var held: SchemaValue):
        self.held = held^

    @staticmethod
    def none() -> Value:
        return Value(named_none())

    @staticmethod
    def boolean(value: Bool) -> Value:
        return Value(named_bool(value))

    @staticmethod
    def integer(value: Int) -> Value:
        return Value(named_int(value))

    @staticmethod
    def number(value: Float64) -> Value:
        return Value(named_float(value))

    @staticmethod
    def text(value: String) -> Value:
        return Value(named_text(value))

    @staticmethod
    def numbers(values: List[Float64]) -> Value:
        """A list of numbers (Sequential.fit's devices=[0, 1], NUMBERS as Python's list)."""
        return Value(named_numbers(values))

    @staticmethod
    def integers(values: List[Int64]) raises -> Value:
        """Exact integers (INTEGERS: MultiLabelBinarizer's classes), read back as given."""
        return Value(named_integers(values, 0))

    @staticmethod
    def bools(values: List[Bool]) raises -> Value:
        """A boolean mask (INTEGERS of 0 / 1 marked as a boolean array's): TotalCountNormalizer's columns reads a mask."""
        return Value(named_bools(values))

    @staticmethod
    def texts(values: List[String]) raises -> Value:
        """A list of texts (TEXTS), read back as given."""
        return Value(named_texts(values))

    @staticmethod
    def byte_strings(items: List[List[UInt8]]) -> Value:
        """Byte strings, NUL bytes and all (BYTES): a model file's contents, one item, for import_model's source."""
        return Value(named_bytes(items))

    @staticmethod
    def array(values: List[Float64], cols: Int) -> Value:
        """Numbers row-major, `cols` 0 a vector (ARRAY)."""
        return Value(named_array(values, cols))

    @staticmethod
    def shaped[T: DType](values: List[Scalar[T]], shape: List[Int]) raises -> Value:
        """An array of any shape (rank 1 .. 8) and element type (`named_shaped`): its true shape and dtype reach the
        parameter."""
        return Value(named_shaped(values, shape))

    @staticmethod
    def estimator(model: MemberWords) -> Value:
        """A nested estimator (a meta-estimator's base, RFE's estimator): `model` a generated struct's `core_words()`
        (or a Member's `words()`). The model must outlive the call; the core clones what it keeps. (Wave 32.)"""
        return Value(model.estimator_value())

    @staticmethod
    def estimators(models: EstimatorList) -> Value:
        """A list of estimators, named or not (Pipeline's steps, a voting ensemble's estimators). (Wave 32.)"""
        return Value(models.value())

    @staticmethod
    def tree(value: TreeValue) -> Value:
        """Any nested value as one TREE, estimator leaves included (ColumnTransformer's transformers). (Wave 32.)"""
        return Value(value.value())

    def named(self) -> SchemaValue:
        return self.held.copy()


struct Seed(Boolable, Copyable, Movable):
    """The seed of a random parameter (random_state, seed): an Int (`random_state=3`: the same every call), None (not
    given: the parameter's default), or a `Value`: `Value.estimator(rng.core_words())` for a RandomStream `rng`, which
    must outlive the call (each use draws the stream's next seed), or `Value.none()` for Python's None."""

    var held: Optional[Value]

    @implicit
    def __init__(out self, value: Int):
        self.held = Value.integer(value)

    @implicit
    def __init__(out self, value: IntLiteral):
        self.held = Value.integer(Int(value))

    @implicit
    def __init__(out self, value: NoneType._mlir_type):
        self.held = None

    @implicit
    def __init__(out self, value: Optional[Int]):
        self.held = None
        if value:
            self.held = Value.integer(value.value())

    @implicit
    def __init__(out self, var value: Value):
        self.held = value^

    def __bool__(self) -> Bool:
        return Bool(self.held)

    def value(self) -> Value:
        """The given value (only when one is: `if seed:`)."""
        return self.held.value().copy()


def lend_f32(mut pins: List[ArcPointer[List[Float32]]], var values: List[Float32], cols: Int) raises -> SchemaValue:
    """THE LENT FLOAT32 VALUE of a construction (ABI 15, PW-4: the NN blocks' in-place float32 state, Mamba /
    Transformer h and conv_window). The caller's List moves into a pin (`pins`, an ArcPointer the Member keeps for the
    state's life and shares with its clones: the header's LENT rule), and the construction gets its address: the packer
    sends it as a LENT float32 `mojolearn_strided` descriptor (mojo_api/capi_pack.mojo), and the core alone decides
    view or copy (capi/mojolearn_core.h "THE CORE ALONE DECIDES VIEW OR COPY": a view of a dense buffer of at least
    MOJOLEARN_LENT_MIN_ELEMENTS elements, the state writing them in place; else a copy). Moving a List moves its pointer,
    never its elements, so the address stays valid when the pin moves."""
    if cols < 0 or (cols > 0 and len(values) % cols != 0):
        raise mojo_api_error("a float32 value of " + String(len(values)) + " elements in " + String(cols) + " columns")
    var held = ArcPointer[List[Float32]](values^)
    var address = Int(held[].unsafe_ptr())
    var count = len(held[])
    pins.append(held^)  # (the address and count read first: the pin moves into the list)
    return lent_view_f32(address, count, cols)


struct _ParkedPins(Defaultable, Movable):
    """THE LENT BUFFERS OF A STATE WHOSE FREE THE CORE DEFERRED (lane thin5-g3, D2 (d)). A state another state holds
    (a decode session's block, a conformal class's caller estimator, a "keep" param's state) outlives its `Member`:
    mojolearn_member_free only marks it free-pending and the LAST HOLDER's free frees it. Until then the state still
    reads the buffers lent to it (the header's LENT rule: "until the state is freed"), so its `Member`'s pins are
    parked here under its handle and dropped once the state table no longer holds the handle live or free-pending
    (the C entry mojolearn_member_held answers 0: lane mojo-fix, over core/member_state_table.mojo
    `member_state_find_held`)."""

    var lock: List[Int64]  # the lock word (mojo_api/values.mojo `slot_lock`): Members die on any thread
    var handles: List[Int]
    var pins: List[List[ArcPointer[List[Float32]]]]

    def __init__(out self):
        # side-effect free besides building the value (a std `_Global`'s first creation may run it twice)
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.handles = List[Int]()
        self.pins = List[List[ArcPointer[List[Float32]]]]()


# lane mojo-link-c: a std `_Global` of this adapter (was core/shared_slot.mojo's SharedSlot; V2: the value is no longer
# behind the SharedSlot layout word, so a process holding the old V1 slot never reads it as this one)
# (V3, cxa-mojo-link: the lock word added to the layout)
comptime _PARKED = _Global[StorageType=_ParkedPins, name="MojolearnMojoApiParkedPinsV3", init_fn=_ParkedPins.__init__]


def _parked_sweep(var handle: Int, var pins: List[ArcPointer[List[Float32]]]):
    """Park `pins` under `handle` (none when `pins` is empty) and drop the parked pins of every handle whose free has
    run since (this one's too, when its free was not deferred). Once per `Member` destruction: one slot fetch and one
    length test when nothing is parked; a parked handle pays one mojolearn_member_held. Never raises (a destructor's
    helper): a failure keeps the pins parked, never drops them early. Under the slot's lock (cxa-mojo-link: the lists
    were appended and popped with none, while two Members of different states may be destroyed on two threads at once,
    which the C rules allow)."""
    try:
        var parked = _PARKED.get_or_create_ptr()
        var word = slot_word(parked[].lock)
        slot_lock(word)
        try:
            if len(pins) > 0:
                parked[].handles.append(handle)
                parked[].pins.append(pins^)
            var k = 0
            while k < len(parked[].handles):  # small-loop(the parked states: those still held by another state, a few)
                # released by its last holder's free (answered 0): its lent buffers are free to go; a refused question
                # (nonzero status) keeps them parked
                var held = Array[Int64, 1](fill=Int64(1))
                var status = mojolearn_member_held(parked[].handles[k], Int(held.unsafe_ptr()))
                var gone = status == 0 and held[0] == 0
                if gone:
                    _ = parked[].handles.pop(k)
                    _ = parked[].pins.pop(k)  # the ArcPointers dropped here (a clone sharing them keeps its own)
                else:
                    k += 1
        except:
            pass
        slot_unlock(word)
    except:
        pass


# ---- the C words of one call (lane mojo-over-c)


# (lane behind-c-b, E1: `_needs_handles`, the kind scan that chose mojolearn_member_call_named over mojolearn_member_fit
# for a fit given an ESTIMATOR / TREE / BYTES keyword, deleted: every fit is one call_named)


#: The ints in one retained raw size, and the number of sizes a Member keeps.
comptime _FORM_WORDS = 6
comptime _FORM_SLOTS = 8


@always_inline
def _plain_op(operation: Int) -> Bool:
    """Lane predict-cache: an op that changes no state (predict, predict_proba, decision, score, transform,
    inverse_transform, predict_std, score_samples, names). Every method that changes its state outside a fit carries a
    query word (a decode session's step / decode / forward / sync_state / close, a layer verb: core/schema/*.json)."""
    # (the ops are the manifest's ops_keep_state, mojo_api/words_generated.mojo; was a list of compares here)
    return op_keeps_state(operation)


@always_inline
def _plain_call(operation: Int, flags: Int) -> Bool:
    """Lane predict-cache: a plain op whose flags carry no query word (the low 16 bits) and no fit output."""
    return (flags & 0xFFFF) == 0 and _plain_op(operation)


@always_inline
def _flags(query: Int, x: MemberMatrix) -> Int:
    """A call's flags word (capi/mojolearn_core.h ABI 8): the method's query + 1 (0 none) and X's step count."""
    return (query + 1 if query >= 0 else 0) | (x.steps << CAPI_STEPS_SHIFT)


struct _Weights(Movable):
    """sample_weight as the C call takes it (lane w35-core; capi/mojolearn_core.h NULL RULES): a vector by pointer with
    its element count; a MATRIX (a sequence estimator's (n_records, max_length), one weight a step) DESCRIBED, a rank-2
    `mojolearn_strided` descriptor with MOJOLEARN_LAYOUT_STRIDED, so the core reads its shape and refuses it for an
    estimator that takes one weight a row (was: its row count only, and the core read its first n values). Layout words
    only; the core decides. The descriptor lives in `desc`, kept past the call by the caller."""
    var data: Int
    var count: Int
    var dtype: Int
    var desc: List[Int64]

    def __init__(out self, weights: MemberMatrix):
        self.data = weights.data
        self.count = weights.rows
        self.dtype = weights.dtype
        self.desc = List[Int64]()
        if weights.data == 0 or weights.cols <= 1:
            return
        var dtype = weights.dtype & 255
        var bytes = dtype_bytes(dtype)
        self.desc = List[Int64](length=ADMIT_STRIDED_WORDS, fill=0)
        self.desc[0] = Int64(weights.data)
        self.desc[1] = Int64(dtype)
        self.desc[2] = 2                              # rank
        self.desc[6] = Int64(weights.rows)            # extent 0
        self.desc[7] = Int64(weights.cols)            # extent 1
        self.desc[14] = Int64(weights.cols * bytes)   # stride 0, in bytes (dense row-major: mojo_api/values.mojo)
        self.desc[15] = Int64(bytes)                  # stride 1, in bytes
        self.data = Int(self.desc.unsafe_ptr())
        self.dtype = dtype | MEMBER_LAYOUT_STRIDED


def _class_of(handle: Int) -> List[UInt8]:
    """The NUL-ended class name of table state `handle` (mojolearn_estimator_class: the text buffer protocol), empty
    for a state that has none (mojolearn_member_new's). Once per state the core handed out (a load, a clone of another
    class, a handle-valued attribute)."""
    var t = TextBuffer()
    if mojolearn_estimator_class(handle, 0, 0, t.length_at()) != 0:
        return List[UInt8]()
    t.size()
    if mojolearn_estimator_class(handle, t.at(), t.cap(), 0) != 0:
        return List[UInt8]()
    var out = List[UInt8]()
    swap(out, t.bytes)  # (the NUL-ended class name; a field moved out by swap: AGENTS.md part 6)
    return out^


def _family_of(class_name: String) raises -> Int:
    """The member family of schema class `class_name` (mojolearn_estimator_describe), refused in the core's words for
    an unknown class."""
    var words = Array[Int64, 3](fill=Int64(0))
    var at = Int(words.unsafe_ptr())
    var name = c_text(class_name)
    capi_check(mojolearn_estimator_describe(Int(name.unsafe_ptr()), at, at + 8, at + 16))
    _ = len(name)
    return Int(words[0])


# (lane mojo-link-c: `_dtype_bytes`, this file's copy of the dtype table, folded into mojo_api/values.mojo `dtype_bytes`,
# the one table the conformance runner reads too; this copy answered 1 byte for I16, U16, U64, BOOL32, DATETIME,
# DATETIME_F64 and an ESTIMATOR's handle word, so an attribute of those dtypes was read into a buffer too small for it)


def _handles_field(fields: NamedOutputs, name: String) raises -> String:
    """The int64 field holding a state RESULT's handles: the one "@handles" names (core/member_result.mojo
    member_result_form), else the attribute's own name (ABI 10's rule). Once per attribute read."""
    if fields.has(String("@handles")):
        var named = fields.texts(String("@handles"))
        if len(named) > 0 and named[0].byte_length() > 0:
            return named[0].copy()
    return name.copy()


struct AttributeAnswer(Movable):
    """A RESULT-VALUED attribute read once (Member.attribute_answer): `fields`, its fields by name (NamedOutputs'
    readers: `names`, `f64`, `ints`, `text`, `count`), and, when the RESULT holds fitted estimators (its "family"
    field), those NEW states, owned here until taken: `models()` how many, `model(k)` the k-th as a fitted Member the
    caller owns. A state never taken is freed once when this value goes (lane w646, method parity)."""

    var fields: NamedOutputs
    var handles: List[Int64]
    var families: List[Int64]

    def __init__(out self, var fields: NamedOutputs, name: String) raises:
        # (the two word fields from the RESULT's one read, no call: as Member.attribute_state reads them). Lane w646b
        # audit: the handles are the int64 field "@handles" names (core/member_result.mojo member_result_form: the
        # attribute's own field, else the ONE int64 / ESTIMATOR field beside "family"), as C++'s present() and Rust's
        # attr reads take it; a RESULT with no "@handles" (form VALUE / FIELDS) holds no states
        var handles = List[Int64]()
        var families = List[Int64]()
        if fields.has(String("family")) and fields.has(String("@handles")):
            handles = fields._i64(_handles_field(fields, name))
            families = fields._i64(String("family"))
        self.fields = fields^
        self.handles = handles^
        self.families = families^

    def __del__(deinit self):
        for k in range(min(len(self.handles), len(self.families))):  # small-loop(the answer's states): untaken freed
            if self.handles[k] != 0:
                _ = mojolearn_member_free(Int(self.families[k]), Int(self.handles[k]))

    def models(self) -> Int:
        """How many fitted states the answer holds (0: none; a single estimator 1)."""
        return min(len(self.handles), len(self.families))

    def model(mut self, k: Int) raises -> Member:
        """The k-th fitted state as a NEW Member the caller owns (taken once; a second take is refused in words)."""
        if k < 0 or k >= self.models():
            raise mojo_api_error("the attribute holds " + String(self.models()) + " fitted states, no item " + String(k))
        var h = self.handles[k]
        if h == 0:
            raise mojo_api_error("fitted state " + String(k) + " of the attribute was already taken")
        self.handles[k] = 0
        return Member(family=Int(self.families[k]), minted=Int(h))


struct StoredAttribute(Movable):
    """One attribute read by name as stored (`Member.attribute_stored`): its MOJOLEARN_DTYPE_* word, the rows and
    columns the core sized it as, and its row-major bytes (one copy by the core)."""

    var dtype: Int
    var rows: Int
    var cols: Int
    var bytes: List[UInt8]

    def __init__(out self, dtype: Int, rows: Int, cols: Int, var bytes: List[UInt8]):
        self.dtype = dtype
        self.rows = rows
        self.cols = cols
        self.bytes = bytes^


struct MemberWords(Copyable, Movable):
    """A BORROW OF ONE MEMBER'S STATE, ANSWERED BY VALUE (lane mojo-compact, 2026-12-10): its member family and table
    handle (the two words every state entry names) and the address and length of its NUL-ended class name. The
    generated structs answer it from their Member (`core_words`, the one required method of the trait
    MojolearnModel in estimators_generated.mojo), and the trait's default methods (digest, training_digest,
    runtime_numeric_mode, runtime_vendor, clone, save) call the methods below; `Member`'s methods of the same names
    call them too, so each is written once. (The trait cannot answer a REFERENCE into the struct: a required method
    `-> ref [self] Member` is refused by this toolchain, ~/mojolearn-evidence/briefs-20261210/trait-trial-original.log.)

    It owns nothing and frees nothing: no method here releases or replaces the state (digest, training_digest, used and
    save read it; `clone` makes a NEW state owned by the Member it returns). It is valid while the Member it was read
    from is alive and unchanged, which holds for the call that borrows that Member (the default's `self`): it is made
    at the start of such a call and never stored. Reading it is four Ints taken from the Member's fields: nothing per
    call beyond passing them."""

    var family: Int
    var handle: Int
    var class_at: Int   # the address of the Member's class_bytes (0 or any address when class_len is 0)
    var class_len: Int  # len(class_bytes): the class name and its NUL; 0 for a state of `Member(family, params)`

    def __init__(out self, family: Int, handle: Int, class_at: Int, class_len: Int):
        self.family = family
        self.handle = handle
        self.class_at = class_at
        self.class_len = class_len

    def estimator_value(self) -> SchemaValue:
        """This state as an ESTIMATOR value (MOJOLEARN_VALUE_ESTIMATOR, the form the C++, Go, Rust and Python adapters
        send): its table handle, which the entry resolves as it resolves every caller's handle (a meta-estimator clones
        it at construction; GradScaler.step's `optimizer` is read in place). The value for another model's parameter
        (a Pipeline step through `EstimatorList`, a meta-estimator's base, a function's estimator argument) and for a
        TREE's estimator leaf (`TreeValue.estimator`: ColumnTransformer's (name, transformer, columns) triples). No C
        call here: the handle travels in the call that takes the value."""
        var handles: List[Int64] = [Int64(self.handle)]
        return SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())

    def digest(self) raises -> String:
        """The fitted digest: 64 lowercase hex digits over the fitted attributes that decide the answers and the
        settings (mojolearn_member_digest), or refused in words. The same fit gives the same digest on every column."""
        var buf = List[UInt8](length=96, fill=0)
        var length = Array[Int64, 1](fill=Int64(0))
        capi_check(mojolearn_member_digest(self.family, self.handle, Int(buf.unsafe_ptr()), 96,
                                           Int(length.unsafe_ptr())))
        return text_of(buf, Int(length[0]))

    def training_digest(self) raises -> String:
        """The training digest: 64 lowercase hex digits over the fitted state's training records
        (mojolearn_member_training_digest)."""
        var buf = List[UInt8](length=96, fill=0)
        var length = Array[Int64, 1](fill=Int64(0))
        capi_check(mojolearn_member_training_digest(self.family, self.handle, Int(buf.unsafe_ptr()), 96,
                                                    Int(length.unsafe_ptr())))
        return text_of(buf, Int(length[0]))

    def used(self) -> List[Int]:
        """[device, vendor, mode] this state runs on (mojolearn_member_used: a state made with device='cpu' on a GPU
        build answers the CPU column's): Python's numeric_mode_used() is mode 1 'identical' / 0 'fast', vendor_used()
        0 cpu / 1 metal / 2 cuda / 3 hip. Never raises (the generated runtime_numeric_mode() does not): the entry reads the
        state's route words and refuses only a handle that is not live, which a Member never holds; that answers
        [-1, -1, -1]."""
        var words = Array[Int64, 3](fill=Int64(-1))
        var at = Int(words.unsafe_ptr())
        if mojolearn_member_used(self.family, self.handle, at, at + 8, at + 16) != 0:
            var none: List[Int] = [-1, -1, -1]
            return none^
        var out: List[Int] = [Int(words[0]), Int(words[1]), Int(words[2])]
        return out^

    def save(self) raises -> List[UInt8]:
        """The model file's bytes of this fitted state made by name (mojolearn_model_save's two-call protocol: the file
        built once on the sizing call and taken by the copy call)."""
        var length = Array[Int64, 1](fill=Int64(0))
        capi_check(mojolearn_model_save(self.family, self.handle, 0, 0, Int(length.unsafe_ptr())))
        var n = Int(length[0])
        var out = List[UInt8](length=n, fill=0)
        capi_check(mojolearn_model_save(self.family, self.handle, Int(out.unsafe_ptr()) if n > 0 else 0, n,
                                        Int(length.unsafe_ptr())))
        _ = length^
        return out^

    def clone(self) raises -> Member:
        """scikit-learn's clone (mojolearn_estimator_clone): a NEW UNFITTED Member with this state's parameters (a META
        state, or one holding a grid or folds, through its settings) and its class (the bytes copied once, as
        `class_bytes.copy()` did); a state not made by name refused in the core's words. The new Member owns the new
        state (freed once by its `__del__`). It shares NO pins: `Member.clone` adds them, and a generated struct whose
        construction lends float32 buffers (mojo_template.py `lends_f32`) overrides the trait's default clone with
        `self.member.clone()` (the LENT rule: a clone borrows the same lent memory)."""
        var out = Array[Int64, 2](fill=Int64(0))
        var at = Int(out.unsafe_ptr())
        capi_check(mojolearn_estimator_clone(self.handle, at, at + 8))
        var class_bytes = List[UInt8](length=self.class_len, fill=0)
        if self.class_len > 0:
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(class_bytes.unsafe_ptr())),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=self.class_at),
                          count=self.class_len)
        return Member(family=Int(out[0]), minted=Int(out[1]), class_bytes=class_bytes^)


struct Member(Movable):
    """One state of the core's state table, owned by this value (module note): `handle` its table handle, `state_family`
    its member family (the two words every entry names), `class_bytes` its class name NUL-ended (the `estimator`
    argument of the attribute entries; empty for a state of `Member(family, params)`), read once per state. Every
    method is one call of the C entry of its name (lane mojo-over-c; was 108 direct calls into the core's member code,
    which skipped the entries' process lock and their CPU forward)."""

    var handle: Int
    var state_family: Int
    var class_bytes: List[UInt8]
    # the arrays the construction keeps (an optimizer's params: the caller's float32 buffers, viewed; the core writes
    # them in place at every step), passed as every "held" array of a later call (`with_block`, `held`)
    var held: List[MemberMatrix]
    # the float32 buffers lent to this state (`lend_f32`: an NN block's in-place state), alive as long as this Member
    # and every clone sharing them (the header's LENT rule); empty for every other state
    var pins: List[ArcPointer[List[Float32]]]
    # Each retained size stores op, rows, features, output rows, output cols and the core's check word.
    var kept_forms: List[Int]

    def __init__(out self, estimator: String, var keys: List[String], var values: List[SchemaValue]) raises:
        """A state of the schema estimator `estimator` (its Python class name) from named values
        (mojolearn_estimator_new_with_handles): the construct stage refuses here (an unknown or repeated name, the
        constructor's checks), the later stages at `fit`. device='cpu' on a GPU build is served by the CPU column's
        library (the entry's forward)."""
        # the C handshake (mojo_api/capi_pack.mojo: the linked library's ABI and schema against this adapter's headers,
        # and the core's once-per-process setup: one slot lookup after the first)
        capi_handshake()
        var c = c_named(keys, values)
        var name = c_text(estimator)
        var out = Array[Int64, 2](fill=Int64(0))
        var at = Int(out.unsafe_ptr())
        capi_check(mojolearn_estimator_new_with_handles(Int(name.unsafe_ptr()), c.n, c.keys_at(), c.kinds_at(),
                                                        c.numbers_at(), c.integers_at(), c.texts_at(), c.tuples_at(),
                                                        c.handles_at(), at, at + 8))
        _ = len(name)
        _ = len(values)  # read through `c`'s addresses during the call (AGENTS.md part 6)
        _ = c.n
        self.state_family = Int(out[0])
        self.handle = Int(out[1])
        # the state's OWN class (a named constructor answers the CONSTRUCTED class: a from_arrays forest, from_config's)
        self.class_bytes = _class_of(self.handle)
        self.held = List[MemberMatrix]()
        self.pins = List[ArcPointer[List[Float32]]]()
        self.kept_forms = List[Int]()

    def __init__(out self, family: Int, params: List[Float64]) raises:
        """MOJOLEARN_OP_NEW of `family` on the linked library's column with the NEW words `params` (mojolearn_member_new; the
        family's documented order, mojolearn_member_defaults gives the library's defaults). It has no class: its
        attributes are not read by name."""
        capi_handshake()  # the C handshake (see the named constructor)
        var out = Array[Int64, 1](fill=Int64(0))
        var address = Int(params.unsafe_ptr()) if len(params) > 0 else 0
        capi_check(mojolearn_member_new(family, address, len(params), CAPI_DEVICE_DEFAULT, Int(out.unsafe_ptr())))
        _ = len(params)  # read through `address` by the NEW call above (AGENTS.md part 6)
        self.state_family = family
        self.handle = Int(out[0])
        self.class_bytes = List[UInt8]()
        self.held = List[MemberMatrix]()
        self.pins = List[ArcPointer[List[Float32]]]()
        self.kept_forms = List[Int]()

    def __init__(out self, *, family: Int, minted: Int, var class_bytes: List[UInt8]):
        """A table state the core already made (a state output's, a clone's), owned by this value from here (freed
        once by `__del__`); its class as given (NUL-ended; empty: none)."""
        self.state_family = family
        self.handle = minted
        self.class_bytes = class_bytes^
        self.held = List[MemberMatrix]()
        self.pins = List[ArcPointer[List[Float32]]]()
        self.kept_forms = List[Int]()

    def __init__(out self, *, family: Int, minted: Int):
        """A table state the core handed out (a load, a handle-valued attribute, a function's answer), owned by this
        value from here; its class read once (mojolearn_estimator_class)."""
        self.state_family = family
        self.handle = minted
        self.class_bytes = _class_of(minted)
        self.held = List[MemberMatrix]()
        self.pins = List[ArcPointer[List[Float32]]]()
        self.kept_forms = List[Int]()

    @staticmethod
    def with_block(estimator: String, var keys: List[String], var values: List[SchemaValue],
                   arrays: List[MemberMatrix], array_keys: List[String], keep: Bool, x: MemberMatrix) raises -> Member:
        """THE ONE-CALL CONSTRUCTION (mojolearn_estimator_new_with_block): the state made by name, then the
        construction's ARRAY BLOCK (`array_keys[k]` names `arrays[k]`; empty: the declared order) handed by the core
        to every method the schema delivers it to (an optimizer's params -> its bind method, a dict param's
        delivering method, CausalLM's weights -> load_state_dict), then, for a class that fits on its data, that fit
        on `x` (MemberMatrix(): none). `keep`: the arrays are the model's held arrays (passed as every later "held"
        array). Any refusal frees the state. Once per construction. (Replaces `construct_block`, which chose the
        delivering methods here from the core's construction steps.)"""
        capi_handshake()  # the C handshake (see the named constructor)
        _check_array_names(arrays, array_keys)  # (audit matlab-mojo: one name per array, or none)
        var c = c_named(keys, values)
        var block = CArrays(arrays, array_keys)
        var name = c_text(estimator)
        var out = Array[Int64, 2](fill=Int64(0))
        var at = Int(out.unsafe_ptr())
        capi_check(mojolearn_estimator_new_with_block(
            Int(name.unsafe_ptr()), c.n, c.keys_at(), c.kinds_at(), c.numbers_at(), c.integers_at(), c.texts_at(),
            c.tuples_at(), c.handles_at(), block.n, block.keys_at(), block.ptrs_at(), block.ranks_at(),
            block.shapes_at(), block.dtypes_at(), x.data, x.rows, x.cols, x.dtype, at, at + 8))
        _ = len(name)
        _ = len(values)  # read through `c`'s addresses during the call (AGENTS.md part 6)
        _ = c.n
        _ = block.n
        var made = Member(family=Int(out[0]), minted=Int(out[1]))
        if keep:
            made.held = arrays.copy()
        return made^

    @staticmethod
    def framework(framework: String, model: String, mode: String, keys: List[String],
                  values: List[SchemaValue]) raises -> Member:
        """A state made from ANOTHER FRAMEWORK'S MODEL DESCRIPTION (lane thin9-g3, moved here from the conformance
        runner's `_mc_framework`; mojolearn_estimator_new_framework): `framework` "parsnip", its `model` and `mode`, the
        values by that framework's names (set_engine()'s by the estimator's). The core chooses the estimator and
        converts the values; its class is `estimator()`. Once per construction."""
        capi_handshake()  # the C handshake (as the other constructors)
        var cn = c_named(keys, values)
        var fw = c_text(framework)
        var md = c_text(model)
        var mo = c_text(mode)
        var out = Array[Int64, 2](fill=Int64(0))
        var at = Int(out.unsafe_ptr())
        capi_check(mojolearn_estimator_new_framework(
            Int(fw.unsafe_ptr()), Int(md.unsafe_ptr()), Int(mo.unsafe_ptr()), cn.n, cn.keys_at(), cn.kinds_at(),
            cn.numbers_at(), cn.integers_at(), cn.texts_at(), cn.tuples_at(), cn.handles_at(), at, at + 8))
        _ = len(fw)
        _ = len(md)
        _ = len(mo)
        _ = len(values)  # read through `cn`'s addresses during the call (AGENTS.md part 6)
        _ = cn.n
        return Member(family=Int(out[0]), minted=Int(out[1]))

    @staticmethod
    def load(bytes: List[UInt8]) raises -> Member:
        """A FITTED Member from a model file's bytes (mojolearn_model_load_as with no class: the file the Python
        package's save writes, or `save` here), on the linked library's column, of any class. Its class is `estimator()`."""
        return Member.load_as(bytes, String(""))

    @staticmethod
    def load_as(bytes: List[UInt8], expected: String) raises -> Member:
        """mojolearn_model_load_as: the file loaded (a META file included); a file of another class than `expected`
        refused in the core's words ("" any class). The generated `load` of each class calls this. A saved model whose
        own device is 'cpu' loads in the CPU column's library beside a GPU build (the entry's forward)."""
        capi_handshake()  # the C handshake: before the load opens a device
        var name = c_text(expected)
        var out = Array[Int64, 2](fill=Int64(0))
        var at = Int(out.unsafe_ptr())
        capi_check(mojolearn_model_load_as(Int(bytes.unsafe_ptr()) if len(bytes) > 0 else 0, len(bytes),
                                           CAPI_DEVICE_DEFAULT, Int(name.unsafe_ptr()), at, at + 8))
        _ = len(bytes)  # read by the load above: alive past it (AGENTS.md part 6)
        _ = len(name)
        return Member(family=Int(out[0]), minted=Int(out[1]))

    @staticmethod
    def format(bytes: List[UInt8]) raises -> String:
        """The format tag of a model file's bytes ("mojolearn-kmeans-1", ...), without loading it (mojolearn_model_format)."""
        var t = TextBuffer()
        var data = Int(bytes.unsafe_ptr()) if len(bytes) > 0 else 0
        capi_check(mojolearn_model_format(data, len(bytes), 0, 0, t.length_at()))
        t.size()
        capi_check(mojolearn_model_format(data, len(bytes), t.at(), t.cap(), 0))
        _ = len(bytes)
        return t.text()

    def clone(self) raises -> Member:
        """scikit-learn's clone (mojolearn_estimator_clone): a NEW UNFITTED Member with this state's parameters (a META
        state, or one holding a grid or folds, through its settings); a state not made by name refused in the core's
        words. It shares this state's pins (the LENT rule: a clone borrows the same lent memory). (lane mojo-compact:
        the clone itself is MemberWords.clone, written once; the pins are this value's to share.)"""
        var made = self.words().clone()
        made.pins = self.pins.copy()
        return made^

    def __del__(deinit self):
        # THE ONE FREE of a table state (mojolearn_member_free): a state another state holds waits for its last holder
        # (the core's deferred free). `pins` (the lent buffers) go with the STATE, not with this value: they are parked
        # under the handle and dropped by the sweep once the table no longer holds it live or free-pending (at once
        # when the free was not deferred).
        var parked = List[ArcPointer[List[Float32]]]()
        if self.handle != 0:
            _ = mojolearn_member_free(self.state_family, self.handle)  # a destructor cannot raise
            swap(parked, self.pins)
        _parked_sweep(self.handle, parked^)

    def estimator_value(self) -> SchemaValue:
        """This state as an ESTIMATOR value (GradScaler.step's `optimizer`, a meta-estimator's base): its own table
        handle, which the entry resolves as it resolves every caller's handle (MemberWords.estimator_value, written
        once; the generated structs answer it through their trait's default)."""
        return self.words().estimator_value()

    def family(self) -> Int:
        return self.state_family

    @always_inline
    def words(self) -> MemberWords:
        """This state's words, a borrow for the call that holds this Member (MemberWords: valid while this value is
        alive and unchanged; never stored)."""
        return MemberWords(self.state_family, self.handle, Int(self.class_bytes.unsafe_ptr()), len(self.class_bytes))

    def estimator(self) -> String:
        """The public class name of this state ("" for a state of `Member(family, params)`)."""
        return text_of(self.class_bytes, len(self.class_bytes) - 1)

    def _named(self, name: String) raises -> Int:
        """The address of this state's NUL-ended class name, refused in words for a state with none."""
        if len(self.class_bytes) == 0:
            raise mojo_api_error("attribute " + name + ": this state was not made by name (no schema estimator)")
        return Int(self.class_bytes.unsafe_ptr())

    def notices(self) raises -> Notices:
        """The warnings this state holds, in Python's order (mojolearn_estimator_notice: the last call's or a model
        load's warnings, else the fitted family's own fit notices). Mojo has no warnings module: the caller reads them
        (`notice_category_name` gives each one's Python class). Read per call (a handful)."""
        var out = Notices()
        notices_into(self.state_family, self.handle, 0, out.texts, out.categories)  # (the one warning loop)
        return out^

    # ---- fits (lane behind-c-b, E1: every fit and partial step ONE mojolearn_member_call_named)

    def _fit(mut self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, classes: Int, operation: Int,
             fit_output: Int, dst: MemberMatrix, keys: List[String], values: List[SchemaValue]) raises:
        """THE FIT OF A TABLE STATE: ONE mojolearn_member_call_named (lane behind-c-b, E1; the core's one fit body behind
        it: a waiting set_params, y's rank and role, the META fit-time admission, the member fit, what it changed kept,
        the fit's warnings). `operation` MEMBER_OP_FIT or MEMBER_OP_PARTIAL_FIT, `fit_output` (the flags' query field)
        with `dst` a fit output. The fit's keywords by name: an estimator, a TREE or BYTES among them taken by the same
        entry. (Deleted: the mojolearn_member_fit call, its `classes` word and the choice of entry by the keywords'
        kinds, `_needs_handles`.)"""
        var dsts = List[MemberMatrix]()
        if fit_output != 0:
            dsts.append(dst)
        self._fit_named(operation, fit_output, x, y, weights, classes, keys, values, List[MemberMatrix](),
                        List[String](), dsts)

    def fit(mut self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, classes: Int) raises:
        """Admit and fit on host views (y, weights: `MemberMatrix()` when not given; classes 0 unless a classifier: its
        class count with int32 codes, MEMBER_CLASSES_LABELS with numeric labels the core encodes, or
        MEMBER_CLASSES_GIVEN). A y whose dtype word carries MEMBER_Y_MATRIX is a matrix even of one column."""
        self._fit(x, y, weights, classes, MEMBER_OP_FIT, 0, MemberMatrix(), List[String](), List[SchemaValue]())

    def fit(mut self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, classes: Int,
            fit_keys: List[String], fit_values: List[SchemaValue]) raises:
        """`fit` with the fit method's keywords by name, checked by the schema at their stages (a state made by name)."""
        self._fit(x, y, weights, classes, MEMBER_OP_FIT, 0, MemberMatrix(), fit_keys, fit_values)

    def fit_arrays(mut self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, classes: Int,
                   fit_keys: List[String], fit_values: List[SchemaValue], array_keys: List[String],
                   arrays: List[MemberMatrix]) raises:
        """`fit` with the fit's keyword ARRAYS (GradientBoosting's eval_set items under the repeated key "eval_set",
        group_id, pairs, pairs_weight): mojolearn_member_call_named with op FIT and the array block (`array_keys[k]`
        names `arrays[k]`), which the core reads into the fit (core/member_fit_arrays.mojo, behind the entry). A given
        y is handed as given (MEMBER_CLASSES_GIVEN: the entry routes it by the fit's schema), or, `classes` > 0, as
        class codes with their count (the entry's reserved "__classes__" keyword); with no arrays, the same one call."""
        self._fit_named(MEMBER_OP_FIT, 0, x, y, weights, classes, fit_keys, fit_values, arrays, array_keys,
                        List[MemberMatrix]())

    def _fit_named(mut self, operation: Int, fit_output: Int, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix,
                   classes: Int, keys: List[String], values: List[SchemaValue], arrays: List[MemberMatrix],
                   array_keys: List[String], dsts: List[MemberMatrix]) raises:
        """A fit (or partial fit) through mojolearn_member_call_named: `fit_output` in the flags' query field (0 none)
        and `dsts` its dst. Class codes with their count (`classes` > 0) go as the entry's reserved INT keyword
        "__classes__" (lane del-g3, core12 last-g3 4, capi/mojolearn_core.h): the keyword lists copied once with one more
        entry, only for such a fit. Any other `classes` word: y handed as given (the entry routes it)."""
        if classes > 0:
            var counted_keys = keys.copy()
            var counted_values = values.copy()
            counted_keys.append(String("__classes__"))
            counted_values.append(named_int(classes))
            var counted = self._call_named(operation, fit_output, x, y, weights, counted_keys, counted_values, arrays,
                                           array_keys, dsts, False)
            _ = counted.value
            return
        var answer = self._call_named(operation, fit_output, x, y, weights, keys, values, arrays, array_keys, dsts,
                                      False)
        _ = answer.value

    def fit_text(mut self, x: MemberMatrix, y: List[String], weights: MemberMatrix, fit_keys: List[String],
                 fit_values: List[SchemaValue], outputs: Int = 1) raises:
        """`fit` on TEXT labels (THE LABELS RULE): `y` packed once (`text_labels`) and handed AS GIVEN
        (MEMBER_CLASSES_GIVEN, routed by the core: a classifier's labels encoded, Python's str encoder). `outputs`
        above 1: the labels of several outputs, `outputs` a row, row by row."""
        var packed = text_labels(y, outputs)
        self._fit(x, text_matrix(packed, len(y) // outputs, outputs), weights, MEMBER_CLASSES_GIVEN, MEMBER_OP_FIT, 0,
                  MemberMatrix(), fit_keys, fit_values)
        _ = len(packed.block)  # read through y's view above: alive past the fit (AGENTS.md part 6)

    def fit_output(mut self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, classes: Int,
                   operation: Int, dst: MemberMatrix) raises:
        """`fit` that also writes `operation`'s output for the training rows into `dst` (fit_predict, fit_transform)
        in the same call."""
        self._fit(x, y, weights, classes, MEMBER_OP_FIT, operation, dst, List[String](), List[SchemaValue]())

    def partial_fit(mut self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, classes: Int,
                    keys: List[String], values: List[SchemaValue]) raises:
        """PARTIAL_FIT with the partial_fit method's KEYWORDS (a classifier's labels as the keyword `classes` on the
        first call; `classes` MEMBER_CLASSES_GIVEN with y as held, routed by the core): one more batch over this state."""
        self._fit(x, y, weights, classes, MEMBER_OP_PARTIAL_FIT, 0, MemberMatrix(), keys, values)

    # ---- calls (no keywords, one dst)

    def _call(mut self, operation: Int, query: Int, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix,
              dst: MemberMatrix, extra: Int = 0) raises -> Float64:
        """One method over the fitted state (lane behind-c-b, E1: mojolearn_member_call_named with no keyword, one dst
        and no RESULT, which runs mojolearn_member_call's body at its cost: the admission, a list-form fit's refusal, the
        call, the call's warnings); its value (SCORE's number; 0 for the others). Nothing built here: the dst's six
        words and the value on the stack (`dst.data` 0: no dst). `extra` or-ed into the flags (lane predict-cache:
        the core's check word when _kept_outputs supplied the destination size)."""
        if query >= 0 or not _plain_op(operation):
            self.kept_forms.clear()  # (lane predict-cache: a query method or another op may change its sizes)
        var value = Array[Float64, 1](fill=0.0)
        # the one dst block: [pointer | rank | dtype | shape address | rows, cols] (`_call_named`'s layout for one)
        var d = Array[Int, 6](fill=0)
        var at = Int(d.unsafe_ptr())
        var n_dst = 1 if dst.data != 0 else 0
        d[0] = dst.data
        d[1] = 1 if dst.cols == 0 else 2
        d[2] = dst.dtype
        d[3] = at + 32
        d[4] = dst.rows
        d[5] = dst.cols
        var w = _Weights(weights)  # lane w35-core: a matrix sample_weight described with its shape
        capi_check(mojolearn_member_call_named(
            self.state_family, self.handle, operation, x.data, x.rows, x.cols, x.dtype, y.data, y.rows, y.cols, y.dtype,
            w.data, w.count, w.dtype, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, n_dst,
            at if n_dst > 0 else 0, at + 8 if n_dst > 0 else 0, at + 24 if n_dst > 0 else 0, at + 16 if n_dst > 0 else 0,
            _flags(query, x) | extra, Int(value.unsafe_ptr()), 0))
        _ = d[0]  # (read through `at` during the call: named again after it, AGENTS.md part 6)
        _ = len(w.desc)  # (read through `w.data` during the call)
        return value[0]

    def apply(mut self, operation: Int, x: MemberMatrix, dst: MemberMatrix) raises -> Float64:
        """Admit and run PREDICT, PREDICT_PROBA, DECISION, TRANSFORM, INVERSE_TRANSFORM, PREDICT_STD or
        SCORE_SAMPLES from `x` into `dst`; returns the call's value (0 for these)."""
        return self._call(operation, -1, x, MemberMatrix(), MemberMatrix(), dst)

    def call(mut self, operation: Int, x: MemberMatrix, dst: MemberMatrix, query: Int) raises -> Float64:
        """`apply` of a method with a QUERY word (predict_log_proba, kneighbors, sample, ...: the schema method's
        `query`, -1 none)."""
        return self._call(operation, query, x, MemberMatrix(), MemberMatrix(), dst)

    def update(mut self, operation: Int, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, classes: Int) raises:
        """A training operation over the fitted state that returns nothing: PARTIAL_FIT (a partial step), or any other
        operation with its y (both one mojolearn_member_call_named)."""
        self.kept_forms.clear()  # (lane predict-cache: a training operation changes its sizes)
        if operation == MEMBER_OP_PARTIAL_FIT:
            self._fit(x, y, weights, classes, MEMBER_OP_PARTIAL_FIT, 0, MemberMatrix(), List[String](),
                      List[SchemaValue]())
            return
        _ = self._call(operation, -1, x, y, weights, MemberMatrix())

    def call_sized[dt: DType](mut self, operation: Int, query: Int, x: MemberMatrix, y: MemberMatrix,
                              weights: MemberMatrix, dtype_word: Int) raises -> List[Scalar[dt]]:
        """A ROWS method that takes y (and sample_weight) beside X (AdaBoost's staged_score: a query word over PREDICT
        with y and the weights), or answers words of a dtype with no apply helper (int64: a forest's apply; y
        `MemberMatrix()`): sized by the two-call protocol from X's rows x features and y's columns, then ONE call
        with X, y and the weights, as `score` sends them, written whole by the core into the list as `dtype_word`
        (MEMBER_F32 ...). Lane w646 (method parity; the generated form sent X only). One sizing call and one call per
        call, nothing per element."""
        var size = self.outputs(operation, query, x.rows, x.cols, y.cols if y.cols > 0 else 1)
        var out = List[Scalar[dt]](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill)
        _ = self._call(operation, query, x, y, weights,
                       MemberMatrix(Int(out.unsafe_ptr()) if len(out) > 0 else 0, size[0], size[1], dtype_word))
        _ = len(out)  # (named after the call: AGENTS.md part 6)
        return out^

    def score(mut self, operation: Int, x: MemberMatrix, y: MemberMatrix) raises -> Float64:
        """Admit and run SCORE: x (and y: `MemberMatrix()` when the estimator scores X alone) -> the value."""
        return self._call(operation, -1, x, y, MemberMatrix(), MemberMatrix())

    def score(mut self, operation: Int, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix) raises -> Float64:
        """`score` with sample_weight (`MemberMatrix()`: none)."""
        return self._call(operation, -1, x, y, weights, MemberMatrix())

    def score_text(mut self, operation: Int, x: MemberMatrix, y: List[String], weights: MemberMatrix,
                   outputs: Int = 1) raises -> Float64:
        """SCORE of a fit on TEXT labels with its y as TEXT (packed once; a label the fit did not see is a miss);
        `outputs` as `fit_text`'s."""
        var packed = text_labels(y, outputs)
        var value = self._call(operation, -1, x, text_matrix(packed, len(y) // outputs, outputs), weights,
                               MemberMatrix())
        _ = len(packed.block)  # read through y's view above
        return value

    def predict_text(mut self, operation: Int, x: MemberMatrix) raises -> List[String]:
        """PREDICT (or a label transformer's inverse_transform) of a fit on TEXT labels: the labels themselves, which the
        core writes into a TEXT field of the call's RESULT (mojolearn_member_call_named, no dst). A numeric output is
        refused in words. Of a fit on several outputs: one label per row and output, row by row."""
        return self.predict_text(operation, x, List[String](), List[SchemaValue]())

    def predict_text(mut self, operation: Int, x: MemberMatrix, keys: List[String],
                     values: List[SchemaValue]) raises -> List[String]:
        """`predict_text` with the method's KEYWORDS by name (audit w660a: a generated `<method>_text` form's optional
        keyword arguments, as its `<method>` form takes them; none given: the call above, empty lists). The same one
        mojolearn_member_call_named with a RESULT; the keywords are one more pointer pair in that call, nothing per
        element."""
        var answer = self.call_named(operation, -1, x, MemberMatrix(), MemberMatrix(), keys, values, MemberMatrix(),
                                     MemberMatrix())
        # (lane mojo-runner-fix: read through the answer's own readers, from its one read: `answer.result` passed as a
        # bare Int was its last use, so Mojo freed the RESULT before the read ran: "result ... is not a live result",
        # the smoke's text_labels_case; and two entry calls a field became none)
        var names = answer.names()
        for k in range(len(names)):  # small-loop(the result's fields: one)
            if answer._size(names[k])[2] == CAPI_DTYPE_TEXT:
                return text_values(answer._text_bytes(names[k]))
        raise mojo_api_error("predict_text answers the labels of a fit on text labels (fit with a List[String] y); "
            + "this output is numeric: read it with apply")

    # ---- attributes by name (mojolearn_estimator_attribute*)

    def _attribute_size(self, name: String) raises -> List[Int]:
        """[rows, cols, dtype] of attribute `name` (the entry's sizing read)."""
        var est = self._named(name)
        var key = c_text(name)
        var words = Array[Int64, 3](fill=Int64(0))
        var at = Int(words.unsafe_ptr())
        capi_check(mojolearn_estimator_attribute(est, self.handle, Int(key.unsafe_ptr()), 0, 0, -1, at, at + 8,
                                                 at + 16))
        _ = len(key)
        var out: List[Int] = [Int(words[0]), Int(words[1]), Int(words[2])]
        return out^

    def _attribute_into(self, name: String, dst: Int, dst_bytes: Int, dst_dtype: Int) raises:
        """Attribute `name` copied into `dst` (dst_dtype -1: as stored)."""
        var est = self._named(name)
        var key = c_text(name)
        var words = Array[Int64, 3](fill=Int64(0))
        var at = Int(words.unsafe_ptr())
        capi_check(mojolearn_estimator_attribute(est, self.handle, Int(key.unsafe_ptr()), dst, dst_bytes, dst_dtype,
                                                 at, at + 8, at + 16))
        _ = words^
        _ = len(key)

    def set_attribute(mut self, name: String, values: List[Float64], rows: Int, cols: Int) raises:
        """ASSIGN fitted attribute `name` (lane thin9-g3; Python's `est.components_ = A`, mojolearn_estimator_set_attribute):
        `rows` x `cols` dense row-major values (cols 0: a vector of rows), at the attribute's current shape. The core
        takes only an attribute its schema declares assignable (IncrementalPCA.components_, KernelPCA.eigenvectors_,
        ...), refuses any other in Python's AttributeError words, a shape in ValueError's, a dtype in TypeError's, and
        copies the values (not kept). Once per assignment."""
        # (lane w675, item 3: f32_matrix's given-empty rule: an empty list is a non-NULL address of no elements, never
        # the NULL the header reads as absent)
        self._set_attribute(name, Int(values.unsafe_ptr()) if len(values) > 0 else Int(UnsafePointer(to=values)), rows,
                            cols, MEMBER_F64)
        _ = len(values)  # read by the entry above (AGENTS.md part 6)

    def set_attribute(mut self, name: String, values: List[Float32], rows: Int, cols: Int) raises:
        """`set_attribute` of float32 values (the same entry; the core converts to the attribute's dtype once)."""
        self._set_attribute(name, Int(values.unsafe_ptr()) if len(values) > 0 else Int(UnsafePointer(to=values)), rows,
                            cols, MEMBER_F32)
        _ = len(values)

    def _set_attribute(mut self, name: String, data: Int, rows: Int, cols: Int, dtype: Int) raises:
        var est = self._named(name)
        var key = c_text(name)
        # (a vector goes as one row of its values, the entry's form of a rank-1 attribute: capi's strided branch
        # assigns a rank-1 descriptor as 1 x n)
        var r = 1 if cols == 0 else rows
        var c = rows if cols == 0 else cols
        self.kept_forms.clear()  # (lane predict-cache: its sizes may change)
        capi_check(mojolearn_estimator_set_attribute(est, self.handle, Int(key.unsafe_ptr()), data, r, c, dtype))
        _ = len(key)

    def attribute(self, name: String) raises -> List[UInt8]:
        """Fitted attribute `name` of a state made by name, as dense row-major bytes as stored (the core says where it
        is stored and how big: the two-call protocol of mojolearn_estimator_attribute); the typed accessors below read
        them. Python's None answers no bytes."""
        var stored = self.attribute_stored(name)
        var bytes = List[UInt8]()
        swap(bytes, stored.bytes)
        return bytes^

    def attribute_stored(self, name: String) raises -> StoredAttribute:
        """Fitted attribute `name` as stored: its bytes AND its MOJOLEARN_DTYPE_* word, rows and columns (the third,
        first and second sizing words mojolearn_estimator_attribute answers: the same two entry calls as `attribute`,
        nothing more). A TEXT attribute's bytes are its NUL-ended values; Python's None answers dtype
        MOJOLEARN_DTYPE_NONE and no bytes. Lane mojo-fix: the dtype of an attribute read by name (the conformance
        runner's `dtype` expectation of an attribute)."""
        var size = self._attribute_size(name)
        var n = size[0] * size[1] * dtype_bytes(size[2])
        var out = StoredAttribute(size[2], size[0], size[1], List[UInt8](length=n, fill=0))
        if n > 0:
            self._attribute_into(name, Int(out.bytes.unsafe_ptr()), n, -1)
        return out^

    def _attribute_words[dt: DType](self, name: String) raises -> List[Scalar[dt]]:
        """Read the stored bytes into their final array. The raw typed accessors expose only complete words."""
        comptime WIDTH = size_of[Scalar[dt]]()
        var size = self._attribute_size(name)
        var nbytes = size[0] * size[1] * dtype_bytes(size[2])
        var words = List[Scalar[dt]](length=(nbytes + WIDTH - 1) // WIDTH, fill=Scalar[dt](0))
        if nbytes > 0:
            self._attribute_into(name, Int(words.unsafe_ptr()), nbytes, -1)
            if nbytes % WIDTH != 0:
                _ = words.pop()
        return words^

    def attribute_f32(self, name: String) raises -> List[Float32]:
        return self._attribute_words[DType.float32](name)

    def attribute_f64(self, name: String) raises -> List[Float64]:
        return self._attribute_words[DType.float64](name)

    def attribute_as_f64(self, name: String) raises -> List[Float64]:
        """Attribute `name` as float64 values whatever its stored dtype (one conversion by the core: the classes_ of a
        fit on numeric labels, float64 or int64 as the labels were)."""
        var size = self._attribute_size(name)
        var out = List[Float64](length=size[0] * size[1], fill=0.0)
        if len(out) > 0:
            self._attribute_into(name, Int(out.unsafe_ptr()), len(out) * 8, MEMBER_F64)
        return out^

    def attribute_int(self, name: String) raises -> Int:
        """A scalar int64 attribute (n_features_in_, n_classes_)."""
        var bytes = self.attribute(name)
        if len(bytes) != 8:
            raise mojo_api_error("attribute " + name + " is not one int64")
        var value = Int(bytes.unsafe_ptr().bitcast[Int64]()[])
        _ = len(bytes)
        return value

    def attribute_float(self, name: String) raises -> Float64:
        """A scalar float64 attribute (intercept_)."""
        var values = self.attribute_f64(name)
        if len(values) != 1:
            raise mojo_api_error("attribute " + name + " is not one float64")
        return values[0]

    def attribute_float_or_none(self, name: String) raises -> Optional[Float64]:
        """A scalar attribute that may be Python's None (best_loss_ after early stopping): None for a read of no element
        (the core's None), else its number as float64."""
        var values = self.attribute_as_f64(name)
        if len(values) == 0:
            return Optional[Float64](None)
        return Optional[Float64](values[0])

    def attribute_int_or_none(self, name: String) raises -> Optional[Int]:
        """`attribute_float_or_none` of an integer attribute (n_nonzero_coefs_ with tol)."""
        var values = self.attribute_ints(name)
        if len(values) == 0:
            return Optional[Int](None)
        return Optional[Int](values[0])

    def attribute_ints(self, name: String) raises -> List[Int]:
        """Attribute `name`'s elements as Python's ints (a tuple / list of ints: kernel_size, Cs_ indices), read as int64
        by the core (one conversion there, exact)."""
        var size = self._attribute_size(name)
        var words = List[Int64](length=size[0] * size[1], fill=0)
        if len(words) > 0:
            self._attribute_into(name, Int(words.unsafe_ptr()), len(words) * 8, MEMBER_I64)
        var out = List[Int](capacity=len(words))
        for k in range(len(words)):  # small-loop(the attribute's elements, once per read)
            out.append(Int(words[k]))
        return out^

    def attribute_texts(self, name: String) raises -> List[String]:
        """A TEXT attribute's values (a tuple / list of texts: ci_labels_), split at their NULs."""
        return text_values(self.attribute(name))

    def attribute_text(self, name: String) raises -> String:
        """A U8 attribute holding UTF-8 text (or a JSON document, returned as its text), the core's trailing NUL left
        out. One copy."""
        var raw = self.attribute(name)
        var n = len(raw)
        while n > 0 and raw[n - 1] == 0:  # small-loop(the trailing end marks, once per read)
            n -= 1
        var text = String(StringSlice(unsafe_from_utf8=Span(raw)[:n]))
        _ = len(raw)
        return text^

    def attribute_shape(self, name: String) raises -> List[Int]:
        """[rank, extent0, extent1, ...] of attribute `name` of this fitted state (mojolearn_estimator_attribute_shape_n:
        every extent of a rank up to 8; a setting-shaped attribute its own rank)."""
        var est = self._named(name)
        var key = c_text(name)
        var rank = Array[Int64, 1](fill=Int64(0))
        var extents = Array[Int64, 8](fill=Int64(0))
        capi_check(mojolearn_estimator_attribute_shape_n(est, self.handle, Int(key.unsafe_ptr()),
                                                         Int(rank.unsafe_ptr()), Int(extents.unsafe_ptr()), 8))
        _ = len(key)
        var r = Int(rank[0])
        var out = List[Int](capacity=r + 1)
        out.append(r)
        for a in range(min(r, 8)):  # small-loop(the attribute's axes: at most 8)
            out.append(Int(extents[a]))
        return out^

    def attribute_items(self, name: String) raises -> Int:
        """The item count of LIST attribute `name` (MLPClassifier's coefs_; mojolearn_estimator_attribute_items); an
        attribute that is not a list is refused in the core's words ("TypeError: <Class>.<attribute> is not a list
        attribute"). Lane adopt-rust-mojo (R13): *items given as MOJOLEARN_ITEMS_REFUSE; was its -1 answered here."""
        return self._attribute_items_given(name, CAPI_ITEMS_REFUSE)

    def _attribute_items_given(self, name: String, given: Int) raises -> Int:
        """The one mojolearn_estimator_attribute_items call, *items given as `given`: CAPI_ITEMS_REFUSE (a non-list
        refused by the core) or 0 (a non-list answered -1: `attribute_optional`, where -1 is an answer)."""
        var est = self._named(name)
        var key = c_text(name)
        var items = Array[Int64, 1](fill=Int64(given))
        capi_check(mojolearn_estimator_attribute_items(est, self.handle, Int(key.unsafe_ptr()), Int(items.unsafe_ptr())))
        _ = len(key)
        return Int(items[0])

    def _item_size(self, name: String, item: Int) raises -> List[Int]:
        var est = self._named(name)
        var key = c_text(name)
        var words = Array[Int64, 3](fill=Int64(0))
        var at = Int(words.unsafe_ptr())
        capi_check(mojolearn_estimator_attribute_item(est, self.handle, Int(key.unsafe_ptr()), item, 0, 0, -1, at,
                                                      at + 8, at + 16))
        _ = len(key)
        var out: List[Int] = [Int(words[0]), Int(words[1]), Int(words[2])]
        return out^

    def _item_into(self, name: String, item: Int, dst: Int, dst_bytes: Int, dst_dtype: Int) raises:
        var est = self._named(name)
        var key = c_text(name)
        var words = Array[Int64, 3](fill=Int64(0))
        var at = Int(words.unsafe_ptr())
        capi_check(mojolearn_estimator_attribute_item(est, self.handle, Int(key.unsafe_ptr()), item, dst, dst_bytes,
                                                      dst_dtype, at, at + 8, at + 16))
        _ = words^
        _ = len(key)

    def attribute_item_f64(self, name: String, item: Int) raises -> List[Float64]:
        """Item `item` of LIST attribute `name` as float64 values, row-major (one conversion by the core); an item that
        is Python's None answers no values."""
        var size = self._item_size(name, item)
        var out = List[Float64](length=size[0] * size[1] if size[2] != CAPI_DTYPE_NONE_WORD else 0, fill=0.0)
        if len(out) > 0:
            self._item_into(name, item, Int(out.unsafe_ptr()), len(out) * 8, MEMBER_F64)
        return out^

    def attribute_item_bytes(self, name: String, item: Int) raises -> List[UInt8]:
        """Item `item` of LIST attribute `name` as its stored bytes (a list of byte strings the core splits by its
        lengths block: TrainedBpeVocabulary.tokens). One copy of the item."""
        var size = self._item_size(name, item)
        var n = size[0] * size[1] * dtype_bytes(size[2])
        var out = List[UInt8](length=n, fill=0)
        if n > 0:
            self._item_into(name, item, Int(out.unsafe_ptr()), n, -1)
        return out^

    def attribute_state(self, name: String, item: Int) raises -> Member:
        """A HANDLE-VALUED attribute (mojolearn_estimator_result: best_estimator_, a GP's kernel_, a meta-estimator's
        estimators_): item `item` of a list attribute (-1: the attribute itself) as a NEW fitted Member this caller
        owns. Every other state the RESULT hands out is freed here (each is a new state the caller owns). Refused in the
        core's words for an attribute that is not handle-valued."""
        var key = c_text(name)
        var out = Array[Int64, 1](fill=Int64(0))
        capi_check(mojolearn_estimator_result(self.handle, Int(key.unsafe_ptr()), Int(out.unsafe_ptr())))
        _ = len(key)
        var answer = NamedOutputs(0.0, Int(out[0]))
        # (lane fields-form: both word fields from the answer's one read, no call; lane w646b audit: the handles' field
        # is the one "@handles" names, else the attribute's own, as AttributeAnswer and C++ / Rust read it)
        var handles = answer._i64(_handles_field(answer, name))
        var families = answer._i64(String("family"))
        var take = 0 if item < 0 else item
        if take >= len(handles) or take >= len(families):
            for k in range(min(len(handles), len(families))):  # small-loop(the handed-out states): none is taken
                _ = mojolearn_member_free(Int(families[k]), Int(handles[k]))
            raise mojo_api_error(name + " holds " + String(len(handles)) + " states, no item " + String(item))
        for k in range(min(len(handles), len(families))):  # small-loop(the handed-out states): the others freed once
            if k != take:
                _ = mojolearn_member_free(Int(families[k]), Int(handles[k]))
        return Member(family=Int(families[take]), minted=Int(handles[take]))

    def attribute_result(self, name: String) raises -> NamedOutputs:
        """A CONTAINER ATTRIBUTE (MOJOLEARN_PRESENT_RESULT; mojolearn_estimator_result): the nested RESULT the core writes
        (a tuple / list as the fields "0" .. "n-1" in their stated types, rows as "<i>.<j>", a csr as data / indices /
        indptr / shape), read by name (`count`, `int_at`, `f64_at`, `bool_at`, `text`). Once per read."""
        var key = c_text(name)
        var out = Array[Int64, 1](fill=Int64(0))
        capi_check(mojolearn_estimator_result(self.handle, Int(key.unsafe_ptr()), Int(out.unsafe_ptr())))
        _ = len(key)
        return NamedOutputs(0.0, Int(out[0]))

    def attribute_answer(self, name: String) raises -> AttributeAnswer:
        """A RESULT-VALUED attribute (the schema's "result" attribute: a search's cv_results_ / best_params_, a
        meta-estimator's estimator_ / estimators_) read ONCE (mojolearn_estimator_result): its fields by name and the
        NEW fitted states it holds, owned by the answer until taken (AttributeAnswer). Lane w646 (method parity): as
        Go's Model.AttributeResult, Rust's Estimator::attr_result and C++'s Model::attribute_result; was not offered in
        Mojo. One C call and the RESULT's one read per call; nothing per element."""
        return AttributeAnswer(self.attribute_result(name), name)

    def present(self, name: String) raises -> NamedOutputs:
        """EVERY ATTRIBUTE ANSWER, BY THE CORE (lane adopt-rust-mojo, B1: mojolearn_estimator_present): attribute `name`
        as ONE RESULT read by name: a class constant one text; a construction value as `get_params` writes it; a composed
        object (monitor_) one field per Python field name and "@result_class"; a mapping one field per
        key; a text form one text; a container its nested fields; any other attribute its presented value under its own
        name. An attribute that hands out NEW states (a keyed state map, a handle-valued one) is read with
        `attribute_state`: here its states are freed at once (each is a new state the caller owns) and the read is refused
        in words. One call where a composed object took 1 + 2k."""
        # (lane fields-form: the answer and its read in ONE call, mojolearn_estimator_present_read; was present, then the
        # form, then each field by name: a param or text attribute is one call)
        var key = c_text(name)
        var out = Array[Int64, 1](fill=Int64(0))
        var d = ResultDir()
        var words = List[Int64](length=RESULT_FIELD_WORDS * RESULT_READ_FIELDS, fill=Int64(0))
        var bytes = List[UInt8](length=RESULT_READ_NAMES, fill=0)
        var rc = mojolearn_estimator_present_read(self.handle, Int(key.unsafe_ptr()), Int(out.unsafe_ptr()),
                                                  Int(d.form.unsafe_ptr()), Int(words.unsafe_ptr()), RESULT_READ_FIELDS,
                                                  Int(bytes.unsafe_ptr()), RESULT_READ_NAMES)
        _ = len(key)
        var answer = NamedOutputs(0.0, Int(out[0]), ResultDir())  # (owns the RESULT from here: freed on every path)
        capi_check(rc)
        d.take(answer.result, words^, bytes^)
        answer.dir = d^
        var kind = Int(answer.dir.form[0])
        if kind == 2 or kind == 3 or kind == 4:  # MOJOLEARN_RESULT_FORM_STATE / _STATES / _NAMED_STATES
            var field = answer.text(String("@handles")) if answer.has(String("@handles")) else name.copy()
            var handles = answer._i64(field)
            var families = answer._i64(String("family"))
            for k in range(min(len(handles), len(families))):  # small-loop(the handed-out states): each freed once
                if handles[k] != 0:
                    _ = mojolearn_member_free(Int(families[k]), Int(handles[k]))
            raise mojo_api_error(name + " hands out fitted states: read them with attribute_state")
        return answer^

    def get_params(self, deep: Bool) raises -> NamedOutputs:
        """scikit-learn's get_params(deep) WHOLE (lane adopt-rust-mojo, B4: mojolearn_estimator_get_params): one field
        per key in the core's order, read by name (`f64`, `ints`, `text`, `count`; a tuple / list of numbers one rank-1
        field, a dict its "<key>.<entry>" fields, an estimator the handle given (int64; never a new state)). One call
        where a reader of every key made 1 + N; a key whose read the core refuses refuses the call."""
        # (lane fields-form: the answer and its read in ONE call, mojolearn_estimator_get_params_read)
        var out = Array[Int64, 1](fill=Int64(0))
        var d = ResultDir()
        var words = List[Int64](length=RESULT_FIELD_WORDS * RESULT_READ_FIELDS, fill=Int64(0))
        var bytes = List[UInt8](length=RESULT_READ_NAMES, fill=0)
        var rc = mojolearn_estimator_get_params_read(self.handle, 1 if deep else 0, Int(out.unsafe_ptr()),
                                                     Int(d.form.unsafe_ptr()), Int(words.unsafe_ptr()),
                                                     RESULT_READ_FIELDS, Int(bytes.unsafe_ptr()), RESULT_READ_NAMES)
        var answer = NamedOutputs(0.0, Int(out[0]), ResultDir())  # (owns the RESULT from here: freed on every path)
        capi_check(rc)
        d.take(answer.result, words^, bytes^)
        answer.dir = d^
        return answer^

    def attribute_optional(self, name: String) raises -> List[Optional[Int]]:
        """An int attribute whose items may be Python's None, in the core's PRESENTED FORM
        (mojolearn_estimator_attribute_form): MOJOLEARN_PRESENT_NONE an empty list (Python's None); else read by item,
        an item the core answers as None (no values) None. No sentinel here: the core decides which items are None."""
        var est = self._named(name)
        var key = c_text(name)
        var form = Array[Int64, 6](fill=Int64(0))
        capi_check(mojolearn_estimator_attribute_form(est, self.handle, Int(key.unsafe_ptr()), Int(form.unsafe_ptr())))
        _ = len(key)
        if Int(form[0]) == _PRESENT_NONE:
            return List[Optional[Int]]()
        # (audit adopt-rust-mojo: -1 is an ANSWER here: core/member_schema_run.mojo `schema_attribute_items` answers a
        # sentinel attribute holding NO sentinel (OneHotEncoder.drop_idx_ with a drop in every column) as no list, "read
        # it whole", so it is read whole as int64, every entry an integer. Through `attribute_items`, which the lane
        # made refuse a non-list (R13), that read was refused; before it, it answered no items at all)
        var n = self._attribute_items_given(name, 0)
        if n < 0:
            var ints = self.attribute_ints(name)
            var entries = List[Optional[Int]](capacity=len(ints))
            for k in range(len(ints)):  # small-loop(the attribute's entries, once per read)
                entries.append(Optional[Int](ints[k]))
            return entries^
        var out = List[Optional[Int]](capacity=n if n > 0 else 0)
        for k in range(n):  # driver-loop: over the attribute's items (one read each)
            var one = self.attribute_item_f64(name, k)
            if len(one) == 0:
                out.append(Optional[Int](None))
            else:
                out.append(Optional[Int](Int(one[0])))
        return out^

    # (Deleted, lane adopt-rust-mojo B1: `attribute_dict`, a dict_keys attribute's float64 read cut to the manifest's
    # keys: the generated accessor reads the core's mapping, Member.present.)

    # ---- the state (mojolearn_member_*)

    def _output_words(self, operation: Int, flags: Int, rows: Int, features: Int, targets: Int,
                      mut words: Array[Int, 4]) raises:
        var at = Int(words.unsafe_ptr())
        capi_check(mojolearn_member_outputs(self.state_family, self.handle, operation, flags,
                                            rows, features, targets, at, at + 8, at + 16))
        if words[1] == CAPI_COLS_ZERO_WIDTH:
            words[1] = 0

    def outputs(self, operation: Int, query: Int, rows: Int, features: Int, targets: Int) raises -> List[Int]:
        """[rows, columns, dtype] of the dst of (`operation`, `query`: -1 none) for a coming call of `rows` x
        `features` X and `targets` y columns: THE TWO-CALL PROTOCOL (mojolearn_member_outputs). A query method is sized
        by its schema rule; a ZERO-WIDTH output (scikit-learn's (n, 0)) is answered as rows x 0: an empty List the call
        writes nothing into."""
        var words = Array[Int, 4](fill=0)
        self._output_words(operation, query + 1 if query >= 0 else 0, rows, features, targets, words)
        var out: List[Int] = [words[0], words[1], words[2]]
        return out^

    def _kept_outputs(mut self, operation: Int, rows: Int, features: Int, mut words: Array[Int, 4]) raises:
        """Write output rows, columns and the checked-call word (index 3) into the caller's stack scratch.
        A miss reads the raw size for a dense X with one target. On a hit the typed flat-buffer caller
        passes the core's word so the size and source dtype are checked under the state lock."""
        var keyed = _plain_op(operation)
        if keyed:
            for at in range(0, len(self.kept_forms), _FORM_WORDS):  # small-loop(the Member's few kept sizes)
                if (self.kept_forms[at] == operation and self.kept_forms[at + 1] == rows
                        and self.kept_forms[at + 2] == features):
                    words[0] = self.kept_forms[at + 3]
                    words[1] = self.kept_forms[at + 4]
                    words[3] = self.kept_forms[at + 5]
                    return
        words[3] = 0
        self._output_words(operation, CAPI_CALL_KEEP_FORM if keyed else 0, rows, features, 1, words)
        if words[3] != 0:
            if len(self.kept_forms) >= _FORM_WORDS * _FORM_SLOTS:
                self.kept_forms.clear()  # (full: the Member's few plain methods at their few shapes, asked again)
            self.kept_forms.append(operation)
            self.kept_forms.append(rows)
            self.kept_forms.append(features)
            self.kept_forms.append(words[0])
            self.kept_forms.append(words[1])
            self.kept_forms.append(words[3])
            words[3] = 0  # fresh size; only a later hit requires the checked call

    def fit_outputs(self, operation: Int, rows: Int, features: Int, targets: Int) raises -> List[Int]:
        """[rows, columns, dtype] of a FIT OUTPUT (fit_transform / fit_predict: `operation` the fit's fit_output) for a
        coming fit of `rows` x `features` X and `targets` y columns, from the constructor settings and THIS input,
        fitted or not (mojolearn_member_outputs with MOJOLEARN_SIZE_FIT_OUTPUT)."""
        var words = Array[Int64, 3](fill=Int64(0))
        var at = Int(words.unsafe_ptr())
        capi_check(mojolearn_member_outputs(self.state_family, self.handle, operation, CAPI_SIZE_FIT_OUTPUT, rows,
                                            features, targets, at, at + 8, at + 16))
        var out: List[Int] = [Int(words[0]), Int(words[1]), Int(words[2])]
        return out^

    def fit_output_form(self, operation: Int, x: MemberMatrix, y: MemberMatrix) raises -> List[Int]:
        """The eight words of a FIT OUTPUT's presented form (rows, cols, dtype, rank, three extents, the call form: 0 a
        dst, else a RESULT) for a coming fit of `x` and `y`, from the settings and THIS input (fix-csmoke audit). Lane
        behind-c-b (E2): mojolearn_member_call_form with the fit's own arguments, op FIT and `operation` in the query
        field (was mojolearn_member_output_form with MOJOLEARN_SIZE_FIT_OUTPUT, the steps word, the X-less rows rule and
        the caller's `targets`: the core's now). One sizing call."""
        var form = Array[Int64, 17](fill=Int64(0))  # MOJOLEARN_X_FORM_WORDS
        # (audit of lane behind-c-b: the flags carry X's step count as the coming fit's do, `_call_named`: a dense rank-3
        # view's t rides in MOJOLEARN_X_STEPS, which call_form keeps in its sizing ask; was dropped, a steps method's fit
        # output sized as t = 1)
        capi_check(mojolearn_member_call_form(self.state_family, self.handle, MEMBER_OP_FIT,
                                              operation | (x.steps << CAPI_STEPS_SHIFT), x.data, x.rows, x.cols,
                                              x.dtype, y.data, y.rows, y.cols, y.dtype, 0, Int(form.unsafe_ptr())))
        var out = List[Int](capacity=8)
        for i in range(8):  # small-loop(the form's eight words)
            out.append(Int(form[i]))
        return out^

    def fit_output_list[dt: DType](mut self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, classes: Int,
                                   operation: Int, dtype_word: Int) raises -> List[Scalar[dt]]:
        """A FIT OUTPUT (fit_transform / fit_predict: `operation` the fit's fit_output) as a list of `dt` words in the
        form THE CORE presents it (fix-csmoke audit: the generated wrappers sized it with `fit_outputs`, which refused a
        width only the fit decides, OneHotEncoder's categories, and a forecaster's forecast(y, h); every other adapter
        asks the core's form, lane behind-c-b E2: mojolearn_member_call_form): the form asked from the settings and
        THIS input; a dst form is allocated
        and written by the one fit (`fit_output`, as before); a RESULT form (a width the fit decides, a zero-width
        output) is the one fit through mojolearn_member_call_named with no dst (`fit_result`), its one field copied once
        into the list as `dtype_word` (MEMBER_F32 ...). `classes` reaches the dst form; the RESULT form's y is routed by
        the core. One sizing call and one fit per call, as before."""
        var form = self.fit_output_form(operation, x, y)
        if form[7] == 0:  # MOJOLEARN_CALL_FORM_DST
            var out = List[Scalar[dt]](unsafe_uninit_length=form[0] * form[1])
            self.fit_output(x, y, weights, classes, operation,
                            MemberMatrix(Int(out.unsafe_ptr()), form[0], form[1], dtype_word))
            return out^
        var answer = self.fit_result(x, y, weights, operation, List[String](), List[SchemaValue]())
        if answer.has(String("indptr")):  # a CSR answer: four fields, no dense list
            raise Error("TypeError: mojolearn Mojo API: this estimator answers a sparse matrix here: call the method's"
                + " _csr form (transform_csr, fit_transform_csr)")
        var name = answer.name_at(0)
        var n = answer.count_of(name)
        var kept = List[Scalar[dt]](length=n, fill=Scalar[dt](0))
        if n > 0:
            var key = c_text(name)
            capi_check(mojolearn_result_get(answer.result, Int(key.unsafe_ptr()), Int(kept.unsafe_ptr()),
                                            n * size_of[dt](), dtype_word, 0, 0, 0))
            _ = len(key)
        _ = answer.value  # (the RESULT the read above names by its bare handle: alive past it, AGENTS.md part 6)
        return kept^

    def _export_size(self, block: Int) raises -> List[Int]:
        var words = Array[Int64, 3](fill=Int64(0))
        var at = Int(words.unsafe_ptr())
        capi_check(mojolearn_member_export(self.state_family, self.handle, block, 0, 0, 0, at, at + 8, at + 16, 0, 0))
        var out: List[Int] = [Int(words[0]), Int(words[1]), Int(words[2])]
        return out^

    def _export_into(self, block: Int, dst: Int, dst_bytes: Int) raises:
        var words = Array[Int64, 3](fill=Int64(0))
        var at = Int(words.unsafe_ptr())
        capi_check(mojolearn_member_export(self.state_family, self.handle, block, 0, dst, dst_bytes, at, at + 8,
                                           at + 16, 0, 0))
        _ = words^

    def export_f32(self, block: Int) raises -> List[Float32]:
        """A copy of a float32 fitted block, row-major (mojolearn_member_export: sized, then copied once)."""
        var size = self._export_size(block)
        if size[2] != MEMBER_F32:
            raise Error("RuntimeError: mojolearn Mojo API: block " + String(block) + " has dtype " + String(size[2])
                + ", expected " + String(MEMBER_F32))
        var out = List[Float32](length=size[0] * size[1], fill=0.0)
        if len(out) > 0:
            self._export_into(block, Int(out.unsafe_ptr()), len(out) * 4)
        return out^

    def export_f64(self, block: Int) raises -> List[Float64]:
        """A copy of a float64 fitted block (SCALARS), row-major."""
        var size = self._export_size(block)
        if size[2] != MEMBER_F64:
            raise Error("RuntimeError: mojolearn Mojo API: block " + String(block) + " has dtype " + String(size[2])
                + ", expected " + String(MEMBER_F64))
        var out = List[Float64](length=size[0] * size[1], fill=0.0)
        if len(out) > 0:
            self._export_into(block, Int(out.unsafe_ptr()), len(out) * 8)
        return out^

    # (Deleted, lane mojo-over-c: `export`, a view of the state's own words. No entry hands out a state's memory:
    # export_f32 / export_f64 copy the block once, as the old ones copied the view.)

    def shape(self) raises -> List[Int]:
        """[features, outputs, classes] of the fitted state (mojolearn_member_shape)."""
        var words = Array[Int64, 3](fill=Int64(0))
        var at = Int(words.unsafe_ptr())
        capi_check(mojolearn_member_shape(self.state_family, self.handle, at, at + 8, at + 16))
        var out: List[Int] = [Int(words[0]), Int(words[1]), Int(words[2])]
        return out^

    # (lane mojo-compact: digest, training_digest, used and save are MemberWords', written once; these forward)
    def digest(self) raises -> String:
        """The fitted digest (MemberWords.digest): 64 lowercase hex digits; the same fit gives the same digest on every
        column."""
        return self.words().digest()

    def training_digest(self) raises -> String:
        """The training digest (MemberWords.training_digest): 64 lowercase hex digits over the training records."""
        return self.words().training_digest()

    def used(self) -> List[Int]:
        """[device, vendor, mode] this state runs on (MemberWords.used); never raises."""
        return self.words().used()

    def save(self) raises -> List[UInt8]:
        """The model file's bytes of this fitted state made by name (MemberWords.save)."""
        return self.words().save()

    def state_save(self) raises -> List[UInt8]:
        """THE STATE BLOB of this state made by name, fitted or not (mojolearn_state_save's two-call protocol): the one
        saved-state form of every language. `Member.state_load` makes it again."""
        var length = Array[Int64, 1](fill=Int64(0))
        capi_check(mojolearn_state_save(self.state_family, self.handle, 0, 0, Int(length.unsafe_ptr())))
        var n = Int(length[0])
        var out = List[UInt8](length=n, fill=0)
        capi_check(mojolearn_state_save(self.state_family, self.handle, Int(out.unsafe_ptr()) if n > 0 else 0, n,
                                        Int(length.unsafe_ptr())))
        _ = length^
        return out^

    @staticmethod
    def state_class(bytes: List[UInt8]) raises -> String:
        """The class a state blob holds, read FROM THE BLOB by the core (lane adopt-rust-mojo R15: mojolearn_state_class,
        the text buffer protocol: its length, then exactly that buffer); bytes that are no blob refused in the core's
        words. With it a blob alone is restored into its own class (`state_load(bytes, "")`)."""
        capi_handshake()  # the C handshake
        var length = Array[Int64, 1](fill=Int64(0))
        var data = Int(bytes.unsafe_ptr()) if len(bytes) > 0 else 0
        capi_check(mojolearn_state_class(data, len(bytes), 0, 0, Int(length.unsafe_ptr())))
        var n = Int(length[0])
        var buf = List[UInt8](length=n + 1, fill=0)
        capi_check(mojolearn_state_class(data, len(bytes), Int(buf.unsafe_ptr()), n + 1, Int(length.unsafe_ptr())))
        _ = length^
        _ = len(bytes)  # read by both calls above: alive past them (AGENTS.md part 6)
        return text_of(buf, n)

    @staticmethod
    def state_load(bytes: List[UInt8], expected: String) raises -> Member:
        """The Member a state blob holds (mojolearn_state_load): `expected` the class restored into ("" any); another
        class or another library build refused in the core's words."""
        capi_handshake()  # the C handshake
        var name = c_text(expected)
        var out = Array[Int64, 2](fill=Int64(0))
        var at = Int(out.unsafe_ptr())
        capi_check(mojolearn_state_load(Int(bytes.unsafe_ptr()) if len(bytes) > 0 else 0, len(bytes),
                                        CAPI_DEVICE_DEFAULT, Int(name.unsafe_ptr()), at, at + 8))
        _ = len(bytes)  # read by the load above: alive past it (AGENTS.md part 6)
        _ = len(name)
        return Member(family=Int(out[0]), minted=Int(out[1]))

    # ---- parameters (mojolearn_estimator_get_param*, _set_params)

    def get_param(self, key: String) raises -> SchemaValue:
        """scikit-learn's get_params()[key] of a state made by name (mojolearn_estimator_get_param, and
        _get_param_items for a list's elements): the value it was made with (an INTEGERS' `exact`, a TEXTS' `texts` as
        given), else the parameter's default; an unknown key refused with Python's KeyError words. The value in the
        Mojo API's form (the reverse of `CNamed.add`)."""
        var k = c_text(key)
        var words = Array[Int64, 4](fill=Int64(0))  # kind, integer, text_length, handle
        var number = Array[Float64, 1](fill=0.0)
        var at = Int(words.unsafe_ptr())
        capi_check(mojolearn_estimator_get_param(self.handle, Int(k.unsafe_ptr()), at, Int(number.unsafe_ptr()), at + 8,
                                                 0, 0, at + 16, at + 24))
        var kind = Int(words[0])
        var integer = words[1]
        var text_length = Int(words[2])
        var text = String("")
        if text_length > 0 and kind == SCHEMA_VALUE_TEXT:
            var buf = List[UInt8](length=text_length + 1, fill=0)
            capi_check(mojolearn_estimator_get_param(self.handle, Int(k.unsafe_ptr()), 0, 0, 0, Int(buf.unsafe_ptr()),
                                                     text_length + 1, at + 16, 0))
            text = text_of(buf, text_length)
        if kind == SCHEMA_VALUE_INT:
            _ = len(k)
            return SchemaValue(SCHEMA_VALUE_INT, number[0], integer, String(""))
        if kind == SCHEMA_VALUE_FLOAT or kind == SCHEMA_VALUE_BOOL or kind == SCHEMA_VALUE_NONE:
            _ = len(k)
            return SchemaValue(kind, number[0], String(""))
        if kind == SCHEMA_VALUE_TEXT:
            _ = len(k)
            return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, text^)
        if kind == SCHEMA_VALUE_ESTIMATOR:
            var one: List[Int64] = [words[3]]
            _ = len(k)
            return SchemaValue(SCHEMA_VALUE_ESTIMATOR, one^, List[String]())
        if kind == SCHEMA_VALUE_TREE or kind == SCHEMA_VALUE_DICT:
            # (lane mojo-fix, core8 g2 #6: a nested value, a param_grid, answers MOJOLEARN_VALUE_TREE: read whole.
            # Lane thin9-g3, core9: a DICT too, as a TREE_DICT node of its (key, value) entries, keys TEXT / INT /
            # FLOAT and values TEXT / FLOAT, so a text value is never told from a number here; was the joined keys and
            # the doubles, which read a dict of text values wrong)
            _ = len(k)
            return self._get_param_tree(key)
        # a list's elements (NUMBERS, ARRAY, ESTIMATOR_LIST, INTEGERS, DATETIMES): their parts, each sized by the core
        # (lane behind-c-b, E3: mojolearn_estimator_get_param_sizes, the exact counts of the doubles, the integers and
        # the joined text; was the items entry's sizing call and `count` doubles / `count` integers here). One call, as
        # before.
        var sizes = Array[Int64, 3](fill=Int64(0))  # n_numbers, n_integers, texts_length
        var q = Int(sizes.unsafe_ptr())
        capi_check(mojolearn_estimator_get_param_sizes(self.handle, Int(k.unsafe_ptr()), q, q + 8, q + 16))
        var n_numbers = Int(sizes[0])
        var n_ints = Int(sizes[1])
        var n_texts = Int(sizes[2])
        var parts = Array[Int64, 2](fill=Int64(0))  # count, texts_length
        var p = Int(parts.unsafe_ptr())
        var numbers = List[Float64](length=max(n_numbers, 1), fill=0.0)
        var ints = List[Int64](length=max(n_ints, 1), fill=Int64(0))
        var names = List[UInt8](length=n_texts + 1, fill=0)
        capi_check(mojolearn_estimator_get_param_items(
            self.handle, Int(k.unsafe_ptr()), 0, Int(numbers.unsafe_ptr()) if n_numbers > 0 else 0, n_numbers,
            Int(ints.unsafe_ptr()) if n_ints > 0 else 0, n_ints,
            Int(names.unsafe_ptr()), n_texts + 1,  # (a list's texts and names each ended by its NUL)
            p, p + 8))
        _ = len(k)
        var count = Int(parts[0])
        if kind == 12:  # MOJOLEARN_VALUE_TEXTS
            return named_texts(text_values(names) if count > 0 else List[String]())
        var cols = Int(number[0])
        if kind == SCHEMA_VALUE_ESTIMATOR_LIST:
            var handles = List[Int64](capacity=count)
            for i in range(min(count, n_ints)):  # small-loop(the list's handles)
                handles.append(ints[i])
            return SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, handles^,
                               text_values(names) if n_texts > 0 else List[String]())
        var views = List[Float64](capacity=count)
        for i in range(min(count, n_numbers)):  # small-loop(the value's elements, once per read)
            views.append(numbers[i])
        if kind == 11 or kind == SCHEMA_VALUE_DATETIMES:  # MOJOLEARN_VALUE_INTEGERS / DATETIMES: exact elements
            var exact = List[Int64](capacity=count)
            for i in range(min(count, n_ints)):  # small-loop(the value's elements)
                exact.append(ints[i])
            var whole: SchemaValue
            if kind == SCHEMA_VALUE_DATETIMES:
                whole = SchemaValue(SCHEMA_VALUE_DATETIMES, views^, cols, List[String]())
            elif cols == 0:
                whole = SchemaValue(views^)
            else:
                whole = SchemaValue(SCHEMA_VALUE_ARRAY, views^, cols, List[String]())
            whole.exact = exact^
            return whole^
        if kind == SCHEMA_VALUE_ARRAY:
            return SchemaValue(SCHEMA_VALUE_ARRAY, views^, cols, List[String]())
        return SchemaValue(views^)  # NUMBERS

    def _get_param_tree(self, key: String) raises -> SchemaValue:
        """get_params()[key] of a NESTED value (mojolearn_estimator_get_param_tree, lane core8): the TREE whole, in the
        form `TreeValue.value()` sends one (2n node words in `exact`, n doubles in `numbers`, n texts in `texts`), so a
        value read back is sent again unchanged. Two entry calls (the sizes, then the buffers); once per read."""
        var k = c_text(key)
        var sizes = Array[Int64, 2](fill=Int64(0))  # n_nodes, texts_length
        var at = Int(sizes.unsafe_ptr())
        capi_check(mojolearn_estimator_get_param_tree(self.handle, Int(k.unsafe_ptr()), at, 0, 0, 0, 0, at + 8))
        var n = Int(sizes[0])
        var text_bytes = Int(sizes[1])
        var v = SchemaValue(SCHEMA_VALUE_TREE, 0.0, String(""))
        v.exact = List[Int64](length=2 * n, fill=Int64(0))
        v.numbers = List[Float64](length=n, fill=0.0)
        var texts = List[UInt8](length=text_bytes, fill=0)  # exactly the n NUL-ended texts: no trailing byte
        if n > 0:
            capi_check(mojolearn_estimator_get_param_tree(
                self.handle, Int(k.unsafe_ptr()), at, Int(v.exact.unsafe_ptr()), Int(v.numbers.unsafe_ptr()),
                Int(texts.unsafe_ptr()) if text_bytes > 0 else 0, text_bytes, at + 8))
        _ = sizes^
        _ = len(k)
        v.texts = text_values(texts)
        return v^

    def get_param_times(self, key: String, unit: Int, unit_count: Int, flags: Int) raises -> List[Int64]:
        """A DATETIMES get_params()[key] as int64 ticks of `unit` x `unit_count` (the mojolearn_strided unit words: D 4,
        h 5, m 6, s 7, ms 8, us 9, ns 10; floored as numpy's astype) from 1970-01-01, or from 0000-12-31 with
        MOJOLEARN_STRIDED_EPOCH_RATA_DIE in `flags`; NaT stays INT64_MIN (mojolearn_estimator_get_param_times: the core
        converts; the caller wraps the ticks in its own date-time type). A value that is not DATETIMES is refused in
        words."""
        var k = c_text(key)
        var count = Array[Int64, 1](fill=Int64(0))
        capi_check(mojolearn_estimator_get_param_times(self.handle, Int(k.unsafe_ptr()), unit, unit_count, flags, 0, 0,
                                                       Int(count.unsafe_ptr())))
        var n = Int(count[0])
        var out = List[Int64](length=n, fill=Int64(0))
        if n > 0:
            capi_check(mojolearn_estimator_get_param_times(self.handle, Int(k.unsafe_ptr()), unit, unit_count, flags,
                                                           Int(out.unsafe_ptr()), n, Int(count.unsafe_ptr())))
        _ = count^
        _ = len(k)
        return out^

    def set_params(mut self, keys: List[String], values: List[SchemaValue]) raises:
        """scikit-learn's set_params of a state made by name (mojolearn_estimator_set_params): the values replace or
        join the state's own, the state is made again from them, a fitted state keeps its fit (carried) or waits for
        its next fit; this Member keeps owning the (same) handle."""
        self.kept_forms.clear()  # (lane predict-cache: its sizes may change)
        var c = c_named(keys, values)
        capi_check(mojolearn_estimator_set_params(self.handle, c.n, c.keys_at(), c.kinds_at(), c.numbers_at(),
                                                  c.integers_at(), c.texts_at(), c.tuples_at(), c.handles_at()))
        _ = len(values)  # read through `c`'s addresses during the call (AGENTS.md part 6)
        _ = c.n

    def method_for(self, method: Int, keys: List[String], values: List[SchemaValue]) raises -> Int:
        """The method a call of `method` (its index in the estimator's methods) with these keywords runs
        (mojolearn_estimator_method_for): a flag keyword set (GaussianProcessRegressor.predict's return_std) selects
        another method, none set answers `method`; two flags, or a flag whose method this library does not serve,
        refused in the core's words. The flags' rule is the core's; the adapter only asks."""
        var c = c_named(keys, values)
        var chosen = Array[Int64, 1](fill=Int64(method))
        capi_check(mojolearn_estimator_method_for(self.handle, method, c.n, c.keys_at(), c.kinds_at(), c.numbers_at(),
                                                  c.integers_at(), c.texts_at(), c.tuples_at(), c.handles_at(),
                                                  Int(chosen.unsafe_ptr())))
        _ = len(values)  # read through `c`'s addresses during the call (AGENTS.md part 6)
        _ = c.n
        return Int(chosen[0])

    @staticmethod
    def model_format(estimator: String) raises -> String:
        """The model file format class `estimator` saves ("" when it has none: save its blocks instead;
        mojolearn_estimator_model_format)."""
        var name = c_text(estimator)
        var t = TextBuffer()
        capi_check(mojolearn_estimator_model_format(Int(name.unsafe_ptr()), 0, 0, t.length_at()))
        t.size()
        capi_check(mojolearn_estimator_model_format(Int(name.unsafe_ptr()), t.at(), t.cap(), 0))
        _ = len(name)
        return t.text()

    # ---- named calls (mojolearn_member_call_named)

    def _call_named(mut self, operation: Int, flags: Int, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix,
                    keys: List[String], values: List[SchemaValue], arrays: List[MemberMatrix],
                    array_keys: List[String], dsts: List[MemberMatrix], keep: Bool) raises -> NamedOutputs:
        """ONE mojolearn_member_call_named: the keywords (`CNamed`), the array block (`CArrays`), `dsts` as the dst block
        (rank 2, or rank 1 for a view of cols 0; MemberMatrix() not written), `flags` the call's flags word, and the
        RESULT the call keeps (`keep`; else none is asked). Its value and RESULT as one NamedOutputs."""
        if not _plain_call(operation, flags):
            self.kept_forms.clear()  # (lane predict-cache: a fit or a query method may change its sizes)
        var c = c_named(keys, values)
        var block = CArrays(arrays, array_keys)
        # the dst block in ONE buffer of 8-byte words (none: nothing allocated): [ptrs n | ranks n | dtypes n | shape
        # addresses n | extents 2n]
        var n_dst = len(dsts)
        var words = List[Int]()
        if n_dst > 0:
            words = List[Int](length=6 * n_dst, fill=0)
        var base = Int(words.unsafe_ptr())
        for k in range(n_dst):  # small-loop(the call's outputs: at most two, or one per output of a list-form fit)
            words[k] = dsts[k].data
            words[n_dst + k] = 1 if dsts[k].cols == 0 else 2
            words[2 * n_dst + k] = dsts[k].dtype
            words[3 * n_dst + k] = base + 8 * (4 * n_dst + 2 * k)
            words[4 * n_dst + 2 * k] = dsts[k].rows
            words[4 * n_dst + 2 * k + 1] = dsts[k].cols
        var value = Array[Float64, 1](fill=0.0)
        var result = Array[Int64, 1](fill=Int64(0))
        var sw = _Weights(weights)  # lane w35-core: a matrix sample_weight described with its shape
        capi_check(mojolearn_member_call_named(
            self.state_family, self.handle, operation, x.data, x.rows, x.cols, x.dtype, y.data, y.rows, y.cols, y.dtype,
            sw.data, sw.count, sw.dtype, c.n, c.keys_at(), c.kinds_at(), c.numbers_at(), c.integers_at(),
            c.texts_at(), c.tuples_at(), c.handles_at(), block.n, block.keys_at(), block.ptrs_at(), block.ranks_at(),
            block.shapes_at(), block.dtypes_at(), n_dst, base if n_dst > 0 else 0,
            base + 8 * n_dst if n_dst > 0 else 0, base + 8 * (3 * n_dst) if n_dst > 0 else 0,
            base + 8 * (2 * n_dst) if n_dst > 0 else 0, flags | (x.steps << CAPI_STEPS_SHIFT),
            Int(value.unsafe_ptr()), Int(result.unsafe_ptr()) if keep else 0))
        # (named again after the call: Mojo frees a local at its last named use, AGENTS.md part 6)
        _ = len(values)
        _ = c.n
        _ = block.n
        _ = len(words)
        _ = len(sw.desc)  # (read through `sw.data` during the call)
        return NamedOutputs(value[0], Int(result[0]) if keep else 0)

    def call_named(mut self, operation: Int, query: Int, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix,
                   keys: List[String], values: List[SchemaValue], dst: MemberMatrix,
                   second: MemberMatrix) raises -> NamedOutputs:
        """One method with its KEYWORDS (by name), up to TWO OUTPUTS (`dst`, `second`: `MemberMatrix()` none) and a
        RESULT (mojolearn_member_call_named): x may be `MemberMatrix()` (a method without X: get_depth, sample,
        __len__), a sparse view (`SparseInput.matrix`), a table X or a rank-3 view (`x.steps` its step count); `query`
        the method's query word (-1 none). Returns the call's value and the RESULT the method keeps."""
        var dsts = List[MemberMatrix]()
        if dst.data != 0 or second.data != 0:
            dsts.append(dst)
        if second.data != 0:
            dsts.append(second)
        return self._call_named(operation, query + 1 if query >= 0 else 0, x, y, weights, keys, values,
                                List[MemberMatrix](), List[String](), dsts, True)

    def call_result(mut self, operation: Int, query: Int, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix,
                    keys: List[String], values: List[SchemaValue]) raises -> NamedOutputs:
        """Every output of the method (several, keyword-sized, X-less: kneighbors, sample, a forecaster's predict(h))
        sized and allocated by the core and returned as the RESULT's fields (mojolearn_member_call_named with no
        output buffers and a RESULT)."""
        return self._call_named(operation, query + 1 if query >= 0 else 0, x, y, weights, keys, values,
                                List[MemberMatrix](), List[String](), List[MemberMatrix](), True)

    def call_keyworded[dt: DType](mut self, operation: Int, query: Int, x: MemberMatrix, y: MemberMatrix,
                                  weights: MemberMatrix, keys: List[String], values: List[SchemaValue],
                                  dtype_word: Int) raises -> List[Scalar[dt]]:
        """A ROWS method called WITH ITS KEYWORDS (lane w660, method parity: a generated method form's optional keyword
        arguments, `level`, `copy`, `lengths`, ...; was LEFT "its keywords ... are not offered"): ONE
        mojolearn_member_call_named with the keywords, no dst and a RESULT (capi/mojolearn_core.h: a keyworded call
        passes no dst and reads the RESULT; a keyword may size the answer), the method's first output read into the
        list the form returns (`NamedOutputs.into`: as stored, or converted once by the core). Only a call given a
        keyword comes here; the form's call without keywords is unchanged."""
        var answer = self.call_result(operation, query, x, y, weights, keys, values)
        return answer.into[dt](answer.name_at(0), dtype_word)

    def score_keyworded(mut self, operation: Int, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix,
                        keys: List[String], values: List[SchemaValue]) raises -> Float64:
        """A SCORE called WITH ITS KEYWORDS (lane w660; an HMM's score(X, lengths)): ONE mojolearn_member_call_named
        with the keywords, its value and a RESULT; the RESULT's first field when the core kept the number there, else
        the value word (Go's scalarAs read). Only a call given a keyword comes here."""
        var answer = self.call_result(operation, -1, x, y, weights, keys, values)
        if answer.field_count() > 0:
            return answer.f64_at(answer.name_at(0))
        return answer.value

    def score_keyworded(mut self, operation: Int, x: MemberMatrix, y: List[String], weights: MemberMatrix,
                        keys: List[String], values: List[SchemaValue], outputs: Int = 1) raises -> Float64:
        """`score_keyworded` of a fit on TEXT labels with its y as TEXT (packed once, as `score_text` packs it)."""
        var packed = text_labels(y, outputs)
        var value = self.score_keyworded(operation, x, text_matrix(packed, len(y) // outputs, outputs), weights, keys,
                                         values)
        _ = len(packed.block)  # read through y's view above
        return value

    def fit_result(mut self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, fit_output: Int,
                   keys: List[String], values: List[SchemaValue]) raises -> NamedOutputs:
        """A FIT METHOD WHOSE OUTPUTS ARE A RESULT (RandomTreesEmbedding's fit_transform: its width known only after the
        fit; a sparse X's fit output of a new structure): mojolearn_member_call_named with op FIT, `fit_output` in the
        flags' query field and no dst; its outputs as the RESULT's fields. A given y is routed by the core (as given).
        A fit with no such method is refused in the core's words."""
        return self._call_named(MEMBER_OP_FIT, fit_output, x, y, weights, keys, values, List[MemberMatrix](),
                                List[String](), List[MemberMatrix](), True)

    def list_counts(self, operation: Int) raises -> List[Int]:
        """THE LIST FORM IN PLACE, its sizing half (mojolearn_member_list_counts): each output's column count when the
        fit has SEVERAL outputs and `operation` answers one array per output, else empty (a fit of one output: the
        plain call)."""
        var t = Array[Int64, 1](fill=Int64(0))
        capi_check(mojolearn_member_list_counts(self.state_family, self.handle, operation, 0, 0, 0,
                                                Int(t.unsafe_ptr())))
        var n = Int(t[0])
        if n <= 0:
            return List[Int]()
        var counts = List[Int64](length=n, fill=Int64(0))
        capi_check(mojolearn_member_list_counts(self.state_family, self.handle, operation, 0,
                                                Int(counts.unsafe_ptr()), n, Int(t.unsafe_ptr())))
        _ = t^
        var out = List[Int](capacity=n)
        for j in range(n):  # small-loop(the fit's outputs)
            out.append(Int(counts[j]))
        return out^

    def call_list(mut self, operation: Int, x: MemberMatrix, counts: List[Int], dsts: List[MemberMatrix]) raises:
        """THE LIST FORM IN PLACE (mojolearn_member_call_named with one dst per output): output j written by the core
        straight into dst j (rows x counts[j], the method's output dtype), no RESULT kept. Any other dst refused in the
        core's words."""
        _ = len(counts)  # (the dsts carry their shapes; the core checks them against its counts)
        var answer = self._call_named(operation, 0, x, MemberMatrix(), MemberMatrix(), List[String](),
                                      List[SchemaValue](), List[MemberMatrix](), List[String](), dsts, False)
        _ = answer.value

    # ---- admit methods (C59: a typed core admission, its array and dst blocks)

    def call_admit(mut self, operation: Int, query: Int, keys: List[String], values: List[SchemaValue],
                   arrays: List[MemberMatrix], word_outputs: List[Bool], mut words: List[Int64]) raises -> NamedOutputs:
        """The admit call (`_admit`) whose outputs are words and RESULT fields (no "state" output, no named block)."""
        var made = List[Int]()
        return self._admit(operation, query, MemberMatrix(), MemberMatrix(), MemberMatrix(), keys, values,
                           CArrays(arrays, List[String]()), word_outputs, List[String](), False, words, made)

    def call_admit_named(mut self, operation: Int, query: Int, keys: List[String], values: List[SchemaValue],
                         arrays: List[MemberMatrix], array_keys: List[String], word_outputs: List[Bool],
                         mut words: List[Int64]) raises -> NamedOutputs:
        """The admit call with the caller's NAMES for its array block (`array_keys[k]` names `arrays[k]`: a
        state_dict's names)."""
        _check_array_names(arrays, array_keys)
        var made = List[Int]()
        return self._admit(operation, query, MemberMatrix(), MemberMatrix(), MemberMatrix(), keys, values,
                           CArrays(arrays, array_keys), word_outputs, List[String](), False, words, made)

    def call_admit_named(mut self, operation: Int, query: Int, x: MemberMatrix, y: MemberMatrix,
                         weights: MemberMatrix, keys: List[String], values: List[SchemaValue],
                         arrays: List[MemberMatrix], array_keys: List[String], word_outputs: List[Bool],
                         mut words: List[Int64]) raises -> NamedOutputs:
        """`call_admit_named` of a method that takes X (and y, sample_weight: `MemberMatrix()` none) BESIDE its declared
        arrays, as the C entry does (lane mojo-fix: the admit call took no X). X may be a rank-3 view (`x.steps`)."""
        _check_array_names(arrays, array_keys)
        var made = List[Int]()
        return self._admit(operation, query, x, y, weights, keys, values, CArrays(arrays, array_keys), word_outputs,
                           List[String](), False, words, made)

    def call_admit_arrays(mut self, operation: Int, query: Int, x: MemberMatrix, y: MemberMatrix,
                          weights: MemberMatrix, keys: List[String], values: List[SchemaValue], datas: List[Int],
                          shapes: List[List[Int]], dtypes: List[Int], array_keys: List[String],
                          word_outputs: List[Bool], state_names: List[String], mut words: List[Int64],
                          mut made: List[Int]) raises -> NamedOutputs:
        """THE WHOLE ADMIT CALL (lane mojo-fix: what the C entry takes, one mojolearn_member_call_named): X / y /
        sample_weight (`MemberMatrix()` none) beside the ARRAY BLOCK of ANY RANK (array k at `datas[k]`, 0 an absent
        optional array, of extents `shapes[k]` and dtype word `dtypes[k]`, named `array_keys[k]`: empty the declared
        order; laid out by the one packer, capi_pack `CArrays`), output k one int64 word written into `words[k]` when
        `word_outputs[k]` (every other output kept in the RESULT), and the NEW states of the outputs `state_names`
        read into `made` as (handle, family) pairs (`call_admit_states`). The arrays are borrowed for the call."""
        return self._admit(operation, query, x, y, weights, keys, values,
                           CArrays(datas=datas, shapes=shapes, dtypes=dtypes, array_keys=array_keys), word_outputs,
                           state_names, False, words, made)

    def call_admit_state(mut self, operation: Int, query: Int, keys: List[String], values: List[SchemaValue],
                         arrays: List[MemberMatrix], array_keys: List[String], class_name: String) raises -> Member:
        """An admit method whose one output is a NEW state the member made (a decode state, a stream, a Program): the
        state the entry minted (its "state" output: (family, handle)), a Member of schema class `class_name` that this
        caller owns. A state another state holds keeps it alive (the core's holders). `array_keys[k]` names
        `arrays[k]` (empty: the declared order), as `call_admit_named` (lane w929's finding: the block of
        CausalLM.resume_generation's checkpoint went without its names)."""
        _check_array_names(arrays, array_keys)
        var words = List[Int64]()
        var made = List[Int]()
        var flags = List[Bool]()
        var answer = self._admit(operation, query, MemberMatrix(), MemberMatrix(), MemberMatrix(), keys, values,
                                 CArrays(arrays, array_keys), flags, List[String](), True, words, made)
        _ = answer.value
        if len(made) < 2 or made[0] == 0:
            raise mojo_api_error("the core answered no new state for " + class_name)
        return Member(family=made[1], minted=made[0], class_bytes=c_text(class_name))

    def call_admit_states(mut self, operation: Int, query: Int, keys: List[String], values: List[SchemaValue],
                          arrays: List[MemberMatrix], array_keys: List[String], word_outputs: List[Bool],
                          state_names: List[String], mut words: List[Int64],
                          mut made: List[Int]) raises -> NamedOutputs:
        """The admit call whose outputs include NEW states (several states of one call; a state beside other outputs;
        a state of another family), named by their outputs' names `state_names` (the manifest's): `made[2 * k]` the
        k-th state's table handle (0: not made this call), `made[2 * k + 1]` its member family; adopt each with
        `adopt_made(made[2 * k], class_name)` (the class the manifest names) or `adopt_made_kind(made[2 * k],
        made[2 * k + 1], -1)`. (Lane mojo-audit: was a count of trailing RESULT fields, which misread a member field as
        a state when an output was not made: the core keeps no field for it.) `array_keys[k]` names `arrays[k]`
        (empty: the declared order)."""
        _check_array_names(arrays, array_keys)
        return self._admit(operation, query, MemberMatrix(), MemberMatrix(), MemberMatrix(), keys, values,
                           CArrays(arrays, array_keys), word_outputs, state_names, False, words, made)

    def call_admit_nd(mut self, operation: Int, query: Int, keys: List[String], values: List[SchemaValue],
                      datas: List[Int], shapes: List[List[Int]], dtypes: List[Int], word_outputs: Int,
                      mut words: List[Int64]) raises -> NamedOutputs:
        """An admit call whose ARRAY BLOCK holds arrays of ANY RANK (a Conv2d's (n, c, h, w), a Mamba block's (b, l, d)):
        array k at address `datas[k]` (0: an absent optional array) of extents `shapes[k]` and dtype word `dtypes[k]`,
        borrowed for the call; the method's first `word_outputs` outputs are one int64 word each (a tensor id), written
        into `words`, every other output kept in the RESULT. One mojolearn_member_call_named. (Lane mojo-audit: the
        native checks' `admit_nd` called the core's member_host_call in place for this; lane mojo-fix: its hand-laid
        block went, `call_admit_arrays` over the one packer.)"""
        var made = List[Int]()
        return self.call_admit_arrays(operation, query, MemberMatrix(), MemberMatrix(), MemberMatrix(), keys, values,
                                      datas, shapes, dtypes, List[String](),
                                      List[Bool](length=word_outputs, fill=True), List[String](), words, made)

    def call_label_sets(mut self, operation: Int, query: Int, sets: List[List[Float64]]) raises -> NamedOutputs:
        """THE LABEL SETS (MultiLabelBinarizer's y, as Python takes it: one list of labels per sample; lane core8
        core/member_call_forms.mojo `member_call_label_sets`): sent as the array list of entries named "y", one float64
        vector per sample, no X and no y (lane mojo-fix; was a flattened y beside its per-sample counts as X, which the
        caller built). The core counts and joins them. `operation` with `query` as `call_admit_arrays` (a FIT: -1, or
        its fit output's op - 1); the outputs kept in the RESULT. One call; the sets are borrowed for it."""
        var n = len(sets)
        var datas = List[Int](capacity=n)
        var shapes = List[List[Int]](capacity=n)
        var dtypes = List[Int](length=n, fill=MEMBER_F64)
        var names = List[String](length=n, fill=String("y"))
        for i in range(n):  # small-loop(the samples: one address and one length each, no label touched)
            # (lane w675, item 3: a sample with no label is GIVEN and empty, a non-NULL address of no elements; 0 is
            # an absent entry, which the core refuses as a None item)
            datas.append(Int(sets[i].unsafe_ptr()) if len(sets[i]) > 0 else Int(UnsafePointer(to=sets[i])))
            shapes.append(List[Int](length=1, fill=len(sets[i])))
        var words = List[Int64]()
        var made = List[Int]()
        var answer = self.call_admit_arrays(operation, query, MemberMatrix(), MemberMatrix(), MemberMatrix(),
                                            List[String](), List[SchemaValue](), datas, shapes, dtypes, names,
                                            List[Bool](), List[String](), words, made)
        _ = len(sets)  # (read through their addresses during the call: AGENTS.md part 6)
        return answer^

    def call_label_sets(mut self, operation: Int, query: Int, sets: List[List[String]]) raises -> NamedOutputs:
        """`call_label_sets` of TEXT labels: each sample's labels packed once as NUL-ended UTF-8 (`text_labels`), one
        MOJOLEARN_DTYPE_TEXT vector per sample."""
        var n = len(sets)
        var packed = List[PackedTexts](capacity=n)
        var datas = List[Int](capacity=n)
        var shapes = List[List[Int]](capacity=n)
        var dtypes = List[Int](length=n, fill=TEXT_WORD)
        var names = List[String](length=n, fill=String("y"))
        for i in range(n):  # small-loop(the samples: one packing of each sample's labels)
            packed.append(text_labels(sets[i]))
            shapes.append(List[Int](length=1, fill=len(sets[i])))
        for i in range(n):  # small-loop(the addresses, after `packed` is full: no growth afterwards)
            datas.append(packed[i].address())
        var words = List[Int64]()
        var made = List[Int]()
        var answer = self.call_admit_arrays(operation, query, MemberMatrix(), MemberMatrix(), MemberMatrix(),
                                            List[String](), List[SchemaValue](), datas, shapes, dtypes, names,
                                            List[Bool](), List[String](), words, made)
        _ = len(packed)  # (read through their addresses during the call: AGENTS.md part 6)
        return answer^

    def _admit(mut self, operation: Int, query: Int, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix,
               keys: List[String], values: List[SchemaValue], block: CArrays, word_outputs: List[Bool],
               state_names: List[String], lone_state: Bool, mut words: List[Int64],
               mut made: List[Int]) raises -> NamedOutputs:
        """AN ADMIT METHOD (mojolearn_member_call_named: ops.Session, a block, a tokenizer). X / y / sample_weight as
        given (`MemberMatrix()` none: most admit methods take no X); the KEYWORDS by name (the core checks them in
        Python's order and words); the ARRAY BLOCK `block` (capi_pack `CArrays`, the one layout: views of rank 1 or 2,
        or arrays of any rank) in the declared order (a variadic list last; an absent optional one at address 0) or by
        its keys, borrowed for the call; `word_outputs[k]` True for an output of one int64 word (a tensor id, an int),
        written into `words[k]` (its dst; every other output's dst is NULL: kept in the RESULT). The NEW states of the
        outputs `state_names` are read by name from the RESULT into `made` as (handle, family) pairs. The words the
        entry reads (pointers, ranks, shapes, dtypes) live in the caller's frame for the call."""
        self.kept_forms.clear()  # (lane predict-cache: an admit method may change its sizes)
        var c = c_named(keys, values)
        var w = len(word_outputs)
        words = List[Int64](length=w, fill=0)
        # the dst block in ONE buffer of 8-byte words (an admit call runs per session step / per decoded token): [dsts w
        # | ranks w | dtypes w | shape addresses w | the one-element shape 1]
        var scratch = List[Int](length=4 * w + 1, fill=0)
        var base = Int(scratch.unsafe_ptr())
        var at_one = 4 * w
        scratch[at_one] = 1
        for k in range(w):  # driver-loop: over the method's outputs (a few)
            if word_outputs[k]:
                scratch[k] = Int(words.unsafe_ptr()) + 8 * k
                scratch[w + k] = 1
                scratch[3 * w + k] = base + 8 * at_one
            scratch[2 * w + k] = MEMBER_I64
        var value = Array[Float64, 1](fill=0.0)
        var result = Array[Int64, 1](fill=Int64(0))
        var sw = _Weights(weights)  # lane w35-core: a matrix sample_weight described with its shape
        capi_check(mojolearn_member_call_named(
            self.state_family, self.handle, operation, x.data, x.rows, x.cols, x.dtype, y.data, y.rows, y.cols, y.dtype,
            sw.data, sw.count, sw.dtype, c.n, c.keys_at(), c.kinds_at(), c.numbers_at(), c.integers_at(),
            c.texts_at(), c.tuples_at(), c.handles_at(), block.n, block.keys_at(), block.ptrs_at(), block.ranks_at(),
            block.shapes_at(), block.dtypes_at(), w, base if w > 0 else 0, base + 8 * w if w > 0 else 0,
            base + 8 * (3 * w) if w > 0 else 0, base + 8 * (2 * w) if w > 0 else 0, _flags(query, x),
            Int(value.unsafe_ptr()), Int(result.unsafe_ptr())))
        # (named again after the call: Mojo frees a local at its last named use, AGENTS.md part 6)
        _ = len(values)
        _ = c.n
        _ = block.n
        _ = len(scratch) + len(words)
        _ = len(sw.desc)  # (read through `sw.data` during the call)
        var answer = NamedOutputs(value[0], Int(result[0]))
        made = List[Int]()
        # the new states: (family, handle) int64 pairs the entry keeps under each state output's name
        # (core/member_state_ops.mojo `member_state_outputs`); an output not made this call has no field: (0, 0)
        for k in range(len(state_names)):  # driver-loop: over the method's state outputs (a few)
            if answer.result != 0 and answer.has(state_names[k]):
                var pair = answer._i64(state_names[k])  # (lane fields-form: from the answer's one read)
                made.append(Int(pair[1]) if len(pair) > 1 else 0)
                made.append(Int(pair[0]) if len(pair) > 0 else 0)
            else:
                made.append(0)
                made.append(0)
        if lone_state and answer.result != 0:
            # a method whose ONE output is the state (`call_admit_state`): its only field, when made
            var names = answer.names()
            if len(names) > 0:
                var pair = answer._i64(names[len(names) - 1])
                made.append(Int(pair[1]) if len(pair) > 1 else 0)
                made.append(Int(pair[0]) if len(pair) > 0 else 0)
        return answer^

    def adopt_made(self, handle: Int, class_name: String) raises -> Member:
        """A NEW state a call of this Member made (`call_admit_states`), owned as a Member of schema class `class_name`
        (its family read from the schema: mojolearn_estimator_describe). The entry minted it already, in its own family
        (a class of another family included: a causal model's block, a session's program)."""
        if handle == 0:
            raise mojo_api_error("the core answered no new state for " + class_name)
        return Member(family=_family_of(class_name), minted=handle, class_bytes=c_text(class_name))

    def adopt_made_kind(self, handle: Int, family: Int, kind: Int) raises -> Member:
        """`adopt_made` of a state the manifest names no one class of (a block of one of several kinds): owned in member
        family `family` (`call_admit_states`' made[2k+1]); its class read from the state (mojolearn_estimator_class).
        `kind` is not read (the entry minted the state of its own kind)."""
        _ = kind
        if handle == 0:
            raise mojo_api_error("the core answered no new state of family " + String(family))
        return Member(family=family, minted=handle)

    # (Deleted, lane mojo-over-c: `construct_block`, which chose the delivering methods here from the core's
    # construction steps (core/member_construct_steps.mojo) and called each: `Member.with_block` is the one call,
    # mojolearn_estimator_new_with_block, in which the core delivers the block. `_schema` (the schema estimator read in
    # place) went with the attribute bodies: the entries read it.)


struct TreeValue(Movable):
    """ONE NESTED VALUE as the core's TREE (capi MOJOLEARN_VALUE_TREE: the Mojo adapter's one tree packer). Mojo holds no
    dynamic value, so the caller writes the value's nodes in pre-order (a list's, tuple's, dict's or record's count,
    then its items; a dict's key before its value): the layout core/member_param_tree.mojo reads (per node: two words,
    kind | count << 8 and an INT's exact value or an ARRAY's item index; a number; a text). The leaves of any value
    (TREE_BYTES its raw bytes, TREE_BIGINT its digits, TREE_RECORD its class, TREE_OTHER its type's name) let digest()
    take any value; the arrays inside it go as the call's "items" list (`items`). Nothing is computed here: the core
    writes the digest's structure text and reads explicit folds from it."""

    var words: List[Int64]
    var numbers: List[Float64]
    var texts: List[String]

    def __init__(out self):
        self.words = List[Int64]()
        self.numbers = List[Float64]()
        self.texts = List[String]()

    def _node(mut self, kind: Int, count: Int, word: Int64, number: Float64, var text: String):
        self.words.append(Int64(kind | (count << 8)))
        self.words.append(word)
        self.numbers.append(number)
        self.texts.append(text^)

    def none(mut self):
        self._node(SCHEMA_VALUE_NONE, 0, 0, 0.0, String(""))

    def boolean(mut self, value: Bool):
        self._node(SCHEMA_VALUE_BOOL, 0, Int64(1) if value else Int64(0), Float64(1.0 if value else 0.0), String(""))

    def integer(mut self, value: Int):
        self._node(SCHEMA_VALUE_INT, 0, Int64(value), Float64(value), String(""))

    def big_integer(mut self, digits: String):
        """An int outside int64, as its decimal text (an optional '-', no leading zeros)."""
        self._node(TREE_BIGINT, 0, 0, 0.0, digits.copy())

    def real(mut self, value: Float64):
        self._node(SCHEMA_VALUE_FLOAT, 0, 0, value, String(""))

    def text_value(mut self, value: String):
        """A text leaf (a NUL byte inside it is part of the text). Its word is its UTF-8 byte length + 1 (the C contract's
        "A TEXT LEAF WITH ITS LENGTH"): the entry reads exactly that many bytes of the packed texts."""
        self._node(SCHEMA_VALUE_TEXT, 0, Int64(value.byte_length() + 1), 0.0, value.copy())

    def bytes(mut self, value: List[UInt8]):
        """A byte string (MOJOLEARN_TREE_BYTES): its RAW bytes with word 2 = their count + 1, a NUL among them kept; the
        core writes their hex. One copy of the bytes."""
        self._node(TREE_BYTES, 0, Int64(len(value) + 1), 0.0, String(StringSlice(unsafe_from_utf8=Span(value))))

    def list(mut self, count: Int):
        """A list of `count` items: write the items next."""
        self._node(TREE_LIST, count, 0, 0.0, String(""))

    def tuple(mut self, count: Int):
        """A tuple of `count` items: write the items next."""
        self._node(TREE_TUPLE, count, 0, 0.0, String(""))

    def dict(mut self, count: Int):
        """A dict of `count` entries: write each key, then its value, next."""
        self._node(TREE_DICT, count, 0, 0.0, String(""))

    def record(mut self, class_name: String, count: Int):
        """An object (a class instance) of `count` fields: write each field's name (a text), then its value, next."""
        self._node(TREE_RECORD, count, 0, 0.0, class_name.copy())

    def other(mut self, type_name: String):
        """Any other value, by its type's name (refused by the core in Python's words where it is reached)."""
        self._node(TREE_OTHER, 0, 0, 0.0, type_name.copy())

    def tensor(mut self, id: Int):
        """A tensor of a Session (its id), told from the number: a function's argument (Session.function's `positional`,
        `list(n)` then each argument; its `arguments`, `dict(n)` then each name and value; a sparse matrix is a `dict(5)`
        of "@sparse" ("csr", "csc" or "coo"), "data", "indices", "indptr" ("col" and "row" for "coo") and "shape")."""
        self._node(TREE_TENSOR, 0, Int64(id), 0.0, String(""))

    def array(mut self, index: Int):
        """An array inside the value: item `index` of the call's "items" array list."""
        self._node(TREE_ARRAY, 0, Int64(index), 0.0, String(""))

    def estimator(mut self, model: MemberWords):
        """A nested estimator inside the value (capi/mojolearn_core.h: an ESTIMATOR node's word is its state handle, as
        the C++ adapter's tree packer writes it): ColumnTransformer's transformers, a list of (name, transformer,
        columns) tuples, is `list(n)`, then per entry `tuple(3)`, `text_value(name)`, `estimator(t.core_words())` (or
        `text_value("drop")` / `text_value("passthrough")`) and its columns. The core resolves the handle and clones the
        model where the holder keeps it. Wave 32: the Mojo adapter had no estimator leaf."""
        self._node(SCHEMA_VALUE_ESTIMATOR, 0, Int64(model.handle), 0.0, String(""))

    def value(self) -> SchemaValue:
        """The TREE as a named value (one copy of the node words)."""
        var v = SchemaValue(SCHEMA_VALUE_TREE, 0.0, String(""))
        v.exact = self.words.copy()
        v.numbers = self.numbers.copy()
        v.texts = self.texts.copy()
        return v^


struct EstimatorList(Movable):
    """A LIST OF ESTIMATORS as one value (capi MOJOLEARN_VALUE_ESTIMATOR_LIST, the C++ adapter's `Value::estimators`):
    Pipeline's steps, a voting or stacking ensemble's estimators, FeatureUnion's transformer_list. Each item is a model
    (its state handle, `add` / `add_named`) or the words "drop" / "passthrough" (MOJOLEARN_HANDLE_DROP -1 /
    _PASSTHROUGH -2). Named items send their names (an unnamed item's name is "", and the core refuses a list naming some
    items but not all, in its words); a list of no names is a plain list. The models must outlive the call the value is
    given to: the core clones what it keeps. Wave 32: the Mojo adapter could not pass this form (Pipeline unusable)."""

    var handles: List[Int64]
    var names: List[String]
    var named: Bool

    def __init__(out self):
        self.handles = List[Int64]()
        self.names = List[String]()
        self.named = False

    def add(mut self, model: MemberWords):
        """An unnamed item: `model` (a generated struct's `core_words()`, a Member's `words()`)."""
        self.handles.append(Int64(model.handle))
        self.names.append(String(""))

    def add_named(mut self, name: String, model: MemberWords):
        """A named item: (`name`, `model`), Python's (name, estimator) pair."""
        self.handles.append(Int64(model.handle))
        self.names.append(name.copy())
        self.named = True

    def drop(mut self, name: String):
        """A named "drop" item (a step or transformer left out)."""
        self.handles.append(Int64(-1))
        self.names.append(name.copy())
        self.named = True

    def passthrough(mut self, name: String):
        """A named "passthrough" item (the data passed on unchanged)."""
        self.handles.append(Int64(-2))
        self.names.append(name.copy())
        self.named = True

    def value(self) -> SchemaValue:
        """The list as a named value (one copy of the handles and names)."""
        return SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, self.handles.copy(),
                           self.names.copy() if self.named else List[String]())


def count_value(answer: NamedOutputs, name: String) raises -> Int:
    """The count a count method answers (LeavePOut.get_n_splits): its int64 field `name`'s one value, else the call's
    number."""
    if answer.has(name):
        var v = answer.ints(name)
        if len(v) != 1:
            raise mojo_api_error("field '" + name + "' holds " + String(len(v)) + " values, not one count")
        return v[0]
    return Int(answer.value)


@fieldwise_init
struct Split(Copyable, Movable):
    """One (train, test) split of a splitter, as the core answers it: the rows of each side."""

    var train: List[Int]
    var test: List[Int]


struct Windows(Movable):
    """A METHOD'S ANSWER READ A WINDOW AT A TIME (the manifest's "iterated": LeavePOut.split over split_window, as
    Python's generator): `next` asks the core for the next `chunk` splits through the window method (Member.call_named
    with its `start` / `count` keywords) and answers them as the core gives them, (train, test) pairs (fields "<j>.0" /
    "<j>.1"). The count is the core's, read once when the walk is made. X is read through its view at every `next`: the
    caller keeps it alive while walking.

        var w = model.split(x, rows, cols)
        while w.has_next():
            var splits = w.next(model.member, f32_matrix(x, rows, cols, "X"))
            for s in range(len(splits)):
                ref split = splits[s]  # split.train, split.test
    """

    var total: Int
    var chunk: Int
    var start: Int
    var operation: Int
    var query: Int

    def __init__(out self, total: Int, chunk: Int, operation: Int, query: Int):
        self.total = total
        self.chunk = chunk if chunk > 0 else 1
        self.start = 0
        self.operation = operation
        self.query = query

    def has_next(self) -> Bool:
        """True while a split is left to read."""
        return self.start < self.total

    def next(mut self, mut member: Member, x: MemberMatrix) raises -> List[Split]:
        """The next window's splits: ONE call of the window method (`start`, `count` = chunk; the core cuts at the last
        split), each split read once from the core's (train, test) pair."""
        if self.start >= self.total:
            raise mojo_api_error("no window past the last of " + String(self.total) + " splits")
        var keys: List[String] = ["start", "count"]
        var values = List[SchemaValue]()
        values.append(named_int(self.start))
        values.append(named_int(self.chunk))
        self.start += self.chunk
        var window = member.call_named(self.operation, self.query, x, MemberMatrix(), MemberMatrix(), keys, values,
                                       MemberMatrix(), MemberMatrix())
        var n = window.count(String(""))
        if n < 0:  # (an answer that is not the core's list of pairs is refused, never read as empty)
            raise mojo_api_error("the window answer is not a list of (train, test) splits")
        var out = List[Split](capacity=max(n, 1))
        for j in range(n):  # driver-loop: over the window's splits (two copies each, one per side)
            out.append(Split(window.ints(String(j) + ".0"), window.ints(String(j) + ".1")))
        return out^


struct FoldPairs(Movable):
    """EXPLICIT CROSS-VALIDATION FOLDS, a `cv` given as (train, test) row-index pairs counted from 0. The folds are laid
    out as any nested value (`TreeValue`: a list of (train, test) tuples, each side a list of ints) and handed, once, as
    the `cv` of the core's explicit-folds splitter, which reads the folds from it (capi `_c_named_into`,
    core/member_param_tree.mojo `tree_fold_words`; a pair of other than two sides refused in scikit-learn's words). The
    splitter is made ONCE, here, owned by this value: `value()` hands over its
    table handle, so every call that takes these folds reuses one state. Pass `value()` as the `cv` of a function call,
    or `Value(folds.value())` to a constructor's `cv`; keep this value alive past the call. (Lane mojo-over-c: the
    in-process `tree_fold_words` call and its NUMBERS value are gone.)"""

    # audit w513a (AGENTS.md "No refactor adds cost on a hot path"): lane w513 had this value hold the TREE only, so
    # the core made one splitter state per CALL that took `value()` (capi `_folds_splitter`: a state construction, the
    # folds decoded from the TREE, a free after the call), where the old code made ONE per FoldPairs at construction. A
    # search, cross_validate or learning_curve given these folds, and every call of a test loop reusing them, paid it
    # each time. Restored: one state per FoldPairs. The class is the core's INTERNAL splitter (split.json "internal":
    # no public name, in no manifest, header, package or doc); its name is this module's private constant, never an
    # adapter-visible type.
    var member: Member

    def __init__(out self, trains: List[List[Int]], tests: List[List[Int]]) raises:
        # (one pair per fold of EITHER list, a missing side left out, so a trains / tests length mismatch is a pair of
        # one side, refused by the core in its words)
        var pairs = max(len(trains), len(tests))
        var tree = TreeValue()
        tree.list(pairs)
        for k in range(pairs):  # driver-loop: over the folds (a handful)
            tree.tuple((1 if k < len(trains) else 0) + (1 if k < len(tests) else 0))
            if k < len(trains):
                tree.list(len(trains[k]))
                for j in range(len(trains[k])):  # small-loop(one side's row indices, one node each)
                    tree.integer(trains[k][j])
            if k < len(tests):
                tree.list(len(tests[k]))
                for j in range(len(tests[k])):  # small-loop(one side's row indices)
                    tree.integer(tests[k][j])
        var keys: List[String] = ["cv"]
        var values = List[SchemaValue]()
        values.append(tree.value())
        self.member = Member(String(_FOLDS_SPLITTER), keys^, values^)

    def value(self) -> SchemaValue:
        """The splitter as an ESTIMATOR value (Member.estimator_value: its table handle; no C call, no copy of the
        folds)."""
        return self.member.estimator_value()


def _kept_apply[dt: DType](mut member: Member, operation: Int, view: MemberMatrix, rows: Int, cols: Int,
                           dtype_word: Int) raises -> List[Scalar[dt]]:
    """`operation` of a dense X into a new List of `dt` words of the core's size (lane predict-cache): the size KEPT
    on the Member for a plain call (`Member._kept_outputs`: one checked C call), else asked
    (the two-call protocol, `Member.outputs`). A kept size's call refused: the Member's kept sizes dropped, the size
    asked again and the call made again (its refusal raised, as the uncached call's). The core writes every word of a
    sized dst, as numpy.empty's callers rely on: no fill pass."""
    var size = Array[Int, 4](fill=0)
    member._kept_outputs(operation, rows, cols, size)
    if size[3] != 0:
        var kept = List[Scalar[dt]](unsafe_uninit_length=size[0] * size[1])
        var done = False
        try:
            _ = member._call(operation, -1, view, MemberMatrix(), MemberMatrix(),
                             MemberMatrix(Int(kept.unsafe_ptr()) if len(kept) > 0 else 0, size[0], size[1],
                                          dtype_word), size[3])
            done = True
        except err:
            if String(err).find("the cached output form changed") < 0:
                raise err^
            member.kept_forms.clear()
        if done:
            return kept^
        member._kept_outputs(operation, rows, cols, size)
    var out = List[Scalar[dt]](unsafe_uninit_length=size[0] * size[1])
    _ = member.apply(operation, view,
                     MemberMatrix(Int(out.unsafe_ptr()) if len(out) > 0 else 0, size[0], size[1], dtype_word))
    return out^


def apply_float32(mut member: Member, operation: Int, x: List[Float32], rows: Int, cols: Int) raises -> List[Float32]:
    """`operation` into a new float32 List of the core's size (lane predict-cache: kept for a steady call,
    `_kept_apply`; else the two-call protocol: `Member.outputs`)."""
    var view = f32_matrix(x, rows, cols, "X")
    var out = _kept_apply[DType.float32](member, operation, view, rows, cols, MEMBER_F32)
    _ = len(x)  # the X view above reads x's bytes: alive past the call (AGENTS.md part 6)
    return out^


def list_float32(mut member: Member, operation: Int, x: List[Float32], rows: Int,
                 cols: Int) raises -> List[List[Float32]]:
    """THE LIST FORM IN PLACE: a fit of SEVERAL outputs answers one float32 List per output, rows x counts[j], each
    written by the core straight into it (`Member.list_counts`, `Member.call_list`: one copy of the answer, no RESULT);
    a fit of one output its one answer (`apply_float32`). Nothing cut here."""
    var counts = member.list_counts(operation)
    var out = List[List[Float32]](capacity=max(len(counts), 1))
    if len(counts) == 0:
        out.append(apply_float32(member, operation, x, rows, cols))
        return out^
    for j in range(len(counts)):  # small-loop(the fit's outputs: one List each, written whole by the core)
        out.append(List[Float32](unsafe_uninit_length=rows * counts[j]))
    var dsts = List[MemberMatrix](capacity=len(counts))
    for j in range(len(counts)):  # small-loop(the fit's outputs)
        dsts.append(out_matrix(out[j], rows, counts[j], MEMBER_F32))
    member.call_list(operation, f32_matrix(x, rows, cols, "X"), counts, dsts)
    _ = len(x)  # the X view above reads x's bytes: alive past the call (AGENTS.md part 6)
    _ = len(out)  # the dsts point into out's Lists
    return out^


def list_float64(mut member: Member, operation: Int, x: List[Float32], rows: Int,
                 cols: Int) raises -> List[List[Float64]]:
    """`list_float32` for a float64 output (the classifiers whose probabilities are float64)."""
    var counts = member.list_counts(operation)
    var out = List[List[Float64]](capacity=max(len(counts), 1))
    if len(counts) == 0:
        out.append(apply_float64(member, operation, x, rows, cols))
        return out^
    for j in range(len(counts)):  # small-loop(the fit's outputs: one List each, written whole by the core)
        out.append(List[Float64](unsafe_uninit_length=rows * counts[j]))
    var dsts = List[MemberMatrix](capacity=len(counts))
    for j in range(len(counts)):  # small-loop(the fit's outputs)
        dsts.append(out_matrix(out[j], rows, counts[j], MEMBER_F64))
    member.call_list(operation, f32_matrix(x, rows, cols, "X"), counts, dsts)
    _ = len(x)
    _ = len(out)
    return out^


def apply_float64(mut member: Member, operation: Int, x: List[Float32], rows: Int, cols: Int) raises -> List[Float64]:
    """`operation` into a new float64 List of the core's size, written by the core (a classifier fitted on numeric
    labels predicts the labels; a float32 output widened once by the core). Lane predict-cache: kept for a steady call
    (`_kept_apply`)."""
    var view = f32_matrix(x, rows, cols, "X")
    var out = _kept_apply[DType.float64](member, operation, view, rows, cols, MEMBER_F64)
    _ = len(x)  # the X view above reads x's bytes: alive past the call (AGENTS.md part 6)
    return out^


def query_float32(mut member: Member, operation: Int, query: Int, x: List[Float32], rows: Int,
                  cols: Int) raises -> List[Float32]:
    """A QUERY method (the base operation with its query word, `Member.call`) into a new float32 List of the size its
    schema rule gives (the two-call protocol; refused in words where the inputs do not size it)."""
    var view = f32_matrix(x, rows, cols, "X")
    var size = member.outputs(operation, query, rows, cols, 1)
    var out = List[Float32](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.call(operation, view, out_matrix(out, size[0], size[1], MEMBER_F32), query)
    return out^


def query_float64(mut member: Member, operation: Int, query: Int, x: List[Float32], rows: Int,
                  cols: Int) raises -> List[Float64]:
    """`query_float32` into float64."""
    var view = f32_matrix(x, rows, cols, "X")
    var size = member.outputs(operation, query, rows, cols, 1)
    var out = List[Float64](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.call(operation, view, out_matrix(out, size[0], size[1], MEMBER_F64), query)
    return out^


def query_int32(mut member: Member, operation: Int, query: Int, x: List[Float32], rows: Int,
                cols: Int) raises -> List[Int32]:
    """`query_float32` into int32."""
    var view = f32_matrix(x, rows, cols, "X")
    var size = member.outputs(operation, query, rows, cols, 1)
    var out = List[Int32](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.call(operation, view, out_matrix(out, size[0], size[1], MEMBER_I32), query)
    return out^


def apply_int32(mut member: Member, operation: Int, x: List[Float32], rows: Int, cols: Int) raises -> List[Int32]:
    """`operation` (one int32 a row: labels, codes) into a new List."""
    var view = f32_matrix(x, rows, cols, "X")
    var out = List[Int32](length=rows, fill=-1)
    _ = member.apply(operation, view, out_matrix(out, rows, 1, MEMBER_I32))
    return out^


# ---- lane forms-c: the helpers above with a TABLE X (the generated table overloads call these; modelled on them)


def apply_float32(mut member: Member, operation: Int, mut x: Table) raises -> List[Float32]:
    """`apply_float32` of a table X (THE TABLE X: `Table.matrix`, admitted by the entry)."""
    var view = x.matrix()
    var size = member.outputs(operation, -1, x.rows(), x.cols(), 1)
    var out = List[Float32](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.apply(operation, view, out_matrix(out, size[0], size[1], MEMBER_F32))
    return out^


def apply_float64(mut member: Member, operation: Int, mut x: Table) raises -> List[Float64]:
    """`apply_float64` of a table X."""
    var view = x.matrix()
    var size = member.outputs(operation, -1, x.rows(), x.cols(), 1)
    var out = List[Float64](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.apply(operation, view, out_matrix(out, size[0], size[1], MEMBER_F64))
    return out^


def apply_int32(mut member: Member, operation: Int, mut x: Table) raises -> List[Int32]:
    """`apply_int32` of a table X."""
    var view = x.matrix()
    var out = List[Int32](length=x.rows(), fill=-1)
    _ = member.apply(operation, view, out_matrix(out, x.rows(), 1, MEMBER_I32))
    return out^


def query_float32(mut member: Member, operation: Int, query: Int, mut x: Table) raises -> List[Float32]:
    """`query_float32` of a table X."""
    var view = x.matrix()
    var size = member.outputs(operation, query, x.rows(), x.cols(), 1)
    var out = List[Float32](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.call(operation, view, out_matrix(out, size[0], size[1], MEMBER_F32), query)
    return out^


def query_float64(mut member: Member, operation: Int, query: Int, mut x: Table) raises -> List[Float64]:
    """`query_float64` of a table X."""
    var view = x.matrix()
    var size = member.outputs(operation, query, x.rows(), x.cols(), 1)
    var out = List[Float64](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.call(operation, view, out_matrix(out, size[0], size[1], MEMBER_F64), query)
    return out^


def query_int32(mut member: Member, operation: Int, query: Int, mut x: Table) raises -> List[Int32]:
    """`query_int32` of a table X."""
    var view = x.matrix()
    var size = member.outputs(operation, query, x.rows(), x.cols(), 1)
    var out = List[Int32](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.call(operation, view, out_matrix(out, size[0], size[1], MEMBER_I32), query)
    return out^


# ---- lane w620c: the helpers above with a VIEW X (a rank-3 X, `f32_steps`: the generated methods of a rank-3 X call
# these). The size is asked with the view's step count in the flags (MOJOLEARN_X_STEPS, `_flags`: a sequence's
# per-step output is sized by its steps), the two-call protocol as the table helpers: once per call, outside every
# loop; the view is the caller's List, which the caller names after the call.


def _view_size(member: Member, operation: Int, query: Int, x: MemberMatrix) raises -> Array[Int, 4]:
    """[rows, columns, dtype, 0] of the dst of (`operation`, `query`: -1 none) for X the view `x` (its steps in the
    flags: mojolearn_member_outputs)."""
    var words = Array[Int, 4](fill=0)
    member._output_words(operation, _flags(query, x), x.rows, x.cols, 1, words)
    return words^


def apply_float32(mut member: Member, operation: Int, x: MemberMatrix) raises -> List[Float32]:
    """`apply_float32` of a view X (a rank-3 X: `f32_steps`)."""
    var size = _view_size(member, operation, -1, x)
    var out = List[Float32](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.apply(operation, x, out_matrix(out, size[0], size[1], MEMBER_F32))
    return out^


def apply_float64(mut member: Member, operation: Int, x: MemberMatrix) raises -> List[Float64]:
    """`apply_float64` of a view X."""
    var size = _view_size(member, operation, -1, x)
    var out = List[Float64](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.apply(operation, x, out_matrix(out, size[0], size[1], MEMBER_F64))
    return out^


def apply_int32(mut member: Member, operation: Int, x: MemberMatrix) raises -> List[Int32]:
    """`apply_int32` of a view X (one int32 a row)."""
    var out = List[Int32](length=x.rows, fill=-1)
    _ = member.apply(operation, x, out_matrix(out, x.rows, 1, MEMBER_I32))
    return out^


def query_float32(mut member: Member, operation: Int, query: Int, x: MemberMatrix) raises -> List[Float32]:
    """`query_float32` of a view X."""
    var size = _view_size(member, operation, query, x)
    var out = List[Float32](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.call(operation, x, out_matrix(out, size[0], size[1], MEMBER_F32), query)
    return out^


def query_float64(mut member: Member, operation: Int, query: Int, x: MemberMatrix) raises -> List[Float64]:
    """`query_float64` of a view X."""
    var size = _view_size(member, operation, query, x)
    var out = List[Float64](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.call(operation, x, out_matrix(out, size[0], size[1], MEMBER_F64), query)
    return out^


def list_float32(mut member: Member, operation: Int, x: MemberMatrix) raises -> List[List[Float32]]:
    """`list_float32` of a view X (one float32 List per output, written by the core straight into it)."""
    var counts = member.list_counts(operation)
    var out = List[List[Float32]](capacity=max(len(counts), 1))
    if len(counts) == 0:
        out.append(apply_float32(member, operation, x))
        return out^
    for j in range(len(counts)):  # small-loop(the fit's outputs: one List each, written whole by the core)
        out.append(List[Float32](unsafe_uninit_length=x.rows * counts[j]))
    var dsts = List[MemberMatrix](capacity=len(counts))
    for j in range(len(counts)):  # small-loop(the fit's outputs)
        dsts.append(out_matrix(out[j], x.rows, counts[j], MEMBER_F32))
    member.call_list(operation, x, counts, dsts)
    _ = len(out)  # the dsts point into out's Lists
    return out^


def list_float64(mut member: Member, operation: Int, x: MemberMatrix) raises -> List[List[Float64]]:
    """`list_float32` of a view X for a float64 output."""
    var counts = member.list_counts(operation)
    var out = List[List[Float64]](capacity=max(len(counts), 1))
    if len(counts) == 0:
        out.append(apply_float64(member, operation, x))
        return out^
    for j in range(len(counts)):  # small-loop(the fit's outputs: one List each, written whole by the core)
        out.append(List[Float64](unsafe_uninit_length=x.rows * counts[j]))
    var dsts = List[MemberMatrix](capacity=len(counts))
    for j in range(len(counts)):  # small-loop(the fit's outputs)
        dsts.append(out_matrix(out[j], x.rows, counts[j], MEMBER_F64))
    member.call_list(operation, x, counts, dsts)
    _ = len(out)
    return out^


def query_int32(mut member: Member, operation: Int, query: Int, x: MemberMatrix) raises -> List[Int32]:
    """`query_int32` of a view X."""
    var size = _view_size(member, operation, query, x)
    var out = List[Int32](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.call(operation, x, out_matrix(out, size[0], size[1], MEMBER_I32), query)
    return out^
