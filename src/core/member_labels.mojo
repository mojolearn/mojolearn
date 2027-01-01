# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CALLER'S NUMERIC CLASS LABELS, ENCODED ONCE IN CORE (lane CORE-ADMIT, 2026-12-05; Andrew's decision 2:
"numeric class labels in core"). Python-free.

A classifier member fits int32 class codes 0 .. classes-1. Until now every adapter encoded its labels itself (the
C path's admission row "class labels to codes: the caller's"; R's `.ml_encode_labels`; the Mojo caller passed
codes). Now an adapter with NUMERIC labels (an integer or float y) hands them to the core as they are
(`call.classes` = MEMBER_CLASSES_LABELS) and the core:

  member_labels_encode(y, est, codes)   refuses what the Python door refuses of a classifier target (no y; a NaN or
                                        infinite float label; a finite non-integral one: "Unknown label type:
                                        continuous"), then builds the sorted classes and one int32 code per row
                                        with THE ONE ENCODER the Python door's numeric path already runs
                                        (core/labels_prepare.mojo `labels_prepare_targets`, the ORDER RULE: numbers
                                        by value; bindings/classical_labels_door.mojo `classical_encode_words`
                                        calls it through its device provider or these host kernels), once per fit;
  (the classes of a fitted state are kept by the state's OWNER in its record, core/member_schema_state.mojo
  `MemberSchemaRecord.labels`: set at a fit with labels, emptied at a fit with codes and at an import; the
  attribute `classes_` reads them by name, core/member_schema_run.mojo SCHEMA_ATTR_LABELS. Lane CAPI-STATE deleted
  the process-wide store `MojolearnMemberLabelsV1` and its put / get / drop, which took a lock and scanned every
  live labelled state on each classifier call);
  member_labels_decode_rows             a predict's codes back to the labels, in the dtype and layout the caller
                                        names (core/member_host_door.mojo `_out_close`), split over the host's cores;
  member_labels_codes(labels, y, codes) a score's y labels to codes (a label the fit did not see is code -1, which
                                        no prediction equals: scikit-learn's accuracy counts it a miss).

TEXT LABELS (lane P3-W1B, 2026-12-06; the orchestrator's ruling: no adapter encodes labels, an encoding is a sort,
computation). A y of MEMBER_LABELS_TEXT (capi MOJOLEARN_DTYPE_TEXT 5) is the caller's labels as UTF-8 TEXT: `rows`
values, each followed by a NUL byte, packed one after the other in ONE buffer (the form of a TEXT attribute, so the
classes come back in the form they went in). The core encodes them with THE str-label encoder the Python door's
code-point path runs (core/str_labels_native_run.mojo `_str_unique_native`, called by
bindings/str_labels_native_door.mojo:161 `str_unique_into` under `str_encode`, which bindings/classical_labels_door.mojo
`classical_encode_labels` reaches for a list of str): the distinct values in CODE-POINT order (Python's
`sorted(dict.fromkeys(labels))`), each label's code its class's rank. The table holds each value's UTF-8 BYTES as its
points: for valid UTF-8 the byte order IS the code-point order and byte equality IS str equality, so the classes and
codes are the Python door's (no decoding pass; the bytes are not validated: an invalid sequence is ordered by its
bytes). A label containing a NUL byte cannot be passed in this form. The classes are kept as their text
(`MemberLabels.text`, the same packed form; `words[c]` the byte offset of class c); `classes_` reads them as TEXT; a
PREDICT of such a state writes the CLASS INDEX (its code: an index into `classes_`), which every adapter maps through
`classes_` (an index lookup, not an encoding); SCORE takes its y as TEXT labels (a label the fit did not see is a
miss, as for numbers). Lane core-labels-out (2026-12-07, docs/plans/NOT_IN_CORE_2026-12-07.md rows 5-6): the core now
WRITES the TEXT labels themselves (`member_labels_text_values`) into a RESULT field for every class-coded output asked
as a RESULT (core/member_present_entry.mojo answers the call form), so no adapter maps indices; the dst path's class
index stays for a C caller that asks it.
Numeric labels keep their path. The numeric classes are kept WIDE, as the encoder writes them: float64 for float32 /
float64 labels, int64 for int32 / int64 labels (`MemberLabels.dtype`), so `classes_` has the dtype numpy gives
`np.unique` of the same y.

Cost: the encode is one pass of the encoder per FIT (the Python door's own cost for the same y); a predict / score
of a classifier reads the classes through its record (no lock, no scan, no copy). Serial by nature except the
decode, which is split over row tasks.
"""
from std.memory import unsafe_memcpy, bitcast
from core.abi.abi_core import MemberMatrix, member_keeps_label_dtype
from core.member_dtypes import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_BOOL, MEMBER_I8, MEMBER_I16, MEMBER_U8, MEMBER_U16,
    MEMBER_U32, MEMBER_U64, MEMBER_F16,
)
from core.member_dtypes import MEMBER_BOOL32  # lane thin4-core (D2): R's 4-byte logical labels
from core.member_dtypes import member_dtype_bytes  # `member_labels_table`
from core.labels_native_api import LabelsPrepareRequest
from core.labels_native_host import LabelsHostKernels
from core.labels_prepare import labels_prepare_targets
from core.label_storage_impl import (
    label_float_target_refusal, LABELS_FLOAT_NONFINITE, LABELS_FLOAT_CONTINUOUS, LABELS_CONTINUOUS_WORDS,
)
from core.admitted_refusals import admitted_finite_wording
from core.native_string import unsafe_string_from_utf8_cstr
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_convert import member_fits, member_narrows, member_convert, MEMBER_NARROW_TEXT
from core.str_labels_table import StrTable
from core.str_labels_native_run import _str_unique_native, _str_codes_native, str_find
# THE LABELS AS A VALUE live in core/member_labels_types.mojo (moved unchanged, lane w57-decls, 2026-12-13): the struct
# `MemberLabels` with its accessors, the request words MEMBER_CLASSES_LABELS / MEMBER_CLASSES_GIVEN, the TEXT dtype
# word MEMBER_LABELS_TEXT, the two TEXT marker bytes and the one scan that reads packed TEXT values (`_text_scan`,
# which the struct's TEXT constructor runs). A unit that only carries labels imports that module and compiles none of
# the encoders below. Every name is imported back here, so an importer of this module finds them where they were.
from core.member_labels_types import (
    MemberLabels, MEMBER_CLASSES_LABELS, MEMBER_CLASSES_GIVEN, MEMBER_LABELS_TEXT, MEMBER_LABELS_TEXT_NA,
    MEMBER_LABELS_TEXT_MIXED, _text_scan,
)
from core.text_utf8 import text_utf8_first_invalid  # the text rule at admission: labels checked once where they enter

comptime _LAYOUT_MASK = 255  # the dtype part of a view's dtype word (an adapter may or a layout flag above it)


#: np.unique's words over None beside str labels (scikit-learn's classifiers sort the labels first); the missing
#: label's byte is core/member_labels_types.mojo MEMBER_LABELS_TEXT_NA
comptime MEMBER_LABELS_TEXT_NA_TEXT = "TypeError: '<' not supported between instances of 'NoneType' and 'str'"
#: np.unique's words over a non-str value beside str labels, around the value's type name (core-owed-a; the value's
#: byte is core/member_labels_types.mojo MEMBER_LABELS_TEXT_MIXED)
comptime MEMBER_LABELS_TEXT_MIXED_HEAD = "TypeError: '<' not supported between instances of '"
comptime MEMBER_LABELS_TEXT_MIXED_TAIL = "' and 'str'"


def _text_table(address: Int, n: Int, mut table: StrTable, mut total: Int) raises:
    """A caller's TEXT labels as a str-label table (`_text_scan`); the first missing label (MEMBER_LABELS_TEXT_NA alone)
    or non-str value (MEMBER_LABELS_TEXT_MIXED, its type name after it) is refused in np.unique's words. Only a
    refused fit reads the flagged value's bytes again."""
    var flagged = _text_scan(address, n, table, total)
    if flagged < 0:
        # THE TEXT RULE AT ADMISSION (core/text_utf8.mojo): the labels are checked as UTF-8 once, here, where they enter
        # (fit, score, a restore): one read of the packed bytes (their NULs are valid), so `classes_` and every predict
        # answer carry valid text and are never scanned again. Refused, never repaired: a repair could merge two labels
        var bad = text_utf8_first_invalid(address, total)
        if bad >= 0:
            var label = 0
            for i in range(n):  # small-loop(the labels, once on the refusal path)
                if table.starts[i] + i <= bad:
                    label = i
            raise Error("ValueError: text label " + String(label) + " is not valid UTF-8 (its byte "
                + String(bad - table.starts[label] - label) + "): labels are text, or numbers given as a numeric array")
        return
    # THE REFUSAL PATH ONLY (core-owed-d): the values read back from the scan's table (each value's bytes within its own
    # length: no read past a value's NUL), so the words name the types actually seen. A str beside the flagged value:
    # np.unique's words for it and 'str' (the missing label's NoneType, or the first non-str value's type name, read as
    # UTF-8: core-owed-b). No str at all (an object array of numbers sent as text): the non-str types seen, never 'str'
    # (was "'int' and 'str'" for labels holding no str)
    var has_str = False
    var names = List[String]()
    var first = String("")
    var have_first = False
    for i in range(n):  # small-loop(the labels, once on the refusal path)
        var s = table.starts[i]
        var length = table.lengths[i]
        var lead = Int(table.points[s]) if length > 0 else -1
        var name = String("")
        if lead == MEMBER_LABELS_TEXT_NA and length == 1:
            name = String("NoneType")
        elif lead == MEMBER_LABELS_TEXT_MIXED:
            var bytes = List[UInt8](capacity=length)
            for q in range(1, length):  # small-loop(the type name's bytes)
                bytes.append(UInt8(table.points[s + q]))
            bytes.append(UInt8(0))
            name = unsafe_string_from_utf8_cstr(bytes.unsafe_ptr())
            _ = len(bytes)
        else:
            has_str = True
            continue
        if not have_first:
            first = name.copy()
            have_first = True
        var seen = False
        for j in range(len(names)):  # small-loop(the distinct type names seen)
            seen = seen or names[j] == name
        if not seen:
            names.append(name^)
    if has_str:
        if first == "NoneType":
            raise Error(MEMBER_LABELS_TEXT_NA_TEXT)
        if first.byte_length() == 0:
            raise Error("TypeError: text labels hold a value that is not a str (labels are all str, or all numbers)")
        raise Error(MEMBER_LABELS_TEXT_MIXED_HEAD + first + MEMBER_LABELS_TEXT_MIXED_TAIL)
    var listed = String("")
    for j in range(len(names)):  # small-loop(the distinct type names seen)
        if names[j].byte_length() > 0:
            listed += (", " if listed.byte_length() > 0 else "") + "'" + names[j] + "'"
    if listed.byte_length() == 0:
        listed = String("values that are not str")
    raise Error("TypeError: text labels hold no str: every value is " + listed + " (labels are all str, or all "
        + "numbers given as a numeric array)")


def member_labels_encode_text(y: MemberMatrix, est: String, mut codes: List[Int32]) raises -> MemberLabels:
    """TEXT labels (module note): `y.rows` NUL-ended UTF-8 values packed at `y.data`, encoded by the Python door's
    str-label encoder (the classes in code-point order, each the first label of its value; each label's code its
    class's rank) into one int32 code per label (`codes`, sized here). Once per fit."""
    if y.cols != 1 and y.rows != 1:
        raise Error("ValueError: a " + est + " member fits one target column")
    var table = StrTable()
    var firsts = _text_encoded(y.data, y.rows * y.cols, table, codes)
    var offsets = List[UInt64](capacity=len(firsts))
    var text = List[UInt8]()
    for c in range(len(firsts)):  # small-loop(the distinct classes, once per fit)
        _text_class_add(table, firsts[c], offsets, text)
    return MemberLabels(offsets^, text^)


def _text_encoded(address: Int, n: Int, mut table: StrTable, mut codes: List[Int32]) raises -> List[Int]:
    """THE ONE ENCODE of `n` packed TEXT labels (one output's, or every output's in one pass): `table` receives them,
    `codes` (sized here) each label's rank among the distinct values in code-point order, and the answer is the first
    label of each distinct value in that order. Once per fit."""
    var total = 0
    _text_table(address, n, table, total)
    return _table_encoded(table, n, codes)


def _table_encoded(table: StrTable, n: Int, mut codes: List[Int32]) raises -> List[Int]:
    """`_text_encoded` of the `n` texts `table` already holds. A code is an int32 word: more distinct texts than it
    counts are refused (one compare, once per encode)."""
    codes = List[Int32](unsafe_uninit_length=n)  # the encoder writes every code
    var firsts = _str_unique_native(table, n, Int(codes.unsafe_ptr()))
    _ = len(codes)  # written through its address above
    if len(firsts) < 1:
        raise Error("RuntimeError: mojolearn core: the label encoder returned 0 classes")
    if len(firsts) > 2147483647:
        raise Error("ValueError: mojolearn core: y holds " + String(len(firsts)) + " distinct text labels; a class code is "
            + "an int32 (at most 2147483647 classes)")
    return firsts^


def member_labels_encode_text_rows(y: MemberMatrix, mut codes: List[Int32]) raises -> Int:
    """THE ROWS OF A MATRIX OF TEXTS AS ONE LABEL EACH: `y` rows x cols NUL-ended values in its layout's order (row by
    row, or column by column: dtype | 256), each row's values joined by one space, the joined texts encoded as one
    output's labels are (code-point order) into one int32 code a row (`codes`, sized here); the class count is returned.
    scikit-learn's StratifiedShuffleSplit of a 2-D y (`" ".join(row.astype("str"))`, then `np.unique`): two rows that
    join alike are one class, as there. The values are checked before the join, as every label is. Once per split."""
    var rows = y.rows
    var cols = y.cols
    var table = StrTable()
    var total = 0
    _text_table(y.data, rows * cols, table, total)
    var column_major = (y.dtype & 256) != 0
    var row_step = 1 if column_major else cols
    var col_step = rows if column_major else 1
    var joined = StrTable()
    joined.points = List[UInt32](capacity=total)  # (every value's bytes and at most one space for its NUL)
    joined.starts = List[Int](capacity=rows)
    joined.lengths = List[Int](capacity=rows)
    # serial by nature: a row starts where the row before it ends (the encode that follows runs over the host's cores)
    for i in range(rows):  # native input marshaling: one joined text a row
        var start = len(joined.points)
        for j in range(cols):  # native input marshaling: the row's values
            if j > 0:
                joined.points.append(UInt32(32))
            var v = i * row_step + j * col_step
            var s = table.starts[v]
            for q in range(table.lengths[v]):  # native input marshaling: the bytes of one value
                joined.points.append(table.points[s + q])
        joined.starts.append(start)
        joined.lengths.append(len(joined.points) - start)
    return len(_table_encoded(joined, rows, codes))


@always_inline
def _text_class_add(table: StrTable, label: Int, mut offsets: List[UInt64], mut text: List[UInt8]):
    """Label `label` of `table` as the next class of a TEXT class table: its offset, its bytes and its NUL."""
    offsets.append(UInt64(len(text)))
    var s = table.starts[label]
    for q in range(table.lengths[label]):  # small-loop(the bytes of one class)
        text.append(UInt8(table.points[s + q]))
    text.append(UInt8(0))


def _encode_text_columns(y: MemberMatrix, mut codes: List[Int32], mut classes: List[MemberLabels],
                         mut counts: List[Int]) raises:
    """Several outputs of TEXT labels (`member_labels_encode_columns`; scikit-learn's `np.unique(y[:, k],
    return_inverse=True)` of each column k): `y.rows` x `y.cols` NUL-ended values packed in the order of y's layout
    (row by row, or column by column: dtype | 256). ONE encode of all the values ranks them in code-point order; an
    output's classes are the values its own column holds, in that same order, so each output (its own unit, across the
    host's cores) marks the ranks it holds, numbers them 0 .. k-1 and writes its column of the rows x outputs codes.
    No label is hashed, compared or copied twice. Once per fit; two passes over the ranks."""
    var rows = y.rows
    var outputs = y.cols
    var table = StrTable()
    var ranks = List[Int32]()
    var firsts = _text_encoded(y.data, rows * outputs, table, ranks)
    var column_major = (y.dtype & 256) != 0
    var row_step = 1 if column_major else outputs
    var output_step = rows if column_major else 1
    var held = List[MemberLabels](length=outputs, fill=MemberLabels(MEMBER_I64, List[UInt64]()))
    var written = List[Int32](unsafe_uninit_length=rows * outputs)  # every output writes its whole column

    # Task j writes slot j of `held` and column j of `written`, and reads the rest: the answer does not depend on the
    # split.
    def _output(j: Int) {mut held, mut written, imm ranks, imm firsts, imm table, imm rows, imm outputs, imm row_step,
                         imm output_step}:
        var own = List[Int32](length=len(firsts), fill=Int32(-1))
        for i in range(rows):  # native input marshaling: the ranks this output holds
            own[Int(ranks[i * row_step + j * output_step])] = Int32(0)
        var offsets = List[UInt64]()
        var text = List[UInt8]()
        for r in range(len(firsts)):  # small-loop(the fit's distinct labels, once per output)
            if own[r] == Int32(0):
                own[r] = Int32(len(offsets))
                _text_class_add(table, firsts[r], offsets, text)
        for i in range(rows):  # native input marshaling: this output's codes
            written[i * outputs + j] = own[Int(ranks[i * row_step + j * output_step])]
        held[j] = MemberLabels(offsets^, text^)

    host_parallelize(_output, outputs, rows * outputs * 2)
    for j in range(outputs):  # driver-loop: over the outputs (each output's classes moved out, no copy)
        var one = MemberLabels(MEMBER_I64, List[UInt64]())
        swap(one, held[j])
        counts.append(one.count())
        classes.append(one^)
    codes = written^


def member_labels_text_restore(words: Int, count: Int, est: String) raises -> MemberLabels:
    """TEXT classes given back to a restored classifier (mojolearn_member_labels_restore with MOJOLEARN_DTYPE_TEXT):
    `count` NUL-ended UTF-8 values packed at `words`, as `classes_` answered them: strictly increasing in code-point
    order (the encoder's), else refused in words. Once per restore."""
    var table = StrTable()
    var total = 0
    _text_table(words, count, table, total)
    for i in range(1, count):  # small-loop(the fit's classes: the encoder's strictly increasing order)
        if table.compare(i - 1, i) >= 0:
            raise Error("ValueError: mojolearn core: the labels given back to " + est + " are not the strictly "
                + "increasing classes_ of a fit")
    var offsets = List[UInt64](capacity=count)
    var text = List[UInt8](capacity=total)
    for c in range(count):  # small-loop(the fit's classes, once per restore)
        offsets.append(UInt64(len(text)))
        var s = table.starts[c]
        for q in range(table.lengths[c]):  # small-loop(the bytes of one class)
            text.append(UInt8(table.points[s + q]))
        text.append(UInt8(0))
    return MemberLabels(offsets^, text^)


def _label_code(dtype: Int) -> Int:
    """The encoder's dtype code (core/classical_labels_run.mojo `_encode_code`), -1 for a dtype it does not take."""
    if dtype == MEMBER_F32:
        return 0
    if dtype == MEMBER_F64:
        return 1
    if dtype == MEMBER_I32:
        return 2
    if dtype == MEMBER_I64:
        return 3
    return -1


def _first(view: MemberMatrix) -> Int:
    return view.data + view.offset * view.stride * MemberMatrix(0, 1, 1, view.dtype & _LAYOUT_MASK).element_bytes()


def _vector(y: MemberMatrix, est: String) raises -> Int:
    """The label count of a y vector (rows x 1, or one row), refused in the member's words otherwise; its words
    must be contiguous (a dense column, or one row)."""
    if y.cols != 1 and y.rows != 1:
        raise Error("ValueError: a " + est + " member fits one target column")
    if y.cols == 1 and y.rows > 1 and y.stride != 1:
        raise Error("ValueError: mojolearn core: the labels of " + est + " are not one contiguous vector")
    return y.rows * y.cols


#: `member_labels_encode`'s `numbers` (lane W1C-CORE): which float labels are classes. CLASSES (0, every classifier):
#: finite and integral, as scikit-learn's type_of_target admits a classifier's y; ANY_NUMBER (1, a label transformer
#: with MEMBER_LABELS_ANY: LabelEncoder / MultiLabelBinarizer, audit-p3-m-prep SN2): every number, infinities
#: included, NaN refused in the Python door's ORDER RULE words; ANY_FINITE (2, UMAP's categorical target, M-MANI SN2:
#: the door codes any finite float label, bindings/mani_umap_native_door.mojo:179-185): finite, any value.
comptime MEMBER_LABELS_CLASSES = 0
comptime MEMBER_LABELS_ANY_NUMBER = 1
comptime MEMBER_LABELS_ANY_FINITE = 2


def _labels_have_nan(address: Int, wide: Bool, n: Int) -> Bool:
    """Whether any of the n float labels at `address` is NaN (float64 when `wide`), over the host's cores; once per
    fit of a label transformer (audit-p3-m-prep SN2)."""
    if n == 0:
        return False
    var tasks = host_predict_task_count_work(n, n * (8 if wide else 4))
    var chunk = host_predict_chunk(n, tasks)
    var found = List[Int](length=max(tasks, 1), fill=0)
    var at = Int(found.unsafe_ptr())

    def _scan(t: Int) {imm address, imm wide, imm at, imm n, imm chunk}:
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        var hit = 0
        for i in range(lo, hi):  # native input marshaling: this task's labels
            var v = Float64(0.0)
            if wide:
                v = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i]
            else:
                v = Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i])
            if v != v:
                hit = 1
                break
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=t] = hit

    if tasks <= 1:
        _scan(0)
    else:
        host_parallelize(_scan, tasks)
    var seen = False
    for t in range(len(found)):  # driver-loop: over the host tasks' answers
        seen = seen or found[t] != 0
    _ = len(found)  # written through `at` above
    return seen


def member_labels_encode(y: MemberMatrix, est: String, mut codes: List[Int32], numbers: Int = 0) raises -> MemberLabels:
    """The classes of the caller's numeric labels `y` and one int32 code per label into `codes` (sized here), in
    the Python door's words and order: no y, then the float target check (NaN / infinity, then a non-integral
    label), then the encoder (module note). `numbers`: MEMBER_LABELS_CLASSES (every classifier), _ANY_NUMBER (a label
    transformer: inf a class, NaN refused) or _ANY_FINITE (UMAP: no continuous refusal)."""
    if not y.given():
        raise Error(est + " requires y to be passed, but the target y is None.")
    var dtype = y.dtype & _LAYOUT_MASK
    if dtype == MEMBER_LABELS_TEXT:
        return member_labels_encode_text(y, est, codes)  # TEXT labels (lane P3-W1B): one compare for every other y
    var code = _label_code(dtype)
    var widened = List[UInt64]()
    var n: Int
    var address: Int
    if code < 0:  # one compare for a y of the four core reals (audit doors-data A)
        if not member_keeps_label_dtype(dtype):
            raise Error("TypeError: mojolearn core: class labels of dtype " + String(dtype) + " are not labels the "
                + "core encodes (numbers, bools or TEXT); hand the core class codes with their class count")
        # lane doors-data D1: a dense y of bool, int8 / int16, uint8 / 16 / 32 / 64 or float16 labels (the core verify's
        # and a C caller's dense form; a described one was converted at admission) widened ONCE to int64 / float64 for
        # the encoder; the fit's y dtype word keeps the caller's dtype, which classes_ and predict answer in
        n = _vector(y, est)
        code = _widen_labels(_first(y), dtype, n, 1, 1, widened)
        address = Int(widened.unsafe_ptr())
    else:
        n = _vector(y, est)
        address = _first(y)
    codes = List[Int32](unsafe_uninit_length=n)  # the encoder writes every code: no fill pass
    var labels = _encode_numeric(address, n, code, numbers, est, Int(codes.unsafe_ptr()))
    _ = len(codes)  # written through its address above
    _ = len(widened)  # read by the encoder through `address`
    return labels^


#: lane thin4-core (D2): labels per block of the logical-NA check (`_widen_labels`): a fixed split, any core count
comptime _BOOL32_BLOCK = 65536


def _widen_columns(y: MemberMatrix, dtype: Int, mut widened: List[UInt64]) raises -> MemberMatrix:
    """A y of several outputs in a kept label dtype as the int64 or float64 view the encoders read, in y's own layout
    (`_widen_labels`; `widened` owns the words, so the caller names it again after the view's last use). Once per fit or
    score given such a y; a y of the four core reals never comes here."""
    var layout = y.dtype & 256
    var code: Int
    if layout != 0:  # column-major: one contiguous run of `rows` labels an output
        code = _widen_labels(_first(y), dtype, y.cols, y.rows, y.rows, widened)
    else:
        code = _widen_labels(_first(y), dtype, y.rows, y.cols, y.stride, widened)
    return MemberMatrix(Int(widened.unsafe_ptr()), y.rows, y.cols, (MEMBER_F64 if code == 1 else MEMBER_I64) | layout)


def _widen_labels(address: Int, dtype: Int, rows: Int, cols: Int, stride: Int, mut widened: List[UInt64]) raises -> Int:
    """`rows` x `cols` labels (`stride` elements from row to row; one contiguous vector: n, 1, 1) of a kept label dtype
    (core/member_abi.mojo `member_keeps_label_dtype`) at `address`
    written once into `widened` (sized here, dense) as int64 (integers, bools; a uint64 above int64 refused, never
    wrapped: core/member_convert.mojo's narrowing test) or float64 (float16). Answers the encoder's dtype code (3 or 1).
    One conversion pass over row tasks (core/member_convert.mojo), once per fit or score given such labels."""
    var wide = MEMBER_F64 if dtype == MEMBER_F16 else MEMBER_I64
    var n = rows * cols
    widened = List[UInt64](unsafe_uninit_length=max(n, 1))  # every word written by the convert
    member_convert(address, dtype, stride, Int(widened.unsafe_ptr()), wide, rows, cols, False)
    if dtype == MEMBER_BOOL32:
        # lane thin4-core (D2): R's logical labels are 0 / 1; its NA (INT32_MIN) or any other word is refused, checked
        # across the host's cores by fixed blocks (one flag per block, read in order). One compare for every other dtype
        var blocks = (n + _BOOL32_BLOCK - 1) // _BOOL32_BLOCK
        var bad = List[Int](length=max(blocks, 1), fill=0)
        var at_bad = Int(bad.unsafe_ptr())
        var at_w = Int(widened.unsafe_ptr())

        def _check(b: Int) {imm at_bad, imm at_w, imm n}:
            var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at_w)
            for i in range(b * _BOOL32_BLOCK, min(n, (b + 1) * _BOOL32_BLOCK)):  # native data loop (this block's labels)
                if w[unsafe_offset=i] != 0 and w[unsafe_offset=i] != 1:
                    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at_bad)[unsafe_offset=b] = 1
                    return

        host_parallelize(_check, blocks, n)
        for b in range(blocks):  # small-loop(the blocks' flags)
            if bad[b] != 0:
                raise Error("ValueError: mojolearn: y holds a logical NA (or a word other than 0 / 1); a missing label "
                    + "is not a class")
        _ = len(widened)
    return 1 if wide == MEMBER_F64 else 3


def _encode_numeric(address: Int, n: Int, code: Int, numbers: Int, est: String, codes_at: Int) raises -> MemberLabels:
    """THE ONE BODY of a numeric encode (lane labels-2d: was inline in `member_labels_encode`, which and
    `member_labels_encode_columns` call it): `n` contiguous labels of encoder dtype `code` at `address`, the float
    target check (`numbers`, as `member_labels_encode`'s), then the encoder, one int32 code per label written at
    `codes_at` (n words the caller owns). Once per fit and output."""
    if (code == 0 or code == 1) and numbers == MEMBER_LABELS_ANY_NUMBER:
        # a label transformer (MEMBER_LABELS_ANY): every number is a class, infinities included; NaN refused in the
        # Python door's ORDER RULE words (bindings/classical_labels_door.mojo:600; audit-p3-m-prep SN2)
        if _labels_have_nan(address, code == 1, n):
            raise Error("mojolearn: y contains a NaN label; NaN is not a class")
    elif code == 0 or code == 1:
        var shape: List[Int] = [n]
        var strides: List[Int] = [8 if code == 1 else 4]
        var refusal = label_float_target_refusal(address, code == 1, shape, strides)
        if refusal == LABELS_FLOAT_NONFINITE:
            # decision (n) (lane W2-CORE's sweep, core/member_admit_words.mojo `member_value_error_finite`): a core refusal
            # names Python's exception class; this label path was missed (lane sfix-geo: capi_smoke.c:939)
            raise Error("ValueError: " + admitted_finite_wording(est, "y"))
        if refusal == LABELS_FLOAT_CONTINUOUS and numbers != MEMBER_LABELS_ANY_FINITE:
            raise Error(LABELS_CONTINUOUS_WORDS)
    var wide = List[UInt64](unsafe_uninit_length=max(n, 1))  # up to n classes (its unique fallback); k are read
    var request = LabelsPrepareRequest(address, Int(wide.unsafe_ptr()), codes_at, 0, code, n, 0, 0)
    var k = labels_prepare_targets[LabelsHostKernels](request)
    if k < 1:
        raise Error("RuntimeError: mojolearn core: the label encoder returned " + String(k) + " classes")
    var classes = List[UInt64](capacity=k)
    for i in range(k):  # small-loop(the distinct classes, once per fit)
        classes.append(wide[i])
    _ = len(wide)  # written through its address above
    return MemberLabels(MEMBER_F64 if code < 2 else MEMBER_I64, classes^)


def _gather_column(src: Int, stride: Int, bytes: Int, rows: Int, dst: Int):
    """One column of a row-major y (`rows` words of `bytes` 4 or 8, `stride` words apart from `src`) copied to the
    contiguous `dst`, which the encoder reads (it takes contiguous labels). Words are moved as bits: no dtype
    dispatch. Runs inside one output's task of `member_labels_encode_columns` (the outputs are the split)."""
    if bytes == 8:
        var s = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=src)
        var d = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=dst)
        for i in range(rows):  # native input marshaling: one output's labels
            d[unsafe_offset=i] = s[unsafe_offset=i * stride]
    else:
        var s = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=src)
        var d = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=dst)
        for i in range(rows):  # native input marshaling: one output's labels
            d[unsafe_offset=i] = s[unsafe_offset=i * stride]


def member_labels_encode_columns(y: MemberMatrix, est: String, mut codes: List[Int32], mut classes: List[MemberLabels],
                                 mut counts: List[Int], numbers: Int = 0) raises:
    """A MULTI-OUTPUT classifier fit's labels (lane labels-2d; scikit-learn's k-NN classifiers take y of shape
    (n_samples, n_outputs), each output its own classes): `y` rows x outputs numeric labels (float32, float64, int32 or
    int64; row-major with its stride, or column-major: dtype | 256), each output encoded as `member_labels_encode`
    encodes one column (the same checks and the same encoder, `_encode_numeric`), its classes appended to `classes`
    and its class count to `counts` (`MemberCall.class_counts`), every code into `codes` (sized here) as ONE rows x
    outputs int32 row-major table. One column (outputs < 2) is `member_labels_encode`'s whole (TEXT included; `counts`
    left empty, as one output's `class_counts` is 0). Several columns of TEXT labels are `_encode_text_columns`'. A y is
    one array, so its columns hold one kind of label (scikit-learn stacks y the same way: a column of numbers beside a
    column of str is str in both).
    Once per fit. THE SPLIT: the outputs are independent units, encoded across the host's cores (`host_parallelize`,
    the grain from rows x outputs); the encoder is serial within one output (its sort and ranks). A column-major
    column is read IN PLACE (the encoder's contiguous input); a row-major one is gathered once inside its own task.
    Each output's codes go to its block of an outputs x rows table, which ONE transposing convert lays out as rows x
    outputs. A refusal is raised for the first refused output in column order (the same words whatever the split)."""
    var outputs = y.cols
    if outputs < 2:
        classes.append(member_labels_encode(y, est, codes, numbers))
        return
    var dtype = y.dtype & _LAYOUT_MASK
    if dtype == MEMBER_LABELS_TEXT:
        _encode_text_columns(y, codes, classes, counts)
        return
    var code = _label_code(dtype)
    var labels = y
    var widened = List[UInt64]()
    if code < 0:  # one compare for a y of the four core reals
        if not member_keeps_label_dtype(dtype):
            raise Error("TypeError: mojolearn core C API: " + est + " takes a multi-output y as numbers, bools or TEXT "
                + "labels, not dtype " + String(dtype))
        # bool, a small or unsigned integer, float16 (scikit-learn: np.unique of each column): the whole y widened once,
        # as one output's labels are; the record keeps the caller's dtype, which classes_ and predict answer in
        labels = _widen_columns(y, dtype, widened)
        code = _label_code(labels.dtype & _LAYOUT_MASK)
    var rows = y.rows
    var column_major = (y.dtype & 256) != 0
    var bytes = labels.element_bytes()
    var first = _first(labels)
    var stride = labels.stride
    # every word of `table` is written by its output's encode before the transpose reads it (no fill pass)
    var table = List[Int32](unsafe_uninit_length=max(outputs * rows, 1))
    var held = List[MemberLabels](length=outputs, fill=MemberLabels(MEMBER_I64, List[UInt64]()))
    var failed = List[UInt8](length=outputs, fill=UInt8(0))
    var errors = List[String](length=outputs, fill=String(""))
    var table_at = Int(table.unsafe_ptr())
    var held_at = Int(held.unsafe_ptr())
    var failed_at = Int(failed.unsafe_ptr())
    var errors_at = Int(errors.unsafe_ptr())
    # the estimator's name by address (audit labels-2d B: a runtime closure captures plain words only, as
    # core/host_parallel.mojo's callers do; `est` is the caller's borrow, alive past the join)
    var est_at = Int(Pointer(to=est))

    # Each task owns output j only: it reads column j, writes codes block j of `table`, slot j of `held`, `failed` and
    # `errors`; no other task touches them, so the codes and each output's class order do not depend on the worker
    # count or on which thread ran j.
    def _output(j: Int) {imm first, imm column_major, imm rows, imm stride, imm bytes, imm code, imm numbers, imm est_at,
                         imm table_at, imm held_at, imm failed_at, imm errors_at}:
        ref name = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=est_at)[]
        try:
            var at = first + j * rows * bytes if column_major else first + j * bytes
            var column = List[UInt8]()
            if not column_major:
                column = List[UInt8](unsafe_uninit_length=max(rows * bytes, 1))
                _gather_column(at, stride, bytes, rows, Int(column.unsafe_ptr()))
                at = Int(column.unsafe_ptr())
            var encoded = _encode_numeric(at, rows, code, numbers, name, table_at + 4 * j * rows)
            _ = len(column)  # read by the encode through its address above: alive past it
            MutPointer[MemberLabels, MutUntrackedOrigin](unsafe_from_address=held_at)[unsafe_offset=j] = encoded^
        except error:
            MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=failed_at)[unsafe_offset=j] = UInt8(1)
            MutPointer[String, MutUntrackedOrigin](unsafe_from_address=errors_at)[unsafe_offset=j] = String(error)

    # THE GRAIN: `work` is the split's scalar operations for the grain rule (core/host_parallel.mojo
    # `host_split_threads`, HOST_MIN_TASK_WORK): each label costs its gather word, the float check and the encoder's
    # hash probe and code write, about 8 operations; so a y below about 2^17 labels in all (rows x outputs) stays on
    # the calling thread, where starting the pool would cost more than the encode, and a larger one takes at most
    # one thread per output and per grain. The rule reads the size of the y in front of it, no fixed row count.
    host_parallelize(_output, outputs, rows * outputs * 8)
    _ = est  # read by the tasks through `est_at`
    _ = len(widened)  # read by the tasks through `first`
    for j in range(outputs):  # driver-loop: over the outputs (the first refusal, in column order)
        if failed[j] != UInt8(0):
            raise Error(errors[j].copy())
    for j in range(outputs):  # driver-loop: over the outputs (each output's classes moved out, no copy)
        var one = MemberLabels(MEMBER_I64, List[UInt64]())
        swap(one, held[j])
        counts.append(one.count())
        classes.append(one^)
    # the outputs x rows table, written column-major as rows x outputs: element (i, j) at codes[i * outputs + j]
    codes = List[Int32](unsafe_uninit_length=max(rows * outputs, 1))
    codes[0] = Int32(0)  # the placeholder word at zero rows is defined; otherwise member_convert overwrites it
    member_convert(table_at, MEMBER_I32, rows, Int(codes.unsafe_ptr()), MEMBER_I32, outputs, rows, True)
    _ = len(table)  # read by the tasks and the convert through its address: alive past them
    _ = len(held)
    _ = len(failed)
    _ = len(errors)


def member_labels_encode_unlabeled(y: MemberMatrix, est: String, mut codes: List[Int32],
                                   numbers: Int = 0) raises -> MemberLabels:
    """`member_labels_encode` of a semi-supervised target (LabelPropagation / LabelSpreading: docs/plans/
    SCHEMA_READER_SPEC.md C43, C_LIBRARY_PASS3_SPEC.md 2.1; lane R1 READER-3): the label -1 marks an UNLABELED row,
    so it is no class (scikit-learn: `classes = np.unique(y); classes = classes[classes != -1]`) and its rows keep
    the code -1, which the member reads as unlabeled; every other label is encoded as `member_labels_encode`
    encodes it, its code counted among the classes without -1. One pass over the codes after the encoder, once
    per fit of such an estimator only (no other caller pays anything). `numbers` as `member_labels_encode`'s (UMAP's
    categorical target: MEMBER_LABELS_ANY_FINITE)."""
    var labels = member_labels_encode(y, est, codes, numbers)
    if labels.is_text():
        return labels^  # TEXT labels have no -1 (scikit-learn's unlabeled marker is the number -1)
    var k = labels.count()
    var unlabeled = -1
    for i in range(k):  # small-loop(the fit's classes: find -1, once per fit)
        var is_minus_one: Bool
        if labels.dtype == MEMBER_I64:
            is_minus_one = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=labels.address())[unsafe_offset=i] == Int64(-1)
        else:
            is_minus_one = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=labels.address())[unsafe_offset=i] == -1.0
        if is_minus_one:
            unlabeled = i
            break
    if unlabeled < 0:
        return labels^
    var kept = List[UInt64](capacity=k - 1)
    for i in range(k):  # small-loop(the fit's classes, once per fit)
        if i != unlabeled:
            kept.append(labels.words[i])
    var n = len(codes)
    var at = Int(codes.unsafe_ptr())
    var u = Int32(unlabeled)
    var tasks = host_predict_task_count_work(n, n * 4)
    var chunk = host_predict_chunk(n, tasks)

    def _rows(t: Int) {imm at, imm n, imm u, imm chunk}:
        var cs = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for r in range(lo, hi):  # native input marshaling: this task's codes
            var c = cs[unsafe_offset=r]
            if c == u:
                cs[unsafe_offset=r] = Int32(-1)
            elif c > u:
                cs[unsafe_offset=r] = c - 1

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    _ = len(codes)  # rewritten through `at` above
    _ = len(labels.words)
    return MemberLabels(labels.dtype, kept^)


def _decode[C: DType, D: DType, W: DType](codes: Int, classes: Int, count: Int, dst: Int, rows: Int, cols: Int,
                                          column_major: Bool, c0: Int, c1: Int) raises:
    """dst (dtype D, row- or column-major) <- the class (dtype C) of each code (dtype W: int32, or int64 from a member
    whose OUTPUTS says int64, LogisticRegression; lanes cfix-a / cfix-shared), over row tasks, for the columns c0 ..
    c1-1 of the rows x cols codes (every column: 0, cols; one output of a multi-output predict: j, j+1, lane
    labels-2d, so each output is decoded straight into the caller's dst in one pass). An integer D that
    cannot hold one of the `count` classes (int64 labels into an int32, a float64 label into an int64 outside its
    range) is refused before any row is written, never wrapped (lane AUDIT-ADMIT): the test is on the classes,
    once per predict, not on the rows."""
    comptime if member_narrows[C, D]():
        var words = MutPointer[Scalar[C], MutUntrackedOrigin](unsafe_from_address=classes)
        for k in range(count):  # small-loop(the fit's classes, once per predict asking a narrower dtype)
            if not member_fits[C, D](words[unsafe_offset=k]):
                raise Error(MEMBER_NARROW_TEXT)
    var tasks = host_predict_task_count_work(rows, rows * (c1 - c0))
    var chunk = host_predict_chunk(rows, tasks)

    def _rows(t: Int) {imm codes, imm classes, imm dst, imm rows, imm cols, imm column_major, imm chunk, imm c0,
                       imm c1}:
        var cs = MutPointer[Scalar[W], MutUntrackedOrigin](unsafe_from_address=codes)
        var table = MutPointer[Scalar[C], MutUntrackedOrigin](unsafe_from_address=classes)
        var written = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=dst)
        var lo = t * chunk
        var hi = min(lo + chunk, rows)
        for r in range(lo, hi):  # native output marshaling: this task's rows
            for c in range(c0, c1):  # native output marshaling: one code a cell
                var at = r + c * rows if column_major else r * cols + c
                written[unsafe_offset=at] = table[unsafe_offset=Int(cs[unsafe_offset=r * cols + c])].cast[D]()

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)


def _decode_rows[W: DType](labels: MemberLabels, codes: Int, dst: Int, dst_dtype: Int, rows: Int, cols: Int,
                           column_major: Bool, c0: Int, c1: Int) raises:
    """`member_labels_decode_rows` for codes of dtype W (int32 or int64), columns c0 .. c1-1 (`_decode`)."""
    var table = labels.address()
    var count = labels.count()
    if labels.dtype == MEMBER_F64:
        _decode_into[DType.float64, W](codes, table, count, dst, dst_dtype, rows, cols, column_major, c0, c1)
    else:
        _decode_into[DType.int64, W](codes, table, count, dst, dst_dtype, rows, cols, column_major, c0, c1)
    _ = len(labels.words)  # read through `table` above


def _decode_into[C: DType, W: DType](codes: Int, table: Int, count: Int, dst: Int, dst_dtype: Int, rows: Int,
                                     cols: Int, column_major: Bool, c0: Int, c1: Int) raises:
    """`_decode` into the caller's `dst_dtype`: the four core reals, and (lane doors-data D1: the deleted door
    gp_labels_native_door.mojo:246 answered a classifier in its labels' dtype) the label dtypes a fit's y may carry,
    bool, int8 / int16, uint8 / 16 / 32 / 64 and float16 (core/member_present.mojo `member_present_label_dtype`). An
    integer dst that cannot hold one of the classes is refused before any row is written (`_decode`'s class test).
    (audit doors-data A: the four core reals are tested in the old order of each table, so an int64 table into an
    int64 dst pays the one compare it paid before; the label dtypes are compiled only for the table they come from,
    int64 for bool / integer labels and float64 for float16 labels: 8 forms per code width, not 16.)"""
    comptime if C == DType.int64:
        if dst_dtype == MEMBER_I64:
            _decode[C, DType.int64, W](codes, table, count, dst, rows, cols, column_major, c0, c1)
        elif dst_dtype == MEMBER_F64:
            _decode[C, DType.float64, W](codes, table, count, dst, rows, cols, column_major, c0, c1)
        elif dst_dtype == MEMBER_I32:
            _decode[C, DType.int32, W](codes, table, count, dst, rows, cols, column_major, c0, c1)
        elif dst_dtype == MEMBER_F32:
            _decode[C, DType.float32, W](codes, table, count, dst, rows, cols, column_major, c0, c1)
        else:
            _decode_int_label[W](codes, table, count, dst, dst_dtype, rows, cols, column_major, c0, c1)
    else:
        if dst_dtype == MEMBER_F64:
            _decode[C, DType.float64, W](codes, table, count, dst, rows, cols, column_major, c0, c1)
        elif dst_dtype == MEMBER_F32:
            _decode[C, DType.float32, W](codes, table, count, dst, rows, cols, column_major, c0, c1)
        elif dst_dtype == MEMBER_I64:
            _decode[C, DType.int64, W](codes, table, count, dst, rows, cols, column_major, c0, c1)
        elif dst_dtype == MEMBER_I32:
            _decode[C, DType.int32, W](codes, table, count, dst, rows, cols, column_major, c0, c1)
        elif dst_dtype == MEMBER_F16:
            _decode[C, DType.float16, W](codes, table, count, dst, rows, cols, column_major, c0, c1)
        else:
            raise Error("TypeError: mojolearn core: labels are written as float32, float64, int32, int64, bool, int8, "
                + "int16, uint8, uint16, uint32, uint64 or float16 (float labels: float16, float32 or float64)")


def _decode_int_label[W: DType](codes: Int, table: Int, count: Int, dst: Int, dst_dtype: Int, rows: Int, cols: Int,
                                column_major: Bool, c0: Int, c1: Int) raises:
    """An int64 label table (integer or bool labels) decoded into the fit's own label dtype (lane doors-data D1)."""
    comptime C = DType.int64
    if dst_dtype == MEMBER_BOOL:
        _decode[C, DType.bool, W](codes, table, count, dst, rows, cols, column_major, c0, c1)
    elif dst_dtype == MEMBER_I8:
        _decode[C, DType.int8, W](codes, table, count, dst, rows, cols, column_major, c0, c1)
    elif dst_dtype == MEMBER_I16:
        _decode[C, DType.int16, W](codes, table, count, dst, rows, cols, column_major, c0, c1)
    elif dst_dtype == MEMBER_U8:
        _decode[C, DType.uint8, W](codes, table, count, dst, rows, cols, column_major, c0, c1)
    elif dst_dtype == MEMBER_U16:
        _decode[C, DType.uint16, W](codes, table, count, dst, rows, cols, column_major, c0, c1)
    elif dst_dtype == MEMBER_U32:
        _decode[C, DType.uint32, W](codes, table, count, dst, rows, cols, column_major, c0, c1)
    elif dst_dtype == MEMBER_U64:
        _decode[C, DType.uint64, W](codes, table, count, dst, rows, cols, column_major, c0, c1)
    elif dst_dtype == MEMBER_BOOL32:
        # lane thin4-core (D2): R's logical labels answered as 4-byte 0 / 1 words
        _decode[C, DType.int32, W](codes, table, count, dst, rows, cols, column_major, c0, c1)
    else:
        raise Error("TypeError: mojolearn core: labels are written as float32, float64, int32, int64, bool, int8, "
            + "int16, uint8, uint16, uint32, uint64 or float16 (integer labels: not float16)")


def member_labels_decode_rows(labels: MemberLabels, codes: Int, dst: Int, dst_dtype: Int, rows: Int, cols: Int,
                              column_major: Bool, codes_dtype: Int) raises:
    """The labels of `rows` x `cols` class codes of `codes_dtype` (int32; or int64, from a member whose OUTPUTS says
    int64: LogisticRegression, lanes cfix-a / cfix-shared) (a member's predict, row-major at `codes`) into the
    caller's `dst` of `dst_dtype` (float32, float64, int32 or int64; row- or column-major). Once per predict."""
    if rows <= 0 or cols <= 0:
        return
    if labels.is_text():
        # TEXT classes: the predict answers the CLASS INDEX (an index into `classes_`, module note), written in the
        # caller's dtype and layout by the one output converter; nothing else changes for numeric labels
        member_convert(codes, codes_dtype, cols, dst, dst_dtype, rows, cols, column_major)
        return
    if codes_dtype == MEMBER_I64:
        _decode_rows[DType.int64](labels, codes, dst, dst_dtype, rows, cols, column_major, 0, cols)
    else:
        _decode_rows[DType.int32](labels, codes, dst, dst_dtype, rows, cols, column_major, 0, cols)


def _code_at(table: Int, count: Int, int_classes: Bool, value: Float64, whole: Int64, is_int: Bool) -> Int32:
    """The code of one label (binary search over the `count` sorted classes at `table`: int64 values when
    `int_classes`, else float64), -1 when the fit did not see it (NaN included). A float label against int64 classes is
    Python's exact `int == float`: a whole float within int64 is searched as that int, any other float sees no class
    (w31-pa, box run 0098, parity_a tail4 row 17: the classes were widened to float64, so 2**53 + 3 rounded to the
    label 2**53 + 4 and matched it; member_partial_classes.mojo `_int_float_equal` is the same rule)."""
    var w = whole
    if int_classes and not is_int:
        if not (value == value and value >= -9223372036854775808.0 and value < 9223372036854775808.0):
            return Int32(-1)  # NaN, infinity, or beyond every int64
        if value != Float64(Int(value)):
            return Int32(-1)  # not a whole number
        w = Int64(Int(value))
    var lo = 0
    var hi = count - 1
    while lo <= hi:  # small-loop(a binary search over the classes)
        var mid = (lo + hi) // 2
        var same: Bool
        var less: Bool
        if int_classes:
            var cls = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=table)[unsafe_offset=mid]
            same = cls == w
            less = cls < w
        else:
            var cls = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=table)[unsafe_offset=mid]
            var v = Float64(Int(whole)) if is_int else value
            same = cls == v
            less = cls < v
        if same:
            return Int32(mid)
        if less:
            lo = mid + 1
        else:
            hi = mid - 1
    return Int32(-1)


def _text_codes(labels: MemberLabels, y: MemberMatrix, est: String, mut codes: List[Int32]) raises:
    """A score's TEXT y as codes (sized here): each label looked up among the fit's TEXT classes by the Python door's
    str-label lookup (core/str_labels_native_run.mojo `_str_codes_native`, over the host's cores), -1 for a label the
    fit did not see. Once per score."""
    if y.cols != 1 and y.rows != 1:
        raise Error("ValueError: a " + est + " member fits one target column")
    var n = y.rows * y.cols
    var rows = StrTable()
    var total = 0
    _text_table(y.data, n, rows, total)
    codes = List[Int32](unsafe_uninit_length=n)  # every code is written below
    # the classes' lookup form kept with them (built once per fit: audit-p3-m-prep SN4; was built per score)
    _ = _str_codes_native(rows, labels.lookup_table, labels.lookup, Int(codes.unsafe_ptr()), False)
    _ = len(codes)


def _same_kind(fitted_text: Bool, given_text: Bool, est: String) raises:
    """A score's labels are of the fit's kind, TEXT or numbers, else refused in words. One compare per TEXT score."""
    if fitted_text != given_text:
        raise Error("TypeError: mojolearn core: " + est + " was fitted on " + ("TEXT" if fitted_text else "numeric")
            + " labels; score takes y as labels of the same kind")


def _text_codes_columns(labels: List[MemberLabels], y: MemberMatrix, mut codes: List[Int32]) raises:
    """`_text_codes` of several outputs: `y` rows x outputs TEXT labels in its layout's order (row by row, or column by
    column: dtype | 256), each looked up among its own output's classes (the lookup form built once at the fit), the
    codes rows x outputs row-major. The rows are split across the host's cores. Once per score."""
    var rows = y.rows
    var outputs = y.cols
    var given = StrTable()
    var total = 0
    _text_table(y.data, rows * outputs, given, total)
    var column_major = (y.dtype & 256) != 0
    var row_step = 1 if column_major else outputs
    var output_step = rows if column_major else 1
    var written = List[Int32](unsafe_uninit_length=rows * outputs)  # every code is written below
    var tasks = host_predict_task_count_work(rows, rows * outputs * 8)
    var chunk = host_predict_chunk(rows, tasks)

    def _rows(t: Int) {mut written, imm labels, imm given, imm rows, imm outputs, imm row_step, imm output_step,
                       imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, rows)):  # native input marshaling: this task's rows
            for j in range(outputs):  # native input marshaling: one label an output
                written[i * outputs + j] = Int32(str_find(given, i * row_step + j * output_step,
                                                          labels[j].lookup_table, labels[j].lookup))

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    codes = written^


def member_labels_codes(labels: MemberLabels, y: MemberMatrix, est: String, mut codes: List[Int32]) raises:
    """A score's y labels as codes into `codes` (sized here): a label the fit did not see is -1 (never equal to a
    predicted code). Once per score: a binary search per label, the labels split over row tasks."""
    var dtype = y.dtype & _LAYOUT_MASK
    if labels.is_text() or dtype == MEMBER_LABELS_TEXT:
        _same_kind(labels.is_text(), dtype == MEMBER_LABELS_TEXT, est)
        _text_codes(labels, y, est, codes)
        return
    var kept = False
    if _label_code(dtype) < 0:  # the one compare it paid before for a y of the four core reals (audit doors-data A)
        if not member_keeps_label_dtype(dtype):
            raise Error("TypeError: mojolearn core: class labels of dtype " + String(dtype) + " are not numeric labels "
                + "the core encodes (numbers or bools)")
        kept = True
    var n = _vector(y, est)
    var address = _first(y)
    var widened = List[UInt64]()
    if kept:
        # lane doors-data D1: a dense y of a kept label dtype, widened once as the fit's (`_widen_labels`)
        dtype = MEMBER_F64 if _widen_labels(address, dtype, n, 1, 1, widened) == 1 else MEMBER_I64
        address = Int(widened.unsafe_ptr())
    codes = List[Int32](unsafe_uninit_length=n)  # every code is written below
    var dst = Int(codes.unsafe_ptr())
    var table = labels.address()
    var count = labels.count()
    # classes in a GIVEN order (MemberLabels' field note): the search runs over their sorted distinct values and each
    # found rank answers its given index; 0 for the encoder's sorted classes (one length test per call, no per-label cost)
    var order_at = 0
    if len(labels.order) > 0:
        table = Int(labels.sorted_words.unsafe_ptr())
        count = len(labels.sorted_words)
        order_at = Int(labels.order.unsafe_ptr())
    var int_classes = labels.dtype == MEMBER_I64
    var tasks = host_predict_task_count_work(n, n * 8)
    var chunk = host_predict_chunk(n, tasks)

    def _rows(t: Int) {imm address, imm dtype, imm dst, imm table, imm count, imm int_classes, imm n, imm chunk,
                       imm order_at}:
        var written = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):  # native input marshaling: this task's labels
            var code: Int32
            if dtype == MEMBER_F32:
                var v = Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i])
                code = _code_at(table, count, int_classes, v, Int64(0), False)
            elif dtype == MEMBER_F64:
                var v = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i]
                code = _code_at(table, count, int_classes, v, Int64(0), False)
            elif dtype == MEMBER_I32:
                var w = Int64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i])
                code = _code_at(table, count, int_classes, 0.0, w, True)
            else:
                var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i]
                code = _code_at(table, count, int_classes, 0.0, w, True)
            if order_at != 0 and code >= 0:
                code = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=order_at)[unsafe_offset=Int(code)]
            written[unsafe_offset=i] = code

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    _ = len(labels.words)  # read through `table` above
    _ = len(labels.sorted_words)
    _ = len(labels.order)
    _ = len(codes)
    _ = len(widened)  # read through `address` by the tasks (lane doors-data D1)


def _code_word(codes: Int, wide: Bool, i: Int) -> Int:
    """Class code i of an int32 (or, `wide`, int64) code buffer."""
    if wide:
        return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=codes)[unsafe_offset=i])
    return Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes)[unsafe_offset=i])


def member_labels_text_values(labels: List[MemberLabels], codes: Int, codes_dtype: Int, rows: Int,
                              cols: Int) raises -> List[UInt8]:
    """THE TEXT LABELS THEMSELVES of `rows` x `cols` class codes (int32, or int64 when `codes_dtype` says so; row-major
    at `codes`), as ONE buffer of NUL-ended UTF-8 values in row-major order: the TEXT form a RESULT field holds (lane
    core-labels-out, NOT_IN_CORE rows 5-6: every adapter mapped the class index through its own copy of classes_; the
    core now writes the labels). Column j is read with `labels[j]` when there is one label table per column (a
    MultiOutputClassifier), else every column with `labels[0]`. A code that names no class is refused in words (never
    read past the table). Once per call: the classes' offsets joined once (one table, a class base per column), then
    TWO passes over the codes across the host's cores (each task's byte count; each task's bytes at its offset)."""
    var n = rows * cols
    if n <= 0:
        return List[UInt8]()
    var per_column = len(labels) == cols and cols > 1
    var tables = cols if per_column else 1
    # the joined class table: class c of table j is entry base[j] + c (start byte in `text`, byte count with its NUL)
    var base = List[Int](capacity=tables)
    var starts = List[Int]()
    var sizes = List[Int]()
    var text = List[UInt8]()
    for j in range(tables):  # driver-loop: over the label tables (one, or one per output)
        if not labels[j].is_text():
            raise Error("RuntimeError: mojolearn core: TEXT labels are written for a fit on TEXT labels only")
        base.append(len(starts))
        var count = labels[j].count()
        var total = len(labels[j].text)
        for c in range(count):  # small-loop(the fit's classes, once per call)
            var start = Int(labels[j].words[c])
            var stop = Int(labels[j].words[c + 1]) if c + 1 < count else total
            starts.append(len(text) + start)
            sizes.append(stop - start)
        if tables > 1:
            # lane audit-move-a: one table (every single-output classifier) is read IN PLACE below; only several
            # tables are joined (the old body copied the classes' bytes byte by byte on every call)
            for b in range(total):  # small-loop(the classes' bytes, once per call)
                text.append(labels[j].text[b])
    var counts_of = List[Int](capacity=tables)
    for j in range(tables):  # driver-loop: over the label tables
        counts_of.append(labels[j].count())
    var wide = codes_dtype == MEMBER_I64
    var tasks = max(host_predict_task_count_work(n, n * 8), 1)
    var chunk = host_predict_chunk(n, tasks)
    var task_bytes = List[Int](length=tasks, fill=0)
    var base_at = Int(base.unsafe_ptr())
    var counts_at = Int(counts_of.unsafe_ptr())
    var starts_at = Int(starts.unsafe_ptr())
    var sizes_at = Int(sizes.unsafe_ptr())
    var bytes_at = Int(task_bytes.unsafe_ptr())
    var text_at = Int(text.unsafe_ptr()) if tables > 1 else Int(labels[0].text.unsafe_ptr())

    def _measure(t: Int) {imm codes, imm wide, imm n, imm cols, imm per_column, imm chunk, imm base_at, imm counts_at,
                          imm sizes_at, imm bytes_at}:
        var size = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=sizes_at)
        var bases = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=base_at)
        var counts = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=counts_at)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        var total = 0
        for i in range(lo, hi):  # native output marshaling: this task's codes
            var j = i % cols if per_column else 0
            var c = _code_word(codes, wide, i)
            if c < 0 or c >= counts[unsafe_offset=j]:
                total = -1
                break
            total += size[unsafe_offset=bases[unsafe_offset=j] + c]
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=bytes_at)[unsafe_offset=t] = total

    if tasks <= 1:
        _measure(0)
    else:
        host_parallelize(_measure, tasks)
    var offsets = List[Int](capacity=tasks)
    var all_bytes = 0
    for t in range(tasks):  # driver-loop: over the host tasks' byte counts (a prefix sum)
        if task_bytes[t] < 0:
            raise Error("RuntimeError: mojolearn core: a class code names none of the fit's classes")
        offsets.append(all_bytes)
        all_bytes += task_bytes[t]
    var out = List[UInt8](unsafe_uninit_length=all_bytes)  # every byte is written below
    var out_at = Int(out.unsafe_ptr())
    var offsets_at = Int(offsets.unsafe_ptr())

    def _write(t: Int) {imm codes, imm wide, imm n, imm cols, imm per_column, imm chunk, imm base_at, imm starts_at,
                        imm sizes_at, imm text_at, imm out_at, imm offsets_at}:
        var size = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=sizes_at)
        var start = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=starts_at)
        var bases = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=base_at)
        var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=offsets_at)[unsafe_offset=t]
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):  # native output marshaling: this task's labels
            var j = i % cols if per_column else 0
            var entry = bases[unsafe_offset=j] + _code_word(codes, wide, i)
            var m = size[unsafe_offset=entry]
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=out_at + at),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=text_at + start[unsafe_offset=entry]),
                          count=m)
            at += m

    if tasks <= 1:
        _write(0)
    else:
        host_parallelize(_write, tasks)
    _ = len(base)  # read through the tasks' pointers above: alive past them
    _ = len(counts_of)
    _ = len(starts)
    _ = len(sizes)
    _ = len(text)
    _ = len(task_bytes)
    _ = len(offsets)
    _ = len(out)
    return out^


def member_labels_decode_columns(labels: List[MemberLabels], codes: Int, dst: Int, dst_dtype: Int, rows: Int,
                                 cols: Int, column_major: Bool, codes_dtype: Int) raises:
    """A MULTI-OUTPUT predict (MultiOutputClassifier; audit-p3-e0b SHARED NEED F1, lane p3-e0b's text): column j of the
    `rows` x `cols` codes decoded with `labels[j]` into the caller's dst. ONE PASS (lane labels-2d; the k-NN
    classifiers' multi-output predict takes it too): each output's column decoded straight from the codes into its
    cells of the caller's dst, in the caller's dtype and layout (`_decode` over columns j .. j+1, row tasks inside);
    was a copy of each column, a decode into a float64 table and a transposing convert. Each output's classes are
    tested against a narrower dtype once, as one output's are. TEXT classes (every output's, as a fit's y is one array):
    the class indices themselves, each into its own output's `classes_`, as one output's are (`member_labels_decode_rows`;
    the labels are `member_labels_text_values`'). Once per predict."""
    if rows <= 0 or cols <= 0:
        return
    if labels[0].is_text():
        member_convert(codes, codes_dtype, cols, dst, dst_dtype, rows, cols, column_major)
        return
    for j in range(cols):  # driver-loop: over the outputs (one decode of its column each)
        if labels[j].is_text():
            raise Error("RuntimeError: mojolearn core: the outputs of one fit hold numeric and TEXT labels")
        if codes_dtype == MEMBER_I64:
            _decode_rows[DType.int64](labels[j], codes, dst, dst_dtype, rows, cols, column_major, j, j + 1)
        else:
            _decode_rows[DType.int32](labels[j], codes, dst, dst_dtype, rows, cols, column_major, j, j + 1)


def member_labels_table(labels: List[MemberLabels], tables: Int, dtype: Int, mut classes: Int) raises -> List[Int32]:
    """The labels of the class codes 0, 1, .. of each of the first `tables` outputs as elements of `dtype` (4 or 8 bytes) in
    int32 words, one output's after another, each padded to `classes`, the most any of them has: the table a program reads an
    answer's labels from where its codes lie (core/member_device_io.mojo `MemberAnswer.labels_of`; lane w1177). By the one
    decode of a host predict. Once per prediction."""
    classes = 0
    for j in range(tables):  # small-loop(the outputs: one, or a few)
        classes = max(classes, labels[j].count())
    var words = member_dtype_bytes(dtype) // 4
    var each = List[Int32](capacity=classes)
    for c in range(classes):  # small-loop(the classes)
        each.append(Int32(c))
    var table = List[Int32](length=tables * classes * words, fill=Int32(0))
    for j in range(tables):  # small-loop(the outputs)
        member_labels_decode_rows(labels[j], Int(each.unsafe_ptr()), Int(table.unsafe_ptr()) + 4 * j * classes * words, dtype,
                                  labels[j].count(), 1, False, MEMBER_I32)
    _ = len(each)  # read through its address above
    return table^


def member_labels_codes_columns(labels: List[MemberLabels], y: MemberMatrix, est: String,
                                mut codes: List[Int32]) raises:
    """A multi-output SCORE's y (rows x outputs labels) as each output's codes (`member_labels_codes` per column),
    rows x outputs int32 row-major (audit-p3-e0b F1 as REWRITTEN by the audit: the caller's column-major layout read in
    place, the element size of the dtype PART of the word, and the output count checked first). TEXT labels:
    `_text_codes_columns`. Once per score."""
    var rows = y.rows
    var outputs = y.cols
    if len(labels) != outputs:
        raise Error("ValueError: mojolearn core: " + est + " was fitted on " + String(len(labels))
            + " outputs, score takes y of " + String(outputs) + " columns")
    var dtype = y.dtype & _LAYOUT_MASK
    if labels[0].is_text() or dtype == MEMBER_LABELS_TEXT:
        _same_kind(labels[0].is_text(), dtype == MEMBER_LABELS_TEXT, est)
        _text_codes_columns(labels, y, codes)
        return
    var column_major = (y.dtype & 256) != 0
    var given = y
    var widened = List[UInt64]()
    if _label_code(dtype) < 0 and member_keeps_label_dtype(dtype):
        # (a y of bool or small integers: widened once, whole, as the fit's is; any other dtype is refused below)
        given = _widen_columns(y, dtype, widened)
        dtype = given.dtype & _LAYOUT_MASK
    var bytes = given.element_bytes()
    var first = _first(given)
    var column = List[UInt8](length=max(rows * bytes, 1), fill=UInt8(0))
    var table = List[Int32](length=max(rows * outputs, 1), fill=Int32(0))
    for j in range(outputs):  # driver-loop: over the outputs
        var src = first + j * rows * bytes if column_major else first + j * bytes
        member_convert(src, dtype, 1 if column_major else given.stride, Int(column.unsafe_ptr()), dtype, rows, 1, False)
        var one = List[Int32]()
        member_labels_codes(labels[j], MemberMatrix(Int(column.unsafe_ptr()), rows, 1, dtype), est, one)
        member_convert(Int(one.unsafe_ptr()), MEMBER_I32, rows, Int(table.unsafe_ptr()) + 4 * j * rows, MEMBER_I32,
                       1, rows, False)
        _ = len(one)  # lane AUDIT-W2-CORE: `one` is read through its pointer by the convert above; keep it alive past it
    _ = len(column)
    _ = len(widened)  # read through `first` above
    codes = List[Int32](length=max(rows * outputs, 1), fill=Int32(0))
    member_convert(Int(table.unsafe_ptr()), MEMBER_I32, rows, Int(codes.unsafe_ptr()), MEMBER_I32, outputs, rows, True)
    _ = len(table)


#: scikit-learn's type_of_target of a y of more than one column (`_outputs_target_type`)
comptime _TARGET_MULTILABEL = 0
comptime _TARGET_MULTICLASS = 1
comptime _TARGET_CONTINUOUS = 2


def _target_type_name(which: Int) -> String:
    if which == _TARGET_MULTILABEL:
        return "multilabel-indicator"
    if which == _TARGET_MULTICLASS:
        return "multiclass-multioutput"
    return "continuous-multioutput"


def _outputs_target_type(values: Int, is_int: Bool, count: Int, input_name: String, dtype_name: String) raises -> Int:
    """scikit-learn's `type_of_target` of a y of more than one column (audit labels-2d D1), over `count` dense words
    at `values` (int64 when `is_int`, else float64; the cell order does not matter): `is_multilabel` first (at most
    two distinct values in the WHOLE matrix, integers or integral floats: "multilabel-indicator", whatever the two
    values are: {1, 2} too), then a float that is not integral: a NaN or an infinity refused in `_assert_all_finite`'s
    words, else "continuous-multioutput"; else "multiclass-multioutput". Once per multi-output score; the cells split
    over row tasks, each keeping up to three distinct values and its flags, merged in task order (no fold: the answer
    does not depend on the split)."""
    var tasks = host_predict_task_count_work(count, count * 4)
    var chunk = host_predict_chunk(count, tasks)
    # per task: [distinct seen (0..3), value 0, value 1, value 2, flags (1 not integral, 2 NaN, 4 infinity)]
    var found = List[UInt64](length=max(tasks, 1) * 5, fill=UInt64(0))
    var at = Int(found.unsafe_ptr())

    def _scan(t: Int) {imm values, imm is_int, imm count, imm chunk, imm at}:
        var dst = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=at + 40 * t)
        var ints = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=values)
        var floats = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=values)
        var seen = 0
        var flags = UInt64(0)
        var lo = t * chunk
        var hi = min(lo + chunk, count)
        for i in range(lo, hi):  # native input marshaling: this task's cells
            var key: UInt64
            if is_int:
                key = ints[unsafe_offset=i]
            else:
                var v = floats[unsafe_offset=i]
                if v != v:
                    flags |= 2
                    continue
                if v - v != 0.0:
                    flags |= 4
                    continue
                # a float of magnitude 2^52 or more is an integer; below it the truncation tells
                if abs(v) < 4503599627370496.0 and Float64(Int(v)) != v:
                    flags |= 1
                key = bitcast[DType.uint64](v + 0.0)  # -0.0 + 0.0 is +0.0: one value, as NumPy's unique
            if seen < 3:
                var fresh = True
                for s in range(seen):  # small-loop(at most three kept values)
                    if dst[unsafe_offset=1 + s] == key:
                        fresh = False
                if fresh:
                    dst[unsafe_offset=1 + seen] = key
                    seen += 1
            elif is_int:
                break  # three distinct integers: multiclass-multioutput, nothing else to learn here
        dst[unsafe_offset=0] = UInt64(seen)
        dst[unsafe_offset=4] = flags

    if tasks <= 1:
        _scan(0)
    else:
        host_parallelize(_scan, tasks)
    var flags = UInt64(0)
    var kept = List[UInt64]()
    for t in range(max(tasks, 1)):  # driver-loop: over the row tasks' answers (the union of their values)
        flags |= found[5 * t + 4]
        for s in range(Int(found[5 * t])):  # small-loop(at most three values a task)
            var key = found[5 * t + 1 + s]
            var fresh = True
            for u in range(len(kept)):  # small-loop(at most three kept values)
                if kept[u] == key:
                    fresh = False
            if fresh and len(kept) < 3:
                kept.append(key)
    _ = len(found)  # written by the tasks through `at`
    if (flags & 2) != 0:
        raise Error("ValueError: Input " + input_name + " contains NaN.")
    if (flags & 4) != 0:
        raise Error("ValueError: Input " + input_name + " contains infinity or a value too large for dtype('"
            + dtype_name + "').")
    if len(kept) < 3 and (flags & 1) == 0:
        return _TARGET_MULTILABEL
    if (flags & 1) != 0:
        return _TARGET_CONTINUOUS
    return _TARGET_MULTICLASS


def member_labels_check_outputs_targets(labels: List[MemberLabels], y: MemberMatrix, predicted: Int, rows: Int) raises:
    """A multi-output classifier's SCORE (lane labels-2d; audit labels-2d D1): scikit-learn's `accuracy_score` of a
    y of more than one column, `_check_targets`: the type of y_true (the caller's y, read as given) and of y_pred
    (`predicted`, rows x outputs int32 codes of `labels`, decoded once); different types are "a mix", and a type other
    than multilabel-indicator "is not supported", each in its words. A multilabel-indicator pair is then scored by
    subset accuracy (`member_labels_subset_misses`). Once per score, after the predict (scikit-learn predicts first).
    A y of one column never comes here (scikit-learn types it as binary or multiclass)."""
    var outputs = len(labels)
    var count = rows * outputs
    if count <= 0:
        return
    if labels[0].is_text():
        # y and the predictions are both TEXT (`member_labels_codes_columns` refused another kind): type_of_target reads
        # str of several columns as multiclass-multioutput whatever its values are
        raise Error("ValueError: " + _target_type_name(_TARGET_MULTICLASS) + " is not supported")
    var dtype = y.dtype & _LAYOUT_MASK
    var true_int = dtype == MEMBER_I32 or dtype == MEMBER_I64
    var wide = MEMBER_I64 if true_int else MEMBER_F64
    var bytes = MemberMatrix(0, 1, 1, dtype).element_bytes()
    var first = y.data + y.offset * y.stride * bytes
    var truth = List[UInt64](unsafe_uninit_length=count)  # every word written by the convert below
    if (y.dtype & 256) != 0:
        # column-major: outputs x rows contiguous (the order of the cells does not change the type)
        member_convert(first, dtype, rows, Int(truth.unsafe_ptr()), wide, outputs, rows, False)
    else:
        member_convert(first, dtype, y.stride, Int(truth.unsafe_ptr()), wide, rows, outputs, False)
    var type_true = _outputs_target_type(Int(truth.unsafe_ptr()), true_int, count, "y_true",
                                         "float32" if dtype == MEMBER_F32 else "float64")
    _ = len(truth)
    var pred_dtype = labels[0].dtype  # every output of one fit holds the same kind (MEMBER_I64 or MEMBER_F64)
    var guess = List[UInt64](unsafe_uninit_length=count)  # every cell decoded below
    member_labels_decode_columns(labels, predicted, Int(guess.unsafe_ptr()), pred_dtype, rows, outputs, False,
                                 MEMBER_I32)
    var type_pred = _outputs_target_type(Int(guess.unsafe_ptr()), pred_dtype == MEMBER_I64, count, "y_pred", "float64")
    _ = len(guess)
    if type_true != type_pred:
        raise Error("ValueError: Classification metrics can't handle a mix of " + _target_type_name(type_true)
            + " and " + _target_type_name(type_pred) + " targets")
    if type_true != _TARGET_MULTILABEL:
        raise Error("ValueError: " + _target_type_name(type_true) + " is not supported")


# ---- A MULTILABEL INDICATOR y (lane w1047; scikit-learn's MLPClassifier, one logistic output a label)


def _indicator_words(y: MemberMatrix, est: String, mut words: List[UInt64]) raises -> Int:
    """The caller's numeric `y`, rows x columns in any label dtype and either layout, written once row-major into `words`
    (sized here) as int64, or float64 for a float dtype: the dtype written. TEXT and any other dtype are refused."""
    var dtype = y.dtype & _LAYOUT_MASK
    if dtype == MEMBER_LABELS_TEXT:
        # (scikit-learn types str labels of several columns as multiclass-multioutput, which its LabelBinarizer refuses)
        raise Error("ValueError: Multioutput target data is not supported with label binarization")
    if _label_code(dtype) < 0 and not member_keeps_label_dtype(dtype):
        raise Error("TypeError: mojolearn core: " + est + " takes a label indicator y as numbers or bools, not dtype "
            + String(dtype))
    var float_words = dtype == MEMBER_F32 or dtype == MEMBER_F64 or dtype == MEMBER_F16
    var wide = MEMBER_F64 if float_words else MEMBER_I64
    var first = _first(y)
    words = List[UInt64](unsafe_uninit_length=max(y.rows * y.cols, 1))  # every word written by the convert
    if (y.dtype & 256) != 0:
        # column-major: a columns x rows table read by rows, written back as rows x columns
        member_convert(first, dtype, y.rows, Int(words.unsafe_ptr()), wide, y.cols, y.rows, True)
    else:
        member_convert(first, dtype, y.stride, Int(words.unsafe_ptr()), wide, y.rows, y.cols, False)
    return wide


def member_labels_indicator(y: MemberMatrix, est: String, mut codes: List[Int32]) raises -> MemberLabels:
    """A multilabel classifier's FIT target (scikit-learn's LabelBinarizer of a y of several columns): `y` must be a label
    indicator (at most two distinct values in the whole matrix, whole numbers), else scikit-learn's refusal; `codes`
    (sized here) its rows x columns truth, row-major, 1 where the value is not 0. Answers classes_, the column indices
    0 .. columns-1. Once per fit; the scan and the two conversions run over the host's row tasks."""
    var words = List[UInt64]()
    var wide = _indicator_words(y, est, words)
    var count = y.rows * y.cols
    if _outputs_target_type(Int(words.unsafe_ptr()), wide == MEMBER_I64, count, "y",
                            "float32" if (y.dtype & _LAYOUT_MASK) == MEMBER_F32 else "float64") != _TARGET_MULTILABEL:
        raise Error("ValueError: Multioutput target data is not supported with label binarization")
    codes = List[Int32](unsafe_uninit_length=max(count, 1))  # every word written by the convert
    member_convert(Int(words.unsafe_ptr()), wide, y.cols, Int(codes.unsafe_ptr()), MEMBER_BOOL32, y.rows, y.cols, False)
    _ = len(words)  # read through its address above
    var columns = List[UInt64](capacity=y.cols)
    for c in range(y.cols):  # small-loop(the labels, once per fit)
        columns.append(UInt64(c))
    return MemberLabels(MEMBER_I64, columns^)


def member_labels_indicator_truth(y: MemberMatrix, rows: Int, outputs: Int, est: String,
                                  mut codes: List[Int32]) raises:
    """The y of a SCORE of a model fitted on a label indicator: rows x `outputs` whole numbers into `codes` (sized here),
    compared as values with the 0 / 1 prediction (`member_labels_subset_misses`). A y of another type is refused in
    scikit-learn's `_check_targets` words, one of another width too. Once per such score."""
    if (y.dtype & _LAYOUT_MASK) == MEMBER_LABELS_TEXT:
        raise Error("ValueError: Classification metrics can't handle a mix of "
            + (_target_type_name(_TARGET_MULTICLASS) if y.cols > 1 else String("multiclass"))
            + " and multilabel-indicator targets")
    var words = List[UInt64]()
    var wide = _indicator_words(y, est, words)
    var kind = _outputs_target_type(Int(words.unsafe_ptr()), wide == MEMBER_I64, y.rows * y.cols, "y_true",
                                    "float32" if (y.dtype & _LAYOUT_MASK) == MEMBER_F32 else "float64")
    if y.cols < 2:
        var one = String("continuous")
        if kind == _TARGET_MULTILABEL:
            one = String("binary")
        elif kind == _TARGET_MULTICLASS:
            one = String("multiclass")
        raise Error("ValueError: Classification metrics can't handle a mix of " + one
            + " and multilabel-indicator targets")
    if kind != _TARGET_MULTILABEL:
        raise Error("ValueError: Classification metrics can't handle a mix of " + _target_type_name(kind)
            + " and multilabel-indicator targets")
    if y.cols != outputs:
        raise Error("ValueError: inconsistent shapes: y has " + String(y.cols) + " labels, the model "
            + String(outputs))
    codes = List[Int32](unsafe_uninit_length=max(rows * outputs, 1))  # every word written by the convert
    member_convert(Int(words.unsafe_ptr()), wide, outputs, Int(codes.unsafe_ptr()), MEMBER_I32, rows, outputs, False)
    _ = len(words)  # read through its address above


def member_labels_subset_misses(codes: Int, predicted: Int, rows: Int, outputs: Int) -> List[Int32]:
    """A multi-output SCORE's rows (lane labels-2d): scikit-learn's accuracy of a multilabel indicator is the SUBSET
    accuracy, a row right only when every output is. `codes` (the y codes) and `predicted` are rows x outputs int32
    row-major; the answer is one word per row, 0 when the row is right and 1 when it is not, which the one accuracy
    (plain or weighted) then reads against a truth of zeros. Once per score; the rows split over the host's cores
    (each row its own word: no fold, so the split moves no bit)."""
    var missed = List[Int32](unsafe_uninit_length=max(rows, 1))  # every row's word is written below
    var dst = Int(missed.unsafe_ptr())
    var tasks = host_predict_task_count_work(rows, rows * outputs)
    var chunk = host_predict_chunk(rows, tasks)

    def _rows(t: Int) {imm codes, imm predicted, imm dst, imm rows, imm outputs, imm chunk}:
        var truth = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes)
        var guess = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=predicted)
        var written = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)
        var lo = t * chunk
        var hi = min(lo + chunk, rows)
        for r in range(lo, hi):  # native output marshaling: this task's rows
            var miss = Int32(0)
            for j in range(outputs):  # native output marshaling: one row's outputs
                if truth[unsafe_offset=r * outputs + j] != guess[unsafe_offset=r * outputs + j]:
                    miss = Int32(1)
            written[unsafe_offset=r] = miss

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    return missed^
