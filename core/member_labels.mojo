# SPDX-License-Identifier: Apache-2.0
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
  member_labels_put / _get / _drop      keep the classes of a fitted (family, state) in one process-wide slot
                                        (`MojolearnMemberLabelsV1`): put at a fit with labels, drop at a fit with
                                        codes and at free; the attribute `classes_` reads them by name
                                        (core/member_schema_run.mojo SCHEMA_ATTR_LABELS);
  member_labels_decode_rows             a predict's codes back to the labels, in the dtype and layout the caller
                                        names (core/member_host_door.mojo `_out_close`), split over the host's cores;
  member_labels_codes(labels, y, codes) a score's y labels to codes (a label the fit did not see is code -1, which
                                        no prediction equals: scikit-learn's accuracy counts it a miss).

Text labels (Python str, R factors and characters) stay the adapter's: it hands the core codes and keeps its own
level table (core cannot see a language's strings). The classes are kept WIDE, as the encoder writes them:
float64 for float32 / float64 labels, int64 for int32 / int64 labels (`MemberLabels.dtype`), so `classes_` has the
dtype numpy gives `np.unique` of the same y.

Cost: the encode is one pass of the encoder per FIT (the Python door's own cost for the same y); the table is
touched once per fit, once per free, and once per predict / score of a CLASSIFIER state only (the door checks the
capability mask first: a regressor, a scaler or a clusterer pays one bit test). Serial by nature except the
decode, which is split over row tasks.
"""
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.member_abi import MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.labels_native_api import LabelsPrepareRequest
from core.labels_native_host import LabelsHostKernels
from core.labels_prepare import labels_prepare_targets
from core.label_storage_impl import (
    label_float_target_refusal, LABELS_FLOAT_NONFINITE, LABELS_FLOAT_CONTINUOUS, LABELS_CONTINUOUS_WORDS,
)
from core.admitted_refusals import admitted_finite_wording
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_convert import member_fits, MEMBER_NARROW_TEXT

#: `call.classes` of a FIT (and of a SCORE) through core/member_host_door.mojo: y holds the caller's NUMERIC labels
#: (float32, float64, int32 or int64), which the core encodes (capi MOJOLEARN_CLASSES_LABELS mirrors it).
comptime MEMBER_CLASSES_LABELS = -1

comptime _LAYOUT_MASK = 255  # the dtype part of a view's dtype word (an adapter may or a layout flag above it)


struct MemberLabels(Copyable, Movable):
    """The sorted classes of one fit: `count` words, int64 values (`dtype` MEMBER_I64) or float64 bit patterns
    (`dtype` MEMBER_F64)."""
    var dtype: Int
    var words: List[UInt64]

    def __init__(out self, dtype: Int, var words: List[UInt64]):
        self.dtype = dtype
        self.words = words^

    def count(self) -> Int:
        return len(self.words)

    def address(self) -> Int:
        return Int(self.words.unsafe_ptr())


struct _LabelsRecord(Copyable, Movable):
    var family: Int
    var state: Int
    var labels: MemberLabels

    def __init__(out self, family: Int, state: Int, var labels: MemberLabels):
        self.family = family
        self.state = state
        self.labels = labels^


struct MemberLabelsTable(Defaultable, Movable):
    var lock: List[Int64]
    var records: List[_LabelsRecord]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.records = List[_LabelsRecord]()


comptime MEMBER_LABELS = SharedSlot[MemberLabelsTable, "MojolearnMemberLabelsV1", 1]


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


def member_labels_encode(y: MemberMatrix, est: String, mut codes: List[Int32]) raises -> MemberLabels:
    """The classes of the caller's numeric labels `y` and one int32 code per label into `codes` (sized here), in
    the Python door's words and order: no y, then the float target check (NaN / infinity, then a non-integral
    label), then the encoder (module note)."""
    if not y.given():
        raise Error(est + " requires y to be passed, but the target y is None.")
    var dtype = y.dtype & _LAYOUT_MASK
    var code = _label_code(dtype)
    if code < 0:
        raise Error("TypeError: mojolearn core: class labels of dtype " + String(dtype) + " are not numeric labels the "
            + "core encodes (float32, float64, int32, int64); hand the core class codes with their class count")
    var n = _vector(y, est)
    var address = _first(y)
    if code == 0 or code == 1:
        var shape: List[Int] = [n]
        var strides: List[Int] = [8 if code == 1 else 4]
        var refusal = label_float_target_refusal(address, code == 1, shape, strides)
        if refusal == LABELS_FLOAT_NONFINITE:
            raise Error(admitted_finite_wording(est, "y"))
        if refusal == LABELS_FLOAT_CONTINUOUS:
            raise Error(LABELS_CONTINUOUS_WORDS)
    codes = List[Int32](unsafe_uninit_length=n)  # the encoder writes every code: no fill pass
    var wide = List[UInt64](unsafe_uninit_length=n)  # it writes up to n classes (its unique fallback); k are read
    var request = LabelsPrepareRequest(address, Int(wide.unsafe_ptr()), Int(codes.unsafe_ptr()), 0, code, n, 0, 0)
    var k = labels_prepare_targets[LabelsHostKernels](request)
    if k < 1:
        raise Error("RuntimeError: mojolearn core: the label encoder returned " + String(k) + " classes")
    var classes = List[UInt64](capacity=k)
    for i in range(k):  # small-loop(the distinct classes, once per fit)
        classes.append(wide[i])
    _ = len(wide)  # written through its address above
    _ = len(codes)
    return MemberLabels(MEMBER_F64 if code < 2 else MEMBER_I64, classes^)


def member_labels_put(family: Int, state: Int, labels: MemberLabels) raises:
    """Keep `labels` as the classes of `family`'s fitted `state` (replacing any older ones). Once per fit."""
    var slot = MEMBER_LABELS.get_or_create_ptr()
    var record = _LabelsRecord(family, state, labels.copy())
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
    shared_slot_lock(word)
    for i in range(len(slot[].records)):  # small-loop(the live labelled states, once per fit)
        if slot[].records[i].state == state and slot[].records[i].family == family:
            _ = slot[].records.pop(i)
            break
    slot[].records.append(record^)
    shared_slot_unlock(word)


def member_labels_get(family: Int, state: Int) raises -> List[MemberLabels]:
    """The classes of `family`'s `state` (a list of one), or an empty list: a state fitted on codes, or unfitted."""
    var found = List[MemberLabels]()
    var slot = MEMBER_LABELS.get_or_create_ptr()
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
    shared_slot_lock(word)
    for i in range(len(slot[].records)):  # small-loop(the live labelled states, once per classifier call)
        if slot[].records[i].state == state and slot[].records[i].family == family:
            found.append(slot[].records[i].labels.copy())
            break
    shared_slot_unlock(word)
    return found^


def member_labels_drop(family: Int, state: Int):
    """Forget `family`'s `state` classes (a fit on codes, a free). Never raises."""
    try:
        var slot = MEMBER_LABELS.get_or_create_ptr()
        var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
        shared_slot_lock(word)
        for i in range(len(slot[].records)):  # small-loop(the live labelled states, once per fit / free)
            if slot[].records[i].state == state and slot[].records[i].family == family:
                _ = slot[].records.pop(i)
                break
        shared_slot_unlock(word)
    except:
        pass


def _decode[C: DType, D: DType, W: DType](codes: Int, classes: Int, count: Int, dst: Int, rows: Int, cols: Int,
                                          column_major: Bool) raises:
    """dst (dtype D, row- or column-major) <- the class (dtype C) of each code (dtype W: int32, or int64 from a member
    whose OUTPUTS says int64, LogisticRegression; lanes cfix-a / cfix-shared), over row tasks. An integer D that
    cannot hold one of the `count` classes (int64 labels into an int32, a float64 label into an int64 outside its
    range) is refused before any row is written, never wrapped (lane AUDIT-ADMIT): the test is on the classes,
    once per predict, not on the rows."""
    comptime if (D == DType.int32 and C != DType.int32) or (D == DType.int64 and C.is_floating_point()):
        var words = MutPointer[Scalar[C], MutUntrackedOrigin](unsafe_from_address=classes)
        for k in range(count):  # small-loop(the fit's classes, once per predict asking a narrower dtype)
            if not member_fits[C, D](words[k]):
                raise Error(MEMBER_NARROW_TEXT)
    var tasks = host_predict_task_count_work(rows, rows * cols)
    var chunk = host_predict_chunk(rows, tasks)

    def _rows(t: Int) {imm codes, imm classes, imm dst, imm rows, imm cols, imm column_major, imm chunk}:
        var cs = MutPointer[Scalar[W], MutUntrackedOrigin](unsafe_from_address=codes)
        var table = MutPointer[Scalar[C], MutUntrackedOrigin](unsafe_from_address=classes)
        var written = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=dst)
        var lo = t * chunk
        var hi = min(lo + chunk, rows)
        for r in range(lo, hi):  # native output marshaling: this task's rows
            for c in range(cols):  # native output marshaling: one code a cell
                var at = r + c * rows if column_major else r * cols + c
                written[at] = table[Int(cs[r * cols + c])].cast[D]()

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)


def _decode_rows[W: DType](labels: MemberLabels, codes: Int, dst: Int, dst_dtype: Int, rows: Int, cols: Int,
                           column_major: Bool) raises:
    """`member_labels_decode_rows` for codes of dtype W (int32 or int64)."""
    var table = labels.address()
    var count = labels.count()
    if labels.dtype == MEMBER_F64:
        if dst_dtype == MEMBER_F64:
            _decode[DType.float64, DType.float64, W](codes, table, count, dst, rows, cols, column_major)
        elif dst_dtype == MEMBER_F32:
            _decode[DType.float64, DType.float32, W](codes, table, count, dst, rows, cols, column_major)
        elif dst_dtype == MEMBER_I64:
            _decode[DType.float64, DType.int64, W](codes, table, count, dst, rows, cols, column_major)
        elif dst_dtype == MEMBER_I32:
            _decode[DType.float64, DType.int32, W](codes, table, count, dst, rows, cols, column_major)
        else:
            raise Error("TypeError: mojolearn core: labels are written as float32, float64, int32 or int64")
    else:
        if dst_dtype == MEMBER_I64:
            _decode[DType.int64, DType.int64, W](codes, table, count, dst, rows, cols, column_major)
        elif dst_dtype == MEMBER_F64:
            _decode[DType.int64, DType.float64, W](codes, table, count, dst, rows, cols, column_major)
        elif dst_dtype == MEMBER_I32:
            _decode[DType.int64, DType.int32, W](codes, table, count, dst, rows, cols, column_major)
        elif dst_dtype == MEMBER_F32:
            _decode[DType.int64, DType.float32, W](codes, table, count, dst, rows, cols, column_major)
        else:
            raise Error("TypeError: mojolearn core: labels are written as float32, float64, int32 or int64")
    _ = len(labels.words)  # read through `table` above


def member_labels_decode_rows(labels: MemberLabels, codes: Int, dst: Int, dst_dtype: Int, rows: Int, cols: Int,
                              column_major: Bool, codes_dtype: Int) raises:
    """The labels of `rows` x `cols` class codes of `codes_dtype` (int32; or int64, from a member whose OUTPUTS says
    int64: LogisticRegression, lanes cfix-a / cfix-shared) (a member's predict, row-major at `codes`) into the
    caller's `dst` of `dst_dtype` (float32, float64, int32 or int64; row- or column-major). Once per predict."""
    if rows <= 0 or cols <= 0:
        return
    if codes_dtype == MEMBER_I64:
        _decode_rows[DType.int64](labels, codes, dst, dst_dtype, rows, cols, column_major)
    else:
        _decode_rows[DType.int32](labels, codes, dst, dst_dtype, rows, cols, column_major)


def _code_at(table: Int, count: Int, int_classes: Bool, value: Float64, whole: Int64, is_int: Bool) -> Int32:
    """The code of one label (binary search over the `count` sorted classes at `table`: int64 values when
    `int_classes`, else float64), -1 when the fit did not see it (NaN included)."""
    var lo = 0
    var hi = count - 1
    while lo <= hi:  # small-loop(a binary search over the classes)
        var mid = (lo + hi) // 2
        var same: Bool
        var less: Bool
        if int_classes:
            var cls = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=table)[mid]
            if is_int:
                same = cls == whole
                less = cls < whole
            else:
                same = Float64(Int(cls)) == value
                less = Float64(Int(cls)) < value
        else:
            var cls = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=table)[mid]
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


def member_labels_codes(labels: MemberLabels, y: MemberMatrix, est: String, mut codes: List[Int32]) raises:
    """A score's y labels as codes into `codes` (sized here): a label the fit did not see is -1 (never equal to a
    predicted code). Once per score: a binary search per label, the labels split over row tasks."""
    var dtype = y.dtype & _LAYOUT_MASK
    if _label_code(dtype) < 0:
        raise Error("TypeError: mojolearn core: class labels of dtype " + String(dtype) + " are not numeric labels the "
            + "core encodes (float32, float64, int32, int64)")
    var n = _vector(y, est)
    var address = _first(y)
    codes = List[Int32](unsafe_uninit_length=n)  # every code is written below
    var dst = Int(codes.unsafe_ptr())
    var table = labels.address()
    var count = labels.count()
    var int_classes = labels.dtype == MEMBER_I64
    var tasks = host_predict_task_count_work(n, n * 8)
    var chunk = host_predict_chunk(n, tasks)

    def _rows(t: Int) {imm address, imm dtype, imm dst, imm table, imm count, imm int_classes, imm n, imm chunk}:
        var written = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):  # native input marshaling: this task's labels
            if dtype == MEMBER_F32:
                var v = Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)[i])
                written[i] = _code_at(table, count, int_classes, v, Int64(0), False)
            elif dtype == MEMBER_F64:
                var v = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)[i]
                written[i] = _code_at(table, count, int_classes, v, Int64(0), False)
            elif dtype == MEMBER_I32:
                var w = Int64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)[i])
                written[i] = _code_at(table, count, int_classes, 0.0, w, True)
            else:
                var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[i]
                written[i] = _code_at(table, count, int_classes, 0.0, w, True)

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    _ = len(labels.words)  # read through `table` above
    _ = len(codes)
