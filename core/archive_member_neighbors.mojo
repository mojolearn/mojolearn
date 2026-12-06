# SPDX-License-Identifier: Apache-2.0
"""THE MODEL FILES OF THE K-NEIGHBORS MEMBERS (lane P3-S1 SAVE-LOAD; docs/plans/C_LIBRARY_PASS3_SPEC.md section 6):
`mojolearn-knn-1` (NearestNeighbors, KNeighborsClassifier, KNeighborsRegressor): SAVE through the ONE writer
(core/native_archive_writer.mojo `native_archive_knn_members`), LOAD through the ONE reader
(core/native_archive_reader.mojo `native_archive_knn_plan`) into core/archive_member_common.mojo `ArchiveLoad`.

The member (core/neighbors_member.mojo): NEW words [0] kind (0 classifier, 1 regressor, 2 NearestNeighbors), [1]
n_neighbors, [2] metric code, [3] Minkowski's p, [4] weights, [5] query_tile; blocks FAMILY the points float32 n x
features, FAMILY + 1 the targets outputs x n (the classifier's int32 class CODES, the regressor's float32 values).
The file keeps a classifier's targets as its integer LABELS (`y_cols` <i4) with the sorted labels per output
(`classes` <i8, `class_counts`); the codes are the labels' places in that order.

Once per save or load; the code <-> label maps walk the n targets once (a save or load, never a call).
"""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import NativeArchivePlan, native_archive_knn_plan, archive_i32
from core.native_archive_writer import native_archive_knn_members
from core.native_archive_write import NativeArchiveMember, archive_string, archive_owned, archive_uint
from core.member_abi import MemberPlan, MemberMatrix, MEMBER_BLOCK_FAMILY, MEMBER_I32, MEMBER_I64, MEMBER_F64
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_INT
from core.archive_member_common import (
    ArchiveLoad, ArchiveBlock, archive_block, archive_view_member, archive_named_value, archive_word,
    archive_word_int, archive_is_fast, archive_fitted, archive_c_refusal, archive_c_ancestry, archive_saved_text,
    archive_block_of, archive_mode_of_plan, archive_value_int, archive_value_float, archive_value_text,
    archive_i64_vector, archive_enum_table,
)


def _no_tables() -> List[List[String]]:
    return List[List[String]]()


def _text(record: MemberSchemaRecord, name: String, none_text: String) raises -> String:
    """A text parameter as given; None as `none_text` (weights=None saves 'uniform'); an int code by its spelling."""
    var value = archive_named_value(record, name)
    if value.kind == SCHEMA_VALUE_TEXT:
        return value.text.copy()
    if value.kind == SCHEMA_VALUE_NONE and none_text.byte_length() > 0:
        return none_text.copy()
    if value.kind == SCHEMA_VALUE_INT:
        var names = List[String]()
        var codes = List[Int]()
        archive_enum_table(record.index, name, names, codes)
        for k in range(len(names)):  # small-loop(a fixed name table)
            if codes[k] == Int(value.integer):
                return names[k].copy()
    raise Error("ValueError: mojolearn " + record.name + ".save: " + name + " holds a value whose saved text the "
        + "format does not give")


def _i32_bytes(values: List[Int]) -> List[UInt8]:
    var bytes = List[UInt8](capacity=4 * len(values))
    for i in range(len(values)):  # small-loop(the n targets, once per save)
        archive_uint(bytes, UInt64(UInt32(Int32(values[i]))), 4)
    return bytes^


def archive_save_knn(plan: MemberPlan, record: MemberSchemaRecord, state: Int, kind: Int) raises -> List[NativeArchiveMember]:
    """`kind` 0 NearestNeighbors, 1 KNeighborsClassifier, 2 KNeighborsRegressor (the reader's numbering)."""
    archive_fitted(plan, state, String("RuntimeError: this estimator is not fitted yet"))
    var est = record.name.copy()
    var points = archive_block(plan, state, MEMBER_BLOCK_FAMILY, est)
    var n = points.rows
    var nf = points.cols
    var admitted = List[NativeArchiveMember]()
    admitted.append(archive_string(String("algorithm"), _text(record, String("algorithm"), String(""))))
    var outputs = 1
    var targets = MemberMatrix()
    if kind != 0:
        targets = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 1, est)
        outputs = targets.rows if targets.rows > 0 else 1
    if kind == 1:
        # the codes as the file's integer labels: the record's numeric labels (one output), else the codes themselves
        var labels = List[Int]()
        if len(record.labels) > 0:
            ref kept = record.labels[0]
            if kept.is_text():
                raise Error("ValueError: mojolearn: save stores integer class labels; this model was fit on str labels")
            if kept.dtype != MEMBER_I64:
                raise Error("ValueError: mojolearn: save stores integer class labels; this model was fit on real "
                    + "labels")
            var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=kept.address())
            for c in range(kept.count()):  # small-loop(the fit's classes)
                labels.append(Int(words[c]))
        var codes = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=targets.data)
        var flat = List[Int](capacity=outputs * n)
        var counts = List[Int]()
        var classes = List[Int]()
        for o in range(outputs):  # driver-loop: over the classifier's outputs
            var top = 0
            for i in range(n):  # small-loop(the n targets of one output, once per save)
                top = max(top, Int(codes[o * targets.stride + i]))
            var present = List[Bool](length=top + 1, fill=False)
            for i in range(n):  # small-loop(the n targets of one output, once per save)
                var code = Int(codes[o * targets.stride + i])
                present[code] = True
                flat.append(labels[code] if len(labels) > code else code)
            var count = 0
            for c in range(top + 1):  # small-loop(the output's class codes, in order)
                if present[c]:
                    classes.append(labels[c] if len(labels) > c else c)
                    count += 1
            counts.append(count)
        admitted.append(archive_i64_vector(String("class_counts"), counts))
        admitted.append(archive_i64_vector(String("classes"), classes))
        admitted.append(archive_view_member(String("index"), points, [n, nf]))
        admitted.append(archive_string(String("metric"), _text(record, String("metric"), String(""))))
        admitted.append(archive_string(String("weights"), _text(record, String("weights"), String("uniform"))))
        admitted.append(archive_owned(String("y_cols"), String("<i4"), [outputs, n], 4, _i32_bytes(flat)))
    else:
        admitted.append(archive_view_member(String("index"), points, [n, nf]))
        admitted.append(archive_string(String("metric"), _text(record, String("metric"), String(""))))
        if kind == 2:
            admitted.append(archive_string(String("weights"), _text(record, String("weights"), String("uniform"))))
            admitted.append(archive_view_member(String("y_cols"), targets, [outputs, n]))
    var p = archive_named_value(record, String("p"))
    var meta: List[Int] = [nf, n, archive_word_int(record, 1), archive_word_int(record, 5), 1 if outputs > 1 else 0,
                           outputs]
    return native_archive_knn_members(admitted^, est, archive_is_fast(plan), p.number, meta)


def archive_load_knn(members: List[NativeArchiveDecoded], kind: Int) raises -> ArchiveLoad:
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_knn_plan(members, False, 0, kind, archive_c_ancestry(members))
    except error:
        raise Error(archive_c_refusal(String(error), members, _no_tables()))
    var load = ArchiveLoad(archive_saved_text(members, String("estimator")))
    load.mode = archive_mode_of_plan(plan.flags)
    var nf = plan.ints[0]
    var n = plan.ints[1]
    var outputs = plan.ints[5]
    load.put(String("n_neighbors"), archive_value_int(plan.ints[2]))
    load.put(String("query_tile"), archive_value_int(plan.ints[3]))
    load.put(String("metric"), archive_value_text(archive_saved_text(members, String("metric"))))
    load.put(String("algorithm"), archive_value_text(archive_saved_text(members, String("algorithm"))))
    load.put(String("p"), archive_value_float(plan.reals[0]))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY, members[plan.blocks[0]], n, nf))
    if kind == 0:
        load.fitted_shape(nf, 1, 0)
        return load^
    load.put(String("weights"), archive_value_text(archive_saved_text(members, String("weights"))))
    ref y = members[plan.blocks[1]]
    if kind == 2:
        load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 1, y, outputs, n))
        load.fitted_shape(nf, outputs, 0)
        return load^
    if outputs != 1:
        raise Error("NotImplementedError: mojolearn core C API: a KNeighborsClassifier saved with " + String(outputs)
            + " outputs does not load through the C library yet: the core keeps one output's class labels for a "
            + "state (MemberSchemaRecord.labels), and a several-output state takes class codes only")
    var count = plan.ints[6]
    var labels = List[Int]()
    for c in range(count):  # small-loop(the saved classes)
        labels.append(plan.ints[7 + c])
    # the labels as codes (their places in the sorted labels), one walk of the n targets
    # UNTRUSTED (lane AUDIT-P3-S1): a file whose targets name a label its class table does not list (or a table of
    # no class) is refused in words; the search found a place for every value before, so such a target silently
    # became the neighbouring class's code
    if count < 1 and n > 0:
        raise Error("ValueError: mojolearn: the model bytes hold " + String(n) + " KNeighborsClassifier targets "
            + "and no saved class")
    var codes = List[Int](capacity=n)
    for i in range(n):  # small-loop(the n saved targets, once per load)
        var label = archive_i32(y, i)
        var low = 0
        var high = count - 1
        while low < high:  # small-loop(a binary search over the sorted classes)
            var middle = (low + high) // 2
            if labels[middle] < label:
                low = middle + 1
            else:
                high = middle
        if labels[low] != label:
            raise Error("ValueError: mojolearn: the model bytes hold the KNeighborsClassifier target " + String(label)
                + ", which the saved classes do not list")
        codes.append(low)
    load.block(ArchiveBlock(MEMBER_BLOCK_FAMILY + 1, 1, n, MEMBER_I32, _i32_bytes(codes)))
    load.classes = count
    load.labels_i64(labels)
    load.fitted_shape(nf, 1, count)
    return load^
