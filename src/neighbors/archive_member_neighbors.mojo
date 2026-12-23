# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
from core.native_archive_reader import (
    NativeArchivePlan, archive_i32, native_archive_radius_plan, native_archive_radius_index,
    native_archive_ivf_plan, native_archive_ann_plan,
)
from neighbors.native_archive_knn import native_archive_knn_plan  # lane split-seams-b (moved unchanged)
from core.native_archive_writer import (
    native_archive_knn_members, native_archive_ivf_members, native_archive_ann_members,
)
from core.native_archive_write import NativeArchiveMember, archive_string, archive_owned, archive_uint
from core.member_abi import MemberPlan, MemberMatrix, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_I32, MEMBER_I64, MEMBER_F64
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_INT
from core.archive_member_common import (
    ArchiveLoad, ArchiveBlock, archive_block, archive_view_member, archive_named_value, archive_word,
    archive_word_int, archive_is_fast, archive_fitted, archive_c_refusal, archive_c_ancestry, archive_saved_text,
    archive_block_of, archive_mode_of_plan, archive_value_int, archive_value_float, archive_value_text,
    archive_i64_vector, archive_enum_table, archive_value_none,
)
from core.archive_member_common import archive_classes_member, archive_load_classes  # w2-core-b: TEXT labels
from core.native_archive_fields import native_archive_field_index
# lane w709: metric_params in the k-NN file
from core.native_archive_reader import archive_exact, archive_f64
from core.native_archive_writer import archive_add_named, archive_f64_words
from neighbors.metric_params_schema import metric_params_saved, metric_params_loaded

#: w2-core-b: the class names of a k-NN classifier fitted on TEXT labels (a list of str beside the codes' table)
comptime _KNN_CLASS_NAMES = "class_names"


def archive_metric_params_save(mut admitted: List[NativeArchiveMember], record: MemberSchemaRecord):
    """metric_params in a k-NN or DBSCAN file (lane w709), an optional member <f8: a file without it (every one written
    without the parameter or before it) loads as None, so the format keeps its version. One length test per save."""
    var params = metric_params_saved(record.words)
    if len(params) > 0:
        archive_add_named(admitted, archive_f64_words(String("metric_params"), params))


def archive_metric_params_load(members: List[NativeArchiveDecoded], mut load: ArchiveLoad) raises:
    """`archive_metric_params_save`'s member put back; the completing import makes the metric's map from it."""
    if native_archive_field_index(members, "metric_params") < 0:
        return
    var at = archive_exact(members, "metric_params", "<f8")
    var saved = List[Float64]()
    for k in range(members[at].layout.count):  # small-loop(the metric's own values, once per load)
        saved.append(archive_f64(members[at], k))
    load.put(String("metric_params"), metric_params_loaded(saved))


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


def _fingerprint_refuse(record: MemberSchemaRecord) raises:
    """origin/main's save refusal of a model fitted on a fingerprint metric (python/mojolearn/neighbors.py:1205-1209,
    :1615-1619; lane parity-large-a, G07): the fit holds fingerprint words, which the format does not store. One read
    of the named metric, once per save."""
    var value = archive_named_value(record, String("metric"))
    if value.kind == SCHEMA_VALUE_TEXT and (value.text == "tanimoto" or value.text == "jaccard"
                                           or value.text == "minmax"):
        raise Error("ValueError: mojolearn: save does not store a model fitted on a fingerprint metric ('tanimoto', "
            + "'jaccard', 'minmax'); keep the fingerprints and call fit again")


#: the k-NN member's `n_classes_per_output_` block (cluster/neighbors_member.mojo NEIGHBORS_BLOCK_CLASSES_PER_OUTPUT:
#: int64 1 x outputs, each output's declared class count; written here as the number, as this file names the other
#: blocks, so the archive file does not import the member)
comptime _KNN_CLASSES_PER_OUTPUT = MEMBER_BLOCK_FAMILY + 24


def _saved_labels(record: MemberSchemaRecord, j: Int) raises -> List[Int]:
    """Output `j`'s class labels as the file's integers (the record's numeric labels; empty: a fit on codes), refused
    in the save's words for str or real labels. Once per output per save."""
    var labels = List[Int]()
    if len(record.labels) > j:
        ref kept = record.labels[j]
        if kept.is_text():
            raise Error("ValueError: mojolearn: save stores integer class labels; this model was fit on str labels")
        if kept.dtype != MEMBER_I64:
            raise Error("ValueError: mojolearn: save stores integer class labels; this model was fit on real "
                + "labels")
        var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=kept.address())
        for c in range(kept.count()):  # small-loop(the fit's classes)
            labels.append(Int(words[c]))
    return labels^


def archive_save_knn(plan: MemberPlan, record: MemberSchemaRecord, state: Int, kind: Int) raises -> List[NativeArchiveMember]:
    """`kind` 0 NearestNeighbors, 1 KNeighborsClassifier, 2 KNeighborsRegressor (the reader's numbering)."""
    # lane fix-classical: the fingerprint refusal first (a fitted fingerprint state refuses the walk's export in those
    # words, which `archive_fitted` hid behind "not fitted yet": smoke 2afcec3334, fingerprint-knn.minmax-regressor)
    _fingerprint_refuse(record)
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
        # the codes as the file's integer labels: the record's numeric labels (each output its own: lane labels-2d, a
        # multi-output fit keeps one table per output), else the codes themselves
        var codes = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=targets.data)
        var flat = List[Int](capacity=outputs * n)
        var counts = List[Int]()
        var classes = List[Int]()
        var per_output = len(record.labels) == outputs and outputs > 1
        # lane audit-roundtrip: a fit on CODES (no labels; the file is marked `class_codes` by
        # core/archive_member_common.mojo `archive_mark_class_codes`) writes each output's DECLARED codes 0 .. k-1, the
        # class count the fit was given (the state's fitted shape for one output, its n_classes_per_output_ block for
        # several), not only the codes present: a fit whose codes 0 and 2 appear and 1 does not saved [0, 2], which the
        # marked load refused (and an unmarked one read code 2 as code 1). The reader accepts such a table for a marked
        # file only (neighbors/native_archive_knn.mojo); the loaded state keeps k classes and predict_proba's k columns
        # (a zero column for the absent code), as the fitted one. A labelled fit's table is unchanged. Bits change: the
        # k-NN file of a codes fit with an absent code. Once per save: one export for several outputs
        var codes_fit = len(record.labels) == 0
        var declared = List[Int](length=outputs, fill=0)
        if codes_fit:
            if outputs > 1:
                var per = archive_block(plan, state, _KNN_CLASSES_PER_OUTPUT, est)
                if per.dtype == MEMBER_I64 and per.rows * per.cols >= outputs:
                    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=per.data)
                    for o in range(outputs):  # small-loop(the outputs' declared class counts)
                        declared[o] = Int(words[o])
            elif len(record.fitted_shape) == 3:
                declared[0] = record.fitted_shape[2]
        # w2-core-b (w2-adapters-b item 2; rust the_abi_6 "KNeighborsClassifier: text labels: save"): a ONE-output fit on
        # TEXT labels saves its targets as the class codes, its table the codes present (every class of a labelled fit
        # is present), and the class names beside them ("class_names", a list of str: the shared
        # core/archive_member_common.mojo `archive_classes_member`, the GP / SVM / linear / GBDT files' class table),
        # which the load restores as the text labels. A several-output text fit keeps the refusal. One compare per save
        var text_fit = outputs == 1 and len(record.labels) > 0 and record.labels[0].is_text()
        for o in range(outputs):  # driver-loop: over the classifier's outputs
            var labels = List[Int]() if text_fit else _saved_labels(record, o if per_output else 0)
            var top = 0
            for i in range(n):  # small-loop(the n targets of one output, once per save)
                top = max(top, Int(codes[o * targets.stride + i]))
            var present = List[Bool](length=top + 1, fill=False)
            for i in range(n):  # small-loop(the n targets of one output, once per save)
                var code = Int(codes[o * targets.stride + i])
                present[code] = True
                flat.append(labels[code] if len(labels) > code else code)
            var count = 0
            if codes_fit:
                # every declared code (at least every code present), in order
                for c in range(max(declared[o], top + 1)):  # small-loop(the output's declared class codes)
                    classes.append(c)
                    count += 1
                counts.append(count)
                continue
            for c in range(top + 1):  # small-loop(the output's class codes, in order)
                if present[c]:
                    classes.append(labels[c] if len(labels) > c else c)
                    count += 1
            counts.append(count)
        admitted.append(archive_i64_vector(String("class_counts"), counts))
        if text_fit:
            # (name order: "class_counts" < "class_names" < "classes")
            admitted.append(archive_classes_member(plan, record, state, String(_KNN_CLASS_NAMES)))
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
    # w520-s2: NearestNeighbors keeps its radius (radius_neighbors' default; RadiusNeighbors' file kept it before the
    # merge, plan P10); the k-NN estimators write none (-1). An int p or radius as its float (as the radius file did)
    var radius = -1.0
    if kind == 0:
        var r = archive_named_value(record, String("radius"))
        radius = r.number if r.kind != SCHEMA_VALUE_INT else Float64(r.integer)
    archive_metric_params_save(admitted, record)
    return native_archive_knn_members(admitted^, est, archive_is_fast(plan),
        p.number if p.kind != SCHEMA_VALUE_INT else Float64(p.integer), meta, radius)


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
    archive_metric_params_load(members, load)
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY, members[plan.blocks[0]], n, nf))
    if kind == 0:
        if len(plan.reals) > 1:
            load.put(String("radius"), archive_value_float(plan.reals[1]))  # w520-s2: NearestNeighbors' saved radius
        load.fitted_shape(nf, 1, 0)
        return load^
    load.put(String("weights"), archive_value_text(archive_saved_text(members, String("weights"))))
    ref y = members[plan.blocks[1]]
    if kind == 2:
        load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 1, y, outputs, n))
        load.fitted_shape(nf, outputs, 0)
        return load^
    if outputs != 1:
        # lane labels-2d: the core keeps one class table per output (MemberSchemaRecord.labels), so a several-output
        # file loads (it was refused here)
        return _load_knn_outputs(load^, plan, y, n, nf, outputs)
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
    var names_at = native_archive_field_index(members, String(_KNN_CLASS_NAMES))
    if names_at >= 0:
        # w2-core-b: a fit on TEXT labels (its saved targets the codes 0 .. count-1): the class names restored as the
        # text labels (the shared `archive_load_classes`, which refuses a table of another form or a short one)
        archive_load_classes(load, members[names_at])
        if load.labels_count != count:
            raise Error("ValueError: mojolearn: the model bytes hold " + String(load.labels_count)
                + " KNeighborsClassifier class names for " + String(count) + " saved classes")
    else:
        load.labels_i64(labels)
    load.fitted_shape(nf, 1, count)
    return load^


def _load_knn_outputs(var load: ArchiveLoad, plan: NativeArchivePlan, y: NativeArchiveDecoded, n: Int, nf: Int,
                      outputs: Int) raises -> ArchiveLoad:
    """A KNeighborsClassifier file of several outputs (lane labels-2d): the reader's per-output class counts
    (`plan.ints[6 .. 6 + outputs)`) and sorted labels after them (core/native_archive_knn.mojo, checked there against
    the targets), each output's saved targets (`y_cols` [outputs, n], element (o, i) at o * n + i in C order) as codes
    (their places in that output's labels), the outputs x n codes block, each output's class count for the completing
    import (`ArchiveLoad.class_counts`, the member's `call.class_counts`) and the labels output after output
    (`labels_i64` of them all, split by the counts at the restore). Once per load: one walk of the n x outputs targets,
    a binary search each."""
    var counts = List[Int](capacity=outputs)
    var labels = List[Int]()
    var at = 6 + outputs
    for o in range(outputs):  # driver-loop: over the saved outputs
        var count = plan.ints[6 + o]
        if count < 1 and n > 0:
            raise Error("ValueError: mojolearn: the model bytes hold " + String(n) + " KNeighborsClassifier targets "
                + "and no saved class for output " + String(o))
        counts.append(count)
        for c in range(count):  # small-loop(one output's saved classes)
            labels.append(plan.ints[at + c])
        at += count
    var codes = List[Int](capacity=outputs * n)
    var base = 0
    for o in range(outputs):  # driver-loop: over the saved outputs (their targets as codes)
        var count = counts[o]
        for i in range(n):  # small-loop(the n saved targets of one output, once per load)
            var label = archive_i32(y, o * n + i)
            var low = 0
            var high = count - 1
            while low < high:  # small-loop(a binary search over the output's sorted classes)
                var middle = (low + high) // 2
                if labels[base + middle] < label:
                    low = middle + 1
                else:
                    high = middle
            if labels[base + low] != label:
                raise Error("ValueError: mojolearn: the model bytes hold the KNeighborsClassifier target " + String(label)
                    + ", which the saved classes of output " + String(o) + " do not list")
            codes.append(low)
        base += count
    load.block(ArchiveBlock(MEMBER_BLOCK_FAMILY + 1, outputs, n, MEMBER_I32, _i32_bytes(codes)))
    load.classes = 0
    load.class_counts = counts^
    load.labels_i64(labels)
    load.fitted_shape(nf, outputs, 0)
    return load^


# ---------------------------------------------------------------- RadiusNeighbors files and IVFIndex (lane lack-b2)
# `mojolearn-radius-1` (RadiusNeighbors' file, read only since w520-s2 merged it into NearestNeighbors: block FAMILY
# the fitted points float32 n x features) and
# `mojolearn-ivf-flat-1` (IVFIndex's member form, cluster/ann_member_form.mojo: SCALARS [n_rows_, n_lists_, pq_dim_,
# pq_bits_, pq_len_, seed_, graph_degree_, metric_code_], FAMILY + ANN_BLOCK_CENTERS 0 / OFFSETS 1 / INDICES 2 / NORMS 8
# / LIST_DATA 13, its SAVE walk), through the ONE writer (core/native_archive_writer.mojo native_archive_radius_members,
# native_archive_ivf_members) and the ONE reader (core/native_archive_reader.mojo native_archive_radius_plan / _index,
# native_archive_ivf_plan), as the Python classes' saves (bindings/mojolearn/neighbors.py RadiusNeighbors.save,
# bindings/mojolearn/_ivf_impl.py's registered steps). Once per save or load.
comptime _IVF_CENTERS = MEMBER_BLOCK_FAMILY + 0
comptime _IVF_OFFSETS = MEMBER_BLOCK_FAMILY + 1
comptime _IVF_INDICES = MEMBER_BLOCK_FAMILY + 2
comptime _IVF_NORMS = MEMBER_BLOCK_FAMILY + 8
comptime _IVF_LIST_DATA = MEMBER_BLOCK_FAMILY + 13
comptime _ANN_SCALARS = 8
#: IVFIndex's metric codes (core/schema/neighbors.json spellings): 0 'sqeuclidean' (L2Expanded), 1 'euclidean'
def _ivf_metric_text(code: Int) -> String:
    return String("euclidean") if code == 1 else String("sqeuclidean")


def _int_param(record: MemberSchemaRecord, name: String) raises -> Int:
    """An int parameter as saved (the IVF save's `strict` int step: its TypeError words for any other value)."""
    var value = archive_named_value(record, name)
    if value.kind == SCHEMA_VALUE_INT:
        return Int(value.integer)
    raise Error("TypeError: mojolearn " + record.name + ": " + name + " must be an int, got "
        + (String("NoneType") if value.kind == SCHEMA_VALUE_NONE else String("float")))


# TOMBSTONE: RadiusNeighbors (merged into NearestNeighbors, plan P10: NearestNeighbors(radius=).radius_neighbors runs
# the same `_radius_csr` search) deleted 2026-12-20 by lane w520-s2; its save `archive_save_radius` and the writer
# core/native_archive_writer.mojo `native_archive_radius_members` are recoverable at 064887f131.
# Restore: experiments/removed/RadiusNeighbors.patch


def archive_load_radius(members: List[NativeArchiveDecoded]) raises -> ArchiveLoad:
    """A `mojolearn-radius-1` file (RadiusNeighbors' save before its merge into NearestNeighbors, plan P10) loads as a
    NearestNeighbors with the saved radius, p, metric and algorithm and the saved points, the kind-2 state whose
    radius_neighbors is the same search (n_neighbors and query_tile keep NearestNeighbors' defaults). Once per load."""
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_radius_plan(members, False, 0, archive_c_ancestry(members))
        native_archive_radius_index(members, plan)
    except error:
        raise Error(archive_c_refusal(String(error), members, _no_tables()))
    var load = ArchiveLoad(String("NearestNeighbors"))
    load.mode = archive_mode_of_plan(plan.flags)
    var nf = plan.ints[0]
    var n = plan.ints[1]
    load.put(String("radius"), archive_value_float(plan.reals[0]))
    load.put(String("p"), archive_value_float(plan.reals[1]))
    load.put(String("metric"), archive_value_text(archive_saved_text(members, String("metric"))))
    load.put(String("algorithm"), archive_value_text(archive_saved_text(members, String("algorithm"))))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY, members[plan.blocks[0]], n, nf))
    load.fitted_shape(nf, 1, 0)
    return load^


def archive_save_ivf(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """IVFIndex.save: center_norms, centers, list_data (exported from the resident index on first read), list_indices,
    list_offsets; meta [n_rows_, n_features_in_, n_lists_, metric_code_, n_probes, n_neighbors, kmeans_n_iters,
    random_state]."""
    archive_fitted(plan, state, String("RuntimeError: mojolearn IVFIndex: call fit before save"))
    var est = record.name.copy()
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    if not scalars.dense_host(MEMBER_F64) or scalars.rows * scalars.cols != _ANN_SCALARS:
        raise Error("RuntimeError: mojolearn core: an IVFIndex state's scalars are its eight fitted words")
    var s = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars.data)
    var n = Int(s[0])
    var lists = Int(s[1])
    var metric = Int(s[7])
    var centers = archive_block(plan, state, _IVF_CENTERS, est)
    var d = centers.cols
    var meta: List[Int] = [n, d, lists, metric, _int_param(record, String("n_probes")),
                           _int_param(record, String("n_neighbors")), _int_param(record, String("kmeans_n_iters")),
                           _int_param(record, String("random_state"))]
    var admitted = List[NativeArchiveMember]()
    admitted.append(archive_view_member(String("center_norms"), archive_block(plan, state, _IVF_NORMS, est), [lists]))
    admitted.append(archive_view_member(String("centers"), centers, [lists, d]))
    admitted.append(archive_view_member(String("list_data"), archive_block(plan, state, _IVF_LIST_DATA, est), [n, d]))
    admitted.append(archive_view_member(String("list_indices"), archive_block(plan, state, _IVF_INDICES, est), [n]))
    admitted.append(archive_view_member(String("list_offsets"), archive_block(plan, state, _IVF_OFFSETS, est),
                                        [lists + 1]))
    return native_archive_ivf_members(admitted^, est, archive_is_fast(plan), meta)


def archive_load_ivf(members: List[NativeArchiveDecoded]) raises -> ArchiveLoad:
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_ivf_plan(members, False, 0, archive_c_ancestry(members))
    except error:
        raise Error(archive_c_refusal(String(error), members, _no_tables()))
    var load = ArchiveLoad(archive_saved_text(members, String("estimator")))
    load.mode = archive_mode_of_plan(plan.flags)
    var n = plan.ints[0]
    var d = plan.ints[1]
    var lists = plan.ints[2]
    var metric = plan.ints[3]
    load.put(String("n_lists"), archive_value_int(lists))
    load.put(String("n_probes"), archive_value_int(plan.ints[4]))
    load.put(String("n_neighbors"), archive_value_int(plan.ints[5]))
    load.put(String("kmeans_n_iters"), archive_value_int(plan.ints[6]))
    load.put(String("random_state"), archive_value_int(plan.ints[7]))
    load.put(String("metric"), archive_value_text(_ivf_metric_text(metric)))
    # SCALARS as the member's fit writes them (`_scalars`): n, n_lists, no PQ words, the seed, no graph, the metric
    var words: List[Float64] = [Float64(n), Float64(lists), 0.0, 0.0, 0.0, Float64(plan.ints[7]), 0.0, Float64(metric)]
    var bytes = List[UInt8](length=8 * _ANN_SCALARS, fill=UInt8(0))
    for k in range(_ANN_SCALARS):  # small-loop(the eight scalar words)
        archive_put_f64(bytes, k, words[k])
    load.block(ArchiveBlock(MEMBER_BLOCK_SCALARS, 1, _ANN_SCALARS, MEMBER_F64, bytes^))
    load.block(archive_block_of(_IVF_CENTERS, members[plan.blocks[0]], lists, d))
    load.block(archive_block_of(_IVF_NORMS, members[plan.blocks[1]], 1, lists))
    load.block(archive_block_of(_IVF_OFFSETS, members[plan.blocks[2]], 1, lists + 1))
    load.block(archive_block_of(_IVF_INDICES, members[plan.blocks[3]], 1, n))
    load.block(archive_block_of(_IVF_LIST_DATA, members[plan.blocks[4]], n, d))
    load.fitted_shape(d, 1, 0)
    return load^


def archive_put_f64(mut bytes: List[UInt8], index: Int, value: Float64):
    """Float64 word `index` of an owned little-endian block (the scalars an import reads)."""
    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))[index] = value


# ---------------------------------------------------------------- the four ANN index kinds (lane lack-b2)
# IVFPQIndex `mojolearn-ivf-pq-1`, CagraIndex `mojolearn-cagra-2`, IVFSQIndex `mojolearn-ivf-sq-1`, IVFRaBitQIndex
# `mojolearn-ivf-rabitq-1`: each class's save tables (bindings/mojolearn/_ann_*.py `_SAVE_FORMAT`, `_SAVE_PARAMS`,
# `_SAVE_FITTED`, `_SAVE_ARRAYS`) as data here, over the member form's blocks (cluster/ann_member_form.mojo ANN_BLOCK_*,
# its SAVE walk and `ann_member_import`), the ONE writer (`native_archive_ann_members`: the arrays named without their
# trailing underscore, in name order) and the ONE reader (`native_archive_ann_plan`: params, then the fitted sizes,
# then the arrays in table order).
comptime _ANN_BLOCK_CENTERS = 0
comptime _ANN_BLOCK_OFFSETS = 1
comptime _ANN_BLOCK_INDICES = 2
comptime _ANN_BLOCK_CODEBOOKS = 3
comptime _ANN_BLOCK_CODES = 4
comptime _ANN_BLOCK_VMIN = 6
comptime _ANN_BLOCK_DELTA = 7
comptime _ANN_BLOCK_NORMS = 8
comptime _ANN_BLOCK_IPS = 9
comptime _ANN_BLOCK_DATASET = 10
comptime _ANN_BLOCK_GRAPH = 11


struct AnnSaveTable(Movable):
    """One ANN class's save tables: its format tag, its saved parameters, its saved fitted sizes (the SCALARS word
    each comes from: 0 n_rows_, 1 n_lists_, 2 pq_dim_, 3 pq_bits_, 4 pq_len_, 5 seed_, 6 graph_degree_; -1
    n_features_in_), its arrays (names without the trailing underscore, dtypes, member block offsets)."""
    var tag: String
    var params: List[String]
    var fitted: List[Int]
    var arrays: List[String]
    var dtypes: List[String]
    var blocks: List[Int]

    def __init__(out self, var tag: String, var params: List[String], var fitted: List[Int], var arrays: List[String],
                 var dtypes: List[String], var blocks: List[Int]):
        self.tag = tag^
        self.params = params^
        self.fitted = fitted^
        self.arrays = arrays^
        self.dtypes = dtypes^
        self.blocks = blocks^


def archive_ann_table(name: String) raises -> AnnSaveTable:
    """The save tables of ANN class `name` (module section note), refused for any other class."""
    if name == "IVFPQIndex":
        return AnnSaveTable(String("mojolearn-ivf-pq-1"),
            ["n_lists", "n_probes", "pq_dim", "pq_bits", "n_neighbors", "kmeans_n_iters", "pq_kmeans_n_iters",
             "random_state"],
            [-1, 0, 1, 2, 3, 4],
            ["centers", "list_offsets", "list_indices", "codebooks", "codes"], ["<f4", "<i4", "<i4", "<f4", "<i4"],
            [_ANN_BLOCK_CENTERS, _ANN_BLOCK_OFFSETS, _ANN_BLOCK_INDICES, _ANN_BLOCK_CODEBOOKS, _ANN_BLOCK_CODES])
    if name == "CagraIndex":
        return AnnSaveTable(String("mojolearn-cagra-2"),
            ["graph_degree", "intermediate_graph_degree", "n_neighbors", "itopk_size", "search_width",
             "max_iterations", "n_seeds", "random_state"],
            [-1, 0, 6], ["dataset", "graph"], ["<f4", "<i4"], [_ANN_BLOCK_DATASET, _ANN_BLOCK_GRAPH])
    if name == "IVFSQIndex":
        return AnnSaveTable(String("mojolearn-ivf-sq-1"),
            ["n_lists", "n_probes", "n_neighbors", "kmeans_n_iters", "random_state"], [-1, 0, 1],
            ["centers", "list_offsets", "list_indices", "sq_vmin", "sq_delta", "codes"],
            ["<f4", "<i4", "<i4", "<f4", "<f4", "<i4"],
            [_ANN_BLOCK_CENTERS, _ANN_BLOCK_OFFSETS, _ANN_BLOCK_INDICES, _ANN_BLOCK_VMIN, _ANN_BLOCK_DELTA,
             _ANN_BLOCK_CODES])
    if name == "IVFRaBitQIndex":
        return AnnSaveTable(String("mojolearn-ivf-rabitq-1"),
            ["n_lists", "n_probes", "n_neighbors", "kmeans_n_iters", "random_state"], [-1, 0, 1, 5],
            ["centers", "list_offsets", "list_indices", "codes", "norms", "ip_factors"],
            ["<f4", "<i4", "<i4", "<i4", "<f4", "<f4"],
            [_ANN_BLOCK_CENTERS, _ANN_BLOCK_OFFSETS, _ANN_BLOCK_INDICES, _ANN_BLOCK_CODES, _ANN_BLOCK_NORMS,
             _ANN_BLOCK_IPS])
    raise Error("RuntimeError: mojolearn core: " + name + " is not an ANN index class")


def _ann_order(names: List[String]) -> List[Int]:
    """The arrays' indices in name order (the writer's admitted order), a handful: insertion sort."""
    var order = List[Int](capacity=len(names))
    for i in range(len(names)):  # small-loop(a class's few saved arrays)
        var at = len(order)
        order.append(i)
        while at > 0 and names[order[at - 1]] > names[i]:  # small-loop(the insertion)
            order[at] = order[at - 1]
            at -= 1
        order[at] = i
    return order^


def _ann_param(record: MemberSchemaRecord, name: String) raises -> Int:
    """An ANN index's saved parameter (`_int_param`), but random_state=None (the default: a fixed seed, AGENTS.md
    "Unseeded calls") saved as -1, which no fit can have kept (a negative seed is refused at the search); the load
    publishes -1 as None. lane fix-classical (smoke 2afcec3334: "CagraIndex: random_state must be an int, got
    NoneType": a default CagraIndex could not be saved). Once per saved parameter."""
    if name == "random_state" and archive_named_value(record, name).kind == SCHEMA_VALUE_NONE:
        return -1
    return _int_param(record, name)


def archive_save_ann(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """An ANN index's save (module section note): params (each an int as given), fitted (from the state's SCALARS
    and n_features_in_), the arrays as the member holds them (IVF-PQ's codes exported from the device index on first
    read, the member's own rule)."""
    var est = record.name.copy()
    archive_fitted(plan, state, String("RuntimeError: mojolearn " + est + ": call fit before save"))
    var table = archive_ann_table(est)
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    if not scalars.dense_host(MEMBER_F64) or scalars.rows * scalars.cols != _ANN_SCALARS:
        raise Error("RuntimeError: mojolearn core: an " + est + " state's scalars are its eight fitted words")
    var s = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars.data)
    var views = List[MemberMatrix]()
    for i in range(len(table.blocks)):  # small-loop(a class's few saved arrays)
        views.append(archive_block(plan, state, MEMBER_BLOCK_FAMILY + table.blocks[i], est))
    var d = views[0].cols  # centers (lists x d) or dataset (n x d)
    var params = List[Int]()
    for i in range(len(table.params)):  # small-loop(a class's saved parameters)
        params.append(_ann_param(record, table.params[i]))
    var fitted = List[Int]()
    for i in range(len(table.fitted)):  # small-loop(a class's saved fitted sizes)
        fitted.append(d if table.fitted[i] < 0 else Int(s[table.fitted[i]]))
    var admitted = List[NativeArchiveMember]()
    var order = _ann_order(table.arrays)
    for k in range(len(order)):  # small-loop(a class's few saved arrays, in name order)
        var i = order[k]
        ref v = views[i]
        # each array at its Python attribute's shape (bindings/mojolearn/_ann_*.py: Python's save writes the arrays
        # "exactly as fit left them" and its load keeps the file's shape): lane audit-lack, settling lane lack-b2's
        # doubt. Before, a view of more than one row was written 2-D and any other 1-D, so codebooks_ (pq_dim, 2**pq_bits,
        # pq_len_) went 2-D and a one-list centers_ (1, d) went 1-D. The member form holds the 2-D arrays as rows x
        # cols, the vectors as 1 x n and codebooks_ as (pq_dim * 2**pq_bits) x pq_len_ (cluster/ann_member_form.mojo)
        var shape = List[Int]()
        var block = table.blocks[i]
        if block == _ANN_BLOCK_CODEBOOKS:
            var pq_dim = Int(s[2])
            if pq_dim < 1 or v.rows % pq_dim != 0:
                raise Error("RuntimeError: mojolearn core: an " + est + " state's codebooks are not pq_dim_ blocks")
            shape.append(pq_dim)
            shape.append(v.rows // pq_dim)
            shape.append(v.cols)
        elif (block == _ANN_BLOCK_CENTERS or block == _ANN_BLOCK_CODES or block == _ANN_BLOCK_DATASET
                or block == _ANN_BLOCK_GRAPH):
            shape.append(v.rows)
            shape.append(v.cols)
        else:
            shape.append(v.rows * v.cols)
        admitted.append(archive_view_member(table.arrays[i].copy(), v, shape^))
    return native_archive_ann_members(admitted^, table.tag, est, archive_is_fast(plan), params, fitted)


def archive_load_ann(members: List[NativeArchiveDecoded], saved: String) raises -> ArchiveLoad:
    """An ANN index's load (module section note): the saved parameters by name, the SCALARS as the member's fit
    writes them (n_rows_, n_lists_, pq_dim_, pq_bits_, pq_len_, seed_, graph_degree_, metric 0), the arrays as import
    blocks (centers lists x d and the dataset n x d give the width; the others as their element count)."""
    var table = archive_ann_table(saved)
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_ann_plan(members, False, 0, archive_c_ancestry(members), saved, len(table.params),
                                       len(table.fitted), table.arrays, table.dtypes)
    except error:
        raise Error(archive_c_refusal(String(error), members, _no_tables()))
    var load = ArchiveLoad(archive_saved_text(members, String("estimator")))
    load.mode = archive_mode_of_plan(plan.flags)
    var p = len(table.params)
    for i in range(p):  # small-loop(a class's saved parameters)
        if table.params[i] == "random_state" and plan.ints[i] < 0:
            # random_state=None, saved as -1 (`_ann_param`): published as None again
            load.put(table.params[i].copy(), archive_value_none())
            continue
        load.put(table.params[i].copy(), archive_value_int(plan.ints[i]))
    var words = List[Float64](length=_ANN_SCALARS, fill=0.0)
    var d = 0
    for i in range(len(table.fitted)):  # small-loop(a class's saved fitted sizes)
        if table.fitted[i] < 0:
            d = plan.ints[p + i]
        else:
            words[table.fitted[i]] = Float64(plan.ints[p + i])
    var n = Int(words[0])
    var bytes = List[UInt8](length=8 * _ANN_SCALARS, fill=UInt8(0))
    for k in range(_ANN_SCALARS):  # small-loop(the eight scalar words)
        archive_put_f64(bytes, k, words[k])
    load.block(ArchiveBlock(MEMBER_BLOCK_SCALARS, 1, _ANN_SCALARS, MEMBER_F64, bytes^))
    for i in range(len(table.blocks)):  # small-loop(a class's few saved arrays, in table order)
        ref member = members[plan.blocks[i]]
        var count = member.layout.count
        var wide = table.blocks[i] == _ANN_BLOCK_CENTERS or table.blocks[i] == _ANN_BLOCK_DATASET
        var rows = count // d if (wide and d > 0) else 1
        var cols = d if (wide and d > 0) else count
        load.block(archive_block_of(MEMBER_BLOCK_FAMILY + table.blocks[i], member, rows, cols))
    load.fitted_shape(d, 1, 0)
    _ = n
    return load^
