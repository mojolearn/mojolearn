# SPDX-License-Identifier: Apache-2.0
"""THE MODEL FILES OF THE CLUSTERING MEMBERS (lane P3-S1 SAVE-LOAD; docs/plans/C_LIBRARY_PASS3_SPEC.md section 6):
per format, SAVE (a fitted state -> the writer's typed words and members: core/native_archive_writer.mojo
`native_archive_<format>_members`, the body Python's save calls) and LOAD (the reader's plan:
core/native_archive_reader.mojo `native_archive_<format>_plan`, the body Python's load calls -> the named values,
the blocks to import, the fitted shape: core/archive_member_common.mojo `ArchiveLoad`). One format, one reader, one
writer: a file either side writes, the other reads.

Formats here: mojolearn-kmeans-1 (KMeans).

Each save reads the state's exported blocks in place and its NEW words (core/member_schema_state.mojo `words`),
each load the reader's plan; nothing per row. Once per save or load.
"""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import native_archive_kmeans_plan, NativeArchivePlan, ARCHIVE_KMEANS_CENTERS, ARCHIVE_KMEANS_LABELS
from core.native_archive_writer import native_archive_kmeans_members
from core.native_archive_write import NativeArchiveMember, archive_string
from core.member_abi import MemberPlan, MemberMatrix, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_F32, MEMBER_I32
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SCHEMA_VALUE_TEXT, SCHEMA_VALUE_INT, SCHEMA_VALUE_ARRAY
from core.archive_member_common import (
    ArchiveLoad, ArchiveBlock, archive_block, archive_view_member, archive_named_value, archive_word,
    archive_word_int, archive_word_bits, archive_is_fast, archive_f64_at, archive_fitted, archive_enum_table,
    archive_c_refusal, archive_c_ancestry, archive_saved_text, archive_block_of, archive_block_f64,
    archive_mode_of_plan, archive_value_int, archive_value_float, archive_value_text,
)


# ---- KMeans (`mojolearn-kmeans-1`; bindings/mojolearn/cluster.py `_native_archive_bridge.register(KMeans, ...)`) ----
#
# The member (core/kmeans_member.mojo): NEW words [0] n_clusters, [1] init code, [2] n_init, [3] max_iter, [4] tol,
# [5] random_state's int64 bits, [6] metric code, [7] oversampling_factor; blocks FAMILY centers float32 k x d,
# SCALARS float64 [inertia, n_iter, sum_scale, weight_scale], FAMILY + 1 labels int32 1 x n.
# The file: centers <f4 (k, d), init / metric texts, labels <i4 (n,), meta <i8 [k, d, n, n_iter_, metric code, init
# code, max_iter, n_init, random_state], reals <f8 [inertia_, sum_scale_, weight_scale_, tol, oversampling_factor].

comptime _KMEANS_LABELS = MEMBER_BLOCK_FAMILY + 1
comptime _KMEANS_INIT_SAVED: StaticString = "k-means++,random,array"   # cluster.py _INIT_SAVED by code
comptime _KMEANS_METRIC_SAVED: StaticString = "euclidean,l2_sqrt_expanded"  # cluster.py _METRIC_SAVED by code


def _saved_names(table: StaticString) -> List[String]:
    var names = List[String]()
    var parts = String(table).split(",")
    for i in range(len(parts)):  # small-loop(a fixed name table)
        names.append(String(parts[i]))
    return names^


def _kmeans_text(record: MemberSchemaRecord, name: String, codes: List[String], array_name: String) raises -> String:
    """KMeans' saved metric / init text (the save schema's `choice` step): the str given as given, an int code by its
    saved name; an init given as an array is 'array' (the step's fallback)."""
    var value = archive_named_value(record, name)
    if value.kind == SCHEMA_VALUE_TEXT:
        return value.text.copy()
    if value.kind == SCHEMA_VALUE_ARRAY and array_name.byte_length() > 0:
        return array_name.copy()
    if value.kind == SCHEMA_VALUE_INT and Int(value.integer) >= 0 and Int(value.integer) < len(codes):
        return codes[Int(value.integer)].copy()
    if value.kind == SCHEMA_VALUE_INT:
        raise Error("ValueError: mojolearn KMeans.save: " + name + " code " + String(Int(value.integer))
            + " is not one of " + String(len(codes)) + " saved codes")
    raise Error("ValueError: mojolearn KMeans.save: " + name + " holds a value whose saved name the format does "
        + "not give")


def archive_save_kmeans(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """KMeans.save's members (the writer's order and words) from a fitted C state."""
    archive_fitted(plan, state, String("RuntimeError: this estimator is not fitted yet"))
    var est = record.name.copy()
    var metric = _kmeans_text(record, String("metric"), _saved_names(_KMEANS_METRIC_SAVED), String(""))
    var init = _kmeans_text(record, String("init"), _saved_names(_KMEANS_INIT_SAVED), String("array"))
    var centers = archive_block(plan, state, MEMBER_BLOCK_FAMILY, est)
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var labels = archive_block(plan, state, _KMEANS_LABELS, est)
    var n = labels.rows * labels.cols if labels.given() else 0
    var admitted = List[NativeArchiveMember]()
    admitted.append(archive_view_member(String("centers"), centers, [centers.rows, centers.cols]))
    admitted.append(archive_string(String("init"), init))
    admitted.append(archive_view_member(String("labels"), labels, [n]))
    admitted.append(archive_string(String("metric"), metric))
    var meta: List[Int] = [
        centers.rows, centers.cols, n, Int(archive_f64_at(scalars, 1, est)), archive_word_int(record, 6),
        archive_word_int(record, 1), archive_word_int(record, 3), archive_word_int(record, 2),
        archive_word_bits(record, 5),
    ]
    var reals: List[Float64] = [
        archive_f64_at(scalars, 0, est), archive_f64_at(scalars, 2, est), archive_f64_at(scalars, 3, est),
        archive_word(record, 4), archive_word(record, 7),
    ]
    return native_archive_kmeans_members(admitted^, est, archive_is_fast(plan), meta, reals)


def archive_load_kmeans(members: List[NativeArchiveDecoded], index: Int) raises -> ArchiveLoad:
    """KMeans.load through C: the reader's checks in their order (its refusals' marks filled for a C caller), then
    the state's named values (KMeans.load sets n_clusters, init, n_init, max_iter, tol, random_state, metric,
    oversampling_factor, bindings/host_archive_native_door.mojo `host_archive_kmeans`) and blocks."""
    var metric_names = List[String]()
    var metric_codes = List[Int]()
    archive_enum_table(index, String("metric"), metric_names, metric_codes)
    var start_names = List[String]()
    var start_codes = List[Int]()
    archive_enum_table(index, String("init"), start_names, start_codes)
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_kmeans_plan(members, False, 0, metric_names, metric_codes, start_names, start_codes,
                                          archive_c_ancestry(members))
    except error:
        var tables = List[List[String]]()
        tables.append(metric_names.copy())
        tables.append(start_names.copy())
        raise Error(archive_c_refusal(String(error), members, tables))
    var load = ArchiveLoad(archive_saved_text(members, String("estimator")))
    load.mode = archive_mode_of_plan(plan.flags)
    var k = plan.ints[0]
    var d = plan.ints[1]
    var n = plan.ints[2]
    load.put(String("n_clusters"), archive_value_int(k))
    load.put(String("init"), archive_value_text(archive_saved_text(members, String("init"))))
    load.put(String("n_init"), archive_value_int(plan.ints[7]))
    load.put(String("max_iter"), archive_value_int(plan.ints[6]))
    load.put(String("tol"), archive_value_float(plan.reals[3]))
    load.put(String("random_state"), archive_value_int(plan.ints[8]))
    load.put(String("metric"), archive_value_text(archive_saved_text(members, String("metric"))))
    load.put(String("oversampling_factor"), archive_value_float(plan.reals[4]))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY, members[plan.blocks[ARCHIVE_KMEANS_CENTERS]], k, d))
    var scalars: List[Float64] = [plan.reals[0], Float64(plan.ints[3]), plan.reals[1], plan.reals[2]]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    if n > 0:
        load.block(archive_block_of(_KMEANS_LABELS, members[plan.blocks[ARCHIVE_KMEANS_LABELS]], 1, n))
    load.fitted_shape(d, 1, 0)
    return load^
