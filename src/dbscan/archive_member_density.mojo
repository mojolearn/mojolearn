# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MODEL FILES OF THE DENSITY UNIT'S MEMBERS (split unchanged out of cluster/archive_member_cluster.mojo by lane
w1083, 2026-12-28, whose note says how a format's save and load are written): mojolearn-dbscan-1 (DBSCAN),
mojolearn-kde-1 (KernelDensity), mojolearn-agglomerative-1 (AgglomerativeClustering), mojolearn-hdbscan-4 (HDBSCAN). Read
by the density unit only (dbscan/archive_unit_density.mojo). Once per save or load, nothing per row."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import (
    NativeArchivePlan, native_archive_dbscan_plan, native_archive_kde_plan, native_archive_agglomerative_plan,
)
from core.native_archive_reader import native_archive_hdbscan_plan  # lane lack-a3
from core.native_archive_writer import native_archive_hdbscan_members  # lane lack-a3
from core.native_archive_writer import (
    native_archive_dbscan_members, native_archive_kde_members, native_archive_agglomerative_members,
    archive_add_named, archive_f64_words,
)
from core.native_archive_reader import archive_f64, archive_exact  # (lane w709a) DBSCAN's p
from neighbors.archive_member_neighbors import archive_metric_params_save, archive_metric_params_load  # (lane w709a)
from neighbors.metric_params_schema import metric_params_saved  # (lane w1012) HDBSCAN's
from core.native_archive_fields import native_archive_field_index  # (lane w709a) DBSCAN's p
from core.native_archive_write import NativeArchiveMember, archive_string
from core.member_abi import MemberPlan, MemberMatrix, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE
from core.member_schema_text import schema_repr_text
from core.archive_member_common import (
    ArchiveLoad, archive_block, archive_view_member, archive_named_value, archive_word,
    archive_word_int, archive_is_fast, archive_f64_at, archive_fitted,
    archive_c_refusal, archive_c_ancestry, archive_saved_text, archive_block_of, archive_block_f64,
    archive_mode_of_plan, archive_value_int, archive_value_float, archive_value_text, archive_value_bool,
    archive_value_none,
)
from cluster.archive_member_words import (
    archive_saved_names, archive_no_tables, archive_one_table, archive_given_text, archive_names_of,
)


# ---- DBSCAN (`mojolearn-dbscan-1`; bindings/archive_schema_native_door.mojo `_typed_save_dbscan`) ----
#
# The member (dbscan/density_member.mojo, kind 1): NEW words [1] eps, [2] min_samples, [7] prediction_data (absent:
# 1); blocks FAMILY labels int32 1 x n, + 1 core sample indices int32 1 x m, + 2 components float32 m x features,
# + 3 core labels int32 1 x m, SCALARS float64 [n_iter, features].

def archive_save_dbscan(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    archive_fitted(plan, state, String("RuntimeError: this estimator is not fitted yet"))
    if len(record.words) > 7 and archive_word(record, 7) == 0.0:
        raise Error("ValueError: mojolearn DBSCAN.save: prediction data was not stored; fit with "
            + "DBSCAN(prediction_data=True). A model without it can label no new row, so there is nothing a saved "
            + "file could serve")
    var est = record.name.copy()
    var labels = archive_block(plan, state, MEMBER_BLOCK_FAMILY, est)
    var indices = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 1, est)
    var components = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 2, est)
    var core_labels = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 3, est)
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var n = labels.rows * labels.cols if labels.given() else 0
    var m = indices.rows * indices.cols if indices.given() else 0
    var nf = Int(archive_f64_at(scalars, 1, est))
    var admitted = List[NativeArchiveMember]()
    admitted.append(archive_string(String("algorithm"), archive_given_text(record, String("algorithm"))))
    admitted.append(archive_view_member(String("components"), components, [m, nf]))
    admitted.append(archive_view_member(String("core_labels"), core_labels, [m]))
    admitted.append(archive_view_member(String("core_sample_indices"), indices, [m]))
    admitted.append(archive_view_member(String("labels"), labels, [n]))
    admitted.append(archive_string(String("metric"), archive_given_text(record, String("metric")).lower()))
    # lane w709a: metric_params and a given p, optional members: predict measures with them (a file without them loads
    # as None, so the format keeps its version)
    archive_metric_params_save(admitted, record)
    var p = archive_named_value(record, String("p"))
    if p.kind != SCHEMA_VALUE_NONE:
        var power: List[Float64] = [p.number if p.kind != SCHEMA_VALUE_INT else Float64(p.integer)]
        archive_add_named(admitted, archive_f64_words(String("p"), power))
    var meta: List[Int] = [nf, n, archive_word_int(record, 2)]
    return native_archive_dbscan_members(admitted^, est, archive_is_fast(plan), archive_word(record, 1), meta)


def archive_load_dbscan(members: List[NativeArchiveDecoded], index: Int) raises -> ArchiveLoad:
    var metrics = archive_names_of(index, String("metric"))
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_dbscan_plan(members, False, 0, metrics, archive_c_ancestry(members))
    except error:
        raise Error(archive_c_refusal(String(error), members, archive_one_table(metrics^)))
    var load = ArchiveLoad(archive_saved_text(members, String("estimator")))
    load.mode = archive_mode_of_plan(plan.flags)
    var nf = plan.ints[0]
    var n = plan.ints[1]
    load.put(String("eps"), archive_value_float(plan.reals[0]))
    load.put(String("min_samples"), archive_value_int(plan.ints[2]))
    load.put(String("metric"), archive_value_text(archive_saved_text(members, String("metric"))))
    load.put(String("algorithm"), archive_value_text(archive_saved_text(members, String("algorithm"))))
    load.put(String("prediction_data"), archive_value_bool(True))
    archive_metric_params_load(members, load)
    if native_archive_field_index(members, "p") >= 0:
        var p_at = archive_exact(members, "p", "<f8")
        if members[p_at].layout.count != 1:
            raise Error("ValueError: mojolearn: the model bytes are malformed: p must hold one value")
        load.put(String("p"), archive_value_float(archive_f64(members[p_at], 0)))
    ref components = members[plan.blocks[0]]
    var m = members[plan.blocks[1]].layout.count
    if n > 0:
        load.block(archive_block_of(MEMBER_BLOCK_FAMILY, members[plan.blocks[3]], 1, n))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 1, members[plan.blocks[1]], 1, m))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 2, components, m, nf))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 3, members[plan.blocks[2]], 1, m))
    var scalars: List[Float64] = [0.0, Float64(nf)]  # n_iter is not in the file (DBSCAN.load sets none)
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    load.fitted_shape(nf, 1, 0)
    return load^


# ---- KernelDensity (`mojolearn-kde-1`; `_typed_save_kde`) ----
#
# The member (kind 0): NEW word [1] bandwidth; blocks FAMILY + 4 the training rows float32 n x features (its first
# export copies the borrowed X into the state), FAMILY + 5 the weights float32 1 x n (empty: none), SCALARS float64
# [rows, features].

def archive_save_kde(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    archive_fitted(plan, state, String("RuntimeError: this estimator is not fitted yet"))
    var est = record.name.copy()
    var x = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 4, est)
    var weights = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 5, est)
    var n = x.rows
    var nf = x.cols
    var weighted = weights.given() and weights.rows * weights.cols > 0
    var admitted = List[NativeArchiveMember]()
    admitted.append(archive_string(String("kernel"), archive_given_text(record, String("kernel"))))
    admitted.append(archive_string(String("metric"), archive_given_text(record, String("metric"))))
    if weighted:
        admitted.append(archive_view_member(String("weights"), weights, [n]))
    admitted.append(archive_view_member(String("x"), x, [n, nf]))
    var meta: List[Int] = [nf, n, 1 if weighted else 0]
    # w520-s2: the bandwidth the fit used (density member block FAMILY + 7, bandwidth_): the given float, or the value
    # of bandwidth='scott' / 'silverman' (NEW word [1] holds the rule's negative code, which the file cannot carry)
    var used = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 7, est)
    var bandwidth = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=used.data)[unsafe_offset=0]
    archive_metric_params_save(admitted, record)  # lane w849
    return native_archive_kde_members(admitted^, est, archive_is_fast(plan), bandwidth, meta)


def archive_load_kde(members: List[NativeArchiveDecoded]) raises -> ArchiveLoad:
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_kde_plan(members, False, 0, archive_c_ancestry(members))
    except error:
        raise Error(archive_c_refusal(String(error), members, archive_no_tables()))
    var load = ArchiveLoad(archive_saved_text(members, String("estimator")))
    load.mode = archive_mode_of_plan(plan.flags)
    var nf = plan.ints[0]
    var n = plan.ints[1]
    load.put(String("bandwidth"), archive_value_float(plan.reals[0]))
    load.put(String("kernel"), archive_value_text(archive_saved_text(members, String("kernel"))))
    load.put(String("metric"), archive_value_text(archive_saved_text(members, String("metric"))))
    archive_metric_params_load(members, load)  # lane w849
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 4, members[plan.blocks[0]], n, nf))
    if plan.blocks[1] >= 0:
        load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 5, members[plan.blocks[1]], 1, n))
    var scalars: List[Float64] = [Float64(n), Float64(nf)]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    load.fitted_shape(nf, 1, 0)
    return load^


# ---- AgglomerativeClustering (`mojolearn-agglomerative-1`; bindings/mojolearn/_hierarchy_impl.py) ----
#
# The member (hierarchy/hierarchy_member.mojo): NEW words [3] linkage code (3 'single'), [8] prediction_data;
# blocks FAMILY labels int32 1 x n, + 1 the merge tree, + 2 the reference rows float32 n x features (0 x features
# when the fit keeps none), SCALARS float64 [n_clusters_, n_boruvka_rounds_, n_connected_components_].

comptime _AGGLO_SAVED_METRICS: StaticString = "euclidean,l2"  # _hierarchy_impl.py _METRICS (the predict rule's)


def archive_save_agglomerative(plan: MemberPlan, record: MemberSchemaRecord,
                               state: Int) raises -> List[NativeArchiveMember]:
    archive_fitted(plan, state, String("RuntimeError: this estimator is not fitted yet"))
    var est = record.name.copy()
    var linkage = archive_given_text(record, String("linkage"))
    var metric = archive_given_text(record, String("metric"))
    var refusal = ("NotImplementedError: mojolearn AgglomerativeClustering.save: linkage=" + schema_repr_text(linkage)
        + ", metric=" + schema_repr_text(metric) + " has no predict rule to save; only "
        + "linkage='single' with metric='euclidean' or 'l2' saves")
    if linkage != "single":
        raise Error(refusal)
    var listed = False
    var saved = archive_saved_names(_AGGLO_SAVED_METRICS)
    for i in range(len(saved)):  # small-loop(a fixed name table)
        listed = listed or saved[i] == metric
    if not listed:
        raise Error(refusal)
    var x = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 2, est)
    if not x.given() or x.rows == 0:
        raise Error("ValueError: mojolearn AgglomerativeClustering.save: prediction data was not stored; fit with "
            + "AgglomerativeClustering(linkage='single', prediction_data=True)")
    var labels = archive_block(plan, state, MEMBER_BLOCK_FAMILY, est)
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var n = x.rows
    var admitted = List[NativeArchiveMember]()
    # lane w695b, THE MERGE TREE: children_ (block FAMILY + 1, int32 merges x 2), distances_ (FAMILY + 3, float32, when
    # the fit kept them) and the two merge scalars are saved, so a loaded model answers children_, distances_,
    # n_boruvka_rounds_, n_connected_components_ and linkage_matrix_ as the fitted one does (scikit-learn's pickled
    # model holds them; the load declared all five not held). Optional members in name order before labels; views of
    # the state's words (no copy here). Once per save
    var children = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 1, est)
    var distances = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 3, est)
    var merges = children.rows
    var tree = List[Int]()
    if merges > 0 and children.given():
        admitted.append(archive_view_member(String("children"), children, [merges, 2]))
        if distances.given() and distances.rows * distances.cols == merges:
            admitted.append(archive_view_member(String("distances"), distances, [merges]))
        tree.append(Int(archive_f64_at(scalars, 1, est)))
        tree.append(Int(archive_f64_at(scalars, 2, est)))
    admitted.append(archive_view_member(String("labels"), labels, [n]))
    admitted.append(archive_string(String("metric"), metric))
    admitted.append(archive_view_member(String("x"), x, [n, x.cols]))
    var meta: List[Int] = [Int(archive_f64_at(scalars, 0, est)), x.cols, n]
    return native_archive_agglomerative_members(admitted^, est, archive_is_fast(plan), meta, tree)


def archive_load_agglomerative(members: List[NativeArchiveDecoded], index: Int) raises -> ArchiveLoad:
    var metrics = archive_names_of(index, String("metric"))
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_agglomerative_plan(members, False, 0, metrics, archive_c_ancestry(members))
    except error:
        raise Error(archive_c_refusal(String(error), members, archive_one_table(metrics^)))
    var load = ArchiveLoad(archive_saved_text(members, String("estimator")))
    load.mode = archive_mode_of_plan(plan.flags)
    var k = plan.ints[0]
    var nf = plan.ints[1]
    var n = plan.ints[2]
    load.put(String("n_clusters"), archive_value_int(k))
    load.put(String("metric"), archive_value_text(archive_saved_text(members, String("metric"))))
    load.put(String("linkage"), archive_value_text(String("single")))
    load.put(String("prediction_data"), archive_value_bool(True))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY, members[plan.blocks[1]], 1, n))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 2, members[plan.blocks[0]], n, nf))
    # n_boruvka_rounds_ and n_connected_components_ are not in the file, nor the merge tree (children_,
    # distances_): AgglomerativeClustering.load sets none of them (bindings/host_archive_native_door.mojo:577-613
    # sets n_clusters_, n_leaves_, labels_, _fit_X, n_features_in_): placeholders for the import, refused after it
    if len(plan.blocks) >= 4 and len(plan.ints) >= 5:
        # lane w695b, THE MERGE TREE the file holds (`archive_save_agglomerative`): children_, distances_ (when the
        # fit kept them) and the two merge scalars imported, so nothing is declared not held and linkage_matrix_ is
        # built from them at its read as the fitted state builds it. A file written before them takes the branch below
        var merges = members[plan.blocks[2]].layout.count // 2
        load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 1, members[plan.blocks[2]], merges, 2))
        if plan.blocks[3] >= 0:
            load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 3, members[plan.blocks[3]], 1, merges))
        var held: List[Float64] = [Float64(k), Float64(plan.ints[3]), Float64(plan.ints[4])]
        load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, held))
        load.fitted_shape(nf, 1, 0)
        return load^
    var scalars: List[Float64] = [Float64(k), 0.0, 0.0]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    load.not_held(String("children_"))
    load.not_held(String("distances_"))
    load.not_held(String("n_boruvka_rounds_"))
    load.not_held(String("n_connected_components_"))
    # (lane w695) linkage_matrix_ is built from the merge tree and its distances (hierarchy/hierarchy_member.mojo
    # _BLOCK_LINKAGE), which the file does not hold: a loaded state answered an EMPTY matrix (its merge tree empty), where
    # the fitted one answered the merges or AttributeError (the first verify run, local-units-r9: identity.agglomerative
    # refused "(differs: +linkage_matrix_)"). Declared not held, refused after the load in Python's words
    load.not_held(String("linkage_matrix_"))
    load.fitted_shape(nf, 1, 0)
    return load^


# ---- HDBSCAN (`mojolearn-hdbscan-4`; bindings/archive_schema_native_door.mojo
# `_typed_save_hdbscan`, the loader bindings/host_archive_native_door.mojo `host_archive_hdbscan`; lane lack-a3) ----
#
# The member (hdbscan/hdbscan_member.mojo, THE C FORM, an owned state fitted with prediction_data): NEW words [1]
# min_samples (0: None), [2] min_cluster_size, [3] max_cluster_size, [4] allow_single_cluster, [5] method code, [6]
# metric code, [7] prediction_data, [8] alpha, [9] cluster_selection_epsilon; blocks by name: HDB_BLOCK_SAVED_SCALARS
# FAMILY+14 [n_clusters_, info[0..4], n_exemplars] (the import's SCALARS form), +9 _raw_data rows x features, +6
# labels_, +7 core_distances_, FAMILY parents and +2 lambdas (1 x n_edges), +10 deaths, +11 selected_clusters, +12
# exemplar_label_offsets, +13 index_into_children, +5 exemplar_idx, then +15 centroids_ and +16
# medoids_ when store_centers asked them (NEW word [11]) and +17 minimum_spanning_tree_ ((n - 1) x 3 float64) when
# gen_min_span_tree (NEW word [12]) kept it. The file holds no probabilities_ (Python's loaded
# model has none: refused in its words after a C load). Reads and writes the fitted state only: no fit runs.

comptime _HDB_PARENTS = MEMBER_BLOCK_FAMILY
comptime _HDB_LAMBDAS = MEMBER_BLOCK_FAMILY + 2
comptime _HDB_EXEMPLARS = MEMBER_BLOCK_FAMILY + 5
comptime _HDB_LABELS = MEMBER_BLOCK_FAMILY + 6
comptime _HDB_CORE = MEMBER_BLOCK_FAMILY + 7
comptime _HDB_RAW = MEMBER_BLOCK_FAMILY + 9
comptime _HDB_DEATHS = MEMBER_BLOCK_FAMILY + 10
comptime _HDB_SELECTED = MEMBER_BLOCK_FAMILY + 11
comptime _HDB_OFFSETS = MEMBER_BLOCK_FAMILY + 12
comptime _HDB_INDEX_INTO = MEMBER_BLOCK_FAMILY + 13
comptime _HDB_SAVED_SCALARS = MEMBER_BLOCK_FAMILY + 14
#: lane w520-s3a: store_centers' centroids_ / medoids_ (k x d float32), saved when held
comptime _HDB_CENTROIDS = MEMBER_BLOCK_FAMILY + 15
comptime _HDB_MEDOIDS = MEMBER_BLOCK_FAMILY + 16
#: audit w530-t16a: gen_min_span_tree's minimum_spanning_tree_ ((n - 1) x 3 float64), saved when held
#: (hdbscan/hdbscan_member.mojo HDB_BLOCK_MST)
comptime _HDB_MST = MEMBER_BLOCK_FAMILY + 17


def _held_centers(plan: MemberPlan, state: Int, block: Int, est: String) raises -> MemberMatrix:
    """store_centers' block `block` when the state holds it, else an empty view (the member answers scikit-learn's
    AttributeError for an attribute store_centers did not ask: the file then holds no member for it)."""
    try:
        return archive_block(plan, state, block, est)
    except:
        return MemberMatrix()


def archive_save_hdbscan(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """HDBSCAN.save's members (the writer's order and words) from a fitted owned state; the Python save's refusals in
    its words and order: unfitted, then no prediction data (the member's export of the prediction blocks)."""
    var est = record.name.copy()
    var labels = MemberMatrix()
    try:
        labels = archive_block(plan, state, _HDB_LABELS, est)
    except:
        raise Error("ValueError: mojolearn HDBSCAN.save: this HDBSCAN instance is not fitted yet; call fit first")
    var raw = archive_block(plan, state, _HDB_RAW, est)  # refused in Python's words without prediction data
    var scalars = archive_block(plan, state, _HDB_SAVED_SCALARS, est)
    var n = raw.rows
    var d = raw.cols
    var parents = archive_block(plan, state, _HDB_PARENTS, est)
    var lambdas = archive_block(plan, state, _HDB_LAMBDAS, est)
    var deaths = archive_block(plan, state, _HDB_DEATHS, est)
    var selected = archive_block(plan, state, _HDB_SELECTED, est)
    var offsets = archive_block(plan, state, _HDB_OFFSETS, est)
    var index_into = archive_block(plan, state, _HDB_INDEX_INTO, est)
    var exemplars = archive_block(plan, state, _HDB_EXEMPLARS, est)
    var core = archive_block(plan, state, _HDB_CORE, est)
    # lane w520-s3a: store_centers' answers, a member each when held with at least one cluster (a k = 0 answer is
    # restored on load from the store_centers word, the twelfth int)
    var centroids = _held_centers(plan, state, _HDB_CENTROIDS, est)
    var medoids = _held_centers(plan, state, _HDB_MEDOIDS, est)
    # audit w530-t16a (`mojolearn-hdbscan-4`): gen_min_span_tree's minimum_spanning_tree_ ((n - 1) x 3 float64), a
    # member when held (the member's table, built once at its first read: the save reads it as a caller would)
    var mst = _held_centers(plan, state, _HDB_MST, est)
    var admitted = List[NativeArchiveMember]()  # name order
    if centroids.rows > 0:
        admitted.append(archive_view_member(String("centroids"), centroids, [centroids.rows, centroids.cols]))
    admitted.append(archive_string(String("cluster_selection_method"),
                                   archive_given_text(record, String("cluster_selection_method"))))
    admitted.append(archive_view_member(String("core_distances"), core, [n]))
    admitted.append(archive_view_member(String("deaths"), deaths, [deaths.rows * deaths.cols]))
    admitted.append(archive_view_member(String("exemplar_idx"), exemplars, [exemplars.rows * exemplars.cols]))
    admitted.append(archive_view_member(String("exemplar_label_offsets"), offsets, [offsets.rows * offsets.cols]))
    admitted.append(archive_view_member(String("index_into_children"), index_into,
                                        [index_into.rows * index_into.cols]))
    admitted.append(archive_view_member(String("labels"), labels, [n]))
    admitted.append(archive_view_member(String("lambdas"), lambdas, [lambdas.rows * lambdas.cols]))
    if medoids.rows > 0:
        admitted.append(archive_view_member(String("medoids"), medoids, [medoids.rows, medoids.cols]))
    admitted.append(archive_string(String("metric"), archive_given_text(record, String("metric"))))
    if mst.rows > 0:
        admitted.append(archive_view_member(String("minimum_spanning_tree"), mst, [mst.rows, mst.cols]))
    admitted.append(archive_view_member(String("parents"), parents, [parents.rows * parents.cols]))
    admitted.append(archive_view_member(String("raw_data"), raw, [n, d]))
    admitted.append(archive_view_member(String("selected_clusters"), selected, [selected.rows * selected.cols]))
    # lane w1012: metric_params, an optional member as DBSCAN's (HDBSCAN's tail starts after its fifteen words): without
    # it a loaded model placed points by an unweighted distance, or a minkowski power by p = 2
    var params = metric_params_saved(record.words, 15)
    if len(params) > 0:
        archive_add_named(admitted, archive_f64_words(String("metric_params"), params))
    var samples = archive_named_value(record, String("min_samples"))
    var ints: List[Int] = [d, Int(archive_f64_at(scalars, 0, est)), Int(archive_f64_at(scalars, 2, est)),
                           Int(archive_f64_at(scalars, 3, est)), Int(archive_f64_at(scalars, 4, est)),
                           Int(archive_f64_at(scalars, 5, est)), archive_word_int(record, 2),
                           -1 if samples.kind == SCHEMA_VALUE_NONE else archive_word_int(record, 1),
                           archive_word_int(record, 3), 1 if archive_word(record, 4) != 0.0 else 0,
                           Int(archive_f64_at(scalars, 6, est)),
                           archive_word_int(record, 11) if len(record.words) > 11 else 0,  # w520-s3a store_centers
                           # audit w530-t16a: gen_min_span_tree (NEW word 12), the thirteenth int
                           1 if len(record.words) > 12 and archive_word(record, 12) != 0.0 else 0]
    var reals: List[Float64] = [archive_word(record, 8), archive_word(record, 9)]
    return native_archive_hdbscan_members(admitted^, est, archive_is_fast(plan), ints, reals)


def archive_load_hdbscan(members: List[NativeArchiveDecoded], saved: String) raises -> ArchiveLoad:
    """HDBSCAN.load through C: the reader's checks in their order, the saved settings by name (min_samples -1: None;
    prediction_data True, as the loader sets it), then the blocks into an owned state (the scalars first, exemplar_idx
    last), probabilities_ refused in Python's words (the file holds none)."""
    var tables = List[List[String]]()
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_hdbscan_plan(members, False, 0, archive_c_ancestry(members))
    except error:
        raise Error(archive_c_refusal(String(error), members, tables))
    var load = ArchiveLoad(saved.copy())
    var mode = archive_mode_of_plan(plan.flags)
    load.mode = mode if mode >= 0 else 1
    ref w = plan.ints
    var d = w[0]
    var sel = w[1]
    var edges = w[5]
    var condensed = w[4]
    load.put(String("min_cluster_size"), archive_value_int(w[6]))
    load.put(String("min_samples"), archive_value_none() if w[7] == -1 else archive_value_int(w[7]))
    load.put(String("cluster_selection_epsilon"), archive_value_float(plan.reals[1]))
    load.put(String("max_cluster_size"), archive_value_int(w[8]))
    load.put(String("metric"), archive_value_text(archive_saved_text(members, String("metric"))))
    load.put(String("alpha"), archive_value_float(plan.reals[0]))
    load.put(String("cluster_selection_method"),
             archive_value_text(archive_saved_text(members, String("cluster_selection_method"))))
    load.put(String("allow_single_cluster"), archive_value_bool(w[9] != 0))
    load.put(String("prediction_data"), archive_value_bool(True))
    archive_metric_params_load(members, load)  # lane w1012
    var centers = w[11]  # lane w520-s3a: store_centers (0: None)
    if centers == 1 or centers == 2 or centers == 3:
        load.put(String("store_centers"), archive_value_text(String("centroid") if centers == 1 else (
            String("medoid") if centers == 2 else String("both"))))
    if w[12] == 1:  # audit w530-t16a: gen_min_span_tree (0: False, the default)
        load.put(String("gen_min_span_tree"), archive_value_bool(True))
    ref b = plan.blocks
    var n = members[b[0]].layout.shape[0]
    var scalars: List[Float64] = [Float64(sel), Float64(sel), Float64(w[2]), Float64(w[3]), Float64(condensed),
                                  Float64(edges), Float64(w[10])]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))  # first: the member's import clears the state
    load.block(archive_block_of(_HDB_RAW, members[b[0]], n, d))
    load.block(archive_block_of(_HDB_CORE, members[b[1]], 1, n))
    load.block(archive_block_of(_HDB_LABELS, members[b[2]], 1, n))
    load.block(archive_block_of(_HDB_PARENTS, members[b[3]], 1, edges))
    load.block(archive_block_of(_HDB_LAMBDAS, members[b[4]], 1, edges))
    load.block(archive_block_of(_HDB_DEATHS, members[b[5]], 1, condensed))
    load.block(archive_block_of(_HDB_SELECTED, members[b[6]], 1, max(sel, 1)))
    load.block(archive_block_of(_HDB_INDEX_INTO, members[b[7]], 1, edges + 1))
    load.block(archive_block_of(_HDB_OFFSETS, members[b[9]], 1, sel + 1))
    # lane w520-s3a: store_centers' answers (the file's centroids / medoids, before the completing block)
    if b[10] >= 0:
        load.block(archive_block_of(_HDB_CENTROIDS, members[b[10]], sel, d))
    if b[11] >= 0:
        load.block(archive_block_of(_HDB_MEDOIDS, members[b[11]], sel, d))
    # audit w530-t16a: gen_min_span_tree's tree (the file's minimum_spanning_tree member, before the completing
    # block); a file without it (a fit that did not ask it) loads with none, and the read answers the hdbscan
    # package's AttributeError (hdbscan/hdbscan_member.mojo HDB_BLOCK_MST)
    if b[12] >= 0:
        load.block(archive_block_of(_HDB_MST, members[b[12]], n - 1, 3))
    load.block(archive_block_of(_HDB_EXEMPLARS, members[b[8]], 1, max(w[10], 1)))  # last: MEMBER_IMPORT_DONE
    load.not_held(String("probabilities_"))
    load.fitted_shape(d, 1, 0)
    return load^
