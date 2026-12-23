# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLUSTER / NEIGHBORS FAMILY UNIT of the split C library (lane split-build, 2026-12-08; core/split_unit.mojo; the
form of capi/split/unit_neural.mojo): Neighbors, XNeighbors, XCluster, Mixture, Density, Hdbscan, Hierarchy, Spectral
(fam2d: their kind rule, kind word and route words), Graph (lane untangle2-meta) and KMeans (lane untangle2-map, O4),
with core/member_route_resolve.mojo's statements for them. Exports `mjunit_cluster_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.member_abi import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result, split_unit_fail, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_CLUSTER
# this unit's three function tables, one route (SPLIT_OP_FN_ROUTE, `_function_route`) and one packed-rows seam
# (core/function_schema_rows_cluster.mojo, generated over them): lane w520-s3a's mojolearn.cluster.functions.v1
# (the clustering fits' steps as scikit-learn's functions; lane w780: and mojolearn.vq.functions.v1, cluster.vq, by the
# same rows file), lane w530-t9's mojolearn.hierarchy.functions.v1
# (cluster.hierarchy's linkage, fcluster, cophenet, leaves_list, inconsistent on the agglomerative body this unit
# compiles) and lane w740's mojolearn.sparse.linalg.v1 (the Krylov solvers, and eigsh and svds on this unit's Lanczos
# and LOBPCG)
from core.split_unit import SPLIT_OP_FN_ROUTE, split_table_at
from core.split_unit_fn import split_put_function_route
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.function_schema_rows_cluster import function_schema_rows_cluster
from cluster.function_rows_cluster import fn_cluster_route_serves, fn_cluster_route
from hierarchy.function_rows_hierarchy import fn_hierarchy_route_serves, fn_hierarchy_route
from spectral.function_rows_sparse_linalg import fn_sparse_linalg_route_serves, fn_sparse_linalg_route
# wave 55 (lane w55-schema-tables' seam, wired by lane w55-layers): this unit's estimators' packed schema rows
# (core/member_schema_rows_cluster.mojo, generated), answered to SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_cluster import schema_rows_cluster
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from cluster.member_route_rows_fam2d import (
    fam2d_route_serves, fam2d_route_refusal, fam2d_route, fam2d_new_kind, fam2d_route_words,
)
# KMeans (24): its row moved out of the linear unit's own rows (lane untangle2-map, O4), with the own rows' rule
from core.split_unit import split_with_kind, split_library_refusal
from cluster.member_route_rows_kmeans import kmeans_rows_serves, kmeans_rows_route
# lane untangle2-meta (2026-12-09, O5): Graph (cluster/ code since lane untangle2-map) from the stats unit: its rows (no
# kind rule, no route words: core/member_route_resolve.mojo's `_with_kind` over its row) and its admission answer,
# unchanged
from cluster.member_route_rows_graph import graph_route_serves, graph_route_refusal, graph_route
# lane w738: ClusterExt (81): the library's request rules in its own row, no kind rule, no route words
from cluster.member_route_rows_clext import clext_route_serves, clext_route
from cluster.member_admit_stats import member_admit_stats_answer
# audit untangle2-meta (2026-12-09, OWED O10): the resident k-means fit SeqMC's HMM init asks once per fit
# (cluster/seam_kmeans_resident.mojo), on the caller's context and buffers, launched here where its kernels are compiled
from max.gpu.host import DeviceBuffer, DeviceContext
from core.seam_ids_meta import SEAM_KMEANS_ROWS_RESIDENT
from cluster.estimator import kmeans_fit_rows_resident
from cluster.seam_kmeans_ivf_answer import kmeans_ivf_seam_answer  # audit untangle2-map I: seams 503-505
# lane untangle3 (untangle2-map-AUDIT I): the IVF-PQ build's subspace codebooks, once per PQ build (seam 601)
from core.seam_ids_u3 import SEAM_PQ_CODEBOOKS
from x_ann.stage_timer import AnnStages
from cluster.pq_codebooks_device import pq_codebooks_subspaces
# lane untangle3 (untangle2-map-AUDIT I): UMAP's spectral start, once per UMAP fit's init (seams 602-605,
# spectral/seam_umap_spectral.mojo): the device solves in a GPU build, the host solves on every column
from core.seam_ids_u3 import (
    SEAM_UMAP_SPECTRAL_COO, SEAM_UMAP_SPECTRAL_COO_REPORT, SEAM_UMAP_SPECTRAL_WHOLE_HOST, SEAM_UMAP_SPECTRAL_REPORT_HOST,
)
from spectral.impl.sparse.coo import CooGraph
from umap.spectral_components_math import SpectralInitReport
from spectral.umap_spectral_init import spectral_initialize_device_coo, spectral_initialize_device_coo_report
from spectral.host.umap_spectral_components_host import host_spectral_initialize_report, host_spectral_initialize_whole
# lane w767: the one-query tree search of the manifold estimators' neighbors_algorithm (seam 609,
# cluster/seam_neighbor_tree.mojo), over the tree this unit compiles for its own members
from std.memory import bitcast
from core.seam_ids_u3 import SEAM_NEIGHBOR_TREE_KNN_F32
from cluster.neighbor_search import neighbor_tree_knn_once
# lane w768a: one operation of this unit's sparse.linalg entry for Ridge's named solvers (seam 610,
# spectral/seam_sparse_linalg.mojo)
from core.seam_ids_u3 import SEAM_SPARSE_LINALG
from core.native_call_output import NativeCallOutput
from core.native_descriptor_call import native_descriptor_call_spans
from spectral.sparse_linalg_fn_entry import sparse_linalg_fn_v1
# the front's calls into this unit (lane split-seams-b: core/seam_ids_b.mojo), answered with the direct calls the
# single library's seam modules make
from core.split_unit import SPLIT_OP_SEAM
from cluster.archive_unit_cluster import archive_unit_cluster_answer
from cluster.member_admit_cluster import member_admit_cluster_answer
from cluster.front_seam_answer import front_seam_cluster_answer  # lane untangle-front: the outlier-label block
from core.split_unit import SEAM_SCHEMA_HOOK
from core.split_hooks_cluster import split_hooks_answer  # generated into the split stage by tools/ops/capi_split.py


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One front call (core/split_unit.mojo SPLIT_OP_SEAM): the seam id, then its words and addresses; each family
    module answers its own seams (`*_answer`: True when the seam is its)."""
    var seam = split_int(pp, np, 0)
    # audit2-seams (2026-12-09): the per-public-call admission answers first (they were behind the hook and archive
    # compares), then per param admission, per save / load, per fit, per build
    if member_admit_cluster_answer(seam, aa, na, pp, np):
        return
    if member_admit_stats_answer(seam, aa, na, pp, np):  # lane untangle2-meta: Graph's X-shape rule (SEAM_ADMIT_SHAPE)
        return
    if seam == SEAM_SCHEMA_HOOK:
        split_hooks_answer(aa, na, pp, np)  # this unit's param hooks (generated: core/split_hooks_cluster.mojo)
        return
    if archive_unit_cluster_answer(seam, aa, na, pp, np):
        return
    if front_seam_cluster_answer(seam, aa, na, pp, np):  # lane untangle-front: core/seam_door_family.mojo (440)
        return
    # audit untangle2-map I (503-505): the IVF-Flat device build's k-means steps, once per build or extend (a GPU build
    # only: the answer's column guard)
    if kmeans_ivf_seam_answer(seam, aa, na, pp, np):
        return
    # lane untangle3 (ids 604-605; core/seam_ids_u3.mojo's layouts): UMAP's host spectral start, once per fit's init,
    # after the per-call seams above; host code, so on every column
    if seam == SEAM_UMAP_SPECTRAL_WHOLE_HOST or seam == SEAM_UMAP_SPECTRAL_REPORT_HOST:
        var graph = MutPointer[CooGraph, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var seed_at = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
        if seam == SEAM_UMAP_SPECTRAL_WHOLE_HOST:
            var embedding = MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
            embedding[] = host_spectral_initialize_whole(graph[], split_int(pp, np, 1), split_int(pp, np, 2),
                                                         seed_at[])
        else:
            var report = MutPointer[SpectralInitReport, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
            report[] = host_spectral_initialize_report(graph[], split_int(pp, np, 1), seed_at[])
        return
    # lane w767 (id 609; core/seam_ids_u3.mojo's layout): the tree Isomap or LocallyLinearEmbedding names, once per fit or
    # transform, after the per-call seams above, on this library's column
    if seam == SEAM_NEIGHBOR_TREE_KNN_F32:
        neighbor_tree_knn_once[DType.float32](
            String("LocallyLinearEmbedding") if split_int(pp, np, 1) != 0 else String("Isomap"), split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(aa, na, 0), split_int(pp, np, 4), split_int(pp, np, 5), split_int(pp, np, 6),
            bitcast[DType.float64](Int64(split_int(pp, np, 7))), split_int(aa, na, 1), split_int(pp, np, 8),
            split_int(pp, np, 9), split_int(pp, np, 10) != 0, split_int(aa, na, 2), split_int(aa, na, 3))
        return
    # lane w768a (id 610; core/seam_ids_u3.mojo's layout): one solve of a Ridge fit that names 'lsqr' or 'sparse_cg', on
    # this library's column
    if seam == SEAM_SPARSE_LINALG:
        var output = NativeCallOutput()
        var answer = 0
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            answer = native_descriptor_call_spans(sparse_linalg_fn_v1[False], split_int(pp, np, 1),
                split_int(aa, na, 0), split_int(pp, np, 2), split_int(aa, na, 1), split_int(pp, np, 3),
                split_int(aa, na, 2), split_int(pp, np, 4), output)
        else:
            answer = native_descriptor_call_spans(sparse_linalg_fn_v1[True], split_int(pp, np, 1),
                split_int(aa, na, 0), split_int(pp, np, 2), split_int(aa, na, 1), split_int(pp, np, 3),
                split_int(aa, na, 2), split_int(pp, np, 4), output)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))[] = answer
        return
    # audit untangle2-map G (THE COLUMN GUARD of capi/split/unit_nbr.mojo `_entry_code`): the resident fit launches
    # device kernels, so it is referenced only in a GPU build, as its caller seqmc/hmm_device.mojo is reached only there
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if seam == SEAM_KMEANS_ROWS_RESIDENT:
            # audit untangle2-meta (O10, id 545; core/seam_ids_meta.mojo's layout): once per HMM fit, after the per-call
            # seams above. The caller's context and buffers by address; the result is not read (as the single form).
            var ctx = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
            var x = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
            var centroids = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
            var labels = MutPointer[DeviceBuffer[DType.uint32], MutUntrackedOrigin](
                unsafe_from_address=split_int(aa, na, 3))
            var tol = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 4))
            var seed = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 5))
            var over = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 6))
            _ = kmeans_fit_rows_resident(
                ctx[], x[], split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3), centroids, labels[],
                max_iter=split_int(pp, np, 4), tol=tol[], seed=seed[], n_init=split_int(pp, np, 5),
                init=split_int(pp, np, 6), metric=split_int(pp, np, 7), oversampling_factor=over[],
            )
            return
        if seam == SEAM_PQ_CODEBOOKS:
            # lane untangle3 (id 601; core/seam_ids_u3.mojo's layout): once per IVF-PQ build, after the per-call seams
            # above; the whole subspace loop (gather kernel, k-means fit) runs here on the caller's context
            var ctx = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
            var dr = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
            var drows = MutPointer[DeviceBuffer[DType.int32], MutUntrackedOrigin](
                unsafe_from_address=split_int(aa, na, 2))
            var rows = MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))
            var codebooks = MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 4))
            var cbs = MutPointer[AnnStages, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 5))
            pq_codebooks_subspaces(ctx[], dr[], drows[], split_int(pp, np, 1) != 0, rows[], split_int(pp, np, 2),
                                   split_int(pp, np, 3), split_int(pp, np, 4), split_int(pp, np, 5),
                                   split_int(pp, np, 6), split_int(pp, np, 7), split_int(pp, np, 8),
                                   split_int(pp, np, 9), codebooks[], cbs[])
            return
        if seam == SEAM_UMAP_SPECTRAL_COO or seam == SEAM_UMAP_SPECTRAL_COO_REPORT:
            # lane untangle3 (ids 602-603): UMAP's device spectral start, once per fit's init. The caller's buffers are
            # handed on as retained handles (`.copy()`: the same allocation, as the caller's own `coo.rows.copy()`)
            var ctx = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
            var rows = MutPointer[DeviceBuffer[DType.int32], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
            var cols = MutPointer[DeviceBuffer[DType.int32], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
            var vals = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](
                unsafe_from_address=split_int(aa, na, 3))
            var seed_at = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 4))
            if seam == SEAM_UMAP_SPECTRAL_COO:
                var embedding = MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 5))
                embedding[] = spectral_initialize_device_coo(
                    ctx[], split_int(pp, np, 1), split_int(pp, np, 2), rows[].copy(), cols[].copy(), vals[].copy(),
                    split_int(pp, np, 3), split_int(pp, np, 4), seed_at[],
                )
            else:
                var report = MutPointer[SpectralInitReport, MutUntrackedOrigin](
                    unsafe_from_address=split_int(aa, na, 5))
                report[] = spectral_initialize_device_coo_report(
                    ctx[], split_int(pp, np, 1), split_int(pp, np, 2), rows[].copy(), cols[].copy(), vals[].copy(),
                    split_int(pp, np, 3), split_int(pp, np, 4), seed_at[],
                )
            return
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # lanes w520-s3a, w530-t9: twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_cluster(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
        schema_rows_put(schema_rows_cluster(split_int(pp, np, 1)), aa, na)
        return
    raise split_not_here("cluster", "seam " + String(seam))


def _kmeans_answer(operation: Int, family: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    """KMeans (lane untangle2-map, O4): what capi/split/unit_linear.mojo answered for it, as the single library's
    resolver does (core/member_route_resolve.mojo `_own_route`: no rule of its own, then the library's rules and the
    row; no kind, no words). Once per route question or construction."""
    if operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), String(""))  # no rule of its own
    elif operation == SPLIT_OP_ROUTE:
        var refusal = split_library_refusal(split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4))
        if refusal.byte_length() > 0:
            raise Error(refusal)
        split_put_plan(split_int(aa, na, 0), split_with_kind(kmeans_rows_route(family, split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4)), split_int(pp, np, 1)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    else:
        raise split_not_here("cluster", "operation " + String(operation))


def _clext_answer(operation: Int, family: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    """ClusterExt (lane w738), as core/member_route_resolve.mojo answers it: no rule of its own beyond its row's, no
    kind-dependent route, no words. Once per route question or construction."""
    if operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), String(""))
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), split_with_kind(clext_route(family, split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4)), split_int(pp, np, 1)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    else:
        raise split_not_here("cluster", "operation " + String(operation))


def _function_route(table_at: Int, route_at: Int) raises:
    """This unit's three function tables (mojolearn.cluster.functions.v1, lane w520-s3a; mojolearn.hierarchy.functions.v1,
    lane w530-t9; mojolearn.sparse.linalg.v1, lane w740), once per function per process."""
    var table = split_table_at(table_at)
    if fn_cluster_route_serves(table[]):
        split_put_function_route(route_at, fn_cluster_route(table[]))
    elif fn_hierarchy_route_serves(table[]):
        split_put_function_route(route_at, fn_hierarchy_route(table[]))
    elif fn_sparse_linalg_route_serves(table[]):
        split_put_function_route(route_at, fn_sparse_linalg_route(table[]))
    else:
        raise split_not_here("cluster", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # audit2-seams: first (per public call), before VERIFY and HELLO
        _seam(aa, na, pp, np)
        return
    if operation == SPLIT_OP_FN_ROUTE:  # lanes w520-s3a, w530-t9: the cluster and hierarchy function tables
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_CLUSTER, aa, na)
        return
    var family = split_int(pp, np, 0)
    if not fam2d_route_serves(family):
        # KMeans (lane untangle2-map, O4; audit: asked after the fam2d families, as Graph below, so their route
        # questions pay no added compare)
        if kmeans_rows_serves(family):
            _kmeans_answer(operation, family, aa, na, pp, np, result)
            return
        if clext_route_serves(family):  # lane w738
            _clext_answer(operation, family, aa, na, pp, np, result)
            return
        # lane untangle2-meta (O5; audit 2026-12-09: asked only after the cluster families, so their route questions
        # pay no added compare): Graph, as the stats unit answered it (no kind rule, no route words)
        if not graph_route_serves(family):
            raise split_not_here("cluster", "the " + member_family_name(family) + " member family")
        if operation == SPLIT_OP_REFUSAL:
            split_put_text(split_int(aa, na, 0), graph_route_refusal(family, split_int(pp, np, 2),
                split_int(pp, np, 3), split_int(pp, np, 4)))
        elif operation == SPLIT_OP_ROUTE:
            split_put_plan(split_int(aa, na, 0), split_with_kind(graph_route(family, split_int(pp, np, 2),
                split_int(pp, np, 3), split_int(pp, np, 4)), split_int(pp, np, 1)))
        elif operation == SPLIT_OP_NEW_KIND:
            split_put_result(result, -1)  # no kind-dependent rule (core/member_route_resolve.mojo MEMBER_ROUTE_KIND_NONE)
        elif operation == SPLIT_OP_WORDS:
            pass  # no route words
        else:
            raise split_not_here("cluster", "operation " + String(operation))
        return
    if operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), fam2d_route_refusal(family, split_int(pp, np, 1), split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), fam2d_route(family, split_int(pp, np, 1), split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, fam2d_new_kind(family, split_int(pp, np, 1), split_int(pp, np, 2)))
    elif operation == SPLIT_OP_WORDS:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var words = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        fam2d_route_words(family, split_int(pp, np, 1), plan[], words[])
    else:
        raise split_not_here("cluster", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_cluster import CLUSTER_GUARDS_OK


@export
def mjunit_cluster_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert CLUSTER_GUARDS_OK, "invalid integrated experiment configuration (cluster guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
