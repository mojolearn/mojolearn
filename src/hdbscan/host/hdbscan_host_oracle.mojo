# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HDBSCAN on the HOST: `hdbscan/estimator.mojo::hdbscan_fit_host` and
`hdbscan/impl/runner.mojo::fit_hdbscan` restated without a device (CPU
training for the workstream D estimators, 2026-09-15).

WHAT THIS IS. The device fit runs its distances, its mutual reachability
graph, its Boruvka MST and its stabilities in kernels, and its condensing,
selection and labelling on the host behind device buffers. This file runs
the same stages in the same order with no `DeviceContext` and no card. The
stages already written as host code on the device path (the condensing
BFS and collapse, the cluster tree and its CSR, the union-find labelling,
the order keys, the mutual reachability max) are CALLED; the kernels are
restated beside the device line they mirror:

    the core distances      reachability.mojo::compute_core_dists: the k-NN
                            of every row against X at k = min_samples + 1
                            (core/knn_host_predict.mojo::host_knn_search,
                            the knn host lane's restatement), slot k - 1
    the pairwise distances  connectivities.mojo::pairwise_distances:
                            row_norm_kernel's pinned fold and
                            pinned_distance_tile_kernel
                            (hierarchy/checks/linkage_oracle.mojo::
                            host_row_norms_pinned, host_pinned_distance),
                            FLOAT32_MAX on the diagonal, the NaN refusal
    mutual reachability     mutual_reachability_dense_kernel (mr_scale,
                            mr_max3), then the non-finite refusal
    the MST and its rounds  sparse/solver/mst_solver.mojo's Boruvka on the
                            dense graph, serially: each vertex's minimum
                            outgoing edge under (weight key, lo, hi), each
                            color's minimum, the pair de-duplication by the
                            larger color, the color as the smallest vertex
                            of its merged component, and the round count
                            with its final empty round
    the sort and orientation
                            coo_sort_by_weight's (weight key, lo, hi) order,
                            then edge_lo and edge_hi
    the dendrogram          agglomerative.mojo::build_dendrogram_host
    the condensed tree      condense.mojo::build_condensed_hierarchy
    stabilities             stabilities.mojo::births_init_kernel and
                            cluster_stability_kernel
    selection               select.mojo::excess_of_mass (and perform_bfs's
                            negation) or leaf
    labels                  labelling_host.mojo::do_labelling_on_host and the
                            label map

WHAT IS REFUSED, BY NAME, AS ON THE DEVICE: fewer than two rows, no column,
min_samples above n_rows or below 1, a metric other than L2SqrtExpanded, a
selection method other than eom and leaf, a non-positive or non-finite
alpha, more rows than PAIRWISE_MAX_ROWS, min_cluster_size below 2 or above
n_rows, and NaN distances or non-finite mutual reachability cells.

THE SABOTAGE. `-D MOJOLEARN_HOST_SABOTAGE=1` reads the core distance one
slot early (the (k - 1)-th neighbor instead of the k-th), so every core
distance, and with it the whole graph, differs.
"""
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into a CPU host binding (bindings/mojolearn/host_surface.py names which); product, not only a check.


from std.sys.compile import is_defined
from std.memory import unsafe_memcpy  # lane w530-t16: the MST copies of gen_min_span_tree
from core.host_parallel import host_parallelize

from neighbors.knn_host_words import KNN_HOST_METRIC_FROM_IS_SQRT
# the nbr stack's whole host k-NN search (lane untangle2-map, seam 500: inlined in the single library, the nbr unit's
# in a split build), once per search
from neighbors.seam_knn import seam_host_knn_search
from core.host_predict_threads import (
    HostF32Ptr,
    host_list_ptr,
    host_predict_chunk,
)
from core.host_predict_threads import host_predict_task_count_work  # lane w749b: `hdbh_core_given`'s grain
from hdbscan.checks.hdbscan_sabotage import HDB_SAB_NONE, mr_max3, mr_scale
from hdbscan.checks.mutual_reachability_dense import refuse_nonfinite_host
from hdbscan.impl.condensed_hierarchy import CondensedHierarchy
from hdbscan.impl.prediction_data import (
    PredictionData,
    prediction_core_rank,
    prediction_neighborhood,
    refuse_nonfinite_queries,
    refuse_soft_clustering_inputs,
)
from hdbscan.impl.detail.condense import _add_edge, _collapse_host, bfs_from_node_host
from hdbscan.impl.detail.predict import min_mr_row, prediction_lambda, cluster_probability_row
from hdbscan.impl.detail.soft_clustering import (
    SoftF32,
    SoftI32,
    dist_membership_body,
    exemplar_min_dist_body,
    soft_combine_body,
    soft_merge_height_body,
    soft_outlier_body,
    soft_prob_body,
    soft_row_norm_body,
    soft_row_prep_body,
)
from hdbscan.host.labelling_host import do_labelling_on_host
from hdbscan.host.metric_table_host import (
    metric_core_host, metric_exemplar_row_host, metric_knn_host, metric_mst_host, metric_shown_host,
)
from hdbscan.hdbscan_metric import HDB_METRIC_EUCLIDEAN, HDB_METRIC_PRECOMPUTED, hdb_metric_check, hdb_metric_name
from hdbscan.impl.detail.sparse_mr import (
    boruvka_rounds_on_tree,
    mr_edge_weight,
    sort_edges_total_order,
    triple_less_i,
)
from x_decomp.host_cells import ftz_v, mul_add_v
from hdbscan.impl.detail.stability_fold import (
    stability_fold_host,
    stability_order_key_bits,
    stability_order_unkey_bits,
)
from hdbscan.impl.detail.utils import (
    cluster_epsilon_search_host,
    make_cluster_tree,
    select_parent_csr,
    utils_parent_csr,
)
from hierarchy.checks.edge_order import (
    edge_hi,
    edge_lo,
    pack_edge_key,
    triple_less,
    weight_order_key,
)
from hierarchy.checks.linkage_oracle import (
    host_pinned_distance,
    host_row_norms_pinned,
)
from hierarchy.impl.sparse.op.sort import merge_sort_u64_with_index_host
from checks.numerics import (
    ftz,
    identical_div,
    identical_exp,
    identical_mul,
    identical_mul_add,
    identical_sqrt,
)
from std.memory import bitcast

comptime HDBH_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()

comptime HDBH_SELECTION_EOM = 0
comptime HDBH_SELECTION_LEAF = 1
comptime HDBH_METRIC_L2_SQRT_EXPANDED = 1
comptime HDBH_PAIRWISE_MAX_ROWS = 46340
comptime HDBH_FLOAT32_MAX = Float32(3.4028234663852886e38)
comptime HDBH_KEY_SENTINEL: Int32 = 0x7FFFFFFF

comptime HdbhI32Ptr = MutPointer[Int32, MutUntrackedOrigin]

comptime HDBH_GRAPH_AUTO = 0
comptime HDBH_GRAPH_DENSE = 1
comptime HDBH_GRAPH_SPARSE = 2
"""`single_linkage.mojo`'s `MR_GRAPH_*`, the same values: auto is the
dense graph up to HDBH_PAIRWISE_MAX_ROWS and the sparse walk past it
(DEVIATION 1620)."""

comptime HDBH_PRIM_CHUNK = 2048
"""Vertices per task in one Prim step (`linkage_host.PRIM_CHUNK`)."""
comptime HDBH_PRIM_W = 8
"""Edges per SIMD group; lanes run across edges, never along a fold."""


@fieldwise_init
struct HdbscanHostFit(Movable):
    var labels: List[Int32]
    var core_dists: List[Float32]
    var n_clusters: Int
    var n_outliers: Int
    var n_boruvka_rounds: Int
    var n_condensed_clusters: Int
    var tree: CondensedHierarchy
    """The condensed tree, kept for `prediction_data=True`
    (`hdbscan/impl/prediction_data.mojo`). Nothing above reads it."""
    var inverse_label_map: List[Int32]
    """final label -> condensed cluster id counted from 0, ascending, as
    `extract.mojo::extract_clusters` builds it."""


@fieldwise_init
struct HdbscanHostPredict(Movable):
    var labels: List[Int32]
    var probabilities: List[Float32]
    var min_mr_inds: List[Int32]
    """The nearest mutual reachability neighbor of each query, which
    `hdbh_membership_vector` reads."""
    var prediction_lambdas: List[Float32]
    """`1 / min_mr_dist` (FLOAT32_MAX at zero), before any sabotage."""


comptime HDBH_PREDICT_SABOTAGE = (
    HDBH_HOST_SABOTAGE or is_defined["MOJOLEARN_HDBSCAN_PREDICT_SABOTAGE"]()
)
"""The prediction pass's negative control. It rides on the family's
`-D MOJOLEARN_HOST_SABOTAGE=1`, and `-D MOJOLEARN_HDBSCAN_PREDICT_SABOTAGE=1`
arms it ALONE, so a fit stays correct and only the query pass moves."""


def hdbh_i32_ptr(x: List[Int32]) -> HdbhI32Ptr:
    """A List's storage as `HdbhI32Ptr` (`host_list_ptr`'s rebind for
    int32). The List must outlive every read through the result."""
    return rebind[HdbhI32Ptr](x.unsafe_ptr())


def hdbh_approximate_predict(
    x: List[Float32],
    m: Int,
    n: Int,
    input_core: List[Float32],
    labels: List[Int32],
    tree_lambdas: List[Float32],
    n_leaves: Int,
    deaths: List[Float32],
    selected_clusters: List[Int32],
    index_into_children: List[Int32],
    queries: List[Float32],
    nq: Int,
    min_samples: Int,
) raises -> HdbscanHostPredict:
    """`hdbh_approximate_predict_ptr` over Lists the caller owns."""
    return hdbh_approximate_predict_ptr(
        x, m, n, host_list_ptr(input_core), hdbh_i32_ptr(labels),
        host_list_ptr(tree_lambdas), n_leaves, host_list_ptr(deaths),
        hdbh_i32_ptr(selected_clusters), hdbh_i32_ptr(index_into_children),
        queries, nq, min_samples,
    )


def hdbh_approximate_predict_ptr(
    x: List[Float32],
    m: Int,
    n: Int,
    input_core: HostF32Ptr,
    labels: HdbhI32Ptr,
    tree_lambdas: HostF32Ptr,
    n_leaves: Int,
    deaths: HostF32Ptr,
    selected_clusters: HdbhI32Ptr,
    index_into_children: HdbhI32Ptr,
    queries: List[Float32],
    nq: Int,
    min_samples: Int,
    metric: Int = HDB_METRIC_EUCLIDEAN,
) raises -> HdbscanHostPredict:
    """`hdbscan/impl/detail/predict.mojo::approximate_predict` (cuML
    `predict.cuh:220-262`) on the host, restated beside each device line:
    the k-NN at `prediction_neighborhood` through `host_knn_search`, the
    `prediction_core_rank`-th for the query core distance, the strict `>` scan for
    the nearest mutual reachability neighbor (DEVIATION 1615), `1 / d`, and
    the label and probability rule of `cluster_probability_kernel`."""
    # Lane perf-small-fixes (2026-11-06): the fitted arrays are read in
    # place through the caller's buffers (no owned copy per call). `x` and
    # `queries` stay Lists because `core/knn_host_predict.mojo::
    # host_knn_search` takes Lists (a pointer form there is owed).
    if nq < 1:
        raise Error(
            "hdbscan.approximate_predict: points_to_predict has no rows;"
            " refused by name"
        )
    refuse_nonfinite_queries(queries, nq, n)
    var k = prediction_neighborhood(min_samples, m)
    var dist = List[Float32](length=nq * k, fill=Float32(0.0))
    var idx = List[UInt32](length=nq * k, fill=UInt32(0))
    if metric == HDB_METRIC_EUCLIDEAN:
        seam_host_knn_search(x, m, queries, nq, n, k, KNN_HOST_METRIC_FROM_IS_SQRT, True, dist, idx)
    else:
        metric_knn_host(x, m, queries, nq, n, k, metric, dist, idx)
    var out_labels = List[Int32](capacity=nq)
    var out_probs = List[Float32](capacity=nq)
    var out_inds = List[Int32](capacity=nq)
    var out_lams = List[Float32](capacity=nq)
    var nl = Int32(n_leaves)
    var ic = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(input_core))
    var dp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(dist.unsafe_ptr()))
    var ipp = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(idx.unsafe_ptr()))  # UInt32 rows < 2^31
    var iic = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(index_into_children))
    var dth = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(deaths))
    var sc = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(selected_clusters))
    var tl = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(tree_lambdas))
    var core_slot = prediction_core_rank(min_samples, m) - 1
    for q in range(nq):
        # the device's core-distance slot, then its three kernels' bodies
        var pcore = dist[q * k + core_slot]
        var best = HDBH_FLOAT32_MAX
        var best_ind = Int32(-1)
        min_mr_row(ic, pcore, dp, ipp, q * k, k, best, best_ind)
        var lam = prediction_lambda(best)
        out_inds.append(best_ind)
        out_lams.append(lam)
        var got = Int32(-1)
        var prob = Float32(0.0)
        cluster_probability_row(labels[unsafe_offset=Int(best_ind)], lam, iic, dth, sc, tl, nl, got, prob)
        out_labels.append(got)
        comptime if HDBH_PREDICT_SABOTAGE:
            # THE SABOTAGE ARM: the lowest bit of every probability. Wrong
            # on purpose.
            prob = bitcast[DType.float32](
                bitcast[DType.uint32](prob) ^ UInt32(1)
            )
        out_probs.append(prob)
    _ = len(idx)  # `ipp` reads it through the loop
    _ = len(dist)
    return HdbscanHostPredict(out_labels^, out_probs^, out_inds^, out_lams^)


comptime HDBH_SOFT_PREDICT = 0
comptime HDBH_SOFT_ALL_POINTS = 1


def hdbh_soft_pass(
    mode: Int,
    rows: HostF32Ptr,
    n_rows: Int,
    n: Int,
    x: HostF32Ptr,
    parents: HdbhI32Ptr,
    lambdas: HostF32Ptr,
    pd: PredictionData,
    min_mr_inds: List[Int32],
    prediction_lambdas: List[Float32],
    row0: Int,
    metric: Int = HDB_METRIC_EUCLIDEAN,
) raises -> List[Float32]:
    """`hdbscan/impl/detail/soft_clustering.mojo::_soft_pass` on the host:
    the SAME per-row bodies the device kernels are (`soft_row_norm_body`,
    `exemplar_min_dist_body`, `dist_membership_body`, `soft_row_prep_body`,
    `soft_merge_height_body`, `soft_outlier_body`, `soft_prob_body`,
    `soft_combine_body`), run over the rows in chunks across the host cores
    (rows are independent: one row's answer reads no other row). Lane
    cov-audit-all (2026-12-01): this function restated every kernel's math
    beside its device line; it now calls the bodies (AGENTS.md "One body per
    operation"), with the same order of every operation, so bits do not
    change. `rows` (n_rows x n), `x` (the training rows), `parents` and
    `lambdas` are read in place through the caller's buffers."""
    var ns = pd.n_selected_clusters
    var nx = pd.n_exemplars
    var nl = Int(pd.n_leaves)
    var cells = n_rows * ns
    # copy_rows: the exemplar rows, then their norms (the device's
    # row-norm kernel over the exemplars)
    var ex = List[Float32](capacity=nx * n)
    for j in range(nx):  # driver-loop: over the exemplars (a gather of whole rows)
        for f in range(n):
            ex.append(x[unsafe_offset=Int(pd.exemplar_idx[j]) * n + f])
    var exp_ = rebind[SoftF32](ex.unsafe_ptr())
    var enorm = List[Float32](length=nx, fill=Float32(0.0))
    var enp = rebind[SoftF32](enorm.unsafe_ptr())
    for j in range(nx):  # driver-loop: over the exemplars, the body the device kernel runs per exemplar
        enp.unsafe_store(j, soft_row_norm_body(exp_, j, n))
    var rnorm = List[Float32](length=n_rows, fill=Float32(0.0))
    var min_dist = List[Float32](length=cells, fill=Float32(0.0))
    var dist_mv = List[Float32](length=cells, fill=Float32(0.0))
    var row_lambda = List[Float32](length=n_rows, fill=Float32(0.0))
    var row_death = List[Float32](length=n_rows, fill=Float32(0.0))
    var heights = List[Float32](length=cells, fill=Float32(0.0))
    var outlier = List[Float32](length=cells, fill=Float32(0.0))
    var prob = List[Float32](length=n_rows, fill=Float32(0.0))
    var out = List[Float32](length=cells, fill=Float32(0.0))
    var rp = rebind[SoftF32](rows)
    var rnp = rebind[SoftF32](rnorm.unsafe_ptr())
    var offp = rebind[SoftI32](pd.exemplar_label_offsets.unsafe_ptr())
    var mdp = rebind[SoftF32](min_dist.unsafe_ptr())
    var dmp = rebind[SoftF32](dist_mv.unsafe_ptr())
    var mrip = rebind[SoftI32](min_mr_inds.unsafe_ptr())
    var plp = rebind[SoftF32](prediction_lambdas.unsafe_ptr())
    var parp = rebind[SoftI32](parents)
    var iicp = rebind[SoftI32](pd.index_into_children.unsafe_ptr())
    var lamp = rebind[SoftF32](lambdas)
    var deap = rebind[SoftF32](pd.deaths.unsafe_ptr())
    var selp = rebind[SoftI32](pd.selected_clusters.unsafe_ptr())
    var rlp = rebind[SoftF32](row_lambda.unsafe_ptr())
    var rdp = rebind[SoftF32](row_death.unsafe_ptr())
    var hp = rebind[SoftF32](heights.unsafe_ptr())
    var op = rebind[SoftF32](outlier.unsafe_ptr())
    var pp = rebind[SoftF32](prob.unsafe_ptr())
    var outp = rebind[SoftF32](out.unsafe_ptr())
    var md = Int32(mode)
    var tasks = host_predict_task_count_work(n_rows, n_rows * (2 * n * nx + 64 * ns + 64))
    var chunk = host_predict_chunk(n_rows, tasks)
    # a table metric's smallest exemplar distances first, over the same tasks' rows; the pass below then keeps them (the
    # euclidean call pays one compare a task)
    var tabled = metric != HDB_METRIC_EUCLIDEAN
    if tabled:
        var unfit = List[Bool](length=max(tasks, 1), fill=False)

        def _nearest(c: Int) {imm rp, imm exp_, imm offp, imm mdp, mut unfit, imm chunk, imm n_rows, imm n, imm nx, imm ns, imm metric}:
            for r in range(c * chunk, min((c + 1) * chunk, n_rows)):  # native data loop (this task's rows)
                if not metric_exemplar_row_host(rp, exp_, nx, n, offp, ns, metric, r, mdp):
                    unfit[c] = True

        host_parallelize(_nearest, max(tasks, 1))
        for c in range(len(unfit)):  # small-loop(one flag a task)
            if unfit[c]:
                raise Error("ValueError: mojolearn HDBSCAN: metric='" + hdb_metric_name(metric) + "' has no finite float32 "
                    + "value for some point and exemplar; rescale the data")

    def _rows(c: Int) {imm rp, imm rnp, imm exp_, imm enp, imm offp, imm mdp, imm dmp, imm mrip, imm plp, imm parp, imm iicp, imm lamp, imm deap, imm selp, imm rlp, imm rdp, imm hp, imm op, imm pp, imm outp, imm md, imm chunk, imm n_rows, imm n, imm ns, imm nl, imm row0, imm tabled}:
        var lo = c * chunk
        var hi = min(lo + chunk, n_rows)
        if not tabled:
            for r in range(lo, hi):
                rnp.unsafe_store(r, soft_row_norm_body(rp, r, n))
                exemplar_min_dist_body(rp, rnp, exp_, enp, offp, r, n, ns, mdp)
        for r in range(lo, hi):
            dist_membership_body(mdp, r, ns, dmp)
            soft_row_prep_body(md, mrip, plp, parp, iicp, lamp, deap, nl, row0, r, rlp, rdp)
            soft_merge_height_body(md, mrip, parp, iicp, lamp, selp, rlp, row0, r, ns, hp)
            soft_outlier_body(md, hp, rdp, r, ns, op)
            soft_prob_body(md, hp, rlp, deap, selp, nl, r, ns, pp)
            soft_combine_body(md, op, dmp, pp, r, ns, outp)
            comptime if HDBH_PREDICT_SABOTAGE:
                # THE SABOTAGE ARM: the lowest bit of every membership cell.
                # Wrong on purpose.
                for k in range(r * ns, (r + 1) * ns):
                    var v = outp.unsafe_load(k)
                    outp.unsafe_store(k, bitcast[DType.float32](bitcast[DType.uint32](v) ^ UInt32(1)))

    if n_rows > 0:
        if tasks == 1:
            _rows(0)
        else:
            host_parallelize(_rows, tasks)
    # every List the bodies read or wrote through a pointer lives to here
    _ = ex
    _ = enorm
    _ = rnorm
    _ = min_dist
    _ = dist_mv
    _ = row_lambda
    _ = row_death
    _ = heights
    _ = outlier
    _ = prob
    return out^


def _hdbh_soft_pd(
    m: Int,
    n_edges: Int,
    n_clusters: Int,
    var deaths: List[Float32],
    var selected_clusters: List[Int32],
    var index_into_children: List[Int32],
    var exemplar_idx: List[Int32],
    var exemplar_label_offsets: List[Int32],
) -> PredictionData:
    """The prediction data, taking the caller's Lists (lane
    perf-small-fixes: moved in, not copied a second time)."""
    var n_selected = len(selected_clusters)
    var n_exemplars = len(exemplar_idx)
    return PredictionData(
        m, n_edges, n_clusters, n_selected, n_exemplars,
        deaths^, exemplar_idx^, exemplar_label_offsets^,
        selected_clusters^, index_into_children^,
    )


def hdbh_membership_vector(
    x: List[Float32],
    m: Int,
    n: Int,
    input_core: HostF32Ptr,
    labels: HdbhI32Ptr,
    parents: List[Int32],
    tree_lambdas: List[Float32],
    n_edges: Int,
    n_clusters: Int,
    var deaths: List[Float32],
    var selected_clusters: List[Int32],
    var index_into_children: List[Int32],
    var exemplar_idx: List[Int32],
    var exemplar_label_offsets: List[Int32],
    queries: List[Float32],
    nq: Int,
    min_samples: Int,
    metric: Int = HDB_METRIC_EUCLIDEAN,
) raises -> List[Float32]:
    """`soft_clustering.mojo::membership_vector` (cuML
    `soft_clustering.cuh:501-627`) on the host: the refusals in its order,
    `hdbh_approximate_predict` for the nearest neighbor and its lambda,
    then `hdbh_soft_pass`. `input_core` and `labels` are read in place;
    the five prediction-data Lists are moved into the PredictionData."""
    if nq < 1:
        raise Error(
            "hdbscan.membership_vector: points_to_predict has no rows;"
            " refused by name"
        )
    refuse_nonfinite_queries(queries, nq, n)
    var pd = _hdbh_soft_pd(
        m, n_edges, n_clusters, deaths^, selected_clusters^,
        index_into_children^, exemplar_idx^, exemplar_label_offsets^,
    )
    refuse_soft_clustering_inputs(
        parents, tree_lambdas, pd, m, "hdbscan.membership_vector"
    )
    var near = hdbh_approximate_predict_ptr(
        x, m, n, input_core, labels, host_list_ptr(tree_lambdas), m,
        host_list_ptr(pd.deaths), hdbh_i32_ptr(pd.selected_clusters),
        hdbh_i32_ptr(pd.index_into_children), queries, nq, min_samples, metric,
    )
    return hdbh_soft_pass(
        HDBH_SOFT_PREDICT, host_list_ptr(queries), nq, n, host_list_ptr(x),
        hdbh_i32_ptr(parents), host_list_ptr(tree_lambdas), pd,
        near.min_mr_inds, near.prediction_lambdas, 0, metric,
    )


def hdbh_all_points_membership_vectors(
    x: HostF32Ptr,
    m: Int,
    n: Int,
    parents: List[Int32],
    tree_lambdas: List[Float32],
    n_edges: Int,
    n_clusters: Int,
    var deaths: List[Float32],
    var selected_clusters: List[Int32],
    var index_into_children: List[Int32],
    var exemplar_idx: List[Int32],
    var exemplar_label_offsets: List[Int32],
    row0: Int,
    count: Int,
    metric: Int = HDB_METRIC_EUCLIDEAN,
) raises -> List[Float32]:
    """`soft_clustering.mojo::all_points_membership_vectors` (cuML
    `soft_clustering.cuh:385-482`) on the host, training rows `row0 ..
    row0 + count - 1`. `x` (m x n) is read in place through the caller's
    buffer and the rows are its `[row0, row0 + count)` slice (lane
    perf-small-fixes: the per-element row copy is gone)."""
    if count < 1 or row0 < 0 or row0 + count > m:
        raise Error(
            "hdbscan.all_points_membership_vectors: rows " + String(row0)
            + " + " + String(count) + " are outside the " + String(m)
            + " training rows; refused by name"
        )
    var pd = _hdbh_soft_pd(
        m, n_edges, n_clusters, deaths^, selected_clusters^,
        index_into_children^, exemplar_idx^, exemplar_label_offsets^,
    )
    refuse_soft_clustering_inputs(
        parents, tree_lambdas, pd, m, "hdbscan.all_points_membership_vectors"
    )
    return hdbh_soft_pass(
        HDBH_SOFT_ALL_POINTS, x.unsafe_offset(row0 * n), count, n, x,
        hdbh_i32_ptr(parents), host_list_ptr(tree_lambdas), pd,
        List[Int32](), List[Float32](), row0, metric,
    )


@fieldwise_init
struct HdbscanHostMst(Movable):
    var src: List[Int32]
    var dst: List[Int32]
    var weights: List[Float32]
    var rounds: Int


def hdbh_core_given(address: Int, m: Int, k: Int) raises -> List[Float32]:
    """The core distances from k-NN distances found elsewhere (lane w749b: a tree's, cluster/neighbor_search.mojo):
    `core_distances_kernel`'s slot `k - 1` of each of the m rows of the m x k float32 words at `address`, the rows
    across the host's cores, then the guard `hdbh_core_distances` applies."""
    var core = List[Float32](length=m, fill=Float32(0.0))
    var given = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)
    var tasks = max(host_predict_task_count_work(m, m), 1)
    var chunk = host_predict_chunk(m, tasks)

    def _slice(c: Int) {imm given, mut core, imm m, imm k, imm chunk}:
        for row in range(c * chunk, min((c + 1) * chunk, m)):  # native data loop (this task's rows)
            core[row] = given[unsafe_offset=row * k + k - 1]

    host_parallelize(_slice, tasks)
    refuse_nonfinite_host(
        core, "hdbscan.compute_core_dists", "core distances", HDB_SAB_NONE
    )
    return core^


def hdbh_core_distances(
    x: List[Float32], m: Int, n: Int, k: Int
) raises -> List[Float32]:
    """`compute_core_dists`: the k-NN of X against itself, sqrt distances,
    then `core_distances_kernel`'s slot `k - 1`."""
    var dist = List[Float32](length=m * k, fill=Float32(0.0))
    var idx = List[UInt32](length=m * k, fill=UInt32(0))
    seam_host_knn_search(x, m, x, m, n, k, KNN_HOST_METRIC_FROM_IS_SQRT, True, dist, idx)
    var slot = k - 1
    comptime if HDBH_HOST_SABOTAGE:
        # THE SABOTAGE ARM: one neighbor early. Wrong on purpose.
        if slot > 0:
            slot = slot - 1
    var core = List[Float32](capacity=m)
    for row in range(m):
        core.append(dist[row * k + slot])
    refuse_nonfinite_host(
        core, "hdbscan.compute_core_dists", "core distances", HDB_SAB_NONE
    )
    return core^


def hdbh_mutual_reachability(
    x: List[Float32], m: Int, n: Int, core: List[Float32], alpha: Float32
) raises -> List[Float32]:
    """`pairwise_distances` at L2SqrtExpanded, then
    `mutual_reachability_dense_kernel`, written cell by cell into one
    `m x m` array."""
    var norms = host_row_norms_pinned(x, m, n)
    var inv_alpha = identical_div(Float32(1.0), alpha)
    var mr = List[Float32](length=m * m, fill=Float32(0.0))
    var xp = host_list_ptr(x)
    var np = host_list_ptr(norms)
    var cp = host_list_ptr(core)
    var mp = host_list_ptr(mr)
    var tasks = host_predict_task_count_work(m, m * m * (n + 8))
    var chunk = host_predict_chunk(m, tasks)

    def _rows(c: Int) {imm xp, imm np, imm cp, imm mp, imm chunk, imm m, imm n, imm inv_alpha}:
        var lo = c * chunk
        var hi = min(lo + chunk, m)
        for row in range(lo, hi):
            mp.unsafe_store(row * m + row, HDBH_FLOAT32_MAX)
            # Expanded L2 is symmetric.  One task owns each undirected
            # edge and writes its two directed dense cells.
            for col in range(row + 1, m):
                # `host_pinned_distance`, over pointers so row tasks share
                # only immutable inputs and write disjoint dense cells.
                var acc = Float32(0.0)
                for f in range(n):
                    var qv = ftz(xp.unsafe_load(row * n + f))
                    var yv = ftz(xp.unsafe_load(col * n + f))
                    # Tried 2026-10-08 (MOJOLEARN_GRAPH_DIRECT_DISTANCE, run ge123e6f9): (x-y)^2 distances for HDBSCAN's mutual-reachability
                    # MST and the linkage tile; NV/AMD hdbscan istella 1.76x/1.70x, taxi 1.14x/1.16x SLOWER -> deleted. Recoverable at
                    # main 42d1e42c6; row in docs/apple-fast/EXPERIMENTS.md.
                    acc = ftz(identical_mul_add(qv, yv, acc))
                var d = ftz(identical_mul_add(
                    Float32(-2.0), acc,
                    ftz(ftz(np.unsafe_load(row)) + ftz(np.unsafe_load(col))),
                ))
                # Tried 2026-10-08 (MOJOLEARN_GRAPH_DIRECT_DISTANCE, run ge123e6f9): (x-y)^2 distances for HDBSCAN's mutual-reachability
                # MST and the linkage tile; NV/AMD hdbscan istella 1.76x/1.70x, taxi 1.14x/1.16x SLOWER -> deleted. Recoverable at
                # main 42d1e42c6; row in docs/apple-fast/EXPERIMENTS.md.
                if d <= Float32(0.0):
                    d = Float32(0.0)
                d = ftz(identical_sqrt(d))
                var value = mr_max3(
                    cp.unsafe_load(row), cp.unsafe_load(col),
                    mr_scale(inv_alpha, d), HDB_SAB_NONE,
                )
                mp.unsafe_store(row * m + col, value)
                mp.unsafe_store(col * m + row, value)

    if tasks == 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    # Keep the owner alive while untracked pointers are consumed by row tasks.
    _ = norms^
    var n_nan = 0
    for cell in range(m * m):
        if mr[cell] != mr[cell]:
            n_nan += 1
    if n_nan != 0:
        raise Error(
            "hierarchy.pairwise_distances: " + String(n_nan) + " of "
            + String(m * m) + " distance cells are NaN (a non-finite input"
            " row, or two rows whose squared norms overflow Float32); remove"
            " the non-finite rows or rescale the data"
        )
    refuse_nonfinite_host(
        mr, "hdbscan.build_mr_linkage", "mutual reachability cells", HDB_SAB_NONE
    )
    return mr^


def hdbh_boruvka(mr: List[Float32], m: Int) raises -> HdbscanHostMst:
    """`MST_solver.solve` on the dense graph (`symmetrize_output=False`,
    colors initialized), serially. Returns the edges in the order
    `compact_new_edges_kernel` appends them (rounds ascending, vertex
    ascending within a round) and the round count, which includes the final
    round that finds nothing."""
    var color = List[Int](capacity=m)
    for v in range(m):
        color.append(v)
    var src = List[Int32]()
    var dst = List[Int32]()
    var weights = List[Float32]()
    var rounds = 0
    var cand = List[Int](length=m, fill=-1)
    var cand_wk = List[Int32](length=m, fill=HDBH_KEY_SENTINEL)
    var cand_lo = List[Int32](length=m, fill=Int32(0))
    var cand_hi = List[Int32](length=m, fill=Int32(0))
    var cmin_wk = List[Int32](length=m, fill=HDBH_KEY_SENTINEL)
    var cmin_lo = List[Int32](length=m, fill=Int32(0))
    var cmin_hi = List[Int32](length=m, fill=Int32(0))
    # The m x m scan reads the matrix and the colors through pointers (its inner loop makes no test a list's index could
    # add); each row's answer goes into the lists themselves, one task its own rows.
    var mrp = rebind[MutPointer[Float32, MutUntrackedOrigin]](mr.unsafe_ptr())
    var colorp = rebind[MutPointer[Int, MutUntrackedOrigin]](color.unsafe_ptr())
    var tasks = host_predict_task_count_work(m, 8 * m * m)
    var chunk = host_predict_chunk(m, tasks)

    for _it in range(m):

        def _vertex_min(task: Int) {imm mrp, imm colorp, mut cand, mut cand_wk, mut cand_lo, mut cand_hi, imm chunk, imm m}:
            var lo_u = task * chunk
            var hi_u = min(lo_u + chunk, m)
            for u in range(lo_u, hi_u):
                var best = -1
                var bwk = HDBH_KEY_SENTINEL
                var blo = Int32(0x7FFFFFFF)
                var bhi = Int32(0x7FFFFFFF)
                var cu = colorp.unsafe_load(u)
                var base = u * m
                for j in range(m):
                    if colorp.unsafe_load(j) == cu:
                        continue
                    var wk = weight_order_key(mrp.unsafe_load(base + j))
                    var edge_l = edge_lo(Int32(u), Int32(j))
                    var edge_h = edge_hi(Int32(u), Int32(j))
                    if triple_less(wk, edge_l, edge_h, bwk, blo, bhi):
                        bwk = wk
                        blo = edge_l
                        bhi = edge_h
                        best = j
                if bwk == HDBH_KEY_SENTINEL:
                    best = -1
                cand[u] = best
                cand_wk[u] = bwk
                cand_lo[u] = blo
                cand_hi[u] = bhi

        # kernel_min_edge_per_vertex: the minimum triple over a vertex's
        # row, restricted to edges leaving its color.
        for c in range(m):
            cmin_wk[c] = HDBH_KEY_SENTINEL
            cmin_lo[c] = Int32(0x7FFFFFFF)
            cmin_hi[c] = Int32(0x7FFFFFFF)
        if tasks > 1:
            host_parallelize(_vertex_min, tasks)
        else:
            _vertex_min(0)
        # Preserve min_edge_per_color's original ascending-vertex fold.  The
        # parallel region changes only where each independent row scan runs.
        for u in range(m):
            var best = cand[u]
            var bwk = cand_wk[u]
            var blo = cand_lo[u]
            var bhi = cand_hi[u]
            var cu = color[u]
            # min_edge_{,lo_,hi_}per_color: the color's minimum triple.
            if best >= 0 and triple_less(bwk, blo, bhi, cmin_wk[cu], cmin_lo[cu], cmin_hi[cu]):
                cmin_wk[cu] = bwk
                cmin_lo[cu] = blo
                cmin_hi[cu] = bhi
        # min_edge_per_supervertex, at symmetrize_output = False.
        var added = 0
        var new_src = List[Int32]()
        var new_dst = List[Int32]()
        for u in range(m):
            var j = cand[u]
            if j < 0:
                continue
            var cu = color[u]
            if not (
                cand_wk[u] == cmin_wk[cu]
                and cand_lo[u] == cmin_lo[cu]
                and cand_hi[u] == cmin_hi[cu]
            ):
                continue
            var cj = color[j]
            var add_edge = True
            if cand[j] == u:
                var j_is_min = (
                    cand_wk[j] == cmin_wk[cj]
                    and cand_lo[j] == cmin_lo[cj]
                    and cand_hi[j] == cmin_hi[cj]
                )
                if j_is_min and cu > cj:
                    add_edge = False
            if add_edge:
                new_src.append(Int32(u))
                new_dst.append(Int32(j))
                added += 1
        rounds += 1
        if added == 0:
            break
        for e in range(added):
            var u = Int(new_src[e])
            var j = Int(new_dst[e])
            src.append(Int32(u))
            dst.append(Int32(j))
            weights.append(mr[u * m + j])
        # label_prop: every vertex takes the smallest color of its merged
        # component. A union-find over the old colors and the new edges.
        var parent = List[Int](capacity=m)
        for v in range(m):
            parent.append(v)
        for e in range(added):
            var a = color[Int(new_src[e])]
            var b = color[Int(new_dst[e])]
            while parent[a] != a:
                a = parent[a]
            while parent[b] != b:
                b = parent[b]
            if a != b:
                if a < b:
                    parent[b] = a
                else:
                    parent[a] = b
        for v in range(m):
            var r = color[v]
            while parent[r] != r:
                r = parent[r]
            color[v] = r
    if len(src) != m - 1:
        raise Error(
            "hierarchy.build_sorted_mst: the MST has " + String(len(src))
            + " edges for " + String(m) + " vertices; a spanning tree has m - 1"
        )
    return HdbscanHostMst(src^, dst^, weights^, rounds)


def hdbh_sparse_prim(
    x: List[Float32], m: Int, n: Int, core: List[Float32], alpha: Float32
) raises -> HdbscanHostMst:
    """DEVIATION 1620 on the CPU: the dense graph's minimum spanning tree
    under (weight key, lo, hi) with no m x m array, by Prim. Each edge's
    weight is `hdbh_mutual_reachability`'s cell (`mr_edge_weight` over the
    pinned chain; vectors run across eight edges, never along a fold). The
    tree under a total order is unique, so it is `hdbh_boruvka`'s edge for
    edge; returned sorted by (weight key, lo, hi) and oriented (lo, hi),
    with the dense solver's round count replayed on the tree."""
    var norms = host_row_norms_pinned(x, m, n)
    var inv_alpha = identical_div(Float32(1.0), alpha)
    var xt = List[Float32](length=m * n, fill=Float32(0.0))
    for v in range(m):
        for f in range(n):
            xt[f * m + v] = ftz(x[v * n + f])
    var in_tree = List[UInt8](length=m, fill=UInt8(0))
    var bwk = List[Int32](length=m, fill=HDBH_KEY_SENTINEL)
    var blo = List[Int32](length=m, fill=Int32(0x7FFFFFFF))
    var bhi = List[Int32](length=m, fill=Int32(0x7FFFFFFF))
    var bw = List[Float32](length=m, fill=Float32(0.0))
    var n_chunks = (m + HDBH_PRIM_CHUNK - 1) // HDBH_PRIM_CHUNK
    var ch_arg = List[Int](length=n_chunks, fill=-1)
    var ch_bad = List[Int](length=n_chunks, fill=-1)
    var xtp = host_list_ptr(xt)
    var nrp = host_list_ptr(norms)
    var crp = host_list_ptr(core)
    var bwp = host_list_ptr(bw)
    var itp = in_tree.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var wkp = bwk.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var lop = blo.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var hip = bhi.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var lo = List[Int32](capacity=m)
    var hi = List[Int32](capacity=m)
    var w = List[Float32](capacity=m)
    var tasks = host_predict_task_count_work(n_chunks, 2 * m * (n + 8))
    var cur = 0
    in_tree[0] = UInt8(1)
    for _step in range(m - 1):
        var cur_row = List[Float32](length=n, fill=Float32(0.0))
        for f in range(n):
            cur_row[f] = xt[f * m + cur]
        var qp = host_list_ptr(cur_row)
        var n_cur = norms[cur]
        var c_cur = core[cur]

        def _chunk(c: Int) {imm xtp, imm nrp, imm crp, imm bwp, imm itp, imm wkp, imm lop, imm hip, mut ch_arg, mut ch_bad, imm qp, imm cur, imm n_cur, imm c_cur, imm m, imm n, imm inv_alpha}:
            var v0 = c * HDBH_PRIM_CHUNK
            var v1 = min(v0 + HDBH_PRIM_CHUNK, m)
            var bad = -1
            var v = v0
            while v < v1:
                var width = HDBH_PRIM_W if v + HDBH_PRIM_W <= v1 else 1
                var acc = SIMD[DType.float32, HDBH_PRIM_W](0)
                if width == HDBH_PRIM_W:
                    for f in range(n):
                        var q = SIMD[DType.float32, HDBH_PRIM_W](qp.unsafe_load(f))
                        acc = ftz_v[HDBH_PRIM_W](mul_add_v[HDBH_PRIM_W](
                            q, (xtp.unsafe_offset(f * m).unsafe_offset(v)).unsafe_load[width=HDBH_PRIM_W](), acc
                        ))
                else:
                    var a1 = Float32(0.0)
                    for f in range(n):
                        a1 = ftz(identical_mul_add(qp.unsafe_load(f), xtp.unsafe_load(f * m + v), a1))
                    acc[0] = a1
                for l in range(width):
                    var u = v + l
                    if itp[unsafe_offset=u] != UInt8(0):
                        continue
                    var wt = mr_edge_weight(
                        acc[l], n_cur, nrp.unsafe_load(u), c_cur,
                        crp.unsafe_load(u), inv_alpha, HDB_SAB_NONE,
                    )
                    if (bitcast[DType.uint32](wt) & 0x7F800000) == 0x7F800000:
                        if bad < 0:
                            bad = u
                        continue
                    var wk = weight_order_key(wt)
                    var a = Int32(cur if cur < u else u)
                    var b = Int32(u if cur < u else cur)
                    if triple_less_i(wk, Int(a), Int(b), wkp[unsafe_offset=u], Int(lop[unsafe_offset=u]), Int(hip[unsafe_offset=u])):
                        wkp[unsafe_offset=u] = wk
                        lop[unsafe_offset=u] = a
                        hip[unsafe_offset=u] = b
                        bwp.unsafe_store(u, wt)
                v += width
            var amin = -1
            for u in range(v0, v1):
                if itp[unsafe_offset=u] != UInt8(0):
                    continue
                if amin < 0 or triple_less_i(
                    wkp[unsafe_offset=u], Int(lop[unsafe_offset=u]), Int(hip[unsafe_offset=u]),
                    wkp[unsafe_offset=amin], Int(lop[unsafe_offset=amin]), Int(hip[unsafe_offset=amin]),
                ):
                    amin = u
            ch_arg[c] = amin
            ch_bad[c] = bad

        if tasks > 1:
            host_parallelize(_chunk, n_chunks, 2 * m * (n + 8))
        else:
            for c in range(n_chunks):
                _chunk(c)
        _ = cur_row^
        var nv = -1
        for c in range(n_chunks):
            if ch_bad[c] >= 0:
                raise Error(
                    "hdbscan.build_mr_linkage: the mutual reachability weight"
                    " of rows " + String(cur) + " and " + String(ch_bad[c])
                    + " is NaN or infinite; remove the non-finite rows or"
                    " rescale the data"
                )
            var u = ch_arg[c]
            if u < 0:
                continue
            if nv < 0 or triple_less_i(
                bwk[u], Int(blo[u]), Int(bhi[u]),
                bwk[nv], Int(blo[nv]), Int(bhi[nv]),
            ):
                nv = u
        lo.append(blo[nv])
        hi.append(bhi[nv])
        w.append(bw[nv])
        in_tree[nv] = UInt8(1)
        cur = nv
    var order = sort_edges_total_order(lo, hi, w)
    var slo = List[Int32](capacity=m)
    var shi = List[Int32](capacity=m)
    var sw = List[Float32](capacity=m)
    for t in range(len(order)):
        slo.append(lo[order[t]])
        shi.append(hi[order[t]])
        sw.append(w[order[t]])
    var rounds = boruvka_rounds_on_tree(slo, shi, sw, m)
    _ = xt^
    _ = norms^
    _ = in_tree^
    _ = bwk^
    _ = blo^
    _ = bhi^
    _ = bw^
    _ = ch_arg^
    _ = ch_bad^
    return HdbscanHostMst(slo^, shi^, sw^, rounds)


@fieldwise_init
struct HdbscanHostDendrogram(Movable):
    var children: List[Int32]
    var deltas: List[Float32]
    var sizes: List[Int32]


def hdbh_dendrogram(
    lo: List[Int32], hi: List[Int32], w: List[Float32], n_edges: Int
) -> HdbscanHostDendrogram:
    """`build_dendrogram_host`: a union-find over the sorted MST."""
    var n_leaves = n_edges + 1
    var parent = List[Int](length=2 * n_leaves - 1, fill=-1)
    var size = List[Int](length=2 * n_leaves - 1, fill=0)
    for i in range(n_leaves):
        size[i] = 1
    var next_label = n_leaves
    var children = List[Int32](capacity=2 * n_edges)
    var deltas = List[Float32](capacity=n_edges)
    var sizes = List[Int32](capacity=n_edges)
    for i in range(n_edges):
        var aa = Int(lo[i])
        while parent[aa] != -1:
            aa = parent[aa]
        var bb = Int(hi[i])
        while parent[bb] != -1:
            bb = parent[bb]
        children.append(Int32(aa))
        children.append(Int32(bb))
        deltas.append(w[i])
        sizes.append(Int32(size[aa] + size[bb]))
        size[next_label] = size[aa] + size[bb]
        parent[aa] = next_label
        parent[bb] = next_label
        next_label += 1
    return HdbscanHostDendrogram(children^, deltas^, sizes^)


def hdbh_condense(
    h_children: List[Int32],
    h_delta: List[Float32],
    h_sizes: List[Int32],
    min_cluster_size: Int,
    n_leaves: Int,
) raises -> CondensedHierarchy:
    """`build_condensed_hierarchy` over host lists, its helpers called."""
    if min_cluster_size < 2:
        raise Error(
            "hdbscan.build_condensed_hierarchy: min_cluster_size="
            + String(min_cluster_size)
            + " refused by name; it must be at least 2"
        )
    if min_cluster_size > n_leaves:
        raise Error(
            "hdbscan.build_condensed_hierarchy: min_cluster_size="
            + String(min_cluster_size) + " > n_rows=" + String(n_leaves)
            + " refused by name; no subtree can reach that size"
        )
    var root = 2 * (n_leaves - 1)
    var n_samples = n_leaves
    refuse_nonfinite_host(
        h_delta, "hdbscan.build_condensed_hierarchy", "dendrogram deltas",
        HDB_SAB_NONE,
    )
    var next_label = n_samples + 1
    var node_list = List[Int32]()
    bfs_from_node_host(root, n_samples, h_children, node_list, HDB_SAB_NONE)
    var relabel = List[Int](length=root + 1, fill=0)
    var ignore = List[Int](length=root + 1, fill=0)
    relabel[root] = n_samples
    var out_parent = List[Int32]()
    var out_child = List[Int32]()
    var out_lambda = List[Float32]()
    var out_size = List[Int32]()
    for idx in range(len(node_list)):
        var node = Int(node_list[idx])
        if ignore[node] != 0 or node < n_samples:
            continue
        var left = Int(h_children[(node - n_samples) * 2])
        var right = Int(h_children[(node - n_samples) * 2 + 1])
        var distance = h_delta[node - n_samples]
        var lambda_value = HDBH_FLOAT32_MAX
        if distance > Float32(0.0):
            lambda_value = identical_div(Float32(1.0), distance)
        var left_count = 1
        if left >= n_samples:
            left_count = Int(h_sizes[left - n_samples])
        var right_count = 1
        if right >= n_samples:
            right_count = Int(h_sizes[right - n_samples])
        if left_count >= min_cluster_size and right_count >= min_cluster_size:
            relabel[left] = next_label
            next_label += 1
            _add_edge(
                out_parent, out_child, out_lambda, out_size,
                relabel[node], relabel[left], lambda_value, left_count,
            )
            relabel[right] = next_label
            next_label += 1
            _add_edge(
                out_parent, out_child, out_lambda, out_size,
                relabel[node], relabel[right], lambda_value, right_count,
            )
        elif left_count < min_cluster_size and right_count < min_cluster_size:
            _collapse_host(
                left, node, n_samples, h_children, relabel, ignore,
                out_parent, out_child, out_lambda, out_size, lambda_value,
                HDB_SAB_NONE,
            )
            _collapse_host(
                right, node, n_samples, h_children, relabel, ignore,
                out_parent, out_child, out_lambda, out_size, lambda_value,
                HDB_SAB_NONE,
            )
        elif left_count < min_cluster_size:
            relabel[right] = relabel[node]
            _collapse_host(
                left, node, n_samples, h_children, relabel, ignore,
                out_parent, out_child, out_lambda, out_size, lambda_value,
                HDB_SAB_NONE,
            )
        else:
            relabel[left] = relabel[node]
            _collapse_host(
                right, node, n_samples, h_children, relabel, ignore,
                out_parent, out_child, out_lambda, out_size, lambda_value,
                HDB_SAB_NONE,
            )
    var tree = CondensedHierarchy(n_leaves)
    tree.condense(out_parent, out_child, out_lambda, out_size)
    refuse_nonfinite_host(
        tree.lambdas, "hdbscan.build_condensed_hierarchy",
        "condensed tree lambdas", HDB_SAB_NONE,
    )
    return tree^


def hdbh_stabilities(tree: CondensedHierarchy) raises -> List[Float32]:
    """`compute_stabilities`: `births_init_kernel` then
    `cluster_stability_kernel`, one cluster at a time, its sum in the
    kernel's blocked order (`stability_fold_host`)."""
    var n_clusters = tree.n_clusters
    var n_edges = tree.n_edges
    if n_clusters < 1:
        raise Error(
            "hdbscan.compute_stabilities: n_clusters=" + String(n_clusters)
            + " < 1; the condensed tree has no cluster to score"
        )
    var indptr = utils_parent_csr(tree)
    var births = List[Float32](length=n_clusters, fill=Float32(0.0))
    for i in range(n_edges):
        var child = Int(tree.children[i])
        if child >= tree.n_leaves:
            births[child - tree.n_leaves] = tree.lambdas[i]
    var stab = List[Float32](length=n_clusters, fill=Float32(0.0))
    for c in range(n_clusters):
        var lo = Int(indptr[c])
        var hi = Int(indptr[c + 1])
        var seg_key = stability_order_key_bits(
            bitcast[DType.uint32](HDBH_FLOAT32_MAX)
        )
        for i in range(lo, hi):
            var lam_key = stability_order_key_bits(
                bitcast[DType.uint32](tree.lambdas[i])
            )
            if lam_key < seg_key:
                seg_key = lam_key
        var birth_bits = bitcast[DType.uint32](births[c])
        if c > 0:
            if seg_key < stability_order_key_bits(birth_bits):
                birth_bits = stability_order_unkey_bits(seg_key)
            births[c] = bitcast[DType.float32](birth_bits)
        var birth = bitcast[DType.float32](birth_bits)
        # the device kernel's blocked order (STAB_FOLD partials, then the
        # pairwise tree), the one function both columns' order lives in.
        stab[c] = stability_fold_host(tree.lambdas, tree.sizes, lo, hi, birth)
    return stab^


def hdbh_select(
    tree: CondensedHierarchy,
    stab_in: List[Float32],
    method: Int,
    allow_single_cluster: Bool,
    max_cluster_size: Int,
    cluster_selection_epsilon: Float32,
) raises -> List[Int32]:
    """`select_clusters`: `excess_of_mass` (with `perform_bfs`'s negation)
    or `leaf`, then the epsilon search. Returns `is_cluster`."""
    var n_clusters = tree.n_clusters
    var cluster_tree = make_cluster_tree(tree)
    var n_edges = cluster_tree.n_edges
    var is_cluster = List[Int32](length=n_clusters, fill=Int32(0))
    if method == HDBH_SELECTION_EOM:
        var cluster_sizes = List[Int](length=n_clusters, fill=0)
        for i in range(n_edges):
            var parent = Int(cluster_tree.parents[i])
            var child = Int(cluster_tree.children[i])
            var size = Int(cluster_tree.sizes[i])
            if parent == 0:
                cluster_sizes[0] += size
            if child < 0 or child >= n_clusters:
                raise Error(
                    "hdbscan.excess_of_mass: cluster-tree child " + String(child)
                    + " at edge " + String(i) + " is outside [0, "
                    + String(n_clusters) + ")"
                )
            cluster_sizes[child] = size
        var frontier = List[Int32](length=n_clusters, fill=Int32(0))
        for i in range(n_clusters):
            is_cluster[i] = Int32(1)
        is_cluster[0] = Int32(1) if allow_single_cluster else Int32(0)
        var indptr = select_parent_csr(cluster_tree)
        var stab = stab_in.copy()
        var tree_top = 0 if allow_single_cluster else 1
        var node = n_clusters - 1
        while node >= tree_top:
            var node_stability = stab[node]
            var lo = Int(indptr[node])
            var hi = Int(indptr[node + 1])
            var subtree_stability = Float32(0.0)
            if hi - lo > 0:
                for i in range(lo, hi):
                    var child = Int(cluster_tree.children[i])
                    subtree_stability = ftz(
                        identical_mul_add(Float32(1.0), stab[child], subtree_stability)
                    )
            if (
                subtree_stability > node_stability
                or cluster_sizes[node] > max_cluster_size
            ):
                stab[node] = subtree_stability
                is_cluster[node] = Int32(0)
            else:
                frontier[node] = Int32(1)
            node -= 1
        # perform_bfs
        var n_left = 0
        for i in range(n_clusters):
            n_left += Int(frontier[i])
        while n_left > 0:
            var next_frontier = List[Int32](length=n_clusters, fill=Int32(0))
            for cluster in range(n_clusters):
                if frontier[cluster] == Int32(0):
                    continue
                frontier[cluster] = Int32(0)
                for i in range(Int(indptr[cluster]), Int(indptr[cluster + 1])):
                    var child = Int(cluster_tree.children[i])
                    next_frontier[child] = Int32(1)
                    is_cluster[child] = Int32(0)
            frontier = next_frontier^
            n_left = 0
            for i in range(n_clusters):
                n_left += Int(frontier[i])
    elif method == HDBH_SELECTION_LEAF:
        if n_edges > 0:
            var is_parent = List[Int32](length=n_clusters, fill=Int32(0))
            for i in range(n_edges):
                var p = Int(cluster_tree.parents[i])
                if p >= 0 and p < n_clusters:
                    is_parent[p] = Int32(1)
            for i in range(n_edges):
                var c = Int(cluster_tree.children[i])
                if c >= 0 and c < n_clusters:
                    if is_parent[c] == Int32(0):
                        is_cluster[c] = Int32(1)
    else:
        raise Error(
            "HDBSCAN: cluster_selection_method="
            + String(method)
            + " is not a cluster selection method; pass 0 (eom)"
            " or 1 (leaf)"
        )
    var n_selected = 0
    for i in range(n_clusters):
        if is_cluster[i] != Int32(0):
            n_selected += 1
    if cluster_selection_epsilon != Float32(0.0) and n_edges > 0:
        var epsilon_search = n_selected != 0
        if method == HDBH_SELECTION_EOM and n_selected == 1:
            if is_cluster[0] != Int32(0) and allow_single_cluster:
                epsilon_search = False
        if epsilon_search:
            # DEVIATION 5115: the GPU route's own host function.
            cluster_epsilon_search_host(
                cluster_tree, is_cluster, n_clusters,
                cluster_selection_epsilon, allow_single_cluster,
            )
    return is_cluster^


def hdbh_fit(
    x: List[Float32],
    m: Int,
    n: Int,
    min_samples: Int,
    min_cluster_size: Int,
    max_cluster_size_in: Int,
    alpha: Float32,
    allow_single_cluster: Bool,
    method: Int,
    cluster_selection_epsilon: Float32,
    metric: Int,
    graph: Int = HDBH_GRAPH_AUTO,
    mst_from: Int = 0,
    mst_to: Int = 0,
    mst_distance: Int = 0,
    knn_given: Int = 0,
    knn_width: Int = 0,
) raises -> HdbscanHostFit:
    """`hdbscan_fit_host` then `fit_hdbscan`, in their order. `graph` as
    `build_mr_linkage`'s (DEVIATION 1620). `mst_*` as `fit_hdbscan`'s (lane
    w530-t16, gen_min_span_tree; 0: not asked): the sorted, oriented MST the
    dendrogram reads (`lo`, `hi`, `w` below) copied into the caller's words."""
    if m < 2:
        raise Error("hdbscan_fit_host needs n_rows >= 2, got " + String(m))
    if n < 1:
        raise Error("hdbscan_fit_host needs n_cols >= 1, got " + String(n))
    if min_samples > m:
        raise Error(
            "hdbscan.fit_hdbscan: min_samples must be at most the number of"
            " samples in X (min_samples=" + String(min_samples)
            + ", n_rows=" + String(m) + ")"
        )
    hdb_metric_check(metric, m, n)
    # a metric with no euclidean form: its distance table's stages (metric_table_host.mojo); one compare a fit otherwise
    var tabled = metric != HDBH_METRIC_L2_SQRT_EXPANDED
    if method != HDBH_SELECTION_EOM and method != HDBH_SELECTION_LEAF:
        raise Error(
            "HDBSCAN: cluster_selection_method=" + String(method)
            + " is not a cluster selection method; pass 0 (eom)"
            " or 1 (leaf)"
        )
    # effective_min_samples
    if min_samples < 1:
        raise Error(
            "hdbscan: min_samples=" + String(min_samples) + " refused by"
            " name; it must be at least 1"
        )
    var k = min_samples + 1
    if min_samples + 1 > m:
        k = m
    var use_sparse = graph == HDBH_GRAPH_SPARSE or (
        graph == HDBH_GRAPH_AUTO and m > HDBH_PAIRWISE_MAX_ROWS
    )
    if graph != HDBH_GRAPH_AUTO and graph != HDBH_GRAPH_DENSE and graph != HDBH_GRAPH_SPARSE:
        raise Error(
            "hdbscan.build_mr_linkage: graph=" + String(graph)
            + " refused by name; 0 (auto), 1 (dense) or 2 (sparse)"
        )
    if m > HDBH_PAIRWISE_MAX_ROWS and not use_sparse and not tabled:
        raise Error(
            "hdbscan.build_mr_linkage: n_rows=" + String(m) + " > "
            + String(HDBH_PAIRWISE_MAX_ROWS)
            + "; the dense mutual reachability graph is m * m cells (the"
            " dense arm was asked for by name); pass graph=0 (the default),"
            " which takes the sparse arm"
        )
    if not (alpha > Float32(0.0)) or alpha > HDBH_FLOAT32_MAX:
        raise Error(
            "HDBSCAN: alpha=" + String(alpha)
            + " is refused; alpha must be finite and strictly"
            " positive (1.0, the default, leaves the distances unweighted)"
        )

    var core: List[Float32]
    if knn_given != 0:
        # lane w749b (algorithm='kd_tree' / 'ball_tree'): the core distances from k-NN distances found by a tree
        # (cluster/neighbor_search.mojo), m x k at `knn_given`; one compare a fit otherwise
        if knn_width != k:
            raise Error("hdbscan.fit_hdbscan: the given k-NN distances are " + String(knn_width)
                + " wide and the fit's k is " + String(k))
        core = hdbh_core_given(knn_given, m, k)
    elif tabled:
        core = metric_core_host(x, m, n, k, metric)
    else:
        core = hdbh_core_distances(x, m, n, k)
    var n_edges = m - 1
    var lo = List[Int32](capacity=n_edges)
    var hi = List[Int32](capacity=n_edges)
    var w = List[Float32](capacity=n_edges)
    var mst_rounds: Int
    if tabled:
        var tree_edges = metric_mst_host(x, m, n, core, alpha, metric)
        mst_rounds = tree_edges.rounds
        swap(lo, tree_edges.lo)
        swap(hi, tree_edges.hi)
        swap(w, tree_edges.weights)
    elif use_sparse:
        # DEVIATION 1620: already sorted by (weight key, lo, hi), oriented.
        var sp = hdbh_sparse_prim(x, m, n, core, alpha)
        mst_rounds = sp.rounds
        lo = sp.src.copy()
        hi = sp.dst.copy()
        w = sp.weights.copy()
    else:
        var mr = hdbh_mutual_reachability(x, m, n, core, alpha)
        var mst = hdbh_boruvka(mr, m)
        _ = mr^
        mst_rounds = mst.rounds

        # coo_sort_by_weight, then the orientation.
        var keys = List[UInt64](capacity=n_edges)
        var order = List[Int](capacity=n_edges)
        for i in range(n_edges):
            var u = mst.src[i]
            var v = mst.dst[i]
            keys.append(pack_edge_key(weight_order_key(mst.weights[i]), edge_lo(u, v), edge_hi(u, v)))
            order.append(i)
        merge_sort_u64_with_index_host(keys, order)
        for t in range(n_edges):
            var i = order[t]
            lo.append(edge_lo(mst.src[i], mst.dst[i]))
            hi.append(edge_hi(mst.src[i], mst.dst[i]))
            w.append(mst.weights[i])

    var dendro = hdbh_dendrogram(lo, hi, w, n_edges)
    if metric == HDB_METRIC_PRECOMPUTED:
        # a missing distance is answered as the infinity it was given as (metric_table_cells.mojo MISSING DISTANCES);
        # the dendrogram has read the weights and nothing below reads either list but the copies out
        metric_shown_host(core)
        metric_shown_host(w)
    if mst_from != 0 and n_edges > 0:
        # lane w530-t16 (gen_min_span_tree): the MST as the fit holds it, three copies
        unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=mst_from), src=lo.unsafe_ptr(),
                      count=n_edges)
        unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=mst_to), src=hi.unsafe_ptr(),
                      count=n_edges)
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=mst_distance),
                      src=w.unsafe_ptr(), count=n_edges)
    var tree = hdbh_condense(
        dendro.children, dendro.deltas, dendro.sizes, min_cluster_size, m
    )
    var stab = hdbh_stabilities(tree)
    var max_cluster_size = max_cluster_size_in
    if max_cluster_size <= 0:
        max_cluster_size = m
    var is_cluster = hdbh_select(
        tree, stab, method, allow_single_cluster, max_cluster_size,
        cluster_selection_epsilon,
    )

    var n_clusters = tree.n_clusters
    var label_map = List[Int32](length=n_clusters, fill=Int32(-1))
    var n_selected = 0
    for i in range(n_clusters):
        if is_cluster[i] != Int32(0):
            label_map[i] = Int32(n_selected)
            n_selected += 1
    var in_clusters = List[Int32](length=m + n_clusters, fill=Int32(0))
    for i in range(n_clusters):
        if is_cluster[i] != Int32(0):
            in_clusters[i + m] = Int32(1)
    var raw = do_labelling_on_host(
        tree, in_clusters, m, allow_single_cluster, cluster_selection_epsilon
    )
    var labels = List[Int32](capacity=m)
    var n_outliers = 0
    for i in range(m):
        var l = raw[i]
        if l != Int32(-1):
            labels.append(label_map[Int(l)])
        else:
            labels.append(Int32(-1))
        if labels[i] == Int32(-1):
            n_outliers += 1
    var inverse_label_map = List[Int32](capacity=n_selected)
    for i in range(n_clusters):
        if is_cluster[i] != Int32(0):
            inverse_label_map.append(Int32(i))
    var n_condensed = tree.n_clusters
    return HdbscanHostFit(
        labels^, core^, n_selected, n_outliers, mst_rounds, n_condensed,
        tree^, inverse_label_map^,
    )
