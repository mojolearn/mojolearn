# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""cuML's HDBSCAN runner: linkage, condense, extract, score, relabel.

Reference: `cuml-v26.08.00/cpp/src/hdbscan/runner.h` (cuML `265b9da`):
`build_linkage` (`:54-150`) and `_fit_hdbscan` (`:152-234`).
Steps run in the reference order.

WHAT THE REFERENCE `build_linkage` DOES THAT THIS ONE DOES NOT, AND WHY. The reference
`:66-113` fills a `mutual_reachability_params` and, inside it, an
`all_neighbors_params` carrying `overlap_factor`, `n_clusters` and either
`brute_force_params` or `nn_descent_params`. That whole block is the
26.08 all-neighbors graph builder, which exists to build the mutual
reachability graph on datasets larger than device memory by partitioning
the data into overlapping clusters (`hdbscan.hpp:159-176`). It reaches
`cuvs::neighbors::all_neighbors::build`, which the pinned cuVS checkout
(`94c2819`) does not have at all, and it is the SPARSE graph path
DEVIATION 1600 refuses. `hdbscan/NOT_IMPLEMENTED.tsv` has the row, and
`GRAPH_BUILD_ALGO::NN_DESCENT` is refused BY NAME rather than downgraded
to brute force.

WHAT SURVIVES OF IT, AND IT IS THE PART THAT CHANGES THE ANSWER: their
`min_samples + 1` adjustment and its clamp (`:68-80`),

    // (min_samples+1) is used to account for self-loops in the KNN graph
    // and be consistent with scikit-learn-contrib.
    if (min_samples + 1 > m) { warn; min_samples = m; }
    else                     { min_samples = min_samples + 1; }

which is why the core distance is the distance to the `min_samples`-th
neighbour EXCLUDING self. Kept exactly, warning included.

THE HOST/DEVICE SPLIT, stated once for the whole lane. cuML 26.08 put
`condense` and the labelling on the host (`condense.cuh:92-212`,
`extract.cuh:88-167`). Ours runs every stage of the fit on the device
(lane cgr2-hdbscan, 2026-10-03): the distances, MST and mutual
reachability (`build_mr_linkage`), the condensed tree
(`tree_device.mojo`), the stabilities, the Excess-of-Mass or leaf
selection and the epsilon search (`select.mojo`), the labelling, the
stability scores, the label remap and the probabilities (`extract.mojo`).
The only transfers after the input are a few scalar sizes (the split count,
the cluster-tree depth, the selected count) and the outputs, downloaded
once at the end. The CPU column (`hdbscan/host/hdbscan_host_oracle.mojo`)
runs the same stages as host loops in the same orders.
"""

from max.gpu.host import DeviceBuffer, DeviceContext
from core.transfer import TRANSFER_TIER_IDENTICAL, transfer_download_f32_list

#: The pinned download stages of this module and tier (core/transfer.mojo).
comptime _XFER_POOL = "MojolearnHdbscanRunnerTransferStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL else "MojolearnHdbscanRunnerTransferStagesFastV1"

from core.identity_trace import IdentityTrace
from hdbscan.hdbscan_metric import HDB_METRIC_PRECOMPUTED, hdb_metric_check, hdb_metric_name
from hdbscan.impl.detail.metric_table import metric_shown_device
from hdbscan.checks.mutual_reachability_dense import MR_TPB
from hdbscan.impl.cluster.detail.single_linkage import (
    MR_GRAPH_AUTO,
    build_mr_linkage,
)
from hdbscan.impl.condensed_hierarchy import CondensedHierarchy
from hdbscan.impl.detail.condense import (
    build_condensed_hierarchy,
    download_condensed,
)
from hdbscan.impl.detail.extract import ExtractOutput, extract_clusters
from hdbscan.impl.detail.idn_switches import IDN_HDB_ONE_SYNC
from hdbscan.impl.detail.tree_device import (
    td_stage_f32,
    td_stage_i32,
    td_take_f32,
    td_take_i32,
)
from hdbscan.impl.detail.reachability import CORE_TPB
from hdbscan.impl.detail.select import (
    CLUSTER_SELECTION_EOM,
    CLUSTER_SELECTION_LEAF,
    SELECT_TPB,
)
from hdbscan.impl.detail.stabilities import STAB_TPB
from hierarchy.impl.cluster.detail.connectivities import (
    DISTANCE_L2_SQRT_EXPANDED,
)
from neighbors.checks.pinned_distance_tile import PINNED_TILE_TPB
from std.sys import is_defined
from std.time import perf_counter_ns

#: Stage timers: `-D MOJOLEARN_STAGE_TIMES` builds print stage walls; default
#: builds compile them out. Before (lane envgate-classical-deviceplan,
#: plan ENV_GATES_2026-11-15 (git history)): a getenv per fit / call.
comptime STAGE_TIMES_ON = is_defined["MOJOLEARN_STAGE_TIMES"]()


comptime GRAPH_BUILD_BRUTE_FORCE_KNN = 0
comptime GRAPH_BUILD_NN_DESCENT = 1
"""`hdbscan.hpp:127` `enum GRAPH_BUILD_ALGO { BRUTE_FORCE_KNN, NN_DESCENT }`.
`BRUTE_FORCE_KNN` is their default (`:198`) and the only value this lane
accepts; NN_DESCENT is refused by name in `fit_hdbscan`."""


@fieldwise_init
struct HDBSCANParams(Copyable, Movable):
    """`hdbscan.hpp:129-140` `RobustSingleLinkageParams` plus `:192-199`
    `HDBSCANParams`, minus `build_params` (the all-neighbors graph
    builder, refused; see this file's header). Their defaults are in
    `default_hdbscan_params`."""

    var min_samples: Int
    var min_cluster_size: Int
    var max_cluster_size: Int
    var cluster_selection_epsilon: Float32
    var allow_single_cluster: Bool
    var alpha: Float32
    var cluster_selection_method: Int
    var build_algo: Int


def default_hdbscan_params() -> HDBSCANParams:
    """`hdbscan.hpp:132-140` and `:197-198`, value for value:
    `min_samples = 5`, `min_cluster_size = 5`, `max_cluster_size = 0`,
    `cluster_selection_epsilon = 0.0`, `allow_single_cluster = false`,
    `alpha = 1.0`, `cluster_selection_method = EOM`,
    `build_algo = BRUTE_FORCE_KNN`."""
    return HDBSCANParams(
        5, 5, 0, Float32(0.0), False, Float32(1.0),
        CLUSTER_SELECTION_EOM, GRAPH_BUILD_BRUTE_FORCE_KNN,
    )


struct HDBSCANOutput(Movable):
    """`hdbscan.hpp:203-...`'s `hdbscan_output` plus
    `robust_single_linkage_output`, reduced to what rung 1 produces.
    `probabilities` is computed on the device with the rest
    (DEVIATION 5116)."""

    var n_clusters: Int
    var n_outliers: Int
    var n_boruvka_rounds: Int
    var labels: List[Int32]
    """`n_rows`, FINAL labels: `0 .. n_clusters-1` or `-1` for noise,
    after their `runner.h:226-233` remap through `label_map`."""
    var raw_labels: List[Int32]
    """`n_rows`, the CONDENSED cluster ids the labelling returned,
    before the remap. Recorded so a card diff can separate a selection
    difference from a numbering one."""
    var core_dists: List[Float32]
    var stabilities: List[Float32]
    """`n_clusters`, `get_stability_scores`' normalized output."""
    var tree_stabilities: List[Float32]
    """`n_condensed_clusters`, AFTER Excess of Mass mutated it."""
    var is_cluster: List[Int32]
    var inverse_label_map: List[Int32]
    var condensed: CondensedHierarchy
    var probabilities: List[Float32]
    """`n_rows`, `Membership::get_probabilities` computed on the device
    (`extract.mojo::probabilities_kernel`, DEVIATION 5116)."""

    def __init__(
        out self,
        n_clusters: Int,
        n_outliers: Int,
        n_boruvka_rounds: Int,
        var labels: List[Int32],
        var raw_labels: List[Int32],
        var core_dists: List[Float32],
        var stabilities: List[Float32],
        var tree_stabilities: List[Float32],
        var is_cluster: List[Int32],
        var inverse_label_map: List[Int32],
        var condensed: CondensedHierarchy,
        var probabilities: List[Float32],
    ):
        self.n_clusters = n_clusters
        self.n_outliers = n_outliers
        self.n_boruvka_rounds = n_boruvka_rounds
        self.labels = labels^
        self.raw_labels = raw_labels^
        self.core_dists = core_dists^
        self.stabilities = stabilities^
        self.tree_stabilities = tree_stabilities^
        self.is_cluster = is_cluster^
        self.inverse_label_map = inverse_label_map^
        self.condensed = condensed^
        self.probabilities = probabilities^


def effective_min_samples(min_samples: Int, m: Int) raises -> Int:
    """`runner.h:68-80`, the `min_samples + 1` self-loop adjustment and
    its clamp. Returns the `k` the k-NN actually runs at.

    Their warning text, printed rather than logged because this tree has
    no logger: "min_samples (%d) must be less than the number of samples
    in X (%zu), setting min_samples to %zu".

    THE CLAMP IS THEIRS AND IT IS NOT THE SAME AS THEIR MESSAGE. `:77`
    sets `linkage_params.min_samples = m`, not `m - 1`, while the warning
    says it is setting it to `m - 1`. `m` is the right value -- a k-NN
    over `m` points can return at most `m` neighbours including self --
    and the message is what is wrong. Transcribed with THEIR value and
    THEIR text, and the discrepancy is named here rather than silently
    corrected in one direction or the other.
    """
    if min_samples < 1:
        raise Error(
            "hdbscan: min_samples=" + String(min_samples) + " refused by"
            " name; it must be at least 1. The core distance is the k-th"
            " order statistic of a row's distances and there is no 0-th"
        )
    if min_samples + 1 > m:
        print(
            "hdbscan warning: min_samples (" + String(min_samples) + ") must"
            " be less than the number of samples in X (" + String(m) + "),"
            " setting min_samples to " + String(m - 1)
            + " (runner.h:71-77; the clamp their code applies is m = "
            + String(m) + ", which is the value used here)"
        )
        return m
    return min_samples + 1


def fit_hdbscan(
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    mut x_host: List[Float32],
    mut x: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    metric: Int,
    params: HDBSCANParams,
    tile_tpb: Int = PINNED_TILE_TPB,
    mst_tpb: Int = 256,
    mr_tpb: Int = MR_TPB,
    core_tpb: Int = CORE_TPB,
    stab_tpb: Int = STAB_TPB,
    select_tpb: Int = SELECT_TPB,
    graph: Int = MR_GRAPH_AUTO,
    mst_from: Int = 0,
    mst_to: Int = 0,
    mst_distance: Int = 0,
    knn_given: Int = 0,
    knn_width: Int = 0,
    labels_there: Int = 0,
) raises -> HDBSCANOutput:
    """`runner.h:152-234` `_fit_hdbscan`, with their `build_linkage`
    (`:54-150`) inlined at the point their `:170` calls it -- one Mojo
    function for their pair.

    `mst_from` / `mst_to` / `mst_distance` (lane w530-t16, `gen_min_span_tree`;
    0: not asked): host addresses of n_rows - 1 int32, int32 and float32 words
    that receive the minimum spanning tree of the mutual reachability graph
    the linkage was built from, sorted and oriented as the dendrogram reads it
    (weight, then (lo, hi): DEVIATION 1614 / 1620). Three copies of the
    device buffers the fit already holds and one wait, only when asked.

    `knn_given` / `knn_width` (lane w749b, algorithm='kd_tree' / 'ball_tree'; 0: the fit's own k-NN): the host
    address of n_rows x knn_width float32 distances, each row's `knn_width` = k nearest rows nearest first (the row
    itself first), found by a tree on the library's column; `build_mr_linkage` takes the core distances from them.

    `labels_there` (lane w1144): `extract_clusters`' (fit_predict's labels left in a caller's slot too).
    """
    # NOT THEIRS, and it is first on purpose. `build_mr_linkage` refuses
    # `n_rows < 2` too, but only after this function has sized `n_edges =
    # m - 1` buffers -- and a zero-length allocation raises with a message
    # about a buffer rather than about the caller's data.
    if m < 2:
        raise Error(
            "hdbscan.fit_hdbscan: n_rows=" + String(m) + " < 2 refused by"
            " name; a dendrogram over fewer than two points has no merge"
            " and their root index 2 * (n_rows - 1) is not a node"
        )
    if n < 1:
        raise Error(
            "hdbscan.fit_hdbscan: n_cols=" + String(n) + " < 1 refused by"
            " name"
        )
    # `:166-168` RAFT_EXPECTS(min_samples <= m, "min_samples must be at
    # most the number of samples in X"), their wording.
    if params.min_samples > m:
        raise Error(
            "hdbscan.fit_hdbscan: min_samples must be at most the number of"
            " samples in X (min_samples=" + String(params.min_samples)
            + ", n_rows=" + String(m) + ")"
        )
    # Their RAFT_EXPECTS takes L2SqrtExpanded only; the other metrics' words
    # go through the distance table (hdbscan/hdbscan_metric.mojo).
    hdb_metric_check(metric, m, n)
    if params.build_algo != GRAPH_BUILD_BRUTE_FORCE_KNN:
        raise Error(
            "hdbscan.fit_hdbscan: build_algo=" + String(params.build_algo)
            + " refused; only BRUTE_FORCE_KNN (0, cuML's default) is"
            " implemented. NN_DESCENT is an approximate graph builder whose"
            " output is not a function of the input alone. Pass build_algo=0."
        )
    if (
        params.cluster_selection_method != CLUSTER_SELECTION_EOM
        and params.cluster_selection_method != CLUSTER_SELECTION_LEAF
    ):
        raise Error(
            "hdbscan.fit_hdbscan: cluster_selection_method="
            + String(params.cluster_selection_method)
            + " refused; pass EOM (0) or LEAF (1)"
        )

    var k = effective_min_samples(params.min_samples, m)
    if knn_given != 0 and knn_width != k:
        raise Error("hdbscan.fit_hdbscan: the given k-NN distances are " + String(knn_width) + " wide and the fit's "
            + "k is " + String(k))
    var n_edges = m - 1

    trace.header(
        "hdbscan/impl/runner.mojo n_rows=" + String(m) + " n_cols="
        + String(n) + " min_samples=" + String(params.min_samples)
        + " knn_k=" + String(k) + " min_cluster_size="
        + String(params.min_cluster_size) + " max_cluster_size="
        + String(params.max_cluster_size) + " alpha=" + String(params.alpha)
        + " allow_single_cluster=" + String(params.allow_single_cluster)
        + " cluster_selection_method="
        + String(params.cluster_selection_method)
        + (String(" metric=L2SqrtExpanded graph=DENSE_MUTUAL_REACHABILITY"
           " (DEVIATION 1600)") if metric == DISTANCE_L2_SQRT_EXPANDED
           else String(" metric=") + hdb_metric_name(metric) + String(" graph=DISTANCE_TABLE"))
    )
    trace.record_device[DType.float32](ctx, "hdbscan.x", x, m * n)

    var core_dists = ctx.enqueue_create_buffer[DType.float32](m)
    var mst_rows = ctx.enqueue_create_buffer[DType.int32](n_edges)
    var mst_cols = ctx.enqueue_create_buffer[DType.int32](n_edges)
    var mst_weights = ctx.enqueue_create_buffer[DType.float32](n_edges)
    var children = ctx.enqueue_create_buffer[DType.int32](n_edges * 2)
    var deltas = ctx.enqueue_create_buffer[DType.float32](n_edges)
    var sizes = ctx.enqueue_create_buffer[DType.int32](n_edges)
    ctx.synchronize()

    var st_on = STAGE_TIMES_ON
    var st_t = Int(perf_counter_ns())
    # `:120-133` helpers::build_linkage(..., mutual_reachability_params)
    var rounds = build_mr_linkage(
        ctx, trace, x_host, x, m, n, k, params.alpha, metric,
        core_dists, mst_rows, mst_cols, mst_weights, children, deltas, sizes,
        tile_tpb, mst_tpb, mr_tpb, core_tpb, graph, knn_given,
    )
    if metric == HDB_METRIC_PRECOMPUTED:
        # a missing distance is answered as the infinity it was given as (metric_table_cells.mojo MISSING DISTANCES); the
        # dendrogram has read the weights and nothing below reads either buffer but the copies out
        metric_shown_device(ctx, core_dists, m)
        metric_shown_device(ctx, mst_weights, n_edges)
    if mst_from != 0:
        # lane w530-t16 (`gen_min_span_tree`): the MST the linkage was built from, as the fit holds it (no new work)
        ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=mst_from), src_buf=mst_rows)
        ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=mst_to), src_buf=mst_cols)
        ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=mst_distance),
                         src_buf=mst_weights)
        ctx.synchronize()

    if st_on:
        ctx.synchronize()
        var now = Int(perf_counter_ns())
        print("HDB_STAGE linkage_ms=" + String(Float64(now - st_t) / 1.0e6))
        st_t = now
    # `:172-181` Condense branches of tree according to min cluster size,
    # on the device.
    var dtree = build_condensed_hierarchy(
        ctx, children, deltas, sizes, params.min_cluster_size, m
    )

    if st_on:
        ctx.synchronize()
        var now = Int(perf_counter_ns())
        print("HDB_STAGE condense_ms=" + String(Float64(now - st_t) / 1.0e6))
        st_t = now
    # `:183-233` extract, max_lambda, the stability scores and the label
    # remap, on the device over the same tree.
    var ext = extract_clusters(
        ctx, dtree, params.cluster_selection_method,
        params.allow_single_cluster, params.max_cluster_size,
        params.cluster_selection_epsilon, labels_there,
    )

    if st_on:
        ctx.synchronize()
        var now = Int(perf_counter_ns())
        print("HDB_STAGE extract_ms=" + String(Float64(now - st_t) / 1.0e6))
        st_t = now

    # The outputs, downloaded once.
    var tree: CondensedHierarchy
    var h_core: List[Float32]
    # IDENTICAL on every vendor (IDN_HDB_ONE_SYNC): the tree's four arrays
    # and the core distances staged, ONE wait; the other route
    # (`download_condensed` + `_download_f32`) waits six times.
    # TOMBSTONE: MOJOLEARN_HDB_ONE_SYNC (its FAST Apple term here) deleted 2026-11-15 by lane/expdel2-11-cluster; code recoverable at 0aed7700fc.
    # Restore: git apply experiments/removed/MOJOLEARN_HDB_ONE_SYNC.patch; record in docs/TOMBSTONES.md.
    comptime if IDN_HDB_ONE_SYNC:
        var s_par = td_stage_i32(ctx, dtree.parents)
        var s_chi = td_stage_i32(ctx, dtree.children)
        var s_lam = td_stage_f32(ctx, dtree.lambdas)
        var s_siz = td_stage_i32(ctx, dtree.sizes)
        var s_core = td_stage_f32(ctx, core_dists)
        ctx.synchronize()
        tree = CondensedHierarchy(
            dtree.n_leaves, dtree.n_edges, dtree.n_clusters,
            td_take_i32(s_par, dtree.n_edges),
            td_take_i32(s_chi, dtree.n_edges),
            td_take_f32(s_lam, dtree.n_edges),
            td_take_i32(s_siz, dtree.n_edges),
        )
        h_core = td_take_f32(s_core, m)
        _ = s_par^
        _ = s_chi^
        _ = s_lam^
        _ = s_siz^
        _ = s_core^
    else:
        tree = download_condensed(ctx, dtree)
        h_core = _download_f32(ctx, core_dists, m)
    trace.record_list_i32("hdbscan.condensed.parents", tree.parents)
    trace.record_list_i32("hdbscan.condensed.children", tree.children)
    trace.record_list_f32("hdbscan.condensed.lambdas", tree.lambdas)
    trace.record_list_i32("hdbscan.condensed.sizes", tree.sizes)
    trace.record_list_f32("hdbscan.stabilities", ext.tree_stabilities)
    trace.record_list_i32("hdbscan.selected", ext.is_cluster)
    trace.record_list_i32("hdbscan.raw_labels", ext.labels)
    trace.record_list_i32("hdbscan.labels", ext.final_labels)
    trace.record_list_f32("hdbscan.stability_scores", ext.stability_scores)

    _ = core_dists^
    _ = mst_rows^
    _ = mst_cols^
    _ = mst_weights^
    _ = children^
    _ = deltas^
    _ = sizes^
    _ = dtree^
    return HDBSCANOutput(
        ext.n_selected,
        ext.n_outliers,
        rounds,
        ext.final_labels.copy(),
        ext.labels.copy(),
        h_core^,
        ext.stability_scores.copy(),
        ext.tree_stabilities.copy(),
        ext.is_cluster.copy(),
        ext.inverse_label_map.copy(),
        tree^,
        ext.probabilities.copy(),
    )


def _download_f32(
    ctx: DeviceContext, buf: DeviceBuffer[DType.float32], n: Int
) raises -> List[Float32]:
    # core/transfer.mojo (lane fx-transfer-helpers, 2026-11-18): the copy
    # engine writes the list's own words, one wait. Gone: two waits, a pinned
    # buffer per call and one append per word.
    return transfer_download_f32_list[_XFER_POOL](ctx, buf, n)
