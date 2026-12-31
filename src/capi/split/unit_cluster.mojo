# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLUSTER FAMILY UNIT of the split C library (lane split-build, 2026-12-08; core/split_unit.mojo; the form of
capi/split/unit_neural.mojo): XCluster and Mixture (cluster/member_route_rows_fam2x.mojo: XCluster's kind rule),
KMeans (lane untangle2-map, O4) and ClusterExt (lane w738), with core/member_route_resolve.mojo's statements for them,
and the cluster and cluster.vq function tables. Exports `mjunit_cluster_v1` only.

CUT ON 2026-12-28 (lane w981; its host compile took 231 s). The unit held eleven families and three function tables
and instantiated every one's entries. It is four units by what the entries instantiate, so that none compiles an
entry another does:
  cluster    (this root)                        the centroid and mixture fits: k-means and its variants, the centroid
                                                fits, OPTICS, the Bayesian and the Gaussian mixtures, Harmony, the
                                                self-organizing maps, the trees and biclusterings of ClusterExt; the
                                                cluster and cluster.vq tables (x_cluster's operations); the k-means
                                                seams other units ask (the resident fit, the IVF build's steps, the PQ
                                                codebooks) and the one-query tree search
  neighbors  (capi/split/unit_neighbors.mojo)   Neighbors, XNeighbors, Graph: members over the nbr stack unit's entries
  density    (capi/split/unit_density.mojo)     Density, Hdbscan, Hierarchy; the hierarchy tables
  spectral   (capi/split/unit_spectral.mojo)    Spectral; the sparse.linalg tables; UMAP's spectral start
XCluster and Mixture stay together because each names the other's entry (cluster/member_route_rows_fam2x.mojo WHY THE
TWO TOGETHER); ClusterExt names the k-means and variants entries, so it is here with them.

WHAT A CALL PAYS. A route, a kind or the route words are asked of the unit that holds the family, once per
construction, as before; the front asks the kind only of XCluster and the route words of no family here (the unit map
names only the families that have one: two unit calls fewer per construction of a Mixture, and one fewer of an
XCluster). The admission and model file seams are answered by one module a unit (lane w1083: core/seam_family_map.mojo),
with fewer compares before them than the one root had."""
from core.native_descriptor_abi import NativeDescriptorError
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result, split_unit_fail, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_CLUSTER
# lane w1110e: the derivative rules of cluster's functions live with them (cluster/rule_rows_cluster.mojo) and are answered here
# (core/split_unit.mojo SPLIT_OP_RULE); an edit of one rebuilds this unit alone
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from cluster.rule_rows_cluster import rule_rows_cluster
from cluster.rule_rows_clusterers import rule_rows_clusterers
from x_cluster.rule_rows_som import rule_rows_som
# this unit's function tables, one route (SPLIT_OP_FN_ROUTE, `_function_route`) and one packed-rows seam
# (core/function_schema_rows_cluster.mojo, generated over them): lane w520-s3a's mojolearn.cluster.functions.v1
# (the clustering fits' steps as scikit-learn's functions; lane w780: and mojolearn.vq.functions.v1, cluster.vq, by the
# same rows file)
from core.split_unit import SPLIT_OP_FN_ROUTE, split_table_at
from core.split_unit_fn import split_put_function_route
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.function_schema_rows_cluster import function_schema_rows_cluster
from cluster.function_rows_cluster import fn_cluster_route_serves, fn_cluster_route
# wave 55 (lane w55-schema-tables' seam, wired by lane w55-layers): this unit's estimators' packed schema rows
# (core/member_schema_rows_cluster.mojo, generated), answered to SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_cluster import schema_rows_cluster
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
# XCluster (25), Mixture (26): lane w981, out of the fam2d rows
from cluster.member_route_rows_fam2x import fam2x_route_serves, fam2x_route_refusal, fam2x_route, fam2x_new_kind
# KMeans (24): its row moved out of the linear unit's own rows (lane untangle2-map, O4), with the own rows' rule
from core.split_unit import split_with_kind, split_library_refusal
from cluster.member_route_rows_kmeans import kmeans_rows_serves, kmeans_rows_route
# lane w738: ClusterExt (81): the library's request rules in its own row, no kind rule, no route words
from cluster.member_route_rows_clext import clext_route_serves, clext_route
# audit untangle2-meta (2026-12-09, OWED O10): the resident k-means fit SeqMC's HMM init asks once per fit
# (cluster/seam_kmeans_resident.mojo), on the caller's context and buffers, launched here where its kernels are compiled
from max.gpu.host import DeviceBuffer, DeviceContext
from core.seam_ids_meta import SEAM_KMEANS_ROWS_RESIDENT
from cluster.estimator import kmeans_fit_rows_resident
from cluster.seam_kmeans_ivf_answer import kmeans_ivf_seam_answer  # audit untangle2-map I: seams 503-505; w1083: 507
from x_cluster.seam_spectral_assign_answer import spectral_assign_seam_answer  # lane w1083: seam 508
# lane untangle3 (untangle2-map-AUDIT I): the IVF-PQ build's subspace codebooks, once per PQ build (seam 601)
from core.seam_ids_u3 import SEAM_PQ_CODEBOOKS
from x_ann.stage_timer import AnnStages
from cluster.pq_codebooks_device import pq_codebooks_subspaces
# lane w767, w997: the tree a manifold estimator's state holds for its neighbors_algorithm (seam 609,
# cluster/seam_neighbor_tree.mojo), over the tree this unit compiles for its own members
from std.memory import bitcast
from core.seam_ids_u3 import SEAM_NEIGHBOR_TREE
from cluster.neighbor_search import neighbor_state_drop, neighbor_state_tree
from cluster.tree_state import StateTree
# lane w1024: scipy.spatial's tree functions over an array lent on the device (seam 620, cluster/seam_tree_asked.mojo)
from core.seam_ids_u3 import SEAM_TREE_ASKED
from cluster.clext_trees import tree_asked
from cluster.tree_ask import TreeAsk
# the front's calls into this unit (lane split-seams-b: core/seam_ids_b.mojo), answered with the direct calls the
# single library's seam modules make
from core.split_unit import SPLIT_OP_SEAM
from cluster.archive_unit_cluster import archive_unit_cluster_answer
from cluster.member_admit_cluster import member_admit_cluster_answer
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
    if seam == SEAM_SCHEMA_HOOK:
        split_hooks_answer(aa, na, pp, np)  # this unit's param hooks (generated: core/split_hooks_cluster.mojo)
        return
    if archive_unit_cluster_answer(seam, aa, na, pp, np):
        return
    # audit untangle2-map I (503-505): the IVF-Flat device build's k-means steps, once per build or extend (a GPU build
    # only: the answer's column guard)
    if kmeans_ivf_seam_answer(seam, aa, na, pp, np):
        return
    # lane w1083 (508): the spectral label assignment's entry, once per process and section
    if spectral_assign_seam_answer(seam, aa, na, pp, np):
        return
    # lane w767, w997 (id 609; core/seam_ids_u3.mojo's layout): the tree an Isomap or LocallyLinearEmbedding state holds,
    # once per fit or transform that names one and once at its drop (kind 0), after the per-call seams above, on this
    # library's column
    if seam == SEAM_NEIGHBOR_TREE:
        var kept = MutPointer[StateTree, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        if split_int(pp, np, 2) == 0:
            neighbor_state_drop(kept[])
            return
        neighbor_state_tree(
            kept[], String("LocallyLinearEmbedding") if split_int(pp, np, 1) != 0 else String("Isomap"),
            split_int(pp, np, 2), split_int(aa, na, 1), split_int(pp, np, 3), split_int(pp, np, 4), split_int(pp, np, 5),
            bitcast[DType.float64](Int64(split_int(pp, np, 6))), split_int(aa, na, 2), split_int(pp, np, 7),
            split_int(pp, np, 8), bitcast[DType.float64](Int64(split_int(pp, np, 9))), split_int(pp, np, 10) != 0,
            split_int(aa, na, 3), split_int(aa, na, 4))
        return
    if seam == SEAM_TREE_ASKED:  # lane w1024: once per tree function's call that was lent an array on the device
        tree_asked(MutPointer[TreeAsk, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[])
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
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # lane w520-s3a: twice per function per process (its plan's build)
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
    """This unit's function tables (mojolearn.cluster.functions.v1, lane w520-s3a, and mojolearn.vq.functions.v1, lane
    w780, of the one rows file), once per function per process."""
    var table = split_table_at(table_at)
    if fn_cluster_route_serves(table[]):
        split_put_function_route(route_at, fn_cluster_route(table[]))
    else:
        raise split_not_here("cluster", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # audit2-seams: first (per public call), before VERIFY and HELLO
        _seam(aa, na, pp, np)
        return
    if operation == SPLIT_OP_FN_ROUTE:  # lane w520-s3a: the cluster function tables
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_CLUSTER, aa, na)
        return
    if operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_cluster(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:  # the centroid fits' classes
            handled = rule_rows_clusterers(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:  # the self-organizing maps'
            handled = rule_rows_som(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
        return
    var family = split_int(pp, np, 0)
    if not fam2x_route_serves(family):
        # KMeans (lane untangle2-map, O4; audit: asked after the fam2x families, so their route questions pay no added
        # compare)
        if kmeans_rows_serves(family):
            _kmeans_answer(operation, family, aa, na, pp, np, result)
            return
        if clext_route_serves(family):  # lane w738
            _clext_answer(operation, family, aa, na, pp, np, result)
            return
        raise split_not_here("cluster", "the " + member_family_name(family) + " member family")
    if operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), fam2x_route_refusal(family, split_int(pp, np, 1), split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), fam2x_route(family, split_int(pp, np, 1), split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, fam2x_new_kind(family, split_int(pp, np, 1), split_int(pp, np, 2)))
    elif operation == SPLIT_OP_WORDS:
        pass  # no route words (the unit map names no words family here; a question that still arrives changes nothing)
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
