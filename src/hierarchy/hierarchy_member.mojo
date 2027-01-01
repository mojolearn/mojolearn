# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AgglomerativeClustering as a MEMBER (core/member_abi.mojo, MEMBER-ABI-V2.md).

One entry, `hierarchy_member_v2`, named by the density family's route rows
(dbscan/member_route_rows_density.mojo): the class's predict runs on the
DBSCAN entry's labeled-reference queries. It runs the
family's existing typed RUN over the entries of the `DeviceRoute` it is
handed: `route.entry` is the image's `dbscan_native_api_v1` entry
(core/dbscan_native_api.mojo `DBSCANNativeDriver`: prepare / resident /
query / release of the labeled reference rows, the requests of
core/agglo_native_api.mojo), `route.flags` that entry's capability word
(`DBSCAN_CAP_*`, read once by the caller's UNPACK); `route.second` is the
solver image's `hierarchy_solver_native_api_v1` entry (`AggloSolverDriver`,
cuML's single-linkage Boruvka fit, the class's own solver route). No other
route slot is read. No kernel is touched.

Kind (MEMBER_OP_NEW word [0]): 0 AgglomerativeClustering, every setting
its fit admits (lane mf-clu6). The class's two numerical owners are kept as
the class picks them (`AggloOptions.solver_route`): the solver route
(single linkage, euclidean, no connectivity matrix, no distance_threshold,
compute_distances=False: cuML's Boruvka fit, `route.second`) and the
x_cluster tree route (`_agglo_x`: every linkage and metric, a connectivity
matrix, a threshold, the per-merge distances: `route.third`, the x_cluster
image's `hierarchy_cluster_native_api_v1` entry, and for metric='cosine'
`route.fourth`, the x_neighbors image's entry for the zero-row test). A
fit with prediction_data=False, or a tree route whose linkage/metric has no
predict (`agglo_x_predicts`), keeps no reference rows: its predict is the
class's own refusal.

Kind 1 FeatureAgglomeration and kind 2 Birch (lane w735, 2026-12-23; scikit-learn 1.9.1 sklearn/cluster/
_agglomerative.py and _birch.py): neither has a linkage of its own, both run the routes above.
  FeatureAgglomeration's fit turns X on the column (the x_neighbors entry's transpose) and runs the tree route over the
features; labels_, children_, distances_ and n_clusters_ are that fit's. transform is the x_neighbors entry's
`pool_cols` (the mean, median, max or min of each cluster's features), inverse_transform its `take_cols`. It has no
predict and keeps no rows. NEW words: the 17 below ([8] 0), [17] pooling_func's code, then the connectivity matrix.
  Birch's fit and partial_fit put the rows into the clustering feature tree. THE TREE'S INSERTION RUNS ON THE HOST, on
every column, one row after the other: each row's place depends on every row before it (hierarchy/cf_tree.mojo says so
in full, and why no parallel insertion gives the same tree). A GPU library says so in the fit's notices, once per fit
(MEMBER_NOTICE_HOST_RAN, part HOST_RAN_PART_CF_TREE: core/host_ran.mojo; lanes w748, w749a): it is never silent. Its leaves'
centroids are then grouped by the two routes above, as rows, and labels_, predict and transform are the x_cluster
entry's nearest center and distances (`route.third`), on the device of a GPU route. partial_fit without X groups the
subclusters again. The state holds the tree, so a restored model's partial_fit goes on from it. NEW words: the 17 below
are the settings of the clusterer the subclusters are grouped with, [17] threshold, [18] branching_factor, [19]
compute_labels, [20] the grouping (0 none, 1 n_clusters an int, 2 an AgglomerativeClustering, 3 another clusterer), then
its connectivity matrix. Another clusterer (KMeans, DBSCAN, a mixture: grouping 3) is [21] its family, [22] its kind and
[23] how many words its own construction handed NEW, those words after the matrix's place; its fit_predict of the
subclusters runs through core/nested_clusterer.mojo (audit w735a). Birch's fitted blocks: `_birch_export`.

MEMBER_OP_NEW parameters (Float64 words, 17 + data): [0] 0, [1] n_clusters
(0 when None), [2] 1 when the process may build the MST without the dense
graph past the pairwise row bound (`MOJOLEARN_NUMERIC_MODE=fast` on Apple,
read by the caller's UNPACK exactly as the class's `_fast_mst`; the
64-feature bound is applied here), else 0, [3] linkage code, [4] metric
code, [5] constrained (a connectivity matrix), [6] has distance_threshold,
[7] compute_distances, [8] prediction_data, [9] full-tree mode, [10] the
threshold, [11] n_clusters given, [12] the connectivity matrix's side (> 0;
-1 not square; 0 unread), [13] its float32 word count, [14] its edge count,
[15] its edge mode (1 dense, 2 sparse COO triples), [16] the byte count of
the refusal its admission raised (0: none); then the float32 words packed
two per word (core/cluster_member_words.mojo), then the refusal's bytes. The
matrix is read once at UNPACK; its refusals (a callable included: the class
never calls it) and its shape check against X are raised at fit, where the
class's `_agglo_x` makes them.
A clusterer, not a classifier: `y` is not read, `classes` is 0.

Views: X dense row-major host float32, BORROWED (never copied at fit): the
solver reads the caller's words, and predict reads the training rows
through the same view, so THE CALLER KEEPS X ALIVE UNTIL THIS STATE IS
FREED OR REFITTED (the member ABI's view lifetime). MEMBER_OP_EXPORT of the
reference block copies the rows into the state once (the class's own fit
copies them into `_fit_X` on every fit); from then on the state reads its
own copy. A row index (lane vdf-scope-cluster8) names a model-selection
fold: taken on the device into an x_prep store slot that the solver, the
x_cluster tree entry, the x_neighbors zero-row test and the labeled-reference
predict read as a negative X word (the state keeps it as THE FITTED-ROWS
SLOT), or gathered on the host cores, the state owning the words. No sample
weights, no column index, no device-home view: refused in words.

Outputs: predict writes int32 labels (rows x 1): the label of the nearest
training row (squared euclidean, ties to the lowest label then the lowest
row), DEVIATION 2740, the class's own rule. `call.fit_output =
MEMBER_OP_PREDICT` writes the training labels in the fit call
(fit_predict).

Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), in index order:
0 `MEMBER_BLOCK_FAMILY` int32 1 x rows, the training labels;
1 `MEMBER_BLOCK_FAMILY + 1` int32 merges x 2, the merge tree
(`children_`; empty after an import that did not give it);
2 `MEMBER_BLOCK_FAMILY + 2` float32 rows x features, the reference rows
(0 x features when the fit keeps none);
3 `MEMBER_BLOCK_SCALARS` float64 [n_clusters_, n_boruvka_rounds_,
n_connected_components_];
4 `MEMBER_BLOCK_FAMILY + 3` float32 1 x merges, the per-merge distances
(empty unless the tree route computed them).
An import needs blocks 0, 2 (0 x features without prediction data: the
labels then give the row count, and the restored predict is refused as the
fitted one's) and 3; 1 and 4 are optional (lane SFIX-RESTORE).

The fitted state is OWNED here, in a process-wide store of fixed chunks: a
slot never moves once minted, so an operation runs on its slot without the
store's lock (the lock covers mint, free and the handle lookup). A state on a
GPU image keeps its reference rows resident after its first query (one
upload per fitted state, as the estimator's own resident owner), released at
its next fit, import or free. Serial by nature here: the store's bookkeeping.
"""
from core.abi.abi_reads import MEMBER_READS_SQUARE_FIT, MEMBER_READS_FIT_LABELS
from std.memory import ArcPointer, unsafe_memcpy
from cluster.cfb_agglo_run import (
    agglo_check_solver_rows, agglo_check_solver_clusters, agglo_solver_request, agglo_check_reference_width,
    agglo_check_tree_rows, agglo_check_precomputed, agglo_checks_zero_rows, agglo_check_zero_rows,
    agglo_zero_rows_request, agglo_check_requested_clusters, agglo_cluster_request, agglo_publishes_distances,
    agglo_cut_counts, agglo_fitted_clusters, agglo_x_predicts, AGGLO_PREDICT_RULE_TEXT, AGGLO_NO_PREDICTION_DATA_TEXT,
    agglo_warns_components,
)
from hierarchy.agglo_native_api import (
    AggloSolverDriver, AggloSolverScratch, agglo_reference_request, agglo_query_request, agglo_resident_query,
    AggloClusterDriver, AggloClusterScratch, AggloZeroRowsDriver, AggloZeroRowsScratch,
)
from core.pairwise_ask import PairwiseAsk
from neighbors.impl.distance.detail.distance_cells import PD_MAHALANOBIS, PD_SEUCLIDEAN
from neighbors.square_distances import SquareDistances
from cluster.cfb_agglo_run import (
    AGGLO_METRIC_HAVERSINE, AGGLO_METRIC_MAHALANOBIS, AGGLO_METRIC_PRECOMPUTED, AGGLO_METRIC_SEUCLIDEAN,
)
from hierarchy.agglo_native_state import AGGLO_PAIRWISE_MAX_ROWS, AggloOptions, agglo_tree_plan, agglo_predicts, agglo_metric_walks
from hierarchy.linkage_matrix import linkage_matrix  # lane w530-t9: linkage_matrix_, built at its read
from core.cluster_member_words import (
    member_words_f32_slots, member_words_byte_slots, member_words_take_f32, member_words_take_text,
)
from neighbors.neighbors_native_driver import XnDriver
from dbscan.dbscan_native_api import DBSCANNativeDriver, DBSCAN_CAP_RESIDENT
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_HOME_DEVICE, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT,
    MEMBER_OP_PREDICT, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT,
    MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX,
    MEMBER_IMPORT_DONE, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.abi.abi_core import MEMBER_BORROWS_FIT, MEMBER_EXPORT_OWN
from core.abi.abi_core import MEMBER_GIL_FREE
from core.abi.abi_core import MEMBER_X_UNTESTED
from core.reference_query_admit import reference_query_finite
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from cluster.resident_handle import resident_handle_keep, resident_handle_seen
from core.member_store import MemberStore
from core.abi.abi_core import MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE
from core.abi.abi_residency import MEMBER_DEVICE_X_PREDICT
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT
from core.abi.abi_core import MEMBER_HOME_HANDOFF
from core.io.io_enter import MemberHanded, member_handoff_fit
from core.abi.abi_residency import MEMBER_DEVICE_X_STEP  # audit w1108a: Birch's fit and partial_fit of an X in a hand-off slot
from core.io.io_core import member_handoff_home, member_word_view
# lane w997: FeatureAgglomeration's turned X left on the device, in a slot the fit owns
from core.io.io_core import member_handoff_route
from core.lent_sparse import HomeSparse  # lane w1090: a sparse connectivity lent on the device
from core.io.io_core import MemberHandoff, member_x_word
from core.member_predict_dst import MemberLeft
# lane w1144: the answers left in slots
from core.abi.abi_residency import MEMBER_DEVICE_DST_CODES, MEMBER_DEVICE_DST_TRANSFORM, MEMBER_DEVICE_X_TRANSFORM
from core.io.io_columns import member_handoff_columns, member_identity_columns
from core.io.io_core import member_handoff_new, member_handoff_read
from core.member_handed_dst import MemberHandedDst
from hierarchy.connectivity_lent import connectivity_edges, connectivity_lent
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from neighbors.handed_slot import HandedSlot
from core.member_fold_x import MemberFoldX, member_fold_x_open, member_fold_x_close, member_fold_store_ready
from core.member_scope_rows import MemberScopeRows, member_scope_rows_in
from core.device_route import DEVICE_GPU
from core.entry_table import EntryRef, entry_ref_unresolved
from core.fold_x_word import fold_x_word
from dbscan.dbscan_native_api import DBSCAN_CAP_FOLD_X
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from hierarchy.solver_descriptor_schema import HIERARCHY_SOLVER_CAPABILITIES, HIERARCHY_SOLVER_CAP_FOLD_X
from hierarchy.cluster_descriptor_schema import HIERARCHY_CLUSTER_CAPABILITIES, HIERARCHY_CLUSTER_CAP_FOLD_X
from core.arena_cache_run import arena_cache_free, arena_store_read
from hierarchy.hierarchy_connectivity_plan import (
    HierarchyConnectivityPlan, connectivity_descriptor,
)  # lane sparse2: a sparse connectivity keyword array's edge triples (Python-free; the Python door's own plan)
# lane w735: FeatureAgglomeration and Birch
from hierarchy.cf_tree import CfTree, CF_NODE_HEAD, CF_ENTRY_HEAD
from core.host_finite_scan import host_all_finite_f32
from core.abi.abi_core import (
    MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_PARTIAL_FIT, MEMBER_CAN_TRANSFORM,
    MEMBER_CAN_INVERSE_TRANSFORM, MEMBER_CAN_PARTIAL_FIT, MEMBER_CAN_NOTICES, MEMBER_BLOCK_NOTICES,
)
from core.member_notices import member_notice_add, MEMBER_NOTICE_WORDS
from core.member_notice_code_birch_subclusters import MEMBER_NOTICE_BIRCH_SUBCLUSTERS
# lanes w748, w749a: Birch's "the tree's insertion ran on the CPU" is the one notice of every family for that fact
from core.member_notice_code_host_ran import MEMBER_NOTICE_HOST_RAN
from core.host_ran import HOST_RAN_PART_CF_TREE, HOST_RAN_PART_SINGLE_ORDER
from core.member_notice_code_agglo_components import MEMBER_NOTICE_AGGLO_COMPONENTS
from core.nested_clusterer import NestedClustererFit, nested_clusterer_labels  # audit w735a: Birch grouped by another family's clusterer

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _EST = "AgglomerativeClustering"
comptime _KIND_AGGLO = 0
# lane w735: FeatureAgglomeration (the tree route over the features) and Birch (its tree's subclusters grouped by the
# same two routes)
comptime _KIND_FEATURES = 1
comptime _KIND_BIRCH = 2
comptime _BLOCK_LABELS = MEMBER_BLOCK_FAMILY
comptime _BLOCK_CHILDREN = MEMBER_BLOCK_FAMILY + 1
comptime _BLOCK_REFS = MEMBER_BLOCK_FAMILY + 2
comptime _BLOCK_DISTANCES = MEMBER_BLOCK_FAMILY + 3
# linkage_matrix_ (lane w530-t9): exported by name only, built at its read from children_ and distances_; never saved
# (the SAVE walk below stays 0 .. 4: it is derived from two saved blocks)
comptime _BLOCK_LINKAGE = MEMBER_BLOCK_FAMILY + 4
# The SAVE walk's block count (MEMBER_BLOCK_BY_INDEX 0 .. 4; lane SFIX-RESTORE: was 4, leaving distances_ out)
comptime _WALK_BLOCKS = 5
comptime _SCALARS = 3
comptime _HEADER = 17
# FeatureAgglomeration's words: AgglomerativeClustering's 17 (word [8], prediction_data, stays 0), then [17] pooling_func
comptime _FEATURES_HEADER = 18
# Birch's words: the 17 of the clusterer its subclusters are grouped with (hierarchy/birch_schema.mojo), then [17]
# threshold, [18] branching_factor, [19] compute_labels, [20] the grouping, [21] .. [23] another clusterer's family, kind
# and word count
comptime _BIRCH_HEADER = 24
comptime _BIRCH_NONE = 0  # n_clusters=None: the subclusters are the clusters
comptime _BIRCH_COUNT = 1  # n_clusters an int: AgglomerativeClustering(n_clusters)
comptime _BIRCH_CLUSTERER = 2  # n_clusters an AgglomerativeClustering
comptime _BIRCH_OTHER = 3  # n_clusters another clusterer: its own fit_predict
# Birch's fitted blocks beside FAMILY, the training labels (none with compute_labels=False)
comptime _BLOCK_CENTERS = MEMBER_BLOCK_FAMILY + 5
comptime _BLOCK_NAMES = MEMBER_BLOCK_FAMILY + 6
comptime _BLOCK_TREE_NODES = MEMBER_BLOCK_FAMILY + 7
comptime _BLOCK_TREE_SUMS = MEMBER_BLOCK_FAMILY + 8
comptime _BIRCH_BLOCKS = 6
comptime _BIRCH_SCALARS = 6
# what a call runs over its rows (`_run_rows`)
comptime _RUN_FEATURE_FIT = 0
comptime _RUN_POOL = 1
comptime _RUN_UNPOOL = 2
comptime _RUN_BIRCH_FIT = 3
comptime _RUN_BIRCH_PARTIAL = 4
comptime _RUN_BIRCH_PREDICT = 5
comptime _RUN_BIRCH_TRANSFORM = 6
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


struct HierarchyMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var clusters: Int
    var fast_mst: Bool
    # The class's settings (NEW words 3-11) and its connectivity matrix as
    # read at UNPACK (words 12-16 and the data behind them).
    var linkage: Int
    var metric: Int
    var constrained: Bool
    var has_threshold: Bool
    var compute_distances: Bool
    var prediction_data: Bool
    var full_tree: Int
    var threshold: Float64
    var has_clusters: Bool
    var conn_side: Int
    var conn_edges: Int
    var conn_mode: Int
    var conn_words: List[Float32]
    var conn_error: String
    # lane sparse2: the last fit read a SPARSE connectivity matrix from its keyword array (C54 "SPARSE", the C
    # library's form of a scipy connectivity; core/hierarchy_connectivity_plan.mojo `connectivity_descriptor`): that
    # fit was constrained (the tree route)
    var conn_fit: Bool
    # Whether the fitted state keeps reference rows (predict is served).
    var predicting: Bool
    var fitted: Bool
    var rows: Int
    var features: Int
    # The reference rows: the caller's borrowed X after a fit (`borrowed`,
    # alive until free or refit), else the state's own copy in `refs`.
    var borrowed: Int
    var refs: List[Float32]
    # THE FITTED-ROWS SLOT (lane vdf-scope-cluster8): a fold fit taken on the device keeps its reference rows as
    # that slot of the x_prep store `rows_store` (-1: none; `borrowed` / `refs` then hold none).
    var rows_slot: Int
    var rows_store: EntryRef
    # The resident reference handle of a GPU image (-1: none minted).
    var handle: Int
    var labels: List[Int32]
    # lane w1144: a fit_predict into a slot leaves its labels in one of the state's own (one, or none for every other fit);
    # `labels` is then empty until a host reader asks (`_labels_home`)
    var labels_there: List[ArcPointer[MemberLeft]]
    var children: List[Int32]
    var distances: List[Float32]
    var scalars: List[Float64]
    # linkage_matrix_ (lane w530-t9): SciPy's Z of children_ and distances_, built at the attribute's first read and
    # kept for the view's life (empty until read; a fit, import or free empties it). A fit never pays for it.
    var linkage_z: List[Float64]
    # lane w735: the kind (NEW word 0) and what the two classes beside AgglomerativeClustering keep. The words above are
    # FeatureAgglomeration's own settings, and those of the clusterer Birch groups its subclusters with.
    var kind: Int
    # the last fit's notices (core/member_notices.mojo triples)
    var notices: List[Float64]
    # FeatureAgglomeration: pooling_func's code (x_neighbors/pool_items.mojo POOL_*), the features grouped by cluster
    # and where each cluster's features start (k + 1 words), made once per fit or import
    var pool_func: Int
    var pool_order: List[Int32]
    var pool_starts: List[Int32]
    # Birch: threshold, branching_factor, compute_labels, how the subclusters are grouped (_BIRCH_NONE / _COUNT /
    # _CLUSTERER / _OTHER: another clusterer's family, kind and NEW words), the tree, subcluster_centers_ (k x d) and
    # subcluster_labels_ (k)
    var radius: Float64
    var branching: Int
    var labels_wanted: Bool
    var grouping: Int
    var nested_family: Int
    var nested_kind: Int
    var nested_words: List[Float64]
    var tree: CfTree
    var centers: List[Float32]
    var names: List[Int32]

    def __init__(out self):
        self.clusters = 0
        self.fast_mst = False
        self.linkage = 3
        self.metric = -1
        self.constrained = False
        self.has_threshold = False
        self.compute_distances = False
        self.prediction_data = True
        self.full_tree = 0
        self.threshold = 0.0
        self.has_clusters = True
        self.conn_side = 0
        self.conn_edges = 0
        self.conn_mode = 0
        self.conn_words = List[Float32]()
        self.conn_error = String("")
        self.conn_fit = False
        self.predicting = False
        self.fitted = False
        self.rows = 0
        self.features = 0
        self.borrowed = 0
        self.refs = List[Float32]()
        self.rows_slot = -1
        self.rows_store = entry_ref_unresolved()
        self.handle = -1
        self.labels_there = List[ArcPointer[MemberLeft]]()
        self.labels = List[Int32]()
        self.children = List[Int32]()
        self.distances = List[Float32]()
        self.scalars = List[Float64]()
        self.linkage_z = List[Float64]()
        self.kind = _KIND_AGGLO
        self.notices = List[Float64]()
        self.pool_func = 0
        self.pool_order = List[Int32]()
        self.pool_starts = List[Int32]()
        self.radius = 0.5
        self.branching = 50
        self.labels_wanted = True
        self.grouping = _BIRCH_NONE
        self.nested_family = -1
        self.nested_kind = -1
        self.nested_words = List[Float64]()
        self.tree = CfTree()
        self.centers = List[Float32]()
        self.names = List[Int32]()

    def options(self) -> AggloOptions:
        return AggloOptions(self.linkage, self.metric, self.constrained or self.conn_fit, self.has_threshold,
            self.compute_distances, self.prediction_data, self.full_tree)

    def clear(mut self):
        """The last fit of the tree route or the solver route goes. Birch keeps its own fields: it groups its
        subclusters with these routes in the middle of its fit."""
        self.notices = List[Float64]()
        self.fitted = False
        self.predicting = False
        self.rows = 0
        self.features = 0
        self.borrowed = 0
        self.refs = List[Float32]()
        self.labels = List[Int32]()
        self.labels_there = List[ArcPointer[MemberLeft]]()
        self.children = List[Int32]()
        self.distances = List[Float32]()
        self.scalars = List[Float64]()
        self.linkage_z = List[Float64]()

    def reference_address(self) -> Int:
        if self.borrowed != 0:
            return self.borrowed
        return Int(self.refs.unsafe_ptr()) if len(self.refs) > 0 else 0


# V7 (lane w1144): HierarchyMemberSlot gained `labels_there`.
# V6 (lane w735, 2026-12-23): HierarchyMemberSlot gained the kind, the notices and FeatureAgglomeration's and Birch's
# fields; name and version moved together.
# V5 (lane w530-t9, 2026-12-20): HierarchyMemberSlot gained `linkage_z` (linkage_matrix_); name and version moved together.
# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# HierarchyMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's cleared lists are freed after the unlock; THE FIRST-QUERY RACE takes the same word through
# `lock_word()`). V4: the store became MemberStoreTable[HierarchyMemberSlot] (generation / live moved from the slot to
# the store's cell); name and version moved together.
# V3 (hand-numbers, 2026-12-08): HierarchyMemberSlot gained `conn_fit`, which moved neither (core/shared_slot.mojo
# THE RULE).
comptime _STORE = MemberStore[HierarchyMemberSlot, "MojolearnHierarchyMemberStoreV7", 7, "AgglomerativeClustering", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[HierarchyMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _Words = MutPointer[Float64, MutUntrackedOrigin]


def _conn_count(words: _Words) -> Int:
    """The float32 words of the connectivity matrix the NEW words carry (rows x cols when given, else none)."""
    if words[unsafe_offset=12] == 0.0:
        return 0
    return max(Int(words[unsafe_offset=13]), 0) * max(Int(words[unsafe_offset=14]), 0)


def _tail_slots(words: _Words) -> Int:
    """The words after a kind's header that hold the connectivity matrix's values and its refusal's bytes."""
    return member_words_f32_slots(_conn_count(words)) + member_words_byte_slots(Int(words[unsafe_offset=16]))


def _header(kind: Int) -> Int:
    """The words of a kind before the connectivity matrix's values."""
    return _HEADER if kind == _KIND_AGGLO else (_FEATURES_HEADER if kind == _KIND_FEATURES else _BIRCH_HEADER)


def _est(kind: Int) -> StaticString:
    """The class of a kind, for the words of a refusal."""
    if kind == _KIND_AGGLO:
        return "AgglomerativeClustering"
    if kind == _KIND_FEATURES:
        return "FeatureAgglomeration"
    return "Birch"


def _leaves(kind: Int) -> StaticString:
    """What the tree of a kind joins, for the words of a refusal."""
    if kind == _KIND_AGGLO:
        return "rows"
    if kind == _KIND_FEATURES:
        return "features"
    return "subclusters"


def _mint(words: _Words) raises -> Int:
    """A new state holding the NEW words (built here, outside the store's lock; a default state is clear, with no
    resident handle and no fitted-rows slot)."""
    var state = HierarchyMemberSlot()
    state.clusters = Int(words[unsafe_offset=1])
    state.fast_mst = words[unsafe_offset=2] != 0.0
    state.linkage = Int(words[unsafe_offset=3])
    state.metric = Int(words[unsafe_offset=4])
    state.constrained = words[unsafe_offset=5] != 0.0
    state.has_threshold = words[unsafe_offset=6] != 0.0
    state.compute_distances = words[unsafe_offset=7] != 0.0
    state.prediction_data = words[unsafe_offset=8] != 0.0
    state.full_tree = Int(words[unsafe_offset=9])
    state.threshold = words[unsafe_offset=10]
    state.has_clusters = words[unsafe_offset=11] != 0.0
    # THE SCHEMA'S CONNECTIVITY WORDS (core/schema/hierarchy.json `connectivity`, its matrix_words pack at 12:
    # [12] given, [13] rows, [14] cols, the rows x cols float32 values after the header; [16] an admission
    # refusal's byte length, 0 from the schema). lane fix-classical (smoke 2afcec3334: x-cluster-agglo-connectivity
    # "takes seventeen parameter words"): the member read the deleted door's layout [side, count, edges, mode]. A
    # given matrix is the dense n x n edge form (x_cluster/agglo.mojo edge_mode 1); a non-square one has side -1,
    # refused at fit in the shape words (`_connectivity_check`). (lane sparse2's `conn_fit = False` of a reused
    # slot: a default state's.)
    var conn_count = _conn_count(words)
    var conn_rows = Int(words[unsafe_offset=13])
    state.conn_side = 0 if words[unsafe_offset=12] == 0.0 else (conn_rows if conn_rows == Int(words[unsafe_offset=14]) else -1)
    state.conn_edges = conn_count
    state.conn_mode = _CONN_KNN if words[unsafe_offset=5] == 2.0 else 1  # (connectivity='knn': no matrix, lane w1289c)
    state.kind = Int(words[unsafe_offset=0])
    var header = _header(state.kind)
    state.conn_words = member_words_take_f32(Int(words), header, conn_count)
    state.conn_error = member_words_take_text(Int(words), header + member_words_f32_slots(conn_count),
        Int(words[unsafe_offset=16]))
    if state.kind == _KIND_FEATURES:
        state.pool_func = Int(words[unsafe_offset=17])
    elif state.kind == _KIND_BIRCH:
        state.radius = words[unsafe_offset=17]
        state.branching = Int(words[unsafe_offset=18])
        state.labels_wanted = words[unsafe_offset=19] != 0.0
        state.grouping = Int(words[unsafe_offset=20])
        if state.grouping == _BIRCH_OTHER:
            state.nested_family = Int(words[unsafe_offset=21])
            state.nested_kind = Int(words[unsafe_offset=22])
            var first = header + _tail_slots(words)
            state.nested_words = List[Float64](capacity=Int(words[unsafe_offset=23]))
            for w in range(Int(words[unsafe_offset=23])):  # small-loop(the clusterer's construction words, once per construction)
                state.nested_words.append(words[unsafe_offset=first + w])
    return _STORE.mint(state^)


def _driver(call: _Call) -> DBSCANNativeDriver:
    return DBSCANNativeDriver(call[].route.entry.call)


def _release_resident(slot: _Slot, call: _Call) raises:
    """Release the slot's resident reference rows, before a new fit or
    import, when the reference rows move, and at free."""
    if slot[].handle < 0:
        return
    var handle = slot[].handle
    slot[].handle = -1
    _ = _driver(call).release(handle)


def _resident_keep(slot: _Slot, call: _Call, handle: Int) raises:
    """THE FIRST-QUERY RACE (cluster/resident_handle.mojo): the slot keeps this handle, or another thread's; the reference set
    it does not keep is released at once."""
    var spare = resident_handle_keep(_STORE.lock_word(), Int(Pointer(to=slot[].handle)), handle)
    if spare >= 0:
        _ = _driver(call).release(spare)


@always_inline
def _handle_seen(slot: _Slot) -> Int:
    return resident_handle_seen(Int(Pointer(to=slot[].handle)))


def _drop_rows_slot(slot: _Slot) raises:
    """Free THE FITTED-ROWS SLOT (a new fit, an import, a free or the first export of the rows replace it). The
    resident reference set (if any) holds its own device copy."""
    if slot[].rows_slot >= 0:
        var held = slot[].rows_slot
        slot[].rows_slot = -1
        arena_cache_free(slot[].rows_store, held)


def _caps(entry: EntryRef, operation: Int) -> Int:
    """An entry's capability word (0 when it answers none)."""
    try:
        var a: Array[Int, 0] = []
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(entry.call, operation, a, p, f)
    except:
        return 0


def _fold_ready(slot: _Slot, call: _Call) -> Bool:
    """THE FOLD X WORD on this fit (lane vdf-scope-cluster8): a GPU route whose image ships the x_prep store, whose
    fit entry takes the word (the solver route: HIERARCHY_SOLVER_CAP_FOLD_X on `route.second`; the tree route:
    HIERARCHY_CLUSTER_CAP_FOLD_X on `route.third`, with the device x_neighbors zero-row test of a GPU route), and,
    when the fit keeps prediction data, whose predict entry reads the word too (DBSCAN_CAP_FOLD_X with
    DBSCAN_CAP_RESIDENT on `route.entry`)."""
    if call[].route.device != DEVICE_GPU or not member_fold_store_ready(call):
        return False
    if slot[].prediction_data and ((call[].route.flags & DBSCAN_CAP_FOLD_X) == 0
            or (call[].route.flags & DBSCAN_CAP_RESIDENT) == 0):
        return False
    if slot[].options().solver_route():
        return (_caps(call[].route.second, HIERARCHY_SOLVER_CAPABILITIES) & HIERARCHY_SOLVER_CAP_FOLD_X) != 0
    return (_caps(call[].route.third, HIERARCHY_CLUSTER_CAPABILITIES) & HIERARCHY_CLUSTER_CAP_FOLD_X) != 0


def _whole_x(call: _Call) raises:
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: an AgglomerativeClustering member reads no column index")
    if call[].x.home == MEMBER_HOME_DEVICE or not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: an AgglomerativeClustering member reads X as a dense host float32 view")


def _labels_out(call: _Call, rows: Int) raises:
    if not call[].dst.dense_host(MEMBER_I32):
        raise Error("TypeError: an AgglomerativeClustering member writes the label buffer as a dense host"
            + " int32 view")
    if call[].dst.rows != rows or call[].dst.cols != 1:
        raise Error("ValueError: the label buffer holds " + String(rows) + " x 1 values")


def _fit(slot: _Slot, call: _Call) raises:
    """THE FIT (`_fit_body`) with this fit's SPARSE connectivity keyword array (lane sparse2; WIRE_WAVE1_CONTRACT.md
    A3.1(c): the C library's form of a scipy connectivity matrix, which Python reads at UNPACK into COO edge
    triples, `hierarchy_connectivity`): a given matrix makes this fit constrained (`conn_fit`, read by `options()`);
    a refused fit leaves the fitted state's own flag as it was. One count compare for a fit without arrays."""
    var prior = slot[].conn_fit
    slot[].conn_fit = _conn_array(call) != 0
    try:
        if slot[].kind == _KIND_FEATURES:
            _run_rows(slot, call, _RUN_FEATURE_FIT)
        else:
            _fit_body(slot, call)
    except error:
        slot[].conn_fit = prior
        raise error^


def _conn_array(call: _Call) -> Int:
    """The fit's connectivity keyword array (core/schema/hierarchy.json fit "arrays": connectivity): its descriptor's
    address, 0 when none was given (an absent optional array is a NULL entry)."""
    if call[].array_count <= 0 or call[].arrays == 0:
        return 0
    return MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].arrays)[unsafe_offset=0]


def _check_finite(call: _Call, kind: Int) raises:
    """The finite test of the X a C caller handed untested (MEMBER_X_UNTESTED: core/member_host_surface.mojo
    `member_host_x_flags`), in the admission's words, before anything is fitted or answered. One parallel scan per
    public call, none for a caller that admitted X. (Lane w735: a fit of AgglomerativeClustering through the C functions
    never made it, so a NaN reached the distances; its predict makes its own, `_predict_words`.)"""
    if (call[].flags & MEMBER_X_UNTESTED) == 0 or call[].x.data <= 0:
        return
    if not host_all_finite_f32(_F32P(unsafe_from_address=call[].x.data), call[].x.rows * call[].x.cols):
        raise Error("ValueError: Input X contains NaN or infinity (" + String(_est(kind)) + ").")



def _fit_body(slot: _Slot, call: _Call) raises:
    """`_agglo_fit`: the class's route predicate picks its owner, the solver
    route (`_agglo_legacy`) or the x_cluster tree route (`_agglo_x`), both on
    the borrowed X. Under a row index (MEMBER_CAN_ROW_INDEX, lane vdf-scope-cluster8) the fold's rows: taken ON
    THE DEVICE into a slot of the x_prep store (`_fold_ready`: the scope's one copy of X), whose negative word the
    fit entry reads and which the state keeps as THE FITTED-ROWS SLOT for predict; else gathered on the host
    cores, the state owning the gathered words."""
    if call[].weights.rows > 0:
        raise Error("TypeError: AgglomerativeClustering takes no sample_weight")
    if call[].column_index.rows > 0 or call[].x.home == MEMBER_HOME_DEVICE or not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: an AgglomerativeClustering member reads X as a dense host float32 view, no column"
            + " index")
    var output = call[].fit_output
    var rows = call[].row_index.rows if call[].row_index.rows > 0 else call[].x.rows
    if output == MEMBER_OP_PREDICT:
        _labels_out(call, rows)
    elif output != 0:
        member_unsupported(_EST, output)
    _check_finite(call, _KIND_AGGLO)
    if call[].row_index.rows == 0:
        _fit_words(slot, call, call[].x.data, call[].x.rows, call[].x.cols)
        slot[].borrowed = call[].x.data if slot[].predicting else 0
    elif _fold_ready(slot, call):
        var fold = MemberFoldX()
        member_fold_x_open(call, fold, _EST)
        var kept = False
        try:
            _fit_words(slot, call, fold.word(), fold.rows, fold.cols)
            if slot[].predicting:
                slot[].rows_slot = fold.slot
                slot[].rows_store = fold.store
                fold.slot = -1  # the state owns the slot now
                kept = True
        finally:
            if not kept:
                member_fold_x_close(fold)
    else:
        var gathered = member_scope_rows_in(call[], call[].route.entry, "x_prep", False, _EST)
        _fit_words(slot, call, gathered.source, gathered.rows, gathered.cols)
        if slot[].predicting:
            swap(slot[].refs, gathered.gathered)  # the state owns the gathered rows (nothing borrowed)
        _ = gathered.rows  # the gathered rows stay alive through the fit
    if output == MEMBER_OP_PREDICT:
        _labels_answer(slot, call, rows)


def _labels_answer(slot: _Slot, call: _Call, n: Int) raises:
    """A fit_predict's n labels from the state into the caller's dst: (lane w1144) from the state's slot (`_labels_into`)
    into the caller's, one device copy of 32-bit words, or host words into host words. One compare."""
    if call[].dst.data < 0:
        member_handoff_columns(call[].route, slot[].labels_there[0][].slot.view(), member_identity_columns(1),
                               member_word_view(call[].dst.data, n, 1), 0, 1.0)
    else:
        unsafe_memcpy(dest=_I32P(unsafe_from_address=call[].dst.data), src=slot[].labels.unsafe_ptr(), count=n)


def _labels_at(slot: _Slot, call: _Call, n: Int) raises -> Int:
    """Where a merge route's entry writes its n labels, after `clear`: `_labels_into` for an AgglomerativeClustering, the
    state's host words for the fits FeatureAgglomeration and Birch make on this route (their own answer is not these)."""
    if slot[].kind == _KIND_AGGLO:
        return _labels_into(slot, call, n)
    slot[].labels = List[Int32](length=n, fill=0)
    return Int(slot[].labels.unsafe_ptr())


def _labels_into(slot: _Slot, call: _Call, n: Int) raises -> Int:
    """Where a fit writes the n labels its state keeps, once: the state's host words, or (lane w1144) for a fit_predict into
    a slot the word of a slot of the state's own, written on the device. Two compares a fit; the state holds none before."""
    if call[].fit_output == MEMBER_OP_PREDICT and call[].dst.data < 0:
        slot[].labels_there.append(ArcPointer(MemberLeft(member_handoff_new(call[].route, n, 1, MEMBER_I32))))
        return member_x_word(slot[].labels_there[0][].slot.view())
    slot[].labels = List[Int32](length=n, fill=0)
    return Int(slot[].labels.unsafe_ptr())


def _labels_home(slot: _Slot) raises:
    """The labels of `labels_there` read home into `labels` for a host reader (labels_, a saved model, a predict's
    reference), once a fit, counted. One compare for a state whose fit left them on the host."""
    if len(slot[].labels_there) == 0:
        return
    var labels = List[Int32](length=slot[].rows, fill=0)
    member_handoff_read(slot[].labels_there[0][].slot, Int(labels.unsafe_ptr()))
    slot[].labels = labels^
    slot[].labels_there = List[ArcPointer[MemberLeft]]()


def _fit_words(slot: _Slot, call: _Call, x_word: Int, rows: Int, d: Int) raises:
    """The class's route predicate picks its owner over X at `x_word` (`rows` x `d`: host words, or a negative
    fold X word); the state borrows nothing here (the caller sets `borrowed` / the kept rows)."""
    if slot[].options().solver_route():
        _fit_solver(slot, call, x_word, rows, d)
    else:
        _fit_tree(slot, call, x_word, rows, d)
    slot[].borrowed = 0


def _fit_solver(slot: _Slot, call: _Call, x_word: Int, rows: Int, d: Int) raises:
    """`_agglo_legacy`: its row and cluster checks, one solver call."""
    agglo_check_solver_rows(rows, d, rows > AGGLO_PAIRWISE_MAX_ROWS and slot[].fast_mst and d <= 64)
    agglo_check_solver_clusters(slot[].clusters, rows)
    _release_resident(slot, call)
    _drop_rows_slot(slot)
    slot[].clear()
    slot[].children = List[Int32](length=(rows - 1) * 2, fill=0)
    var labels_at = _labels_at(slot, call, rows)
    var info = AggloSolverScratch()
    var request = agglo_solver_request(x_word, Int(slot[].children.unsafe_ptr()),
        labels_at, info.address(), rows, d, slot[].clusters)
    _ = AggloSolverDriver(call[].route.second.call).fit(request)
    var scalars: List[Float64] = [Float64(slot[].clusters), Float64(info.rounds()), Float64(info.components())]
    _ = info^
    slot[].scalars = scalars^
    slot[].rows = rows
    slot[].features = d
    slot[].predicting = slot[].prediction_data
    _single_said(slot, call)
    slot[].fitted = True


def _connectivity_check(slot: _Slot, rows: Int) raises:
    """`hierarchy_connectivity`'s refusals, in its order, for the matrix read
    at UNPACK: the shape against X (a sparse matrix's shape is read before
    its storage), then what its admission refused."""
    var counted = String("samples") if slot[].kind == _KIND_AGGLO else String(_leaves(slot[].kind))
    if slot[].conn_side < 0 or (slot[].conn_side > 0 and slot[].conn_side != rows):
        raise Error("Wrong shape for connectivity matrix when X has " + String(rows) + " " + counted)
    if slot[].conn_error.byte_length() > 0:
        raise Error(slot[].conn_error)
    if slot[].conn_side != rows:
        raise Error("Wrong shape for connectivity matrix when X has " + String(rows) + " " + counted)


#: connectivity='knn' in the edge mode's word (x_cluster/entries.mojo `agglo_entry`)
comptime _CONN_KNN = 3


def _knn_neighbors(n: Int) -> Int:
    """The neighbors of a row in the graph of connectivity='knn', the row itself among them: cuML's log2(n) + c with its
    default c = 15, at most every row. Once per fit."""
    var log2 = 0
    while (2 << log2) <= n:  # small-loop(the bits of n)
        log2 += 1
    return min(log2 + 15, n)


def _fit_tree(slot: _Slot, call: _Call, x_word: Int, n: Int, d: Int) raises:
    """`_agglo_x`: the x_cluster route's checks in its order, one cluster fit
    (`route.third`), the zero-row test for cosine on `route.fourth` (both read a
    negative fold X word on the device)."""
    var options = slot[].options()
    agglo_check_tree_rows(n, options.linkage, _est(slot[].kind), _leaves(slot[].kind))  # the dense n x n bound before any allocation (lane AUDIT-WARD)
    agglo_check_precomputed(options.metric, n, d)
    if options.metric == AGGLO_METRIC_HAVERSINE and d != 2:
        raise Error("ValueError: Haversine distance only valid in 2 dimensions")
    if agglo_checks_zero_rows(options.metric):
        agglo_check_zero_rows(d == 0)
        var zrow = AggloZeroRowsScratch(n)
        AggloZeroRowsDriver(XnDriver(call[].route.fourth.call)).run(
            agglo_zero_rows_request(x_word, zrow.address(), n, d))
        agglo_check_zero_rows(zrow.any_zero())
        _ = zrow^
    var requested = 0
    if slot[].has_clusters:
        requested = slot[].clusters
        agglo_check_requested_clusters(requested, n)
    var plan = agglo_tree_plan(options, n, requested)
    var merges = plan.merges
    var conn_address = 0
    var conn_count = 0
    # no connectivity matrix is -1, every pair of rows (lane w702: it was 0, a graph of no edges, so a fit without
    # connectivity joined its n one-row components by all their closest pairs first and answered
    # n_connected_components_ = n, scikit-learn's is 1)
    var edges = -1
    var edge_mode = 0
    var sparse_plan = HierarchyConnectivityPlan()
    var conn_there = MemberLeft(MemberHandoff())  # (a lent matrix's edges, freed with this frame)
    var conn_home = HomeSparse()
    if slot[].conn_fit:
        # lane sparse2: the fit's sparse connectivity keyword array, read for this X as `hierarchy_connectivity` reads
        # a scipy matrix (COO edge triples, edge mode 2); the constructor's own matrix and this one are one parameter
        if slot[].constrained:
            raise Error("TypeError: " + String(_est(slot[].kind)) + ": connectivity is given twice (the constructor's "
                + "matrix and the fit's sparse connectivity array)")
        var descriptor = _conn_array(call)
        # lane w1090: a session's matrix read where it lies, its edges in a slot, where the tree's entry reads one
        # (hierarchy/connectivity_lent.mojo); else its parts come home once each, counted, for the host reader. One dtype
        # test for a host matrix
        if (not MEMBER_ROUTE_COLUMN_HOST and connectivity_lent(descriptor, n) and member_handoff_route(call[].route)
                and (_caps(call[].route.third, HIERARCHY_CLUSTER_CAPABILITIES) & HIERARCHY_CLUSTER_CAP_FOLD_X) != 0):
            conn_there = MemberLeft(connectivity_edges(call[].route, descriptor, n))
        if conn_there.slot.given():
            edges = conn_there.slot.cols
            conn_address = member_x_word(conn_there.slot.view())
        else:
            sparse_plan = connectivity_descriptor(conn_home.address_of(descriptor), n)
            edges = sparse_plan.edges
            conn_address = sparse_plan.address()
        conn_count = 3 * edges
        edge_mode = 2
    elif options.constrained and slot[].conn_mode == _CONN_KNN:
        edges = _knn_neighbors(n)
        edge_mode = _CONN_KNN
    elif options.constrained:
        _connectivity_check(slot, n)
        conn_count = len(slot[].conn_words)
        conn_address = Int(slot[].conn_words.unsafe_ptr()) if conn_count > 0 else 0
        edges = slot[].conn_edges
        edge_mode = slot[].conn_mode
    var threshold = slot[].threshold if options.has_threshold else Float64(0)
    _release_resident(slot, call)
    _drop_rows_slot(slot)
    slot[].clear()
    slot[].children = List[Int32](length=merges * 2, fill=0)
    var labels_at = _labels_at(slot, call, n)
    slot[].distances = List[Float32](length=merges, fill=0.0)
    var scratch = AggloClusterScratch()
    # 'seuclidean' and 'mahalanobis' (lane w1289c): pairwise_distances' run with the variances or the covariance of the rows,
    # once, on the column the fit runs on, read as a precomputed matrix. One compare a fit for every other metric
    var square = SquareDistances()
    var read_at = x_word
    var width = d
    if options.metric == AGGLO_METRIC_SEUCLIDEAN or options.metric == AGGLO_METRIC_MAHALANOBIS:
        if edges >= 0 and edge_mode != _CONN_KNN:
            raise Error("ValueError: " + String(_est(slot[].kind)) + ": with a connectivity graph the metric must be one of "
                + "'cityblock', 'cosine', 'euclidean', 'l1', 'l2', 'manhattan' or 'precomputed', the distances scikit-learn "
                + "takes between paired rows")
        var ask = PairwiseAsk()
        ask.code = PD_SEUCLIDEAN if options.metric == AGGLO_METRIC_SEUCLIDEAN else PD_MAHALANOBIS
        read_at = square.form(call[].route, x_word, n, d, ask)
        if read_at < 0 and (_caps(call[].route.third, HIERARCHY_CLUSTER_CAPABILITIES) & HIERARCHY_CLUSTER_CAP_FOLD_X) == 0:
            # (a `fast` image's tree reads host words: its distances come home, once and counted)
            square.home = member_handoff_home(call[].route, member_word_view(read_at, n, n))
            read_at = Int(square.home.unsafe_ptr())
        width = n
        options.metric = AGGLO_METRIC_PRECOMPUTED
    var request = agglo_cluster_request(read_at, conn_address, Int(slot[].children.unsafe_ptr()),
        labels_at, Int(slot[].distances.unsafe_ptr()), scratch.address(), n * width, conn_count,
        n, width, options, edges, plan, edge_mode, threshold)
    AggloClusterDriver(call[].route.third.call).fit(request)
    _ = square^  # (the fit returned: it read them)
    _ = len(slot[].conn_words)  # the edge words the fit read stay alive through it
    _ = sparse_plan.edges  # lane sparse2: the sparse connectivity's edge words too (read through conn_address)
    _ = conn_there.slot.cols  # (lane w1090: or their slot)
    _ = len(conn_home.words)
    var components = scratch.components()
    var cut_clusters = scratch.clusters() if agglo_cut_counts(options, plan) else 0
    _ = scratch^
    if not agglo_publishes_distances(options):
        slot[].distances = List[Float32]()
    var clusters = agglo_fitted_clusters(options, plan, cut_clusters, requested)
    # n_boruvka_rounds_ is -1 on this route, as `_agglo_x` publishes it.
    var scalars: List[Float64] = [Float64(clusters), -1.0, Float64(components)]
    slot[].scalars = scalars^
    slot[].rows = n
    slot[].features = d
    slot[].predicting = agglo_x_predicts(options)
    if agglo_warns_components(options.constrained, components):
        member_notice_add(slot[].notices, MEMBER_NOTICE_AGGLO_COMPONENTS, Float64(components))
    # (x_cluster/entries.mojo `single_walk`: linkage 3 single, a metric of the walk's, no edges, a whole tree)
    if options.linkage == 3 and agglo_metric_walks(options.metric) and edges < 0 and merges == n - 1:
        _single_said(slot, call)
    slot[].fitted = True


def _single_said(slot: _Slot, call: _Call):
    """A GPU library's fit says that the merges of a single linkage were put in order on the CPU (core/host_ran.mojo): once."""
    if call[].route.device == DEVICE_GPU:
        member_notice_add(slot[].notices, MEMBER_NOTICE_HOST_RAN, Float64(HOST_RAN_PART_SINGLE_ORDER))


# ---- lane w735: FeatureAgglomeration and Birch


def _rows_on_device(slot: _Slot, call: _Call, run: Int) -> Bool:
    """Whether a fold's rows are taken on the device for `run` (THE FOLD X WORD, `_fold_ready`): the x_neighbors entry's
    uploads read it for FeatureAgglomeration's fit and transforms, the x_cluster entry's for Birch's queries where it
    says so (HIERARCHY_CLUSTER_CAP_FOLD_X). Birch's tree reads its rows on the host (hierarchy/cf_tree.mojo), so a fold's
    are gathered there; a whole X in a hand-off slot is read by `_birch_fit` itself."""
    if call[].route.device != DEVICE_GPU or run == _RUN_BIRCH_FIT or run == _RUN_BIRCH_PARTIAL:
        return False
    if not member_fold_store_ready(call):
        return False
    if slot[].kind == _KIND_FEATURES:
        return True
    return (_caps(call[].route.third, HIERARCHY_CLUSTER_CAPABILITIES) & HIERARCHY_CLUSTER_CAP_FOLD_X) != 0


def _run_rows(slot: _Slot, call: _Call, run: Int) raises:
    """`run` over the call's rows of X: the caller's words, or a fold's (`row_index`), taken on the device or gathered
    on the host cores (the rows of `_fit_body`)."""
    var kind = slot[].kind
    if call[].weights.rows > 0:
        raise Error("TypeError: " + String(_est(kind)) + " takes no sample_weight")
    if call[].column_index.rows > 0 or call[].x.home == MEMBER_HOME_DEVICE or not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + String(_est(kind)) + " member reads X as a dense host float32 view, no column index")
    if run != _RUN_UNPOOL:  # scikit-learn's inverse_transform reads its X untested: the values are copied, not computed on
        _check_finite(call, kind)
    if call[].row_index.rows == 0:
        _run_words(slot, call, run, call[].x.data, call[].x.rows, call[].x.cols)
    elif _rows_on_device(slot, call, run):
        var fold = MemberFoldX()
        member_fold_x_open(call, fold, String(_est(kind)))
        try:
            _run_words(slot, call, run, fold.word(), fold.rows, fold.cols)
        finally:
            member_fold_x_close(fold)
    else:
        var gathered = member_scope_rows_in(call[], call[].route.entry, "x_prep", False, String(_est(kind)))
        _run_words(slot, call, run, gathered.source, gathered.rows, gathered.cols)
        _ = gathered.rows  # the gathered rows stay alive through the run


def _run_words(slot: _Slot, call: _Call, run: Int, x_word: Int, n: Int, d: Int) raises:
    """`run` over the n x d rows at `x_word` (host words, or a negative fold X word where `_rows_on_device` allows)."""
    if run == _RUN_FEATURE_FIT:
        _features_fit(slot, call, x_word, n, d)
        return
    if run == _RUN_BIRCH_FIT or run == _RUN_BIRCH_PARTIAL:
        _birch_fit(slot, call, x_word, n, d, run == _RUN_BIRCH_PARTIAL)
        return
    if not slot[].fitted:
        raise Error("NotFittedError: This " + String(_est(slot[].kind)) + " instance is not fitted yet. Call 'fit' with "
                    + "appropriate arguments before using this estimator.")
    var width = len(slot[].pool_starts) - 1 if run == _RUN_UNPOOL else slot[].features
    if d != width:
        raise Error("ValueError: X has " + String(d) + " features, but " + String(_est(slot[].kind)) + " is expecting "
                    + String(width) + (" features as input." if run != _RUN_UNPOOL else " clusters as input."))
    if run == _RUN_POOL:
        _pool(slot, call, x_word, n)
    elif run == _RUN_UNPOOL:
        # each feature takes its cluster's value: the columns of X named by the labels
        _values_out(call, n, slot[].features)
        var a: Array[Int, 3] = [x_word, Int(slot[].labels.unsafe_ptr()), call[].dst.data]
        var p: Array[Int, 3] = [n, d, slot[].features]
        var f: Array[Float64, 0] = []
        _ = _xn(call).run("take_cols", a, p, f)
    elif run == _RUN_BIRCH_PREDICT:
        _labels_out(call, n)
        _birch_labels(slot, call, x_word, n, call[].dst.data)
    else:
        _birch_distances(slot, call, x_word, n)


def _values_out(call: _Call, rows: Int, cols: Int) raises:
    if not call[].dst.dense_host(MEMBER_F32):
        raise Error("TypeError: a transform writes its values as a dense host float32 view")
    if call[].dst.rows != rows or call[].dst.cols != cols:
        raise Error("ValueError: the output holds " + String(rows) + " x " + String(cols) + " values")


def _xn(call: _Call) -> XnDriver:
    return XnDriver(call[].route.fourth.call)


def _features_fit(slot: _Slot, call: _Call, x_word: Int, n: Int, d: Int) raises:
    """`FeatureAgglomeration.fit` (scikit-learn 1.9.1: AgglomerativeClustering's `_fit` of X.T): X turned on the column
    (the x_neighbors entry's transpose), then the tree route over its d rows of n values, with every setting of the
    class. The tree route also where AgglomerativeClustering would take cuML's solver (single linkage): scikit-learn's
    walk over every distance gives children_ in its order. Then the features by cluster, and the transform of a
    fit_transform."""
    if d < 2:
        raise Error("ValueError: Found array with " + String(d) + " feature(s) (shape=(" + String(n) + ", " + String(d)
                    + ")) while a minimum of 2 is required by FeatureAgglomeration.")
    var output = call[].fit_output
    if output != 0 and output != MEMBER_OP_TRANSFORM:
        member_unsupported(String(_est(_KIND_FEATURES)), output)
    var p: Array[Int, 2] = [n, d]
    var f: Array[Float64, 0] = []
    # THE TURNED X STAYS ON THE DEVICE on a GPU library (lane w997; OPEN_WORK E2 (2)): the transpose writes it into a
    # slot OWNED HERE (named again after the tree fit, so it outlives the fit's read of it), and the tree fit is
    # given the slot's word, which its entries read on the device as they read a fold's rows. Before: n x d words
    # came down into a list and went up again for the merge tree. The CPU column's list is where the fit reads it.
    var turned_slot = HandedSlot()
    var turned_word = 0
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        # (only where the tree route's entry says it reads a slot's word: HIERARCHY_CLUSTER_CAP_FOLD_X, which a
        # `fast` image does not say; it then reads the list as before)
        if (member_handoff_route(call[].route)
                and (_caps(call[].route.third, HIERARCHY_CLUSTER_CAPABILITIES) & HIERARCHY_CLUSTER_CAP_FOLD_X) != 0):
            turned_word = turned_slot.make(call[].route, d, n)
    if turned_word < 0:
        var a: Array[Int, 2] = [x_word, turned_word]
        _ = _xn(call).run("p2m_transpose", a, p, f)
        _fit_tree(slot, call, turned_word, d, n)
    else:
        var turned = List[Float32](length=n * d, fill=0.0)
        var a: Array[Int, 2] = [x_word, Int(turned.unsafe_ptr())]
        _ = _xn(call).run("p2m_transpose", a, p, f)
        _fit_tree(slot, call, Int(turned.unsafe_ptr()), d, n)
        _ = len(turned)  # read through the tree fit
    _ = turned_slot^  # the tree fit returned (its device copies of the slot were waited for inside it)
    slot[].features = d
    slot[].predicting = False
    slot[].borrowed = 0
    _pool_groups(slot)
    if output == MEMBER_OP_TRANSFORM:
        _pool(slot, call, x_word, n)


def _pool_groups(slot: _Slot) raises:
    """The features of each cluster together, ascending, and where each cluster starts (`pool_cols`' two lists), from
    labels_: a counting sort over the features, once per fit or import."""
    var d = len(slot[].labels)
    var k = Int(slot[].scalars[0])
    if d != slot[].features or k < 1 or k > d:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a FeatureAgglomeration state's labels and cluster count do not agree")
    var starts = List[Int32](length=k + 1, fill=Int32(0))
    for j in range(d):  # driver-loop: over the features
        var c = Int(slot[].labels[j])
        if c < 0 or c >= k:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a FeatureAgglomeration label is outside its clusters")
        starts[c + 1] = starts[c + 1] + Int32(1)
    for c in range(k):  # driver-loop: over the clusters
        if starts[c + 1] == Int32(0):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a FeatureAgglomeration cluster has no feature")
        starts[c + 1] = starts[c + 1] + starts[c]
    var free = starts.copy()
    var order = List[Int32](length=d, fill=Int32(0))
    for j in range(d):  # driver-loop: over the features
        var c = Int(slot[].labels[j])
        order[Int(free[c])] = Int32(j)
        free[c] = free[c] + Int32(1)
    slot[].pool_order = order^
    slot[].pool_starts = starts^


def _pool(slot: _Slot, call: _Call, x_word: Int, n: Int) raises:
    """`transform`: each row's values pooled over each cluster's features (x_neighbors/pool_items.mojo)."""
    var k = len(slot[].pool_starts) - 1
    _values_out(call, n, k)
    var a: Array[Int, 4] = [x_word, Int(slot[].pool_order.unsafe_ptr()), Int(slot[].pool_starts.unsafe_ptr()),
        call[].dst.data]
    var p: Array[Int, 4] = [n, slot[].features, k, slot[].pool_func]
    var f: Array[Float64, 0] = []
    _ = _xn(call).run("pool_cols", a, p, f)


def _birch_labels(slot: _Slot, call: _Call, x_word: Int, n: Int, dst: Int) raises:
    """The cluster of each row: the label of its nearest subcluster (euclidean, the first subcluster on a tie, as
    scikit-learn's argmin)."""
    AggloClusterDriver(call[].route.third.call).nearest(x_word, Int(slot[].centers.unsafe_ptr()),
        Int(slot[].names.unsafe_ptr()), dst, n, len(slot[].names), slot[].features)


def _birch_distances(slot: _Slot, call: _Call, x_word: Int, n: Int) raises:
    """`transform`: each row's euclidean distance to every subcluster center."""
    _values_out(call, n, len(slot[].names))
    AggloClusterDriver(call[].route.third.call).distances(x_word, Int(slot[].centers.unsafe_ptr()), call[].dst.data,
        n, len(slot[].names), slot[].features)


def _birch_group(slot: _Slot, call: _Call) raises:
    """scikit-learn's `_global_clustering`: subcluster_labels_ from subcluster_centers_. n_clusters=None (or fewer
    subclusters than n_clusters, with its notice) names each subcluster by its place; else the subclusters are the rows
    of AgglomerativeClustering's own fit, on the route its settings pick, or of another clusterer's fit_predict
    (core/nested_clusterer.mojo), whose fit's notices are this fit's. One subcluster asked for as one cluster is
    label 0 (scikit-learn's clusterer refuses to fit one row). `slot.labels` is the clusterer's here: the caller puts
    the training labels back."""
    var d = slot[].features
    var k = len(slot[].centers) // d
    slot[].notices = List[Float64]()
    if slot[].grouping == _BIRCH_OTHER:
        var ask = NestedClustererFit(slot[].nested_family, slot[].nested_kind, k, d)
        # the clusterer's words and the centers are lent to the request (no copy) and come back on every path
        swap(ask.words, slot[].nested_words)
        swap(ask.rows, slot[].centers)
        try:
            nested_clusterer_labels(ask)
        finally:
            swap(ask.words, slot[].nested_words)
            swap(ask.rows, slot[].centers)
        swap(slot[].names, ask.labels)
        swap(slot[].notices, ask.notices)
        return
    if slot[].grouping != _BIRCH_NONE and not (slot[].grouping == _BIRCH_COUNT and (k < slot[].clusters or k == 1)):
        _fit_words(slot, call, Int(slot[].centers.unsafe_ptr()), k, d)
        var names = List[Int32]()
        swap(names, slot[].labels)
        slot[].names = names^
        # the merge tree is the clusterer's, not Birch's
        slot[].children = List[Int32]()
        slot[].distances = List[Float32]()
        slot[].features = d
        slot[].predicting = False
        return
    var names = List[Int32](length=k, fill=Int32(0))
    for i in range(k):  # driver-loop: over the subclusters
        names[i] = Int32(i)
    slot[].names = names^
    if slot[].grouping == _BIRCH_COUNT and k < slot[].clusters:
        member_notice_add(slot[].notices, MEMBER_NOTICE_BIRCH_SUBCLUSTERS, Float64(k), Float64(slot[].clusters))


def _birch_done(slot: _Slot):
    """The state is fitted: the scalars of the tree's blocks beside it."""
    ref tree = slot[].tree
    var scalars: List[Float64] = [Float64(tree.features), Float64(tree.limit), Float64(tree.room), Float64(tree.root),
        Float64(tree.made), tree.radius2]
    slot[].scalars = scalars^
    slot[].fitted = True


def _birch_fit(slot: _Slot, call: _Call, x_word: Int, n: Int, d: Int, partial: Bool) raises:
    """`Birch.fit` / `partial_fit`: the rows into the tree, one after the other (hierarchy/cf_tree.mojo says why), a new
    tree unless a partial_fit goes on with one; the leaves' centroids; their grouping; with compute_labels the labels of
    these rows."""
    var output = call[].fit_output
    if output == MEMBER_OP_PREDICT:
        if not slot[].labels_wanted:
            raise Error("AttributeError: 'Birch' object has no attribute 'labels_' (fit_predict needs compute_labels=True)")
        _labels_out(call, n)
    elif output != 0 and output != MEMBER_OP_TRANSFORM:
        member_unsupported(String(_est(_KIND_BIRCH)), output)
    if partial and slot[].tree.made > 0:
        if d != slot[].tree.features:
            raise Error("ValueError: X has " + String(d) + " features, but Birch is expecting "
                        + String(slot[].tree.features) + " features as input.")
    else:
        slot[].tree.start(d, slot[].branching, slot[].radius)
    slot[].fitted = False
    var home = List[Float32]()
    var rows_at = x_word
    if x_word < 0:
        # (audit w1108a) X in a hand-off slot: the tree's insertion reads its rows here, once and counted; the labels below
        # read them where they lie. The caller has no copy of its own to make, and none goes back up for the labels
        home = member_handoff_home(call[].route, member_word_view(x_word, n, d))
        rows_at = Int(home.unsafe_ptr())
    for i in range(n):  # driver-loop: over the rows the tree takes one by one (serial by nature: cf_tree.mojo)
        slot[].tree.insert(rows_at, i)
    _ = len(home)  # read through its address above
    slot[].features = d
    slot[].centers = slot[].tree.centers()
    _birch_group(slot, call)
    if call[].route.device == DEVICE_GPU:
        # lane w748: a GPU library says, once per fit, that the tree's insertion ran on the CPU (never silent);
        # after `_birch_group`, which starts the fit's notices
        member_notice_add(slot[].notices, MEMBER_NOTICE_HOST_RAN, Float64(HOST_RAN_PART_CF_TREE))
    slot[].labels = List[Int32]()
    slot[].labels_there = List[ArcPointer[MemberLeft]]()
    if slot[].labels_wanted:
        _birch_labels(slot, call, x_word, n, _labels_into(slot, call, n))  # one pass, wherever the state keeps them
    slot[].rows = n
    _birch_done(slot)
    if output == MEMBER_OP_PREDICT:
        _labels_answer(slot, call, n)
    elif output == MEMBER_OP_TRANSFORM:
        _birch_distances(slot, call, x_word, n)


def _birch_partial(slot: _Slot, call: _Call) raises:
    """`partial_fit`: more rows, or with X=None only the grouping of the subclusters again (after a set_params of
    n_clusters), which leaves labels_ as they were."""
    if call[].x.rows > 0 or call[].x.data != 0:
        _run_rows(slot, call, _RUN_BIRCH_PARTIAL)
        return
    if slot[].tree.made == 0:
        raise Error("NotFittedError: This Birch instance is not fitted yet. Call 'fit' with appropriate arguments before "
                    + "using this estimator.")
    var labels = List[Int32]()
    swap(labels, slot[].labels)
    var there = List[ArcPointer[MemberLeft]]()  # (lane w1144: the labels a fit_predict left in a slot, the same way)
    swap(there, slot[].labels_there)
    var rows = slot[].rows
    try:
        _birch_group(slot, call)
    except error:
        slot[].labels = labels^
        slot[].labels_there = there^
        slot[].rows = rows  # (the grouping's own fit counts the subclusters there)
        raise error^
    slot[].labels = labels^
    slot[].labels_there = there^
    slot[].rows = rows
    _birch_done(slot)


def _predict(slot: _Slot, call: _Call) raises:
    """`_agglo_predict`: the label of each query's nearest reference row, on
    the resident copy of a GPU image (minted once per fitted state), else
    the host query with the class's per-query scratch."""
    if slot[].fitted and not agglo_predicts(slot[].linkage, slot[].metric):
        # `_agglo_predict`'s first refusal, in its words (core's one text: the default linkage 'ward' lands here).
        raise Error(String(AGGLO_PREDICT_RULE_TEXT))
    if not slot[].fitted or not slot[].predicting:
        raise Error(String(AGGLO_NO_PREDICTION_DATA_TEXT))
    if call[].row_index.rows == 0:
        _whole_x(call)
        _predict_words(slot, call, call[].x.data, call[].x.rows, call[].x.cols)
        return
    if call[].column_index.rows > 0 or call[].x.home == MEMBER_HOME_DEVICE or not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: an AgglomerativeClustering member reads X as a dense host float32 view, no column"
            + " index")
    # MEMBER_CAN_ROW_INDEX (lane vdf-scope-cluster8): the fold's queries taken on the device (DBSCAN_CAP_FOLD_X)
    # out of the scope's one copy of X, else gathered on the host cores.
    if (call[].route.device == DEVICE_GPU and (call[].route.flags & DBSCAN_CAP_FOLD_X) != 0
            and (call[].route.flags & DBSCAN_CAP_RESIDENT) != 0 and member_fold_store_ready(call)):
        var fold = MemberFoldX()
        member_fold_x_open(call, fold, _EST)
        try:
            _predict_words(slot, call, fold.word(), fold.rows, fold.cols)
        finally:
            member_fold_x_close(fold)
        return
    var gathered = member_scope_rows_in(call[], call[].route.entry, "x_prep", False, _EST)
    _predict_words(slot, call, gathered.source, gathered.rows, gathered.cols)
    _ = gathered.rows  # the gathered queries stay alive through the query call


def _predict_words(slot: _Slot, call: _Call, q_word: Int, queries: Int, cols: Int) raises:
    """`_agglo_predict` over the queries at `q_word` (host words, or a negative fold X word); the reference rows
    are the state's host words or THE FITTED-ROWS SLOT (its negative word, DBSCAN_CAP_FOLD_X)."""
    var d = slot[].features
    agglo_check_reference_width(d, cols)
    if (call[].flags & MEMBER_X_UNTESTED) != 0 and q_word > 0:
        # the old query admission's finite test after its width check (origin/main bindings/cluster_native_door.mojo
        # `_reference_queries`; lane old-python-core r2 F11): the C entry hands X untested (host words only: a
        # negative word is a fold slot an internal caller admitted); once per predict
        reference_query_finite(q_word, queries * cols, "AgglomerativeClustering.predict")
    _labels_out(call, queries)
    _labels_home(slot)
    var driver = _driver(call)
    var refs = fold_x_word(slot[].rows_slot) if slot[].rows_slot >= 0 else slot[].reference_address()
    var labels = Int(slot[].labels.unsafe_ptr())
    var seen = _handle_seen(slot)
    if seen < 0 and (call[].route.flags & DBSCAN_CAP_RESIDENT) != 0:
        _resident_keep(slot, call, driver.prepare(agglo_reference_request(refs, labels, slot[].rows, d)))
        seen = _handle_seen(slot)
    if seen >= 0:
        _ = driver.resident(agglo_resident_query(q_word, call[].dst.data, seen, queries, d))
        return
    # the CPU column alone comes here (the GPU entry always says DBSCAN_CAP_RESIDENT): host words, never a slot's
    var chosen = List[Int32](length=queries, fill=0)
    _ = driver.query(agglo_query_request(refs, labels, q_word, call[].dst.data, Int(chosen.unsafe_ptr()),
        slot[].rows, queries, d))
    _ = chosen^


def _i32_view(values: List[Int32], rows: Int, cols: Int) -> MemberMatrix:
    if len(values) == 0:
        return MemberMatrix(0, 0, cols, MEMBER_I32)
    return MemberMatrix(Int(values.unsafe_ptr()), rows, cols, MEMBER_I32)


def _own_refs(slot: _Slot) raises:
    """Copy the borrowed reference rows into the state, once (the class's
    `_fit_copy`); the state reads its own copy from then on. The resident
    copy (if any) holds the same words and stays. THE FITTED-ROWS SLOT is read
    home once (`arena_store_read`) and freed."""
    if slot[].rows_slot >= 0:
        var words = slot[].rows * slot[].features
        slot[].refs = List[Float32](length=words, fill=0.0)
        if words > 0:
            arena_store_read(slot[].rows_store, slot[].rows_slot, Int(slot[].refs.unsafe_ptr()), words)
        _drop_rows_slot(slot)
        slot[].borrowed = 0
        return
    if slot[].borrowed == 0:
        return
    var count = slot[].rows * slot[].features
    slot[].refs = List[Float32](length=count, fill=0.0)
    if count > 0:
        unsafe_memcpy(dest=slot[].refs.unsafe_ptr(), src=_F32P(unsafe_from_address=slot[].borrowed), count=count)
    slot[].borrowed = 0


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block. The slot owns the words; they stay valid
    until this state's next fit, import or free."""
    if call[].block == MEMBER_BLOCK_NOTICES and (call[].flags & (MEMBER_BLOCK_BY_INDEX | MEMBER_EXPORT_OWN)) == 0:
        # lane w735: the last fit's notices (core/member_notices.mojo), rows 0: none
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
            MEMBER_NOTICE_WORDS, MEMBER_F64)
        return
    if not slot[].fitted:
        raise Error("NotFittedError: This " + String(_est(slot[].kind)) + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    if (call[].flags & MEMBER_EXPORT_OWN) != 0:
        # THE LIFETIME RULE: the training rows, once; no view is answered.
        _own_refs(slot)
        return
    if slot[].kind == _KIND_BIRCH:
        _birch_export(slot, call)
        return
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > 4:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AgglomerativeClustering member has five fitted blocks")
        block = MEMBER_BLOCK_SCALARS if block == 3 else (_BLOCK_DISTANCES if block == 4 else MEMBER_BLOCK_FAMILY + block)
    if block == _BLOCK_LABELS:
        _labels_home(slot)
        call[].dst = _i32_view(slot[].labels, 1, len(slot[].labels))
    elif block == _BLOCK_CHILDREN:
        call[].dst = _i32_view(slot[].children, len(slot[].children) // 2, 2)
    elif block == _BLOCK_REFS:
        _own_refs(slot)
        if not slot[].predicting:
            # No reference rows kept (the class publishes `_fit_X` None).
            call[].dst = MemberMatrix(0, 0, slot[].features)
        else:
            var count = slot[].rows * slot[].features
            call[].dst = MemberMatrix(Int(slot[].refs.unsafe_ptr()) if count > 0 else 0, slot[].rows,
                slot[].features)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, _SCALARS, MEMBER_F64)
    elif block == _BLOCK_DISTANCES:
        var merges = len(slot[].distances)
        call[].dst = MemberMatrix(Int(slot[].distances.unsafe_ptr()) if merges > 0 else 0, 1 if merges > 0 else 0,
            merges)
    elif block == _BLOCK_LINKAGE:
        # lane w530-t9: SciPy's linkage matrix of this fit's merges (hierarchy/linkage_matrix.mojo, from the host words
        # the fit answered; its rows are children_ as they are, no sort), built at the
        # first read and kept in the slot for the view's life. Only when the fit kept the merge distances.
        var merges = len(slot[].children) // 2
        if merges > 0 and len(slot[].distances) != merges:
            raise Error("AttributeError: '" + String(_est(slot[].kind)) + "' object has no attribute 'linkage_matrix_' "
                        + "(it needs the merge distances: fit with compute_distances=True or a distance_threshold)")
        if len(slot[].linkage_z) != 4 * merges:
            slot[].linkage_z = linkage_matrix(slot[].children, slot[].distances, slot[].rows)
        call[].dst = MemberMatrix(Int(slot[].linkage_z.unsafe_ptr()) if merges > 0 else 0, merges, 4, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AgglomerativeClustering member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = _WALK_BLOCKS


def _birch_block_at(index: Int) raises -> Int:
    """Birch's blocks in the order a saved state walks them (lane w735)."""
    if index == 0:
        return _BLOCK_LABELS
    if index == 1:
        return _BLOCK_CENTERS
    if index == 2:
        return _BLOCK_NAMES
    if index == 3:
        return _BLOCK_TREE_NODES
    if index == 4:
        return _BLOCK_TREE_SUMS
    if index == 5:
        return MEMBER_BLOCK_SCALARS
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Birch member has six fitted blocks")


def _birch_export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block of a Birch state (lane w735): labels_ (int32 1 x rows, 1 x 0 columns in a walk without
    labels), subcluster_centers_ (float32 k x features), subcluster_labels_ (int32 1 x k), the tree's nodes (int32 nodes x
    (CF_NODE_HEAD + room)) and sums (float64 nodes x room (CF_ENTRY_HEAD + features)), and the scalars [features,
    branching_factor, room, root, nodes, threshold^2] (float64)."""
    var walk = (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0
    var block = _birch_block_at(call[].block) if walk else call[].block
    var k = len(slot[].names)
    if block == _BLOCK_LABELS:
        _labels_home(slot)
        if not walk and len(slot[].labels) == 0:
            raise Error("AttributeError: 'Birch' object has no attribute 'labels_' (it needs compute_labels=True)")
        call[].dst = _i32_view(slot[].labels, 1, len(slot[].labels))
    elif block == _BLOCK_CENTERS:
        call[].dst = MemberMatrix(Int(slot[].centers.unsafe_ptr()), k, slot[].features)
    elif block == _BLOCK_NAMES:
        call[].dst = _i32_view(slot[].names, 1, k)
    elif block == _BLOCK_TREE_NODES:
        call[].dst = _i32_view(slot[].tree.nodes, slot[].tree.made, CF_NODE_HEAD + slot[].tree.room)
    elif block == _BLOCK_TREE_SUMS:
        call[].dst = MemberMatrix(Int(slot[].tree.sums.unsafe_ptr()), slot[].tree.made,
            slot[].tree.room * (CF_ENTRY_HEAD + slot[].tree.features), MEMBER_F64)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, _BIRCH_SCALARS, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Birch member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = _BIRCH_BLOCKS


def _birch_import(slot: _Slot, call: _Call) raises:
    """Copy one block of `_birch_export` in; MEMBER_IMPORT_DONE completes the state, its tree checked and its centroids
    rebuilt (hierarchy/cf_tree.mojo `rebuild`), so a partial_fit goes on from it."""
    var block = call[].block
    var count = call[].x.rows * call[].x.cols
    if block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        slot[].fitted = False
        slot[].notices = List[Float64]()
    if block == _BLOCK_LABELS:
        slot[].labels = _take_i32(call, "labels")
        slot[].labels_there = List[ArcPointer[MemberLeft]]()
        slot[].rows = len(slot[].labels)
    elif block == _BLOCK_CENTERS:
        if not call[].x.dense_host(MEMBER_F32):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Birch centers block is a dense host float32 matrix")
        slot[].centers = List[Float32](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=slot[].centers.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        slot[].features = call[].x.cols
    elif block == _BLOCK_NAMES:
        slot[].names = _take_i32(call, "subcluster labels")
    elif block == _BLOCK_TREE_NODES:
        slot[].tree.nodes = _take_i32(call, "tree nodes")
    elif block == _BLOCK_TREE_SUMS or block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Birch tree sums and scalars are dense host float64 words")
        var values = List[Float64](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=values.unsafe_ptr(), src=_Words(unsafe_from_address=call[].x.data), count=count)
        if block == _BLOCK_TREE_SUMS:
            slot[].tree.sums = values^
        else:
            slot[].scalars = values^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Birch member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != _BIRCH_SCALARS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted Birch state needs its scalars block")
    slot[].tree.features = Int(slot[].scalars[0])
    slot[].tree.limit = Int(slot[].scalars[1])
    slot[].tree.room = Int(slot[].scalars[2])
    slot[].tree.root = Int(slot[].scalars[3])
    slot[].tree.made = Int(slot[].scalars[4])
    slot[].tree.radius2 = slot[].scalars[5]
    slot[].tree.rebuild()
    var k = len(slot[].names)
    if (slot[].features != slot[].tree.features or k < 1 or len(slot[].centers) != k * slot[].features
            or slot[].tree.subclusters() != k):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted Birch state needs its centers, one label a center, and its tree blocks")
    slot[].fitted = True


def _take_i32(call: _Call, what: String) raises -> List[Int32]:
    var count = call[].x.rows * call[].x.cols
    if count > 0 and not call[].x.dense_host(MEMBER_I32):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a hierarchy member's " + what + " block is dense host int32")
    var values = List[Int32](length=count, fill=0)
    if count > 0:
        unsafe_memcpy(dest=values.unsafe_ptr(), src=_I32P(unsafe_from_address=call[].x.data), count=count)
    return values^


def _import(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    if slot[].kind == _KIND_BIRCH:
        _birch_import(slot, call)
        return
    var block = call[].block
    if block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        _release_resident(slot, call)
        _drop_rows_slot(slot)
        slot[].fitted = False
        slot[].linkage_z = List[Float64]()  # lane w530-t9: the next linkage_matrix_ read rebuilds it
    if block == _BLOCK_LABELS:
        slot[].labels = _take_i32(call, "labels")
        slot[].labels_there = List[ArcPointer[MemberLeft]]()
    elif block == _BLOCK_CHILDREN:
        if call[].x.rows * call[].x.cols > 0 and call[].x.cols != 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the AgglomerativeClustering tree block holds two int32 words per merge")
        slot[].children = _take_i32(call, "children")
    elif block == _BLOCK_REFS:
        var count = call[].x.rows * call[].x.cols
        if count > 0 and not call[].x.dense_host(MEMBER_F32):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the AgglomerativeClustering reference block is a dense host float32 matrix")
        slot[].borrowed = 0
        slot[].refs = List[Float32](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=slot[].refs.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        slot[].rows = call[].x.rows
        slot[].features = call[].x.cols
    elif block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != _SCALARS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the AgglomerativeClustering scalars block is three host float64 words"
                + " (n_clusters_, n_boruvka_rounds_, n_connected_components_)")
        var source = _Words(unsafe_from_address=call[].x.data)
        var scalars: List[Float64] = [source[unsafe_offset=0], source[unsafe_offset=1], source[unsafe_offset=2]]
        slot[].scalars = scalars^
    elif block == _BLOCK_DISTANCES:
        # `distances_` (lane SFIX-RESTORE: block 4 of the SAVE walk; before, export only and outside the walk, so a
        # restored state lost it)
        var count = call[].x.rows * call[].x.cols
        if count > 0 and not call[].x.dense_host(MEMBER_F32):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the AgglomerativeClustering distances block is dense host float32")
        slot[].distances = List[Float32](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=slot[].distances.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data),
                count=count)
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AgglomerativeClustering member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    # A state fit without prediction data (or on a linkage with no predict rule) exports its reference block
    # 0 x features (lane SFIX-RESTORE): its row count is then the labels' count and it restores without
    # reference rows, its predict refused in the class's words as the fitted state's. Before, every such restore
    # was refused here.
    var has_refs = slot[].borrowed != 0 or len(slot[].refs) > 0
    var n = slot[].rows if slot[].rows > 0 else len(slot[].labels)
    var refs_ok = not has_refs or slot[].borrowed != 0 or len(slot[].refs) == n * slot[].features
    var merges = len(slot[].children) // 2
    if (slot[].features <= 0 or n <= 0 or len(slot[].labels) != n or not refs_ok
            or len(slot[].scalars) != _SCALARS
            or (merges > 0 and len(slot[].distances) != 0 and len(slot[].distances) != merges)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted AgglomerativeClustering state needs its labels, its reference rows"
            + " (0 x features without prediction data) and its scalars blocks, and distances one per merge")
    slot[].rows = n
    slot[].predicting = has_refs
    if slot[].kind == _KIND_FEATURES:
        _pool_groups(slot)  # lane w735: the lists its transforms read, from the labels
    slot[].fitted = True


def _own_operation(slot: _Slot, call: _Call, operation: Int) raises -> Bool:
    """The operations FeatureAgglomeration and Birch answer themselves (lane w735); False for one they share with
    AgglomerativeClustering (FeatureAgglomeration's fit takes `_fit`'s connectivity array) or do not have."""
    if slot[].kind == _KIND_FEATURES:
        if operation == MEMBER_OP_TRANSFORM:
            _run_rows(slot, call, _RUN_POOL)
        elif operation == MEMBER_OP_INVERSE_TRANSFORM:
            _run_rows(slot, call, _RUN_UNPOOL)
        else:
            return False
        return True
    if operation == MEMBER_OP_FIT:
        _run_rows(slot, call, _RUN_BIRCH_FIT)
    elif operation == MEMBER_OP_PARTIAL_FIT:
        _birch_partial(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _run_rows(slot, call, _RUN_BIRCH_PREDICT)
    elif operation == MEMBER_OP_TRANSFORM:
        _run_rows(slot, call, _RUN_BIRCH_TRANSFORM)
    else:
        return False
    return True


def _transform_outputs(call: _Call) raises:
    """MEMBER_OP_OUTPUTS of a transform (float32 x the clusters: FeatureAgglomeration's n_clusters_, known before the fit
    when n_clusters was given; float32 x the subclusters of a fitted Birch) and of an inverse transform (x the
    features). A width only the fit decides is refused in the words that make fit_transform's answer a RESULT
    (core/member_present_entry.mojo `_WIDTH_AFTER_FIT`)."""
    var width = 0
    var kind = _KIND_FEATURES
    if call[].state != 0:
        var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        kind = held[].kind
        if kind == _KIND_AGGLO:
            member_unsupported(_EST, call[].flags)
        if held[].fitted:
            if call[].flags == MEMBER_OP_INVERSE_TRANSFORM:
                width = held[].features
            else:
                width = len(held[].names) if kind == _KIND_BIRCH else len(held[].pool_starts) - 1
        elif kind == _KIND_FEATURES and held[].has_clusters and call[].flags == MEMBER_OP_TRANSFORM:
            width = held[].clusters
    elif call[].params and call[].param_count >= _HEADER:
        var words = _Words(unsafe_from_address=call[].params)
        kind = Int(words[unsafe_offset=0])
        if kind == _KIND_FEATURES and words[unsafe_offset=11] != 0.0 and call[].flags == MEMBER_OP_TRANSFORM:
            width = Int(words[unsafe_offset=1])
    if width <= 0:
        raise Error("NotFittedError: the output width of " + String(_est(kind)) + " (its clusters) is known after its fit")
    call[].out_cols = width
    call[].out_dtype = MEMBER_F32


def _hierarchy_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_SQUARE_FIT | MEMBER_READS_FIT_LABELS
        # No MEMBER_CAN_TEST_ROWS: X is admitted finite by the caller (the
        # solver and labeled-reference entries do not test it).
        # MEMBER_BORROWS_FIT: a fitted state reads the caller's X (its
        # training rows) until an export of the rows block, or
        # MEMBER_EXPORT_OWN, copied them.
        # MEMBER_CAN_ROW_INDEX (lane vdf-scope-cluster8): a fold's rows (gathered on the host cores, or taken on
        # the device: MEMBER_CAN_SCOPE on a GPU route whose image ships the x_prep store).
        # MEMBER_CAN_NOTICES (lane w735): a connectivity matrix of several components, Birch's too few subclusters.
        # A state answers its kind's own operations; no state, the family's (state 0: every kind's).
        var which = -1
        if call[].state != 0:
            which = _Slot(unsafe_from_address=_STORE.lookup(call[].state))[].kind
        var caps = (MEMBER_CAN_FIT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_ROW_INDEX | MEMBER_CAN_NOTICES)
        if which < 0 or which == _KIND_AGGLO:
            caps |= MEMBER_CAN_PREDICT | MEMBER_BORROWS_FIT
        if which < 0 or which == _KIND_FEATURES:
            caps |= MEMBER_CAN_TRANSFORM | MEMBER_CAN_INVERSE_TRANSFORM
        if which < 0 or which == _KIND_BIRCH:
            caps |= MEMBER_CAN_PREDICT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_PARTIAL_FIT
        if call[].route.device == DEVICE_GPU and member_fold_store_ready(call):
            caps |= MEMBER_CAN_SCOPE
            # a hand-off X (lane w833, `MemberHanded` in the ABI entry): the predict entries read the slot's word where
            # they read a fold's (`_predict`, `_rows_on_device`)
            var agglo = ((call[].route.flags & DBSCAN_CAP_FOLD_X) != 0
                         and (call[].route.flags & DBSCAN_CAP_RESIDENT) != 0)
            var birch = (_caps(call[].route.third, HIERARCHY_CLUSTER_CAPABILITIES) & HIERARCHY_CLUSTER_CAP_FOLD_X) != 0
            if (which == _KIND_AGGLO and agglo) or (which == _KIND_BIRCH and birch):
                caps |= MEMBER_DEVICE_X_PREDICT
            # (lane w1144) and their labels left in an int32 slot, where the entries write a hand-off slot's word: a predict's,
            # and an AgglomerativeClustering's fit_predict's, whose fit entries write them (`_labels_at`)
            if member_handoff_route(call[].route) and (which == _KIND_AGGLO or (which == _KIND_BIRCH and birch)):
                caps |= MEMBER_DEVICE_DST_CODES
            if which == _KIND_BIRCH and birch:
                caps |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_STEP  # (`_birch_fit`: it keeps no row of X)
            # (lane w1144) transform: Birch's distances and FeatureAgglomeration's pooled columns, from a slot and into one
            if member_handoff_route(call[].route) and ((which == _KIND_BIRCH and birch) or which == _KIND_FEATURES):
                caps |= MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM
            if which == _KIND_AGGLO or which == _KIND_FEATURES:
                var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
                var options = slot[].options()
                if which == _KIND_FEATURES:
                    # lane w1025: X is turned on the device from the slot's word (`_features_fit`), a precomputed matrix as
                    # rows; no kind of this family but AgglomerativeClustering keeps a row of X
                    if _rows_on_device(slot, call, _RUN_FEATURE_FIT):
                        caps |= MEMBER_DEVICE_X_FIT
                elif not agglo_predicts(options.linkage, options.metric) and _fold_ready(slot, call):
                    # lane w928: a state of a linkage and metric that no predict serves keeps no row of X, and both fit
                    # entries read the slot's word where they read a fold's (`_fit_words`); a precomputed matrix too: its
                    # one host check is its shape, its distances are tested where the merge tree mirrors them
                    caps = (caps & ~MEMBER_BORROWS_FIT) | MEMBER_DEVICE_X_FIT
        return caps
    if operation == MEMBER_OP_NEW:
        if not call[].params or call[].param_count < 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a hierarchy member's first parameter word is its kind")
        var words = _Words(unsafe_from_address=call[].params)
        var kind = Int(words[unsafe_offset=0])
        if kind < _KIND_AGGLO or kind > _KIND_BIRCH:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: hierarchy member kind " + String(kind) + " is not published")
        var header = _header(kind)
        if call[].param_count < header or call[].param_count != (header + _tail_slots(words)
                + (max(Int(words[unsafe_offset=23]), 0) if kind == _KIND_BIRCH and Int(words[unsafe_offset=20]) == _BIRCH_OTHER else 0)):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AgglomerativeClustering member takes seventeen parameter words (kind,"
                + " n_clusters, fast_mst, linkage, metric, constrained, has_threshold, compute_distances,"
                + " prediction_data, full_tree, threshold, has_clusters, and the connectivity matrix's given, rows, cols,"
                + " a spare word and the refusal length), a FeatureAgglomeration member pooling_func's code after them, a"
                + " Birch member its threshold, branching_factor, compute_labels, grouping and another clusterer's family,"
                + " kind and word count; then the matrix's rows x cols float32 values and the refusal's bytes, and the"
                + " other clusterer's words")
        if kind == _KIND_BIRCH and (not (words[unsafe_offset=17] > 0.0) or words[unsafe_offset=18] < 2.0):
            raise Error("mojolearn: Birch takes a threshold above 0 and a branching_factor above 1")
        if kind == _KIND_BIRCH and (words[unsafe_offset=20] < 0.0 or words[unsafe_offset=20] > Float64(_BIRCH_OTHER)
                or (Int(words[unsafe_offset=20]) == _BIRCH_OTHER and words[unsafe_offset=23] < 1.0)):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Birch member's grouping is 0 to 3, 3 with the words of a clusterer")
        call[].state = _mint(words)
        return 0
    if operation == MEMBER_OP_FREE:
        var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        try:
            # (audit store-rollout) the fitted-rows slot is freed even when the resident release raises: the old
            # store left rows_slot in the freed cell and the next state minted there freed it at its first fit; a
            # fresh state starts at -1, so a slot skipped here would be held for the process's life
            try:
                _release_resident(held, call)
            finally:
                _drop_rows_slot(held)
        finally:
            _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        call[].out_cols = 1
        call[].classes = 0
        if call[].flags == MEMBER_OP_PREDICT:
            call[].out_dtype = MEMBER_I32  # int32 labels, with or without a state
        elif call[].flags == MEMBER_OP_TRANSFORM or call[].flags == MEMBER_OP_INVERSE_TRANSFORM:
            _transform_outputs(call)
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    var steps = operation == MEMBER_OP_PARTIAL_FIT or (operation == MEMBER_OP_FIT and slot[].kind == _KIND_BIRCH)
    if slot[].kind != _KIND_AGGLO and not (steps and call[].x.home == MEMBER_HOME_HANDOFF) and _own_operation(slot, call, operation):
        return 0
    if (steps or operation == MEMBER_OP_FIT) and call[].x.home == MEMBER_HOME_HANDOFF:
        var saved = member_handoff_fit(call, String(_est(slot[].kind)), "ValueError: Input X contains NaN or infinity ("
                                       + String(_est(slot[].kind)) + ").")
        try:
            if not steps:
                _fit(slot, call)
            elif not _own_operation(slot, call, operation):
                member_unsupported(String(_est(slot[].kind)), operation)
        finally:
            saved.restore(call)
    elif operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT and slot[].kind == _KIND_AGGLO:
        _predict(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(String(_est(slot[].kind)), operation)
    return 0


def hierarchy_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the Hierarchy family (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var handed = MemberHanded(_Call(unsafe_from_address=address), operation, "Hierarchy", transforms=True)
        var left = MemberHandedDst(_Call(unsafe_from_address=address), operation, "Hierarchy", True)  # (lane w1144)
        var word = 0
        try:
            if left.predicts and not left.open_codes(_Call(unsafe_from_address=address)):
                left.refuse("hierarchy", True)
            word = _hierarchy_member(operation, address)
        finally:
            left.close(_Call(unsafe_from_address=address))
            handed.close(_Call(unsafe_from_address=address))
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # (lock word), the labeled-reference resident registry (dbscan/labeled_reference_resident.mojo: its lock
            # word), the x_prep fold store and arena cache (locked), the API tables and contexts (published once; used
            # under the device-work lock); a state's resident handle word is the state's own. So its C calls take no
            # process lock.
            word |= MEMBER_GIL_FREE
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
