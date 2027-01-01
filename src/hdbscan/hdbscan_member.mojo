# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HDBSCAN as a MEMBER (core/member_abi.mojo, family MEMBER_FAMILY_HDBSCAN, kind 0; lane L4d, wave 6).

The public HDBSCAN door's RUN, MOVED in body for body (no kernel, request or order changed): the fit's typed driver
call and its prediction-data driver call (were bindings/hdbscan_fit_boundary_pack.mojo `hdbscan_fit` /
`_hdbscan_prediction_data`), and the three queries' snapshot and run calls (were
bindings/hdbscan_query_boundary_unpack.mojo `hdbscan_query_prepare` / `hdbscan_query_run` with the record's
`__del__` release). One entry, `hdbscan_member_v2`, named by the member route rows of both columns.

The public arrays stay what the door made them: fresh arrays the caller allocated, written in place by the RUN
(no view of a member block is published, no copy is added): the member BORROWS them by address for the call.

ROUTE: `route.entry` = the image's `hdbscan_fit_native_api_v1` entry for a fit state, the image's
`hdbscan_query_native_api_v1` entry for a query state; `route.flags` bit HDB_ROUTE_HOST = that provider's host
snapshot capability (`HDBSCAN_FIT_HOST` / `HDBSCAN_QUERY_HOST`, read once by the caller's UNPACK).

MEMBER_OP_NEW parameters (Float64 words, 10): [0] kind 0, [1] min_samples, [2] min_cluster_size, [3]
max_cluster_size, [4] allow_single_cluster (0 / 1), [5] cluster_selection_method code, [6] metric code, [7]
prediction_data (0 / 1), [8] alpha, [9] cluster_selection_epsilon: the door's `HdbscanFitOptions` words. A query
state reads none of them.

FIT (a fit state): X dense host float32 rows x features (`call.x`, borrowed for the call, admitted finite by the
caller); `call.params` = HDB_FIT_WORDS output addresses [labels int32 rows, core distances float32 rows,
probabilities float32 rows] (the caller's fresh public arrays, written in place). `call.value` = n_clusters. The
fit's tree scratch stays in the state for the caller's PACK (EXPORT) and the prediction data.
TRANSFORM, `call.block` HDB_PREDICTION (a fit state with prediction_data): `call.params` = HDB_PREDICTION_WORDS
addresses [labels, parents, children, lambdas, sizes, inverse_label_map, deaths, selected_clusters,
exemplar_label_offsets, index_into_children] (the caller's arrays: the five heads it copied from the EXPORT views,
four fresh outputs); `call.value` = n_exemplars, whose head EXPORT HDB_BLOCK_EXEMPLARS then views.
EXPORT (a fit state; views of the state's scratch, the counts the door's PACK copied): HDB_BLOCK_PARENTS /
CHILDREN / LAMBDAS / SIZES 1 x n_edges, HDB_BLOCK_INVERSE int32 1 x max(n_clusters, 1), HDB_BLOCK_EXEMPLARS int32
1 x max(n_exemplars, 1), MEMBER_BLOCK_SCALARS float64 [n_clusters, info[0..4]] (info[4] 0 without prediction data).
QUERIES (a query state; one per public query record, as the door's): PREDICT (approximate_predict) and TRANSFORM
with `call.block` HDB_QUERY_MEMBERSHIP / HDB_QUERY_ALL_POINTS. `call.params` = HDB_QUERY_WORDS words: the door's
`HdbscanQueryRequest` (7 dimension words, 13 spans as address and count, query rows, batch), the caller's address
reads in the door's order. On a device image the state's FIRST query takes the fitted arrays once onto the device
(HDBSCAN_QUERY_PREPARE, the door's record snapshot); later queries of the state read the snapshot; a run that
fails releases a snapshot it minted and the next query tries again; FREE releases it (the door's record
`__del__`).

The state is OWNED here, in a process-wide store of fixed chunks (the Density member's form): a slot never moves
once minted; the store's lock covers mint, free and the handle lookup.
SERIAL BY NATURE: the store's bookkeeping; the kernels run inside the drivers.

THE C FORM (lane M-HDB, pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 2.1, 2.3 and the HDBX row): a caller
with no Python (the C library, every language over it) holds ONE state per estimator, as the Python object does, and
the state OWNS what the Python door publishes as arrays. A FIT that is not the door's (no three output addresses:
`call.param_count != HDB_FIT_WORDS`, or MEMBER_FIT_OPTIONS) is the C form, `_fit_owned`: the same request, plan and
driver call as `_fit`, its three outputs the state's own `labels` / `core` / `probs`; with prediction_data the
state's own copy of X (`raw`, the door's `_raw_data`) and the prediction step `_prediction_owned` (the same request,
snapshot and driver call as `_prediction`, its inputs the fit's own scratch heads and its four outputs the state's
own `deaths` / `selected` / `offsets` / `index_into`). `call.fit_output` MEMBER_OP_PREDICT (fit_predict) copies the
labels into `call.dst` once. EXPORT then serves them by name: HDB_BLOCK_LABELS (labels_), HDB_BLOCK_CORE
(core_distances_), HDB_BLOCK_PROBABILITIES (probabilities_), and MEMBER_BLOCK_SCALARS [n_clusters_, info[0] ...]
(n_outliers_ at 2, n_boruvka_rounds_ at 3, n_condensed_clusters_ at 4, the door's PACK order).
THE QUERIES of an owned state (the module functions hdbscan.approximate_predict / membership_vector /
all_points_membership_vectors, the schema's methods of the same names): PREDICT (approximate_predict: dst the int32
labels, `call.y` the float32 probabilities), TRANSFORM with MEMBER_FAMILY_QUERY and `call.block` HDB_QUERY_MEMBERSHIP
(X the points) or HDB_QUERY_ALL_POINTS (no X): dst float32 rows x n_clusters_. The keywords arrive as option words
(MEMBER_FIT_OPTIONS: approximate_predict [device], the two others [batch_size, device]; device 0 None, 1 'cpu',
2 'gpu'). `_query_owned` makes the door's checks in the door's order (core copies: hdbscan/hdbscan_admit.mojo), builds
the door's `HdbscanQueryRequest` over the state's own arrays and runs the door's ONE query body (`_query_run`) on the
QUERY entry, which the route row hands as `route.second` (core/member_route_rows_fam2d.mojo, lane M-HDB's SHARED
NEED). On a device image the state takes ONE snapshot of the fitted arrays at its first query, of the kind that
serves every query (HDBSCAN_QUERY_EVERY: the union of the three kinds' arrays, membership_vector's set), so the three
query kinds read one device copy of the training rows and the tree (`owned_handle`; audit lane AUDIT-P3-M-HDB: it
was one snapshot per kind, up to three device copies of X, as the door's three records still take), released at a
refit and at FREE. A state made with the C form's eleven words is a C-form state from NEW on: its queries before a
fit are `_query_owned`'s, refused in the door's not-fitted words. approximate_predict of a clusterer with no cluster
leaves the door's UserWarning as the state's notice (MEMBER_BLOCK_NOTICES, HDBSCAN_NOTICE_NO_CLUSTERS). The NEW
words of the C form are ELEVEN: the door's ten and [10] = 1 when the constructor's `device` was given (the schema's
derived word): a query's `device` that names the other side is refused in the door's words
(core/function_device.mojo `function_device_member`, core/function_device_fitted.mojo). Bits: the same kernels, the
same requests and the same order as the door: a C fit and a Python fit of the same column give the same bits.
"""
from core.abi.abi_reads import MEMBER_READS_SQUARE_FIT, MEMBER_READS_FIT_LABELS
from std.memory import unsafe_memcpy
from core.hostptr import read_f32
from core.member_walk import walk_take_i32, walk_take_f32  # lane w19-core: the walk's one block copy
from core.member_walk import walk_take_f64  # lane w530-t16: the walked minimum_spanning_tree_ table
from hdbscan.hdbscan_import_check import hdbscan_owned_indices_check  # w463: the imported index words, once
from core.device_route import DEVICE_CPU, DEVICE_GPU, DEVICE_INSTALL, device_gpu_absent
from core.function_device import FunctionDevice, function_device_member
from core.function_device_fitted import function_device_fitted
from core.native_descriptor_abi import NativeDescriptorCall
from hdbscan.hdbscan_admit import (
    HDBSCAN_NOTICE_NO_CLUSTERS, hdbscan_query_not_fitted, hdbscan_query_no_prediction_data, hdbscan_query_batch,
    hdbscan_query_empty, hdbscan_query_finite, hdbscan_query_width, hdbscan_query_neighbors,
)
from hdbscan.hdbscan_fit_api import hdbscan_centers_call  # lane w520-s3a: store_centers
from hdbscan.cut_labels import cut_labels  # lane w1107: dbscan_clustering
# lane w749b: algorithm='kd_tree' / 'ball_tree' through the one neighbour-search entry
from cluster.neighbor_search import neighbor_tree_knn_once
# lane w997: a tree's distances left on the device, in a slot this member owns until the fit has read it
from core.io.io_enter import MemberHanded
from core.io.io_core import member_handoff_finite, member_handoff_route, member_word_view
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT  # lane w1132: `_slot_bits`
# lane w1132b: prediction_data's rows in a slot of the state's own
from core.arena_cache_run import arena_cache_free, arena_store_read
from core.entry_table import EntryRef, entry_ref_unresolved
from core.fold_x_word import fold_x_word
from core.io.io_fit_output import member_handoff_adopt
from core.io.io_block import member_handoff_copy
from core.io.io_inspection import member_handoff_part
from core.abi.abi_residency import MEMBER_DEVICE_DST_CODES, MEMBER_DEVICE_X_QUERY, MEMBER_DEVICE_X_TRANSFORM  # lane w1144
from core.member_handed_dst import MemberHandedDst, MemberHandedSecond, member_second_there
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from neighbors.handed_slot import HandedSlot
# lane w997: metric_params, the fit's rows and the queries' in the metric's space
from cluster.neighbor_search import tree_rows_moved, tree_rows_moved_at
from neighbors.metric_space import (
    MSPACE_FORM_NONE, MSPACE_OFF, MetricSpace, metric_space_build, metric_space_take_list,
)
from cluster.neighbor_words import (
    NEIGHBOR_ALGORITHM_KD_TREE, NEIGHBOR_CODE_EUCLIDEAN, neighbor_tree_serves,
)
from hdbscan.impl.detail.metric_table_cells import mt_nonfinite
from core.member_notices import member_notice_add
from core.member_notice_code_hdbscan_missing import MEMBER_NOTICE_HDBSCAN_MISSING  # audit w1012a: a leaf
from hdbscan.hdbscan_metric import (
    HDB_METRIC_EUCLIDEAN, HDB_METRIC_PRECOMPUTED, hdb_metric_check, hdb_metric_name, hdb_metric_power,
    hdb_metric_predicts, hdb_metric_tree_code,
)
from core.admitted_refusals import admitted_finite_refuse
from core.host_finite_scan import host_all_finite_f32
from hdbscan.hdbscan_fit_api import (
    HdbscanFitDriver, HdbscanFitOptions, HdbscanFitRequest, HdbscanFitPlan, HdbscanPredictionRequest,
    HdbscanPredictionPlan,
)
from hdbscan.hdbscan_query_api import (
    HdbscanQueryDriver, HdbscanQueryDimensions, HdbscanQueryBuffers, HdbscanQueryRequest, HdbscanQueryPlan,
    HDBSCAN_QUERY_APPROXIMATE, HDBSCAN_QUERY_MEMBERSHIP, HDBSCAN_QUERY_ALL_POINTS, HDBSCAN_QUERY_PREPARE,
    HDBSCAN_QUERY_EVERY,
)
from cluster.kmeans_variants_api import VariantsSpan
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_IMPORT, MEMBER_IMPORT_DONE,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_NOTICES,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_NOTICES, MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS,
    MEMBER_BLOCK_BY_INDEX, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.abi.abi_core import MEMBER_GIL_FREE
from core.sparse_admit import sparse_distances_from, sparse_distances_least
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import shared_slot_lock, shared_slot_unlock
from core.member_store import MemberStore

comptime HDBSCAN_MEMBER_KIND = 0
comptime HDBSCAN_MEMBER_WORDS = 10
#: `route.flags` bit: the route's provider is a host image (its snapshot capability word).
comptime HDB_ROUTE_HOST = 1
#: FIT's `call.params` count: the three output addresses.
comptime HDB_FIT_WORDS = 3
#: The prediction step's `call.params` count: ten buffer addresses.
comptime HDB_PREDICTION_WORDS = 10
#: A query's `call.params` count: 7 dimensions, 13 spans (address, count), query rows, batch.
comptime HDB_QUERY_WORDS = 35
#: TRANSFORM `call.block` words (family-local, values no export block takes).
comptime HDB_PREDICTION = MEMBER_BLOCK_FAMILY + 40
comptime HDB_QUERY_MEMBERSHIP = MEMBER_BLOCK_FAMILY + 41
comptime HDB_QUERY_ALL_POINTS = MEMBER_BLOCK_FAMILY + 42
#: lane w1107: scikit-learn's dbscan_clustering, a PREDICT query without X: option words [cut_distance,
#: min_cluster_size], dst the fit's rows of int32 labels (`_cut_owned`)
comptime HDB_QUERY_CUT = MEMBER_BLOCK_FAMILY + 45
#: TRANSFORM `call.block` words of a fit state (family-local; audit lane XG, wave 6): THE SNAPSHOTS UNDER THE GIL.
#: The door made the fit's host snapshot of X (`capture_host_source`, host image) and the prediction step's six
#: input copies (`HdbscanPredictionState.capture`) with the GIL held, then released it for the driver call; the
#: member had moved those copies inside the released call, where a write from another Python thread could tear
#: them. The caller now asks for them first, with the GIL held, over the same `call` it then hands to FIT /
#: HDB_PREDICTION with the GIL released; the state keeps the plan until that call takes it (a fit state lives for
#: one public fit, so no other call can meet it). Without a capture FIT / HDB_PREDICTION make them as before.
comptime HDB_FIT_CAPTURE = MEMBER_BLOCK_FAMILY + 43
comptime HDB_PREDICTION_CAPTURE = MEMBER_BLOCK_FAMILY + 44
#: `call.flags` bit of a query on a HOST route (family-local, 2^47; audit lane XG, wave 6): `call.x.data` is the
#: caller's `HdbscanQueryPlan` storage address for this query's kind, built (its host copies taken) with the GIL
#: held as the door's `hdbscan_query_run` built it; the member only runs it. A query state is shared by the
#: record's calls, so the plan stays the caller's own (never kept in the state).
comptime HDB_QUERY_PLAN_GIVEN = 140737488355328
#: EXPORT blocks of a fit state.
comptime HDB_BLOCK_PARENTS = MEMBER_BLOCK_FAMILY
comptime HDB_BLOCK_CHILDREN = MEMBER_BLOCK_FAMILY + 1
comptime HDB_BLOCK_LAMBDAS = MEMBER_BLOCK_FAMILY + 2
comptime HDB_BLOCK_SIZES = MEMBER_BLOCK_FAMILY + 3
comptime HDB_BLOCK_INVERSE = MEMBER_BLOCK_FAMILY + 4
comptime HDB_BLOCK_EXEMPLARS = MEMBER_BLOCK_FAMILY + 5
#: EXPORT blocks of an OWNED state (THE C FORM): labels_ int32 1 x rows, core_distances_ and probabilities_ float32
#: 1 x rows (core/schema/hdbscan.json "FAMILY+6" .. "FAMILY+8").
comptime HDB_BLOCK_LABELS = MEMBER_BLOCK_FAMILY + 6
comptime HDB_BLOCK_CORE = MEMBER_BLOCK_FAMILY + 7
comptime HDB_BLOCK_PROBABILITIES = MEMBER_BLOCK_FAMILY + 8
#: (lane lack-a3) the OWNED state's prediction data and training rows, by name (EXPORT for its model file
#: `mojolearn-hdbscan-4`, IMPORT from it; dbscan/archive_member_density.mojo): `_raw_data` float32
#: rows x features,
#: deaths float32 1 x n_condensed, selected_clusters int32 1 x max(n_clusters, 1), exemplar_label_offsets int32
#: 1 x (n_clusters + 1), index_into_children int32 1 x (n_edges + 1). IMPORT also takes SCALARS (the six words),
#: HDB_BLOCK_PARENTS / _LAMBDAS (1 x n_edges), _EXEMPLARS (1 x max(n_exemplars, 1)), _LABELS, _CORE and, optionally,
#: _PROBABILITIES (the file holds none: Python's loaded model has no probabilities_)
comptime HDB_BLOCK_RAW = MEMBER_BLOCK_FAMILY + 9
comptime HDB_BLOCK_DEATHS = MEMBER_BLOCK_FAMILY + 10
comptime HDB_BLOCK_SELECTED = MEMBER_BLOCK_FAMILY + 11
comptime HDB_BLOCK_OFFSETS = MEMBER_BLOCK_FAMILY + 12
comptime HDB_BLOCK_INDEX_INTO = MEMBER_BLOCK_FAMILY + 13
#: (lane lack-a3) the scalars in their IMPORT form, EXPORT by name: the six SCALARS words, then n_exemplars
comptime HDB_BLOCK_SAVED_SCALARS = MEMBER_BLOCK_FAMILY + 14
#: lane w520-s3a: store_centers' centroids_ and medoids_ (k x d float32 each; AttributeError when not asked), by name
comptime HDB_BLOCK_CENTROIDS = MEMBER_BLOCK_FAMILY + 15
comptime HDB_BLOCK_MEDOIDS = MEMBER_BLOCK_FAMILY + 16
#: lane w530-t16: gen_min_span_tree's minimum_spanning_tree_ (the hdbscan package's attribute, as its to_numpy()
#: gives it: the minimum spanning tree of the mutual reachability graph, float64 (n - 1) x 3, rows (from, to,
#: distance) in the order the fit's dendrogram read them: by distance, then (lo, hi)), by name; AttributeError when the
#: fit did not ask it. Built at the first read from the fit's three edge lists (`_mst_table`), as
#: AgglomerativeClustering's linkage_matrix_ is built at its read
comptime HDB_BLOCK_MST = MEMBER_BLOCK_FAMILY + 17
#: THE STATE WALK (`_export` with MEMBER_BLOCK_BY_INDEX, `_import`): the scalars' walk form (the seven saved words,
#: then rows and features), the blocks of a state without prediction data, and with it.
comptime _WALK_SCALARS = 9
comptime _WALK_BLOCKS = 9
comptime _WALK_BLOCKS_PD = 15
#: lane w520-s3a: store_centers' centroids_ and medoids_, walked after the blocks above (empty when not held); a walk
#: saved before them has none, and its state then answers scikit-learn's AttributeError for both
comptime _WALK_CENTERS = 2
#: lane w530-t16: gen_min_span_tree's MST table, walked after the centers (empty when not held); a walk saved before it
#: has none, and its state then answers AttributeError for minimum_spanning_tree_
comptime _WALK_MST = 1


@always_inline
def _walk_block(index: Int) -> Int:
    """The block name at walk index 1 .. _WALK_BLOCKS_PD - 1 (index 0 is the scalars): labels_, core_distances_,
    probabilities_, the condensed tree (parents, children, lambdas, sizes, inverse map), then the prediction data
    (_raw_data first, so the import's row count check holds, then deaths, selected, offsets, index_into, exemplars)."""
    if index <= 3:
        return HDB_BLOCK_LABELS + index - 1  # LABELS, CORE, PROBABILITIES
    if index <= 8:
        return HDB_BLOCK_PARENTS + index - 4  # PARENTS, CHILDREN, LAMBDAS, SIZES, INVERSE
    if index <= 13:
        return HDB_BLOCK_RAW + index - 9  # RAW, DEATHS, SELECTED, OFFSETS, INDEX_INTO
    return HDB_BLOCK_EXEMPLARS
#: NEW words of THE C FORM: the door's ten, [10] the constructor's `device` was given (1) or None (0),
#: [11] store_centers.
comptime HDBSCAN_MEMBER_WORDS_C = 15  # lane w520-s3a: [11] store_centers (0 None, 1 centroid, 2 medoid, 3 both)
#: lane w530-t16: [12] gen_min_span_tree (0 False, 1 True: the fit keeps its minimum spanning tree)
comptime _HDB_WORD_MST = 12
#: lane w749b: [13] algorithm (0 'auto' and 'brute': the fit's own k-NN; 2 'kd_tree', 3 'ball_tree': the core
#: distances from that tree's k-NN, cluster/neighbor_search.mojo), [14] leaf_size (the tree's; unread otherwise)
comptime _HDB_WORD_ALGORITHM = 13
comptime _HDB_WORD_LEAF_SIZE = 14
#: A query's default batch_size (the public functions' `batch_size=4096`, bindings/mojolearn/hdbscan.py:366, :421).
comptime _BATCH_DEFAULT = 4096
comptime _EST = "HDBSCAN"
comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _Words = MutPointer[Float64, MutUntrackedOrigin]


struct HdbscanMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var options: List[Float64]
    var rows: Int
    var clusters: Int
    var fitted: Bool
    # The fit's typed scratch (info, tree, inverse) and the prediction step's (exemplars), for the caller's PACK.
    var fit_plan: List[HdbscanFitPlan]
    var prediction_plan: List[HdbscanPredictionPlan]
    # THE SNAPSHOTS UNDER THE GIL (HDB_FIT_CAPTURE / HDB_PREDICTION_CAPTURE): a plan taken by the capture call,
    # held until the FIT / HDB_PREDICTION call that follows it takes it (empty otherwise).
    var pending_fit: List[HdbscanFitPlan]
    var pending_prediction: List[HdbscanPredictionPlan]
    var exemplars: Int
    # The scalars block's words (EXPORT MEMBER_BLOCK_SCALARS).
    var scalars: List[Float64]
    # A query state's device snapshot (0: none) and whether its first query took it.
    var handle: Int
    var prepared: Bool
    # THE C FORM (module note): the state owns its fit's outputs and its prediction data. `owned` marks a state
    # fitted in that form (every query of it is `_query_owned`); `features` the fit's X width.
    var owned: Bool
    var features: Int
    var labels: List[Int32]
    var core: List[Float32]
    var probs: List[Float32]
    # lane w520-s3a: store_centers' answers (k x d each; empty when not asked), written once per fit
    var centroids: List[Float32]
    var medoids: List[Float32]
    # lane w530-t16: gen_min_span_tree's minimum spanning tree (n - 1 edges each; empty when not asked), moved out of
    # the fit's scratch once per such fit, and its float64 (n - 1) x 3 table, built at the first read (`_mst_table`) or
    # taken whole by an import
    var mst_from: List[Int32]
    var mst_to: List[Int32]
    var mst_distance: List[Float32]
    var mst_table: List[Float64]
    var raw: List[Float32]
    # prediction_data fitted on rows in a caller's hand-off slot (lane w1132b): the state's own copy of them on the device,
    # slot `raw_slot` of `raw_store` (-1: none), where the queries' one snapshot takes its training rows; `raw` is then
    # empty until an export reads them home, once (`_raw_home`)
    var raw_slot: Int
    var raw_store: EntryRef
    var deaths: List[Float32]
    var selected: List[Int32]
    var offsets: List[Int32]
    var index_into: List[Int32]
    # An owned state's ONE device snapshot (HDBSCAN_QUERY_EVERY: every query kind reads it; 0 none) and whether
    # its first query took it (audit lane AUDIT-P3-M-HDB: was one per kind, up to three copies of X on the device).
    var owned_handle: Int
    var owned_prepared: Bool
    # An owned state's notice words (MEMBER_BLOCK_NOTICES: [code, a, b] rows), its last query's.
    var notices: List[Float64]
    # metric_params (lane w997; OPEN_WORK B.5): the values as given (the tail of the NEW words) and the map a fit
    # makes from them (neighbors/metric_space.mojo). The fit runs over the rows moved by the map, whose euclidean
    # distances are the metric's; the queries compare the training rows moved alike with the moved points
    # (`raw_moved`: the state's `raw` moved from its first row, made at the first query of a fit or an import and
    # never replaced while the state is fitted; `raw` itself stays the rows as given).
    var space: MetricSpace
    var raw_moved: List[Float32]

    def __init__(out self):
        self.raw_slot = -1
        self.raw_store = entry_ref_unresolved()
        self.space = MetricSpace()
        self.raw_moved = List[Float32]()
        self.options = List[Float64]()
        self.rows = 0
        self.clusters = 0
        self.fitted = False
        self.fit_plan = List[HdbscanFitPlan]()
        self.prediction_plan = List[HdbscanPredictionPlan]()
        self.pending_fit = List[HdbscanFitPlan]()
        self.pending_prediction = List[HdbscanPredictionPlan]()
        self.exemplars = 0
        self.scalars = List[Float64]()
        self.handle = 0
        self.prepared = False
        self.owned = False
        self.features = 0
        self.labels = List[Int32]()
        self.core = List[Float32]()
        self.probs = List[Float32]()
        self.raw = List[Float32]()
        self.centroids = List[Float32]()
        self.medoids = List[Float32]()
        self.mst_from = List[Int32]()
        self.mst_to = List[Int32]()
        self.mst_distance = List[Float32]()
        self.mst_table = List[Float64]()
        self.deaths = List[Float32]()
        self.selected = List[Int32]()
        self.offsets = List[Int32]()
        self.index_into = List[Int32]()
        self.owned_handle = 0
        self.owned_prepared = False
        self.notices = List[Float64]()

    def __init__(out self, *, copy: Self):
        # Only empty slots are copied (the store's chunk fill, core/member_store.mojo): the scratch is never duplicated.
        self.raw_slot = -1
        self.raw_store = entry_ref_unresolved()
        self.space = copy.space.copy()
        self.raw_moved = List[Float32]()
        self.options = copy.options.copy()
        self.rows = copy.rows
        self.clusters = copy.clusters
        self.fitted = copy.fitted
        self.fit_plan = List[HdbscanFitPlan]()
        self.prediction_plan = List[HdbscanPredictionPlan]()
        self.pending_fit = List[HdbscanFitPlan]()
        self.pending_prediction = List[HdbscanPredictionPlan]()
        self.exemplars = copy.exemplars
        self.scalars = copy.scalars.copy()
        self.handle = copy.handle
        self.prepared = copy.prepared
        self.owned = copy.owned
        self.features = copy.features
        self.labels = List[Int32]()
        self.core = List[Float32]()
        self.probs = List[Float32]()
        self.raw = List[Float32]()
        self.centroids = List[Float32]()
        self.medoids = List[Float32]()
        self.mst_from = List[Int32]()
        self.mst_to = List[Int32]()
        self.mst_distance = List[Float32]()
        self.mst_table = List[Float64]()
        self.deaths = List[Float32]()
        self.selected = List[Int32]()
        self.offsets = List[Int32]()
        self.index_into = List[Int32]()
        self.owned_handle = copy.owned_handle
        self.owned_prepared = copy.owned_prepared
        self.notices = List[Float64]()

    def clear(mut self):
        self.rows = 0
        self.clusters = 0
        self.fitted = False
        self.fit_plan = List[HdbscanFitPlan]()
        self.prediction_plan = List[HdbscanPredictionPlan]()
        self.pending_fit = List[HdbscanFitPlan]()
        self.pending_prediction = List[HdbscanPredictionPlan]()
        self.exemplars = 0
        self.scalars = List[Float64]()
        self.handle = 0
        self.prepared = False
        self.clear_owned()

    def clear_owned(mut self):
        """The C form's arrays and snapshot marks (the snapshots themselves are released first, `_release_owned`)."""
        self.owned = False
        self.features = 0
        if self.raw_slot >= 0:  # (lane w1132b)
            try:
                arena_cache_free(self.raw_store, self.raw_slot)
            except:
                pass  # (a clear never raises; the store keeps the slot)
            self.raw_slot = -1
        self.labels = List[Int32]()
        self.core = List[Float32]()
        self.probs = List[Float32]()
        self.raw = List[Float32]()
        self.raw_moved = List[Float32]()  # lane w997: made again from the new rows at their first query
        self.space.kind = MSPACE_OFF  # and the map, which moves rows from the first of the old ones (audit w997a)
        self.centroids = List[Float32]()
        self.medoids = List[Float32]()
        self.mst_from = List[Int32]()
        self.mst_to = List[Int32]()
        self.mst_distance = List[Float32]()
        self.mst_table = List[Float64]()
        self.deaths = List[Float32]()
        self.selected = List[Int32]()
        self.offsets = List[Int32]()
        self.index_into = List[Int32]()
        self.owned_handle = 0
        self.owned_prepared = False
        self.notices = List[Float64]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# HdbscanMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's cleared lists and plans are freed after the unlock; THE FIRST QUERY's snapshot race takes the same
# word through `lock_word()`). V5: the store became MemberStoreTable[HdbscanMemberSlot] (generation / live moved from
# the slot to the store's cell); name and version moved together.
# V3 (audit lane XG, wave 6): the slot gained `pending_fit` / `pending_prediction`; a new name, so no image built
# with the V2 layout ever shares this store.
# V4 (lane M-HDB, pass 3): the slot gained THE C FORM's fields (`owned` ... `notices`); a new name again.
# V7 (lane w530-t16): the slot gained gen_min_span_tree's `mst_from` / `mst_to` / `mst_distance` / `mst_table`; name
# and version moved together.
# V8 (lane w749b): the fit's state the slot's plans hold (hdbscan/hdbscan_fit_api.mojo HdbscanFitState) gained
# `knn_given` / `knn_width` (a tree word's k-NN distances): its layout is the slot's.
# V9 (lane w997): the fit's state gained `knn_word` (a tree's distances left on the device: a slot's word), and the
# slot `space` / `raw_moved` (metric_params).
# V10 (lane w1132b): the slot gained `raw_slot` / `raw_store` (training rows kept on the device).
# V11 (lane w1144): the fit's state gained `labels_word`.
comptime _STORE = MemberStore[HdbscanMemberSlot, "MojolearnHdbscanMemberStoreV11", 11, "HDBSCAN", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[HdbscanMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(words: _Words, count: Int) raises -> Int:
    """A new state holding the NEW words (built here, outside the store's lock; a default state is clear)."""
    var state = HdbscanMemberSlot()
    state.options = List[Float64](capacity=count)
    for i in range(count):  # small-loop(the ten NEW words; eleven in THE C FORM)
        state.options.append(words[unsafe_offset=i])
    # lane w997: metric_params, the tail after THE C FORM's fifteen words (none: an empty space, one compare)
    state.space = metric_space_take_list(state.options, HDBSCAN_MEMBER_WORDS_C)
    return _STORE.mint(state^)


def _host(call: _Call) -> Bool:
    return (call[].route.flags & HDB_ROUTE_HOST) != 0


def _words(call: _Call, count: Int, what: String) raises -> _Words:
    if call[].param_count != count or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an HDBSCAN " + what + " takes " + String(count) + " parameter words")
    return _Words(unsafe_from_address=call[].params)


def _fit_request(slot: _Slot, call: _Call) raises -> HdbscanFitRequest:
    """The fit's request over X and the caller's three outputs (the door's `hdbscan_fit_request` words)."""
    if not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: an HDBSCAN member reads X as a dense host float32 view")
    var outputs = _words(call, HDB_FIT_WORDS, "fit")
    var n = call[].x.rows
    var d = call[].x.cols
    var o = slot[].options.copy()
    var want_pd = o[7] != 0.0
    var options = HdbscanFitOptions(n, d, Int(o[1]), Int(o[2]), Int(o[3]), o[4] != 0.0, Int(o[5]), Int(o[6]),
        want_pd, o[8], o[9])
    return HdbscanFitRequest(VariantsSpan(call[].x.data, n * d), VariantsSpan(Int(outputs[unsafe_offset=0]), n),
        VariantsSpan(Int(outputs[unsafe_offset=1]), n), VariantsSpan(Int(outputs[unsafe_offset=2]), n), options^)


def _fit_plan(slot: _Slot, call: _Call, request: HdbscanFitRequest) raises -> HdbscanFitPlan:
    """The fit's typed plan: the tree scratch for the prediction data, and on a host image the host snapshot of X
    (the door's `capture_host_source`, a copy of the caller's X)."""
    var want_pd = slot[].options[7] != 0.0
    var plan = HdbscanFitPlan(want_pd)
    if want_pd:
        plan.storage[0].prepare_tree(call[].x.rows)
    if _host(call):
        plan.capture_host_source(request)
    return plan^


def _fit_capture(slot: _Slot, call: _Call) raises:
    """HDB_FIT_CAPTURE (THE SNAPSHOTS UNDER THE GIL): the fit's plan and X's host snapshot, made now (the caller
    holds the GIL, as the door did) and kept for the FIT call that follows over the same `call`."""
    var request = _fit_request(slot, call)
    slot[].pending_fit = List[HdbscanFitPlan]()
    slot[].pending_fit.append(_fit_plan(slot, call, request))


def _fit(slot: _Slot, call: _Call) raises:
    """The door's fit RUN (`hdbscan_fit`, after its UNPACK): the typed plan (tree scratch for the prediction
    data), the request over X and the caller's three outputs, the host snapshot of X on a host image, the driver
    call; then the host snapshot dropped, as the door dropped it. The plan is the one HDB_FIT_CAPTURE made with
    the GIL held when the caller asked for it first (the door's order), else made here."""
    var request = _fit_request(slot, call)
    var plan: HdbscanFitPlan
    if len(slot[].pending_fit) > 0:
        plan = slot[].pending_fit.pop()
    else:
        plan = _fit_plan(slot, call, request)
    var n = call[].x.rows
    slot[].fitted = False
    slot[].fit_plan = List[HdbscanFitPlan]()
    slot[].prediction_plan = List[HdbscanPredictionPlan]()
    var n_clusters = HdbscanFitDriver(call[].route.entry.call).fit(request, plan)
    plan.storage[0].host_source = List[Float32]()
    slot[].fit_plan.append(plan^)
    slot[].rows = n
    slot[].clusters = n_clusters
    slot[].exemplars = 0
    slot[].fitted = True
    call[].value = Float64(n_clusters)


def _info(slot: _Slot, at: Int) -> Int:
    """The fit's info word `at` (the door read `plan.storage[0].info[at]`); 0 past its end (no prediction data)."""
    if at >= len(slot[].fit_plan[0].storage[0].info):
        return 0
    return Int(slot[].fit_plan[0].storage[0].info[at])


def _prediction_request(slot: _Slot, call: _Call) raises -> HdbscanPredictionRequest:
    """The prediction step's request over the caller's ten buffers (the door's spans)."""
    if not slot[].fitted or len(slot[].fit_plan) == 0:
        raise Error("NotFittedError: This HDBSCAN instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var a = _words(call, HDB_PREDICTION_WORDS, "prediction data step")
    var n = slot[].rows
    var n_edges = _info(slot, 4)
    var n_cond = _info(slot, 3)
    var n_sel = slot[].clusters
    return HdbscanPredictionRequest(VariantsSpan(Int(a[unsafe_offset=0]), n), VariantsSpan(Int(a[unsafe_offset=1]), n_edges),
        VariantsSpan(Int(a[unsafe_offset=2]), n_edges), VariantsSpan(Int(a[unsafe_offset=3]), n_edges), VariantsSpan(Int(a[unsafe_offset=4]), n_edges),
        VariantsSpan(Int(a[unsafe_offset=5]), n_sel), VariantsSpan(Int(a[unsafe_offset=6]), n_cond), VariantsSpan(Int(a[unsafe_offset=7]), n_sel),
        VariantsSpan(Int(a[unsafe_offset=8]), n_sel + 1), VariantsSpan(Int(a[unsafe_offset=9]), n_edges + 1), n, n_edges, n_cond, n_sel)


def _prediction_plan(slot: _Slot, request: HdbscanPredictionRequest) raises -> HdbscanPredictionPlan:
    """The prediction step's plan with the native snapshot of its six inputs (the published labels_ and the five
    heads: the door's `capture`, its refusals first)."""
    var plan = HdbscanPredictionPlan(slot[].rows)
    plan.storage[0].capture(request)
    return plan^


def _prediction_capture(slot: _Slot, call: _Call) raises:
    """HDB_PREDICTION_CAPTURE (THE SNAPSHOTS UNDER THE GIL): the six input copies made now, with the caller's GIL
    held as the door made them, kept for the HDB_PREDICTION call that follows over the same `call`."""
    var request = _prediction_request(slot, call)
    slot[].pending_prediction = List[HdbscanPredictionPlan]()
    slot[].pending_prediction.append(_prediction_plan(slot, request))


def _prediction(slot: _Slot, call: _Call) raises:
    """The door's prediction-data RUN (`_hdbscan_prediction_data`, after its allocations and head copies): the
    request over the caller's buffers, the native snapshot of its six inputs, the driver call, the inputs
    released; the exemplars stay for the caller's head copy. The snapshot is HDB_PREDICTION_CAPTURE's (made with
    the GIL held) when the caller asked for it first, else made here."""
    var request = _prediction_request(slot, call)
    var plan: HdbscanPredictionPlan
    if len(slot[].pending_prediction) > 0:
        plan = slot[].pending_prediction.pop()
    else:
        plan = _prediction_plan(slot, request)
    var n_exemplars = HdbscanFitDriver(call[].route.entry.call).prediction(request, plan)
    plan.storage[0].release_inputs()
    slot[].prediction_plan = List[HdbscanPredictionPlan]()
    slot[].prediction_plan.append(plan^)
    slot[].exemplars = n_exemplars
    call[].value = Float64(n_exemplars)


def _export(slot: _Slot, call: _Call) raises:
    """A view of the fit's scratch over the count the door's PACK copied (`hdbscan_pack_head`); THE C FORM's own
    arrays by name (HDB_BLOCK_LABELS / _CORE / _PROBABILITIES, 1 x rows) and the state's notices (any state: rows 0
    when it has none)."""
    var block = call[].block
    # lane w17-core (c.log 'HDBSCAN restore: import of block 6 (name 5): ... imports no fitted block 5'): a walk INDEX
    # is never read as a block name: walk index 5 (the condensed tree's children) was answered as the notices block
    # (MEMBER_BLOCK_NOTICES = 5), so the restored state lacked its children and refused its completion
    if block == MEMBER_BLOCK_NOTICES and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        var count = len(slot[].notices) // 3
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()) if count > 0 else 0, count, 3, MEMBER_F64)
        call[].block = block
        return
    if not slot[].fitted or len(slot[].fit_plan) == 0:
        raise Error("NotFittedError: This HDBSCAN instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        # THE STATE WALK (core/member_meta_archive.mojo `_save_member`: the hand-over and state blob of a state whose
        # model file refuses it, fitted without prediction_data, and every HDBSCAN nested in a META). Index 0 is the
        # scalars in the walk's nine-word form; then labels_, core_distances_, probabilities_ and the condensed tree;
        # with prediction data its six blocks after. Every word is a fitted value (no address, handle or timing), and
        # `_import` reads each back by the name answered here. Once per save; one compare for every other export.
        if not slot[].owned:
            raise Error("mojolearn: internal error (please report it): an HDBSCAN state fitted by the door is not walked (its arrays are the door's)")
        var base = _WALK_BLOCKS_PD if len(slot[].prediction_plan) > 0 else _WALK_BLOCKS
        var count = base + _WALK_CENTERS + _WALK_MST
        if block < 0 or block >= count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this HDBSCAN state has " + String(count) + " fitted blocks")
        call[].out_cols = count
        if block == 0:
            # [n_clusters_, info[0..4], n_exemplars, rows, features]: the import's seven saved words, then the two the
            # model file carries in its _raw_data shape (a state without prediction data has no _raw_data)
            slot[].scalars = List[Float64](length=_WALK_SCALARS, fill=0.0)
            slot[].scalars[0] = Float64(slot[].clusters)
            for i in range(5):  # small-loop(the fit's five info words)
                slot[].scalars[1 + i] = Float64(_info(slot, i))
            slot[].scalars[6] = Float64(slot[].exemplars)
            slot[].scalars[7] = Float64(slot[].rows)
            slot[].scalars[8] = Float64(slot[].features)
            call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, _WALK_SCALARS, MEMBER_F64)
            call[].block = MEMBER_BLOCK_SCALARS
            return
        if block >= base + _WALK_CENTERS:
            # lane w530-t16: gen_min_span_tree's MST table, last ((n - 1) x 3 float64; an empty block when not held:
            # `_import` takes it as absent)
            var edges = _mst_table(slot)
            if edges == 0:
                call[].dst = MemberMatrix(0, 0, 0, MEMBER_F64)
            else:
                call[].dst = MemberMatrix(Int(slot[].mst_table.unsafe_ptr()), edges, 3, MEMBER_F64)
            call[].block = HDB_BLOCK_MST
            return
        if block >= base:
            # lane w520-s3a: store_centers' centroids_ then medoids_, last (k x d float32; an empty block when the fit
            # did not ask it or found no cluster: `_import` takes it as absent, and `_centers_settled` restores the
            # empty k = 0 answer from the construction's store_centers word)
            var first = block == base
            var words = len(slot[].centroids) if first else len(slot[].medoids)
            var address = Int(slot[].centroids.unsafe_ptr()) if first else Int(slot[].medoids.unsafe_ptr())
            if words == 0 or slot[].clusters == 0:
                call[].dst = MemberMatrix(0, 0, 0, MEMBER_F32)
            else:
                call[].dst = MemberMatrix(address, slot[].clusters, slot[].features, MEMBER_F32)
            call[].block = HDB_BLOCK_CENTROIDS if first else HDB_BLOCK_MEDOIDS
            return
        block = _walk_block(block)
        ref walked = slot[].fit_plan[0].storage[0]
        if ((block == HDB_BLOCK_CHILDREN or block == HDB_BLOCK_SIZES) and len(walked.tree_children) < _info(slot, 4)
                or block == HDB_BLOCK_INVERSE and len(walked.inverse) < max(slot[].clusters, 1)
                or block == HDB_BLOCK_PROBABILITIES and len(slot[].probs) != slot[].rows):
            # a state loaded from its model file holds no children / sizes / inverse map and no probabilities_ (the
            # file does not; it has its prediction data, the only reader of the first three): walked as empty blocks,
            # which `_import` takes as absent
            call[].dst = MemberMatrix(0, 0, 0, MEMBER_F32 if block == HDB_BLOCK_PROBABILITIES else MEMBER_I32)
            call[].block = block
            return
    if block == HDB_BLOCK_CENTROIDS or block == HDB_BLOCK_MEDOIDS:
        # lane w520-s3a: store_centers' answers (scikit-learn sets the attribute only when asked)
        var words = 0
        if block == HDB_BLOCK_CENTROIDS:
            words = len(slot[].centroids)
        else:
            words = len(slot[].medoids)
        if words == 0:
            raise Error("AttributeError: 'HDBSCAN' object has no attribute '"
                + ("centroids_" if block == HDB_BLOCK_CENTROIDS else "medoids_") + "'")
        var k = slot[].clusters
        var d = slot[].features
        var address = Int(slot[].centroids.unsafe_ptr()) if block == HDB_BLOCK_CENTROIDS else Int(
            slot[].medoids.unsafe_ptr())
        call[].dst = MemberMatrix(address if k > 0 else 0, k, d, MEMBER_F32)
        call[].block = block
        return
    if block == HDB_BLOCK_MST:
        # lane w530-t16: gen_min_span_tree's minimum_spanning_tree_ (the hdbscan package sets it only when asked);
        # audit w530-t16a: its AttributeError in the hdbscan package's own words (hdbscan/hdbscan_.py, the
        # minimum_spanning_tree_ property: two string literals joined without a space), for a fit that did not ask
        # it and for a model loaded from its file
        var edges = _mst_table(slot)
        if edges == 0:
            raise Error("AttributeError: No minimum spanning tree was generated.This may be due to optimized "
                + "algorithm variations that skip explicit generation of the spanning tree.")
        call[].dst = MemberMatrix(Int(slot[].mst_table.unsafe_ptr()), edges, 3, MEMBER_F64)
        call[].block = block
        return
    if block == HDB_BLOCK_LABELS or block == HDB_BLOCK_CORE or block == HDB_BLOCK_PROBABILITIES:
        if not slot[].owned:
            raise Error("mojolearn: internal error (please report it): an HDBSCAN state fitted by the door holds no labels_ / core_distances_ / "
                + "probabilities_ (the door's arrays)")
        if block == HDB_BLOCK_LABELS:
            call[].dst = MemberMatrix(Int(slot[].labels.unsafe_ptr()), 1, slot[].rows, MEMBER_I32)
        elif block == HDB_BLOCK_CORE:
            call[].dst = MemberMatrix(Int(slot[].core.unsafe_ptr()), 1, slot[].rows, MEMBER_F32)
        else:
            call[].dst = MemberMatrix(Int(slot[].probs.unsafe_ptr()), 1, slot[].rows, MEMBER_F32)
        call[].block = block
        return
    if block >= HDB_BLOCK_RAW and block <= HDB_BLOCK_INDEX_INTO:
        # (lane lack-a3) the owned state's prediction data and training rows (its model file's members)
        if not slot[].owned or len(slot[].prediction_plan) == 0:
            raise Error("ValueError: mojolearn HDBSCAN.save: Prediction data not yet generated. Fit with "
                + "HDBSCAN(prediction_data=True), as cuML requires")
        if block == HDB_BLOCK_RAW:
            _raw_home(slot)
            call[].dst = MemberMatrix(Int(slot[].raw.unsafe_ptr()), slot[].rows, slot[].features, MEMBER_F32)
        elif block == HDB_BLOCK_DEATHS:
            call[].dst = MemberMatrix(Int(slot[].deaths.unsafe_ptr()), 1, len(slot[].deaths), MEMBER_F32)
        elif block == HDB_BLOCK_SELECTED:
            call[].dst = MemberMatrix(Int(slot[].selected.unsafe_ptr()), 1, len(slot[].selected), MEMBER_I32)
        elif block == HDB_BLOCK_OFFSETS:
            call[].dst = MemberMatrix(Int(slot[].offsets.unsafe_ptr()), 1, len(slot[].offsets), MEMBER_I32)
        else:
            call[].dst = MemberMatrix(Int(slot[].index_into.unsafe_ptr()), 1, len(slot[].index_into), MEMBER_I32)
        call[].block = block
        return
    var n_edges = _info(slot, 4)
    if (block == HDB_BLOCK_CHILDREN or block == HDB_BLOCK_SIZES) and len(
            slot[].fit_plan[0].storage[0].tree_children) < n_edges:
        # (lane lack-a3) a state loaded from its model file holds no children / sizes (the file does not): never a
        # view past the empty lists; one length compare for these two blocks only
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an HDBSCAN state loaded from its model file holds no condensed-tree children / sizes")
    if block == HDB_BLOCK_INVERSE and len(slot[].fit_plan[0].storage[0].inverse) < max(slot[].clusters, 1):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an HDBSCAN state loaded from its model file holds no inverse label map")
    if block == MEMBER_BLOCK_SCALARS or block == HDB_BLOCK_SAVED_SCALARS:
        # [n_clusters, info[0..4]] as float64 words, in the state's own word list; (lane lack-a3) the saved form
        # HDB_BLOCK_SAVED_SCALARS adds n_exemplars (one compare for the existing SCALARS read)
        var words = 6 if block == MEMBER_BLOCK_SCALARS else 7
        slot[].scalars = List[Float64](length=words, fill=0.0)
        slot[].scalars[0] = Float64(slot[].clusters)
        for i in range(5):  # small-loop(the fit's five info words)
            slot[].scalars[1 + i] = Float64(_info(slot, i))
        if words == 7:
            slot[].scalars[6] = Float64(slot[].exemplars)
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, words, MEMBER_F64)
    elif block == HDB_BLOCK_PARENTS:
        call[].dst = MemberMatrix(Int(slot[].fit_plan[0].storage[0].tree_parents.unsafe_ptr()), 1, n_edges, MEMBER_I32)
    elif block == HDB_BLOCK_CHILDREN:
        call[].dst = MemberMatrix(Int(slot[].fit_plan[0].storage[0].tree_children.unsafe_ptr()), 1, n_edges,
            MEMBER_I32)
    elif block == HDB_BLOCK_LAMBDAS:
        call[].dst = MemberMatrix(Int(slot[].fit_plan[0].storage[0].tree_lambdas.unsafe_ptr()), 1, n_edges)
    elif block == HDB_BLOCK_SIZES:
        call[].dst = MemberMatrix(Int(slot[].fit_plan[0].storage[0].tree_sizes.unsafe_ptr()), 1, n_edges, MEMBER_I32)
    elif block == HDB_BLOCK_INVERSE:
        call[].dst = MemberMatrix(Int(slot[].fit_plan[0].storage[0].inverse.unsafe_ptr()), 1, max(slot[].clusters, 1),
            MEMBER_I32)
    elif block == HDB_BLOCK_EXEMPLARS:
        if len(slot[].prediction_plan) == 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an HDBSCAN state has no exemplars before its prediction data step")
        call[].dst = MemberMatrix(Int(slot[].prediction_plan[0].storage[0].exemplars.unsafe_ptr()), 1,
            max(slot[].exemplars, 1), MEMBER_I32)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an HDBSCAN member has no fitted block " + String(block))
    call[].block = block


def _query_request(call: _Call) raises -> HdbscanQueryRequest:
    """The door's `HdbscanQueryRequest` from the caller's words (its spans as the door read them)."""
    var w = _words(call, HDB_QUERY_WORDS, "query")
    var dims = HdbscanQueryDimensions(Int(w[unsafe_offset=0]), Int(w[unsafe_offset=1]), Int(w[unsafe_offset=2]), Int(w[unsafe_offset=3]), Int(w[unsafe_offset=4]), Int(w[unsafe_offset=5]), Int(w[unsafe_offset=6]))
    var buffers = HdbscanQueryBuffers(VariantsSpan(Int(w[unsafe_offset=7]), Int(w[unsafe_offset=8])), VariantsSpan(Int(w[unsafe_offset=9]), Int(w[unsafe_offset=10])),
        VariantsSpan(Int(w[unsafe_offset=11]), Int(w[unsafe_offset=12])), VariantsSpan(Int(w[unsafe_offset=13]), Int(w[unsafe_offset=14])),
        VariantsSpan(Int(w[unsafe_offset=15]), Int(w[unsafe_offset=16])), VariantsSpan(Int(w[unsafe_offset=17]), Int(w[unsafe_offset=18])),
        VariantsSpan(Int(w[unsafe_offset=19]), Int(w[unsafe_offset=20])), VariantsSpan(Int(w[unsafe_offset=21]), Int(w[unsafe_offset=22])),
        VariantsSpan(Int(w[unsafe_offset=23]), Int(w[unsafe_offset=24])), VariantsSpan(Int(w[unsafe_offset=25]), Int(w[unsafe_offset=26])),
        VariantsSpan(Int(w[unsafe_offset=27]), Int(w[unsafe_offset=28])), VariantsSpan(Int(w[unsafe_offset=29]), Int(w[unsafe_offset=30])),
        VariantsSpan(Int(w[unsafe_offset=31]), Int(w[unsafe_offset=32])))
    return HdbscanQueryRequest(dims^, buffers^, Int(w[unsafe_offset=33]), 0, Int(w[unsafe_offset=34]))


def _query(slot: _Slot, call: _Call, kind: Int) raises:
    """The door's query RUN (`_query` after its UNPACK and buffers): on the state's first query of a device
    image the fitted snapshot (`hdbscan_query_prepare`), then the run (`hdbscan_query_run`) on it; a run that
    fails releases a snapshot this call minted. HDB_QUERY_PLAN_GIVEN (a host route): the caller's plan, its host
    copies taken with the GIL held, is run as it is (the door's `hdbscan_query_run` on the host image)."""
    if _c_form(slot):
        # THE C FORM: a query of the state itself (its own arrays, the route's query entry; an unfitted C-form state
        # is refused there in the door's words)
        _query_owned(slot, call, kind)
        return
    if (call[].flags & HDB_QUERY_PLAN_GIVEN) != 0:
        if not _host(call) or slot[].handle != 0 or call[].x.data == 0:
            raise Error("mojolearn: internal error (please report it): an HDBSCAN query plan is given only on a host route")
        # The host route's first query marks the state prepared and mints nothing (as below).
        slot[].prepared = True
        var given: Array[Int, 1] = [call[].x.data]
        var no_ints: Array[Int, 0] = []
        var no_floats: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(call[].route.entry.call, kind, given, no_ints, no_floats)
        return
    var request = _query_request(call)
    _query_run(slot, call[].route.entry.call, _host(call), request, kind, False)


def _c_form(slot: _Slot) -> Bool:
    """A state of THE C FORM: fitted in it (`owned`), or made with its eleven NEW words (a state made by name: every
    query of it is `_query_owned`'s, an unfitted one refused in the door's not-fitted words; audit lane
    AUDIT-P3-M-HDB: an unfitted C state reached the door's query path and was refused "takes 35 parameter words").
    The door's query states are made with ten zero words and never fitted. One compare per query."""
    return slot[].owned or len(slot[].options) >= HDBSCAN_MEMBER_WORDS_C  # (lane w997: or more: a metric_params tail)


def _mst_table(slot: _Slot) -> Int:
    """(lane w530-t16) minimum_spanning_tree_'s float64 (n - 1) x 3 table (from, to, distance per row, the hdbscan
    package's to_numpy() form), built ONCE from the fit's three edge lists at the first read and kept until the next
    fit, import or free (an imported table is kept as taken); returns its edge count, 0 when not held. Serial by
    nature here: one layout pass of 3 (n - 1) words, once per fit, at the attribute's read (never in the fit), as
    AgglomerativeClustering's linkage_matrix_ is built (hierarchy/linkage_matrix.mojo)."""
    if len(slot[].mst_table) > 0:
        return len(slot[].mst_table) // 3
    var edges = len(slot[].mst_from)
    if edges == 0:
        return 0
    var table = List[Float64](length=3 * edges, fill=0.0)
    for e in range(edges):  # small-loop(one row per MST edge, once per fit at the first read)
        table[3 * e] = Float64(Int(slot[].mst_from[e]))
        table[3 * e + 1] = Float64(Int(slot[].mst_to[e]))
        table[3 * e + 2] = Float64(slot[].mst_distance[e])
    slot[].mst_table = table^
    return edges


def _cut_owned(slot: _Slot, call: _Call) raises:
    """scikit-learn's HDBSCAN.dbscan_clustering(cut_distance, min_cluster_size=5) (lane w1107): the kept minimum spanning
    tree cut at `cut_distance` (hdbscan/cut_labels.mojo), on this library's column. The tree is kept only when the
    construction asked gen_min_span_tree, so a fit that did not is refused in words. A loaded state holds the tree as
    its table, whose rows are checked here before any is read as a row number."""
    if not slot[].fitted:
        raise Error(hdbscan_query_not_fitted(String("dbscan_clustering")))
    var n = slot[].rows
    var edges = max(len(slot[].mst_from), len(slot[].mst_table) // 3)
    if edges != n - 1 or len(slot[].options) <= _HDB_WORD_MST or slot[].options[_HDB_WORD_MST] == 0.0:
        raise Error("ValueError: dbscan_clustering cuts the minimum spanning tree, which this clusterer did not keep: fit "
            + "it with gen_min_span_tree=True")
    if not call[].dst.dense_host(MEMBER_I32) or call[].dst.rows * call[].dst.cols != n:
        raise Error("ValueError: dbscan_clustering writes " + String(n) + " int32 labels")
    var ends = List[Int32](capacity=2 * edges)
    var lengths = List[Float32](capacity=edges)
    if len(slot[].mst_from) == edges:
        ends.extend(slot[].mst_from.copy())
        ends.extend(slot[].mst_to.copy())
        lengths = slot[].mst_distance.copy()
    else:
        for side in range(2):  # small-loop(the two ends of an edge)
            for e in range(edges):  # small-loop(one word per MST edge of a loaded state, laid out once a call)
                var row = slot[].mst_table[3 * e + side]
                if not (row >= 0.0 and row < Float64(n)):
                    raise Error("ValueError: mojolearn: the loaded HDBSCAN's minimum spanning tree names a row outside "
                        + "its " + String(n) + " rows")
                ends.append(Int32(Int(row)))
        for e in range(edges):  # small-loop(as above: the lengths)
            lengths.append(Float32(slot[].mst_table[3 * e + 2]))
    cut_labels(ends, lengths, n, _option(call, 0, 0.0), Int(_option(call, 1, 5.0)), call[].dst.data)
    _ = len(ends)  # uploaded by the call above, which waited
    _ = len(lengths)


def _snapshot_of(slot: _Slot, owned: Bool) -> Int:
    """The device snapshot a query reads: the door's query state's, else an owned state's one snapshot."""
    return slot[].owned_handle if owned else slot[].handle


def _prepared_of(slot: _Slot, owned: Bool) -> Bool:
    return slot[].owned_prepared if owned else slot[].prepared


def _snapshot_set(slot: _Slot, owned: Bool, handle: Int, prepared: Bool):
    if owned:
        slot[].owned_handle = handle
        slot[].owned_prepared = prepared
    else:
        slot[].handle = handle
        slot[].prepared = prepared


def _query_run(slot: _Slot, entry: NativeDescriptorCall, host: Bool, request: HdbscanQueryRequest, kind: Int,
               owned: Bool) raises:
    """THE ONE QUERY BODY (the door's `_query` after its request, moved here unchanged; lane M-HDB shares it with
    THE C FORM): on the snapshot's first query of a device image the fitted snapshot (`hdbscan_query_prepare`), then
    the run (`hdbscan_query_run`) on it; a run that fails releases a snapshot this call minted. `entry` the query
    provider's; `owned` an owned state's snapshot (`_snapshot_of`), taken of the kind that serves every query
    (HDBSCAN_QUERY_EVERY: `request` carries every fitted array), else the door's query state's of `kind`. Once per
    public query; the provider batches inside."""
    var driver = HdbscanQueryDriver(entry)
    var minted = False
    if _snapshot_of(slot, owned) == 0 and not _prepared_of(slot, owned):
        # lane leftovers-a (concurrency latent item): the first query's snapshot is made into a local, then published
        # under the store's lock, first one wins and a loser's copy is released (the kmeans `_resident_keep` form).
        # Was: `prepared` set True before the snapshot existed, so a second first query ran on snapshot 0; and a
        # prepare that raised left `prepared` True with no snapshot (now the next query prepares again).
        var made = 0
        if not host:
            var prepare = HdbscanQueryPlan(request, HDBSCAN_QUERY_PREPARE, False, 0,
                HDBSCAN_QUERY_EVERY if owned else kind)
            made = driver.run(prepare)
            _ = prepare^
        var lock = _STORE.lock_word()  # the store's lock word, as before (core/member_store.mojo)
        var spare = made
        shared_slot_lock(lock)
        if _snapshot_of(slot, owned) == 0 and not _prepared_of(slot, owned):
            _snapshot_set(slot, owned, made, True)
            spare = 0
            minted = made != 0
        shared_slot_unlock(lock)
        if spare != 0:
            driver.release(spare)
    try:
        # (a door's query state holds no metric word: its fits are euclidean)
        var plan = HdbscanQueryPlan(request, kind, host, _snapshot_of(slot, owned), -1,
                                    Int(slot[].options[6]) if owned else HDB_METRIC_EUCLIDEAN)
        _ = driver.run(plan)
        _ = plan^
    except problem:
        if minted:
            try:
                driver.release(_snapshot_of(slot, owned))
            except:
                pass
            _snapshot_set(slot, owned, 0, False)
        raise problem^


# ---- THE C FORM (module note)


def _door_fit(call: _Call) -> Bool:
    """The door's FIT: its three output addresses as the call's parameter words, no option words (the C library
    hands HDBSCAN's fit no parameter words: the schema's fit takes no keywords)."""
    return call[].param_count == HDB_FIT_WORDS and call[].params != 0 and (call[].flags & MEMBER_FIT_OPTIONS) == 0


def _query_entry(call: _Call) -> NativeDescriptorCall:
    """An owned state's query provider: the route's second entry (dbscan/member_route_rows_density.mojo fills it on
    both columns, the query provider of the same column as the fit's `route.entry`)."""
    return call[].route.second.call


from core.member_call_words import member_option as _option


def _device_check(slot: _Slot, call: _Call, method: String, word: Float64) raises:
    """The query's `device` (0 None, 1 'cpu', 2 'gpu') against the side the fitted state runs on (its route), in the
    door's words (bindings/hdbscan_public_lifecycle_pyapi_pack.mojo:226-235: `function_device_admit`, then
    core/function_device_fitted.mojo). One library is one column, so a state runs on the library's side and its
    constructor's device is None or that side. 'gpu' on the CPU column is refused
    with the absent-GPU words BEFORE the fitted rule, whatever the constructor
    said (audit lane AUDIT-P3-M-HDB: an explicit device='cpu' state got `function_device_member`'s words). 'cpu' on a
    GPU column (the door's `host_beside`): a constructor's explicit 'gpu' is `function_device_member`'s refusal, a
    constructor's None the fitted rule's. Once per query."""
    if word == 0.0:
        return
    var asked = DEVICE_CPU if word == 1.0 else DEVICE_GPU
    var side = DEVICE_GPU if call[].route.device == DEVICE_GPU else DEVICE_CPU
    if asked == side:
        return
    var explicit = len(slot[].options) > 10 and slot[].options[10] != 0.0
    if asked == DEVICE_GPU:
        # lane dev-cpu-audit (2026-12-09): a state constructed with an explicit device='cpu' is a CPU state on a GPU
        # installation too (a GPU library forwards its calls here, core/column_forward.mojo): 'gpu' asked of it is the
        # constructor's conflict (`function_device_member`'s words), never "this installation is CPU only". A state
        # whose constructor said None runs here only on a CPU-only installation: the absent-GPU words
        if explicit:
            _ = function_device_member(asked, side, method, _EST)
        device_gpu_absent()
    if explicit:
        _ = function_device_member(asked, side, method, _EST)
    function_device_fitted(FunctionDevice(DEVICE_CPU, True), DEVICE_INSTALL, method, _EST)


def _query_name(kind: Int) -> String:
    if kind == HDBSCAN_QUERY_APPROXIMATE:
        return String("approximate_predict")
    if kind == HDBSCAN_QUERY_MEMBERSHIP:
        return String("membership_vector")
    return String("all_points_membership_vectors")


def _query_owned(slot: _Slot, call: _Call, kind: Int) raises:
    """A query of an OWNED state (THE C FORM): the door's checks in the door's order
    (bindings/hdbscan_public_lifecycle_pyapi_pack.mojo `hdbscan_public_operation` / `_query`,
    bindings/hdbscan_public_lifecycle_pyapi_unpack.mojo `hdbscan_query_unpack` / `_storage` / `hdbscan_query_buffers`):
    the device, fitted, prediction data, batch_size, the no-cluster warning (the state's notice), the points (empty,
    finite, width), the empty membership result, min_samples against the rows; then the door's request over the
    state's own arrays and THE ONE QUERY BODY on the route's query entry with the state's one snapshot. The request
    carries EVERY fitted array whatever the kind (the snapshot is taken of the kind that serves all three, by the
    first query of any kind; a host run and a run on the snapshot read only their kind's arrays). The points' empty
    refusal is made here, in the door's place and words (audit lane AUDIT-P3-M-HDB: the C door's generic X words
    came first, before the fitted checks; its SHARED NEED skips the generic shape check for HDBSCAN's queries).
    A C array is 2-D, so the door's rank refusal has no C form."""
    var method = _query_name(kind)
    var approximate = kind == HDBSCAN_QUERY_APPROXIMATE
    var all_points = kind == HDBSCAN_QUERY_ALL_POINTS
    _device_check(slot, call, method, _option(call, 0 if approximate else 1, 0.0))
    if not slot[].fitted:
        raise Error(hdbscan_query_not_fitted(method))
    if len(slot[].prediction_plan) == 0:
        raise Error(hdbscan_query_no_prediction_data(method))
    var batch = 1  # the door's HdbscanQueryCall default, which approximate_predict keeps
    if not approximate:
        var word = _option(call, 0, Float64(_BATCH_DEFAULT))
        batch = Int(word)
        hdbscan_query_batch(method, batch)
    # the state's notices are its last query's (core/member_notices.mojo, as a TRANSFORM notice): the door's
    # UserWarning where the door issues it, before the points are read
    slot[].notices = List[Float64]()
    if approximate and slot[].clusters == 0:
        var warned: List[Float64] = [Float64(HDBSCAN_NOTICE_NO_CLUSTERS), 0.0, 0.0]
        slot[].notices = warned^
    var n = slot[].rows
    var d = slot[].features
    var sel = slot[].clusters
    var nq = n
    var points = VariantsSpan(0, 0)
    if all_points:
        if call[].x.given():
            raise Error("TypeError: " + method + "() takes no points: it reads the clusterer's own training points")
    else:
        hdbscan_query_empty(call[].x.rows, call[].x.cols)
        if not call[].x.dense_host(MEMBER_F32):
            raise Error("TypeError: an HDBSCAN member reads X as a dense host float32 view")
        if call[].x.data >= 0:
            hdbscan_query_finite(call[].x.data, call[].x.rows, call[].x.cols)
        elif not member_handoff_finite(call[].route, member_word_view(call[].x.data, call[].x.rows, call[].x.cols)):
            raise Error("Input points_to_predict contains NaN or infinity")  # (`hdbscan_query_finite`'s words)
        hdbscan_query_width(method, call[].x.cols, d)
        nq = call[].x.rows
        points = VariantsSpan(call[].x.data, nq * d)
    # METRIC_PARAMS (lane w997): the queries compare in the metric's space, the training rows moved from their first row
    # and the points moved alike, on this library's column. On a GPU both stay there, in slots OWNED HERE (audit w997a:
    # they came down and went up again): the training rows for the call that takes the state's snapshot (no later one
    # reads them), the points for every call whose points are one batch (a slot is read from its first word). Each
    # owner is named again after the query, which reads it through its span. No metric_params: one compare.
    var training_slot = HandedSlot()
    var points_slot = HandedSlot()
    var moved_points = List[Float32]()
    var batched = False
    # (lane w1132b: training rows the fit kept on the device are read by their slot's word, as moved ones are below)
    var training_at = Int(slot[].raw.unsafe_ptr()) if slot[].raw_slot < 0 else fold_x_word(slot[].raw_slot)
    if slot[].space.form != MSPACE_FORM_NONE:
        if (len(slot[].raw) != n * d and slot[].raw_slot < 0) or n < 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an HDBSCAN state with metric_params holds no training rows to move for its queries")
        _space_ready(slot, d)
        var on_device = False
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            on_device = member_handoff_route(call[].route)
        if not on_device:
            training_at = _raw_moved_at(slot, n, d)
        elif _snapshot_of(slot, True) == 0:
            var unused = List[Float32]()
            training_at = _moved_word(call, slot[].space, training_at, n, d, True, training_slot, unused)
        if not all_points and nq > 0:
            # (lane w1008, audit w997a's finding) more points than one batch on a GPU route: each batch's points are
            # moved into a slot of its own below (`batched`), so they stay on the device too; nothing is moved here
            # (lane w1144: points in a slot, or an answer left in one, are moved whole into a slot: the query reads and
            # writes a slot batch by batch, hdbscan/native_query_device.mojo `_run_snapshot`)
            var there = call[].x.data < 0 or call[].dst.data < 0
            batched = on_device and not approximate and nq > batch and not there
            if not batched:
                points = VariantsSpan(_moved_word(call, slot[].space, call[].x.data, nq, d,
                                                  approximate or nq <= batch or there, points_slot, moved_points), nq * d)
    # the outputs: approximate_predict's labels (dst) and probabilities (`call.y`, the second output; a scratch
    # when the caller asked for the labels alone); a membership result nq x n_clusters_
    var scratch = List[Float32]()
    var probabilities = VariantsSpan(0, 0)
    if approximate:
        if not call[].dst.dense_host(MEMBER_I32) or call[].dst.rows * call[].dst.cols != nq:
            raise Error("ValueError: " + method + " writes " + String(nq) + " int32 labels")
        if call[].y.given():
            if not call[].y.dense_host(MEMBER_F32) or call[].y.rows * call[].y.cols != nq:
                raise Error("ValueError: " + method + " writes " + String(nq) + " float32 probabilities")
            probabilities = VariantsSpan(call[].y.data, nq)
        else:
            scratch = List[Float32](length=nq, fill=0.0)
            probabilities = VariantsSpan(Int(scratch.unsafe_ptr()), nq)
    else:
        if sel == 0 or nq == 0:
            return  # the door returns its empty (nq, 0) result here
        if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows * call[].dst.cols != nq * sel:
            raise Error("ValueError: " + method + " writes " + String(nq) + " x " + String(sel) + " float32 values")
    var neighbors = Int(slot[].options[1]) if slot[].options[1] != 0.0 else Int(slot[].options[2])
    hdbscan_query_neighbors(neighbors, n)
    var n_edges = _info(slot, 4)
    var n_cond = _info(slot, 3)
    var dims = HdbscanQueryDimensions(n, d, n_edges, n_cond, slot[].exemplars, sel, neighbors)
    var absent = VariantsSpan(0, 0)
    ref fs = slot[].fit_plan[0].storage[0]
    var training = VariantsSpan(training_at, n * d)
    var lambdas = VariantsSpan(Int(fs.tree_lambdas.unsafe_ptr()), n_edges)
    var deaths = VariantsSpan(Int(slot[].deaths.unsafe_ptr()), n_cond)
    var selected = VariantsSpan(Int(slot[].selected.unsafe_ptr()), sel)
    var children = VariantsSpan(Int(slot[].index_into.unsafe_ptr()), n_edges + 1)
    # every fitted array, for every kind (the docstring: the one snapshot's PREPARE reads them all)
    var core = VariantsSpan(Int(slot[].core.unsafe_ptr()), n)
    var labels = VariantsSpan(Int(slot[].labels.unsafe_ptr()), n)
    var parents = VariantsSpan(Int(fs.tree_parents.unsafe_ptr()), n_edges)
    var exemplars = VariantsSpan(Int(slot[].prediction_plan[0].storage[0].exemplars.unsafe_ptr()), slot[].exemplars)
    var offsets = VariantsSpan(Int(slot[].offsets.unsafe_ptr()), sel + 1)
    if batched:
        # MEMBERSHIP OF MORE POINTS THAN ONE BATCH UNDER metric_params ON A GPU ROUTE (lane w1008; audit w997a: the
        # moved points came home, because the provider reads batch b of a host span at an offset and a slot is read
        # from its first word). The batches are cut HERE, at the provider's own boundaries (`batch` points each, the
        # last one shorter), each batch's points moved on the device into one slot of `batch` rows and asked as one
        # request of that many points, written to its slice of the caller's result: the same launches over the same words
        # as the provider's loop over a host span, and no moved point visits the host. The first request takes the
        # state's snapshot (its training rows from `training_slot`); the others read the snapshot.
        # (the slot is made once a call: a request waited for its copy out of it before the next batch is moved in)
        var batch_slot = HandedSlot()
        var word = batch_slot.make(call[].route, batch, d)
        var first = 0
        while first < nq:  # driver-loop: over the caller's batches
            var count = min(batch, nq - first)
            tree_rows_moved_at[not MEMBER_ROUTE_COLUMN_HOST](slot[].space, call[].x.data + first * d * 4, word, count, d)
            var part = HdbscanQueryBuffers(training, core, labels, parents, lambdas, deaths, selected, children,
                exemplars, offsets, VariantsSpan(word, count * d),
                VariantsSpan(call[].dst.data + first * sel * 4, count * sel), absent)
            _query_run(slot, _query_entry(call), _host(call), HdbscanQueryRequest(dims.copy(), part^, count, 0, count),
                       kind, True)
            first += count
        _ = batch_slot^  # the last request returned
        _ = training_slot^
        return
    var buffers: HdbscanQueryBuffers
    if approximate:
        buffers = HdbscanQueryBuffers(training, core, labels, parents, lambdas, deaths, selected, children, exemplars,
            offsets, points, VariantsSpan(call[].dst.data, nq), probabilities)
    else:
        buffers = HdbscanQueryBuffers(training, core, labels, parents, lambdas, deaths, selected, children, exemplars,
            offsets, points, VariantsSpan(call[].dst.data, nq * sel), absent)
    var request = HdbscanQueryRequest(dims^, buffers^, nq, 0, batch)
    _query_run(slot, _query_entry(call), _host(call), request, kind, True)
    _ = len(scratch)  # the probabilities the kernel wrote when the caller asked for the labels alone
    _ = len(moved_points)  # lane w997: the moved points, read by the query through `points`
    _ = points_slot^  # the query returned: its copies out of the two slots were waited for inside it
    _ = training_slot^


def _raw_home(slot: _Slot) raises:
    """The training rows a fit kept on the device (`raw_slot`), read home into `raw` for the export that asks them, once a
    fit; nothing for a state that holds host rows."""
    if slot[].raw_slot < 0 or len(slot[].raw) > 0:
        return
    var count = slot[].rows * slot[].features
    var words = List[Float32](length=max(count, 1), fill=Float32(0.0))
    arena_store_read(slot[].raw_store, slot[].raw_slot, Int(words.unsafe_ptr()), count)
    slot[].raw = words^


def _moved_word(call: _Call, space: MetricSpace, x: Int, n: Int, d: Int, slots: Bool, mut held: HandedSlot,
                mut home: List[Float32]) raises -> Int:
    """The n x d rows at `x` in the metric's space (lane w997, audit w997a), moved on this library's column: the address
    word an upload of the fit or of a query reads them at. With `slots`, on a GPU route, THE FOLD X WORD of a slot
    `held` makes and owns (the moved rows never visit the host); else the address of `home`, which then holds them. THE
    CALLER names both again after the stage that reads the word."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if slots and member_handoff_route(call[].route):
            var word = held.make(call[].route, n, d)
            tree_rows_moved_at[True](space, x, word, n, d)
            return word
    home = List[Float32](length=max(n * d, 1), fill=Float32(0.0))
    var at = Int(home.unsafe_ptr())
    tree_rows_moved_at[not MEMBER_ROUTE_COLUMN_HOST](space, x, at, n, d)
    return at


def _space_ready(slot: _Slot, d: Int) raises:
    """The state's map stands (lane w997): a fit left it; a loaded state's is built at its first query, from the same
    first row, outside the store's lock and published under it (THE FIRST QUERY's race: a map another query published
    first wins). Once it stands it is never replaced while the state is fitted. One lock a metric_params query."""
    var lock = _STORE.lock_word()
    shared_slot_lock(lock)
    var stands = slot[].space.on()
    shared_slot_unlock(lock)
    if stands:
        return
    var space = slot[].space.copy()
    metric_space_build(space, _space_power(slot), d, Int(slot[].raw.unsafe_ptr()))
    shared_slot_lock(lock)
    if not slot[].space.on():
        swap(slot[].space, space)
    shared_slot_unlock(lock)


def _raw_moved_at(slot: _Slot, n: Int, d: Int) raises -> Int:
    """The address of the state's training rows in its metric's space (lane w997), for a query that reads host words
    (the CPU column, which has no snapshot): moved once, at the first query of a fit or an import, made outside the
    store's lock and published under it as `_space_ready`'s map is; never replaced while the state is fitted, so the
    address stays valid for every query."""
    var lock = _STORE.lock_word()
    shared_slot_lock(lock)
    var at = Int(slot[].raw_moved.unsafe_ptr()) if len(slot[].raw_moved) == n * d else 0
    shared_slot_unlock(lock)
    if at != 0:
        return at
    var rows = tree_rows_moved[not MEMBER_ROUTE_COLUMN_HOST](slot[].space, slot[].raw, n, d)
    shared_slot_lock(lock)
    if len(slot[].raw_moved) != n * d:
        swap(slot[].raw_moved, rows)
    at = Int(slot[].raw_moved.unsafe_ptr())
    shared_slot_unlock(lock)
    return at


def _release_owned(slot: _Slot, call: _Call):
    """An owned state's one device snapshot, released on the route's query entry (at a refit and at FREE; quiet,
    as `_release`)."""
    var handle = slot[].owned_handle
    if handle != 0 and call[].route.has_second:
        try:
            HdbscanQueryDriver(call[].route.second.call).release(handle)
        except:
            pass
    slot[].owned_handle = 0
    slot[].owned_prepared = False


def _metric_admit(options: List[Float64], n: Int, d: Int) raises:
    """What a metric's word cannot do, refused before the fit touches the state (a refused refit leaves the last good
    fit), in the references' words: the shapes 'precomputed' and 'haversine' fix; centers of a distance matrix
    (scikit-learn's HDBSCAN.fit); prediction data of a metric the hdbscan package keeps none for
    (hdbscan/hdbscan_.py `generate_prediction_data`, which warns and keeps nothing: refused here, for the queries it
    leaves could only fail); a tree of a metric it does not search. Once per fit; one compare for 'euclidean'."""
    var metric = Int(options[6])
    if metric == HDB_METRIC_EUCLIDEAN:
        return
    hdb_metric_check(metric, n, d)
    if metric == HDB_METRIC_PRECOMPUTED and len(options) > 11 and options[11] != 0.0:
        raise Error("ValueError: Cannot store centers when using a precomputed distance matrix.")
    var name = hdb_metric_name(metric)
    if options[7] != 0.0 and not hdb_metric_predicts(metric):
        if metric == HDB_METRIC_PRECOMPUTED:
            raise Error("ValueError: Cannot generate prediction data for non-vector space inputs -- access to the source "
                + "data rather than mere distances is required! Pass prediction_data=False")
        raise Error("ValueError: Metric " + name + " not supported for prediction data! Pass prediction_data=False")
    var kind = Int(options[_HDB_WORD_ALGORITHM]) if len(options) > _HDB_WORD_LEAF_SIZE else 0
    if kind < NEIGHBOR_ALGORITHM_KD_TREE:
        return
    var code = hdb_metric_tree_code(metric)
    if code < 0 or not neighbor_tree_serves(kind, code):
        raise Error("ValueError: " + name + " is not a valid metric for a "
            + ("KDTree" if kind == NEIGHBOR_ALGORITHM_KD_TREE else "BallTree")
            + "-based algorithm. Please select a different metric.")


def _space_power(slot: _Slot) -> Float64:
    """Minkowski's power of the state's metric_params (their tail's word after the form and the size: neighbors/
    metric_space.mojo THE WORDS), 2 when they gave none: the power a weight's factor is the root of."""
    ref o = slot[].options
    var at = HDBSCAN_MEMBER_WORDS_C + 2
    return o[at] if len(o) > at and o[at] != 0.0 else 2.0


def _fit_tree_knn(call: _Call, mut plan: HdbscanFitPlan, kind: Int, leaf: Int, n: Int, d: Int,
                  min_samples: Int, mut handed: HandedSlot, rows_address: Int, metric: Int) raises:
    """HDBSCAN.fit UNDER A TREE WORD (lane w749b; AGENTS.md part 2 "A name runs what it names"; scikit-learn's
    `_hdbscan_prims`: the core distances are `tree.query(X, k=min_samples)`'s last column, then the spanning tree
    of the mutual reachability over all pairs). The tree of `kind` is built over the fit's rows with the fit's
    leaf_size on this library's column, ONE k-NN query of every row (k the fit's own: min_samples + 1 with the row
    itself, at most the rows) writes the distances into the plan's words, and the tree is dropped: the fit then
    slices its core distances from them where it sliced its own k-NN's (hdbscan/impl/detail/reachability.mojo
    `compute_core_dists`, hdbscan/host/hdbscan_host_oracle.mojo `hdbh_core_given`) and runs every later stage
    unchanged. The tree searches by the fit's `metric` (`_metric_admit` tested the pair). The rows are tested finite
    first (the tree's own search has no such test; the fit's k-NN made it). A fit of fewer than two rows, or of a min_samples the fit
    refuses, is left to the fit's own refusals. Once per fit.

    THE DISTANCES STAY ON THE DEVICE on a GPU library (lane w997; OPEN_WORK E2 (1)): the tree writes them into a
    slot `handed` makes and owns (neighbors/handed_slot.mojo), the plan is given the slot's word, and the fit's
    upload of its given distances reads the slot there (hdbscan/impl/detail/reachability.mojo). Before: n x k words
    came down into a list and went up again, with n x k row numbers nobody read. THE CALLER names `handed` again
    after the fit, which frees the slot (its lifetime covers the tree's write and the fit's read)."""
    if n < 2 or min_samples < 1 or min_samples > n:
        return
    # (rows moved by metric_params, at another address than X's, were tested before the move: `_fit_owned`)
    # (nor are a slot's here, lane w1132: `_fit_owned` tested them on the device)
    if rows_address == call[].x.data and rows_address >= 0 and not host_all_finite_f32(
            MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=call[].x.data), n * d):
        admitted_finite_refuse(1, "HDBSCAN")
    var k = min(min_samples + 1, n)
    var code = NEIGHBOR_CODE_EUCLIDEAN if metric == HDB_METRIC_EUCLIDEAN else hdb_metric_tree_code(metric)
    var power = Float64(hdb_metric_power(metric))
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if member_handoff_route(call[].route):
            var word = handed.make(call[].route, n, k)
            # (0: the row numbers are not asked for; the fit reads the distances only)
            neighbor_tree_knn_once("HDBSCAN", kind, leaf if leaf >= 1 else 40, rows_address, n, d,
                                   code, power, rows_address, n, k, False, word, 0)
            plan.storage[0].give_knn_word(word, k)
            return
    var distances = List[Float32](length=n * k, fill=Float32(0.0))
    var ids = List[Int32](length=n * k, fill=Int32(0))
    # (`rows_address`, lane w997: the fit's rows, moved into the metric's space where the state has metric_params)
    neighbor_tree_knn_once("HDBSCAN", kind, leaf if leaf >= 1 else 40, rows_address, n, d, code, power,
                           rows_address, n, k, False, Int(distances.unsafe_ptr()), Int(ids.unsafe_ptr()))
    _ = len(ids) + len(distances)  # written through their addresses above
    plan.storage[0].give_knn(distances^, k)


def _fit_owned(slot: _Slot, call: _Call) raises:
    """THE C FORM's FIT (module note): `_fit`'s request, plan and driver call with the state's own three outputs, then
    (prediction_data) the state's copy of X and the prediction step; fit_predict's labels into `call.dst` once. A
    refit releases the previous fit's query snapshots first. Once per fit; the kernels run inside the drivers."""
    if not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: an HDBSCAN member reads X as a dense host float32 view")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_PREDICT:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an HDBSCAN fit writes fit_predict's labels only (fit_output PREDICT)")
    var n = call[].x.rows
    var d = call[].x.cols
    if call[].fit_output == MEMBER_OP_PREDICT and (not call[].dst.dense_host(MEMBER_I32)
            or call[].dst.rows * call[].dst.cols != n):
        raise Error("ValueError: HDBSCAN.fit_predict writes " + String(n) + " int32 labels")
    # rows in a slot (lane w1132): host rows were tested at the admission. Not a matrix of distances, on the host or in a slot
    # (lane w1144): an infinite one is a missing distance, and the fit's own stages refuse a NaN
    if (call[].x.data < 0 and Int(slot[].options[6]) != HDB_METRIC_PRECOMPUTED
            and not member_handoff_finite(call[].route, member_word_view(call[].x.data, n, d))):
        admitted_finite_refuse(1, "HDBSCAN")
    _metric_admit(slot[].options, n, d)
    # a sparse matrix of distances (core/sparse_admit.mojo): the pairs it does not store are the table's missing ones; a
    # row with fewer than min_samples others, and below a graph in several pieces, are scikit-learn's refusals
    # (sklearn/cluster/_hdbscan/hdbscan.py `_brute_mst`)
    var graph = Int(slot[].options[6]) == HDB_METRIC_PRECOMPUTED and sparse_distances_from(call[].flags)
    if graph:
        var most = Int(slot[].options[1])
        if sparse_distances_least(call[].x.data, n, "HDBSCAN") - 1 < most:
            raise Error("ValueError: There exists points with fewer than " + String(most) + " neighbors. Ensure your distance "
                + "matrix has non-zero values for at least `min_sample`=" + String(most) + " neighbors for each points (i.e. "
                + "K-nn graph)")
    _release_owned(slot, call)  # the previous fit's snapshot (none: one compare)
    var labels = List[Int32](length=n, fill=0)
    var core = List[Float32](length=n, fill=0.0)
    var probs = List[Float32](length=n, fill=0.0)
    var o = slot[].options.copy()  # the NEW words, once per fit (as `_fit_request`)
    var want_pd = o[7] != 0.0
    var options = HdbscanFitOptions(n, d, Int(o[1]), Int(o[2]), Int(o[3]), o[4] != 0.0, Int(o[5]), Int(o[6]),
        want_pd, o[8], o[9])
    # METRIC_PARAMS (lane w997; OPEN_WORK B.5; scikit-learn's HDBSCAN(metric=..., metric_params=...)): 'seuclidean' and
    # 'mahalanobis' are the euclidean distances, and weighted 'minkowski' the unweighted distances of the same power, of
    # the rows moved by the metric's map (neighbors/metric_space.mojo), so the fit, a tree word's k-NN and the medoids
    # read the MOVED rows (`fit_x`); the labels, the core distances and the probabilities are then the
    # metric's. Moved on this library's column (cluster/neighbor_search.mojo), once a fit; on a GPU route the moved rows stay
    # on the device in a slot OWNED HERE (`moved_slot`: the tree and the fit read its word, audit w997a), else they are
    # the list `moved`. The rows as given are still what the centroids average and what the state keeps for its
    # queries. The map is this fit's own (`space`) until the fit has answered: a fit refused before it changes the state
    # leaves the last good fit's map with it. No metric_params: one compare, and the fit reads the caller's X as before.
    var moved = List[Float32]()
    var moved_slot = HandedSlot()
    var space = MetricSpace()
    var fit_x = call[].x.data
    if slot[].space.form != MSPACE_FORM_NONE:
        space = slot[].space.copy()
        if n > 0:
            # (tested here: the move would name a non-finite row as one the parameters pushed out of range)
            if call[].x.data < 0:
                # (lane w1144: rows in a slot, tested above; the first one's d numbers are the map's centre)
                var first = member_handoff_part(member_handoff_adopt(call[].route, member_word_view(call[].x.data, n, d)), 0, d)
                metric_space_build(space, _space_power(slot), d, Int(first.unsafe_ptr()))
                _ = len(first)  # read through its address above
            else:
                if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=call[].x.data), n * d):
                    admitted_finite_refuse(1, "HDBSCAN")
                metric_space_build(space, _space_power(slot), d, call[].x.data)
            fit_x = _moved_word(call, space, call[].x.data, n, d, True, moved_slot, moved)
    var request = HdbscanFitRequest(VariantsSpan(fit_x, n * d), VariantsSpan(Int(labels.unsafe_ptr()), n),
        VariantsSpan(Int(core.unsafe_ptr()), n), VariantsSpan(Int(probs.unsafe_ptr()), n), options^)
    var plan = _fit_plan(slot, call, request)
    # lane w530-t16: gen_min_span_tree (NEW word [12]) sizes the MST words the fit writes (n - 1 edges each); without
    # it nothing is sized, written or kept (one compare per fit)
    var want_mst = len(o) > _HDB_WORD_MST and o[_HDB_WORD_MST] != 0.0
    # (a precomputed fit asks its tree too: its last weight says whether distances were missing, the notice below)
    var matrix = Int(o[6]) == HDB_METRIC_PRECOMPUTED
    if want_mst or matrix:
        plan.storage[0].ask_mst(n)
    # lane w749b: algorithm='kd_tree' / 'ball_tree' (NEW word [13] 2 / 3) takes the core distances from that tree's
    # k-NN (`_fit_tree_knn`); one compare per fit for 'auto' and 'brute', whose fit is the call it was
    # lane w997: the slot of a tree's distances left on the device (a GPU library; empty otherwise, and then nothing
    # is made or freed). OWNED HERE: named again after the fit below, so it outlives the fit's read of it
    var knn_slot = HandedSlot()
    if len(o) > _HDB_WORD_LEAF_SIZE and Int(o[_HDB_WORD_ALGORITHM]) >= NEIGHBOR_ALGORITHM_KD_TREE:
        _fit_tree_knn(call, plan, Int(o[_HDB_WORD_ALGORITHM]), Int(o[_HDB_WORD_LEAF_SIZE]), n, d, Int(o[1]), knn_slot,
                      fit_x, Int(o[6]))
    if call[].fit_output == MEMBER_OP_PREDICT and call[].dst.data < 0:
        plan.storage[0].labels_word = call[].dst.data  # (lane w1144) fit_predict's labels copied there where the fit makes them
    var n_clusters = HdbscanFitDriver(call[].route.entry.call).fit(request, plan)
    plan.storage[0].labels_word = 0  # (the caller's slot, the fit's to write only)
    if graph:
        ref edges = plan.storage[0].mst_distance  # sorted: the edges over pairs without a distance are the last
        var pieces = 1
        while pieces <= len(edges) and mt_nonfinite(edges[len(edges) - pieces]):  # small-loop(the graph's pieces)
            pieces += 1
        if pieces > 1:
            raise Error("ValueError: Sparse mutual reachability matrix has " + String(pieces) + " connected components. HDBSCAN "
                + "cannot be performed on a disconnected graph. Ensure that the sparse distance matrix has only one "
                + "connected component.")
    # the fit answered: only now does the last fit go (audit w1012a: it went before the driver's call, so a refit refused
    # on what only the fit's stages see, a matrix that is not symmetric or a pair with no distance, left a state with none)
    slot[].fitted = False
    slot[].clear_owned()
    slot[].fit_plan = List[HdbscanFitPlan]()
    slot[].prediction_plan = List[HdbscanPredictionPlan]()
    plan.storage[0].give_knn(List[Float32](), 0)  # lane w749b: a tree word's distances were the fit's to read only
    _ = knn_slot^  # lane w997: the fit returned (its copy out of the slot ended at its own wait): the slot is freed
    if slot[].space.form != MSPACE_FORM_NONE:
        swap(slot[].space, space)  # the map of the rows this state now holds
    if matrix:
        ref weights = plan.storage[0].mst_distance  # sorted: an infinite one is the last
        if len(weights) > 0 and mt_nonfinite(weights[len(weights) - 1]):
            member_notice_add(slot[].notices, MEMBER_NOTICE_HDBSCAN_MISSING)
        if not want_mst:
            plan.storage[0].ask_mst(0)
    if want_mst:
        # moved out of the fit's scratch into the state (no copy)
        swap(slot[].mst_from, plan.storage[0].mst_from)
        swap(slot[].mst_to, plan.storage[0].mst_to)
        swap(slot[].mst_distance, plan.storage[0].mst_distance)
    # the host image's snapshot of X (`_fit_plan`: `capture_host_source`, a copy of the caller's X the host fit reads
    # and never writes), taken out of the plan as `_fit` drops it; with prediction_data it IS the state's `_raw_data`
    # below (audit lane AUDIT-P3-M-HDB: it was dropped and X copied a second time)
    var source = List[Float32]()
    swap(source, plan.storage[0].host_source)
    slot[].fit_plan.append(plan^)
    slot[].owned = True
    slot[].features = d
    slot[].labels = labels^
    slot[].core = core^
    slot[].probs = probs^
    slot[].rows = n
    slot[].clusters = n_clusters
    slot[].exemplars = 0
    slot[].fitted = True
    if want_pd:
        # the door's `_raw_data` (bindings/hdbscan_fit_boundary_pack.mojo:146-154: the caller's X copied once): the
        # host snapshot moved in where the host image took one (the same words), else one copy; then the prediction
        # data
        # (lane w997: with metric_params the snapshot holds the moved rows; the state keeps the rows as given)
        if call[].x.data < 0:  # rows in the caller's slot (lane w1132b): copied into one of the state's own
            var own = member_handoff_copy(call[].route, member_word_view(call[].x.data, n, d))
            slot[].raw_slot = own.slot
            slot[].raw_store = own.store
        elif len(source) != n * d or slot[].space.form != MSPACE_FORM_NONE:
            source = read_f32(call[].x.data, n * d)
        swap(slot[].raw, source)
        _prediction_owned(slot, call)
    var centers = Int(o[11]) if len(o) > 11 else 0
    if centers != 0:
        # lane w520-s3a: store_centers ('centroid' 1, 'medoid' 2, 'both' 3), scikit-learn's _weighted_cluster_center:
        # one call on the fit entry of this column (the device kernels on a GPU column, the same bodies on the host:
        # hdbscan/impl/centers.mojo), over X, the labels and the probabilities this fit wrote; once per such fit
        var k = n_clusters
        if centers == 1 or centers == 3:
            slot[].centroids = List[Float32](length=max(k * d, 1), fill=Float32(0))
        if centers == 2 or centers == 3:
            slot[].medoids = List[Float32](length=max(k * d, 1), fill=Float32(0))
        hdbscan_centers_call(call[].route.entry.call, call[].x.data, Int(slot[].labels.unsafe_ptr()),
            Int(slot[].probs.unsafe_ptr()), n, d, k,
            Int(slot[].centroids.unsafe_ptr()) if centers == 1 or centers == 3 else 0,
            Int(slot[].medoids.unsafe_ptr()) if centers == 2 or centers == 3 else 0,
            fit_x if slot[].space.form != MSPACE_FORM_NONE else 0, Int(o[6]))
    _ = len(moved)  # lane w997: the moved rows, read through `fit_x` by the fit and by the medoids
    _ = moved_slot^
    if call[].fit_output == MEMBER_OP_PREDICT and call[].dst.data >= 0:  # (a slot has them: `labels_word`)
        if n > 0:
            unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=call[].dst.data),
                src=slot[].labels.unsafe_ptr(), count=n)
    call[].value = Float64(n_clusters)


def _prediction_owned(slot: _Slot, call: _Call) raises:
    """THE C FORM's prediction step (`_prediction`'s request, snapshot and driver call): its six inputs the state's
    labels and the fit's own scratch heads (the door copied the same heads into fresh arrays first:
    bindings/hdbscan_fit_boundary_pack.mojo `_hdbscan_prediction_data`), its four outputs the state's own arrays in
    the door's sizes. Once per fit with prediction_data."""
    var n = slot[].rows
    var n_edges = _info(slot, 4)
    var n_cond = _info(slot, 3)
    var n_sel = slot[].clusters
    slot[].deaths = List[Float32](length=n_cond, fill=0.0)
    slot[].selected = List[Int32](length=max(n_sel, 1), fill=0)
    slot[].offsets = List[Int32](length=n_sel + 1, fill=0)
    slot[].index_into = List[Int32](length=n_edges + 1, fill=0)
    ref fs = slot[].fit_plan[0].storage[0]
    var request = HdbscanPredictionRequest(VariantsSpan(Int(slot[].labels.unsafe_ptr()), n),
        VariantsSpan(Int(fs.tree_parents.unsafe_ptr()), n_edges), VariantsSpan(Int(fs.tree_children.unsafe_ptr()), n_edges),
        VariantsSpan(Int(fs.tree_lambdas.unsafe_ptr()), n_edges), VariantsSpan(Int(fs.tree_sizes.unsafe_ptr()), n_edges),
        VariantsSpan(Int(fs.inverse.unsafe_ptr()), n_sel), VariantsSpan(Int(slot[].deaths.unsafe_ptr()), n_cond),
        VariantsSpan(Int(slot[].selected.unsafe_ptr()), n_sel), VariantsSpan(Int(slot[].offsets.unsafe_ptr()), n_sel + 1),
        VariantsSpan(Int(slot[].index_into.unsafe_ptr()), n_edges + 1), n, n_edges, n_cond, n_sel)
    var plan = _prediction_plan(slot, request)
    var n_exemplars = HdbscanFitDriver(call[].route.entry.call).prediction(request, plan)
    plan.storage[0].release_inputs()
    slot[].prediction_plan = List[HdbscanPredictionPlan]()
    slot[].prediction_plan.append(plan^)
    slot[].exemplars = n_exemplars


# lane w19-core (fold): the copy of an imported block with its size and dtype check is core/member_walk.mojo's, one
# body for every member's walk (was this file's own pair). An empty block is taken (the walk's absent block); a
# required block left empty is refused by MEMBER_IMPORT_DONE's completeness check below
@always_inline
def _take_i32(call: _Call, count: Int, what: String) raises -> List[Int32]:
    return walk_take_i32(call[].x, "HDBSCAN", what, count)


@always_inline
def _take_f32(call: _Call, count: Int, what: String) raises -> List[Float32]:
    return walk_take_f32(call[].x, "HDBSCAN", what, count)


@always_inline
def _walked_count(call: _Call, count: Int) -> Int:
    """`count`, or 0 for an empty block (THE STATE WALK's absent children / sizes / inverse / probabilities_ of a
    state loaded from its model file); any other length is refused by `_take_*` in its words."""
    return 0 if call[].x.rows * call[].x.cols == 0 else count


def _import(slot: _Slot, call: _Call) raises:
    """(lane lack-a3) IMPORT of an OWNED state from its model file (`mojolearn-hdbscan-4`,
    dbscan/archive_member_density.mojo): a READ INTO the state only (module constant note HDB_BLOCK_RAW); nothing of
    the fit, its kernels or its defaults runs. SCALARS first (n_clusters_ and the five info words: the state's earlier fit, snapshot and query
    words are dropped), then the blocks by name; MEMBER_IMPORT_DONE checks the state complete (its prediction data
    included) and marks it fitted and owned: every query of it is `_query_owned`'s, over the imported words. One copy
    of each block; once per load."""
    var block = call[].block
    if block == MEMBER_BLOCK_SCALARS:
        # the export's six words, then (import only) n_exemplars: the saved exemplar head holds max(n_exemplars, 1)
        # words, so its length does not say the count; THE STATE WALK's form adds rows and features (`_export`)
        var words = call[].x.rows * call[].x.cols
        if (words != 7 and words != _WALK_SCALARS) or not call[].x.dense_host(MEMBER_F64):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an HDBSCAN state imports its scalars as seven dense host float64 words (the six "
                + "it exports, then n_exemplars), or nine (then rows and features)")
        var w = _Words(unsafe_from_address=call[].x.data)
        var n_exemplars = Int(w[unsafe_offset=6])
        _release_owned(slot, call)
        _release(slot, call)
        slot[].clear()
        var info = List[Int32](length=5, fill=0)
        for i in range(5):  # small-loop(the fit's five info words)
            info[i] = Int32(Int(w[unsafe_offset=1 + i]))
        var fit = HdbscanFitPlan(True)
        fit.restore_saved(info^, List[Int32](), List[Float32]())
        slot[].fit_plan.append(fit^)
        slot[].clusters = Int(w[unsafe_offset=0])
        slot[].exemplars = n_exemplars if n_exemplars > 0 else 0
        slot[].scalars = List[Float64]()
        if words == _WALK_SCALARS:
            slot[].rows = Int(w[unsafe_offset=7])
            slot[].features = Int(w[unsafe_offset=8])
        return  # never the completing block
    if len(slot[].fit_plan) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an HDBSCAN state imports its scalars block first")
    var n_edges = _info(slot, 4)
    var n_cond = _info(slot, 3)
    var sel = slot[].clusters
    if block == HDB_BLOCK_RAW:
        if call[].x.rows < 2 or call[].x.cols < 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an HDBSCAN state's training rows block is rows x features")
        slot[].rows = call[].x.rows
        slot[].features = call[].x.cols
        slot[].raw = _take_f32(call, slot[].rows * slot[].features, "_raw_data")
    elif slot[].rows < 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an HDBSCAN state imports its training rows block second")
    elif block == HDB_BLOCK_LABELS:
        slot[].labels = _take_i32(call, slot[].rows, "labels_")
    elif block == HDB_BLOCK_CORE:
        slot[].core = _take_f32(call, slot[].rows, "core_distances_")
    elif block == HDB_BLOCK_PROBABILITIES:
        # an empty block: the walk of a state loaded from its model file, which holds none (`_export`)
        slot[].probs = _take_f32(call, _walked_count(call, slot[].rows), "probabilities_")
    elif block == HDB_BLOCK_PARENTS:
        slot[].fit_plan[0].storage[0].tree_parents = _take_i32(call, n_edges, "parents")
    elif block == HDB_BLOCK_CHILDREN:
        # THE STATE WALK's condensed tree (the prediction step's input; empty from a state loaded from its file)
        slot[].fit_plan[0].storage[0].tree_children = _take_i32(call, _walked_count(call, n_edges), "children")
    elif block == HDB_BLOCK_SIZES:
        slot[].fit_plan[0].storage[0].tree_sizes = _take_i32(call, _walked_count(call, n_edges), "sizes")
    elif block == HDB_BLOCK_INVERSE:
        slot[].fit_plan[0].storage[0].inverse = _take_i32(call, _walked_count(call, max(sel, 1)), "inverse map")
    elif block == HDB_BLOCK_LAMBDAS:
        slot[].fit_plan[0].storage[0].tree_lambdas = _take_f32(call, n_edges, "lambdas")
    elif block == HDB_BLOCK_DEATHS:
        slot[].deaths = _take_f32(call, n_cond, "deaths")
    elif block == HDB_BLOCK_SELECTED:
        slot[].selected = _take_i32(call, max(sel, 1), "selected_clusters")
    elif block == HDB_BLOCK_OFFSETS:
        slot[].offsets = _take_i32(call, sel + 1, "exemplar_label_offsets")
    elif block == HDB_BLOCK_INDEX_INTO:
        slot[].index_into = _take_i32(call, n_edges + 1, "index_into_children")
    elif block == HDB_BLOCK_EXEMPLARS:
        var count = call[].x.rows * call[].x.cols
        var plan = HdbscanPredictionPlan(0)
        plan.storage[0].exemplars = _take_i32(call, count, "exemplar_idx")
        slot[].prediction_plan = List[HdbscanPredictionPlan]()
        slot[].prediction_plan.append(plan^)
    elif block == HDB_BLOCK_CENTROIDS or block == HDB_BLOCK_MEDOIDS:
        # lane w520-s3a: store_centers' answers (THE STATE WALK's last two blocks, the model file's `centroids` /
        # `medoids` members): k x d float32 whole, or empty (not held: the read answers scikit-learn's AttributeError)
        var words = call[].x.rows * call[].x.cols
        var name = String("centroids_") if block == HDB_BLOCK_CENTROIDS else String("medoids_")
        var taken = List[Float32]()
        if words > 0:
            if slot[].features < 1 or call[].x.rows != sel or call[].x.cols != slot[].features:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an HDBSCAN state imports " + name + " as n_clusters_ x n_features_in_ "
                    + "float32 (" + String(sel) + " x " + String(slot[].features) + "), not " + String(call[].x.rows)
                    + " x " + String(call[].x.cols))
            taken = _take_f32(call, sel * slot[].features, name)
        if block == HDB_BLOCK_CENTROIDS:
            slot[].centroids = taken^
        else:
            slot[].medoids = taken^
    elif block == HDB_BLOCK_MST:
        # lane w530-t16: gen_min_span_tree's MST table (THE STATE WALK's last block): (n_rows - 1) x 3 float64 whole,
        # or empty (not held: the read answers AttributeError)
        var mst_words = call[].x.rows * call[].x.cols
        var edges = slot[].rows - 1
        if mst_words > 0 and (call[].x.rows != edges or call[].x.cols != 3):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an HDBSCAN state imports its minimum spanning tree as (n_rows - 1) x 3 float64 ("
                + String(edges) + " x 3), not " + String(call[].x.rows) + " x " + String(call[].x.cols))
        slot[].mst_table = walk_take_f64(call[].x, "HDBSCAN", "minimum_spanning_tree_",
                                         3 * edges if mst_words > 0 else 0)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an HDBSCAN member imports no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var n = slot[].rows
    ref fs = slot[].fit_plan[0].storage[0]
    if len(slot[].options) > 7 and slot[].options[7] == 0.0:
        # THE STATE WALK of a state fitted without prediction_data (NEW word [7]): no training rows and no prediction
        # data, as its fit kept none; labels_, core_distances_, probabilities_ and the whole condensed tree instead
        # lane w19-core (cpc1-0094 c.log "HDBSCAN restore: import of block 9 (name 68)"): the walk carries the
        # children, sizes, inverse map and probabilities_ EMPTY when the state holds none (`_export`: a fit that kept
        # none of them, a state loaded from its file), so each is whole or empty here, as `_export` answers it; the
        # labels, core distances, parents and lambdas stay required
        if (n < 2 or slot[].features < 1 or len(slot[].labels) != n or len(slot[].core) != n
                or (len(slot[].probs) != n and len(slot[].probs) != 0)
                or len(fs.tree_parents) != n_edges or len(fs.tree_lambdas) != n_edges
                or (len(fs.tree_children) != n_edges and len(fs.tree_children) != 0)
                or (len(fs.tree_sizes) != n_edges and len(fs.tree_sizes) != 0)
                or (len(fs.inverse) != max(sel, 1) and len(fs.inverse) != 0)):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a loaded HDBSCAN state fitted without prediction data needs its scalars, labels_, "
                + "core_distances_, probabilities_ and the condensed tree (parents, children, lambdas, sizes, inverse)")
        _centers_settled(slot)
        slot[].owned = True
        slot[].fitted = True
        return
    if (n < 2 or len(slot[].raw) != n * slot[].features or len(slot[].labels) != n or len(slot[].core) != n
            or len(fs.tree_parents) != n_edges or len(fs.tree_lambdas) != n_edges or len(slot[].deaths) != n_cond
            or len(slot[].selected) != max(sel, 1) or len(slot[].offsets) != sel + 1
            or len(slot[].index_into) != n_edges + 1 or len(slot[].prediction_plan) == 0):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a loaded HDBSCAN state needs its scalars, training rows, labels_, core_distances_ and "
            + "every prediction-data block")
    if len(slot[].prediction_plan[0].storage[0].exemplars) != max(slot[].exemplars, 1):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a loaded HDBSCAN state's exemplar_idx block does not hold its n_exemplars")
    # SAFE INPUT (w463): the imported index words the queries use as addresses, proven once here
    hdbscan_owned_indices_check(Int(slot[].labels.unsafe_ptr()), n,
        Int(slot[].prediction_plan[0].storage[0].exemplars.unsafe_ptr()), slot[].exemplars,
        Int(slot[].selected.unsafe_ptr()), sel, Int(slot[].offsets.unsafe_ptr()), Int(slot[].index_into.unsafe_ptr()),
        Int(fs.tree_parents.unsafe_ptr()), n_edges, n_cond)
    _centers_settled(slot)
    slot[].owned = True
    slot[].fitted = True


def _centers_settled(slot: _Slot):
    """(lane w520-s3a) A loaded state's store_centers answers when the fit found no cluster: scikit-learn's empty
    (0, n_features_in_) array for each one the construction's store_centers word asks (0 None, 1 centroid, 2 medoid,
    3 both), as `_fit_owned` keeps it (one placeholder word); neither the walk nor the file carries an empty block.
    Nothing for a state with clusters (its blocks were imported whole, or it was saved before store_centers was kept,
    and the read answers AttributeError). Once per load."""
    if slot[].clusters != 0:
        return
    var centers = Int(slot[].options[11]) if len(slot[].options) > 11 else 0
    if (centers == 1 or centers == 3) and len(slot[].centroids) == 0:
        slot[].centroids = List[Float32](length=1, fill=Float32(0))
    if (centers == 2 or centers == 3) and len(slot[].medoids) == 0:
        slot[].medoids = List[Float32](length=1, fill=Float32(0))


def _release(slot: _Slot, call: _Call):
    """A query state's snapshot, released at FREE (the door's record `__del__`; quiet)."""
    if slot[].handle != 0:
        try:
            HdbscanQueryDriver(call[].route.entry.call).release(slot[].handle)
        except:
            pass
        slot[].handle = 0


def _slot_bits(call: _Call) raises -> Int:
    """What a state reads out of a caller's hand-off slot (lane w1132): approximate_predict's points, and a fit's rows where
    nothing but the fit's own programs (and a tree word's search) reads them. Both upload through `fold_x_fill`, so the slot
    is copied device to device and nothing of the state reads it after the call: prediction_data keeps a device copy of its
    own (`raw_slot`), and store_centers averages the slot (hdbscan/impl/centers.mojo; both lane w1132b). (Lane w1144) A
    matrix of distances is its own table on the device, and metric_params moves a slot's rows into another there. A door
    state's caller keeps the rows itself: those of its prediction data stay the caller's host rows. (Lane w1144) The points
    of membership_vector too, and fit_predict's labels, copied into an int32 slot where the fit makes them. Asked with the
    capabilities."""
    if call[].state == 0 or not member_handoff_route(call[].route):
        return 0
    var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    var bits = MEMBER_DEVICE_X_PREDICT
    ref o = held[].options
    if len(o) >= HDBSCAN_MEMBER_WORDS_C:
        bits |= MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_X_QUERY | MEMBER_DEVICE_DST_CODES
    if o[7] == 0.0 or len(o) >= HDBSCAN_MEMBER_WORDS_C:
        bits |= MEMBER_DEVICE_X_FIT
    return bits


def _hdbscan_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_SQUARE_FIT | MEMBER_READS_FIT_LABELS
        # MEMBER_CAN_NOTICES (lane M-HDB): an owned state keeps approximate_predict's warning (THE C FORM); a door
        # state answers MEMBER_BLOCK_NOTICES with no rows (no family door publishes HDBSCAN as a member yet:
        # bindings/member_hdbscan_boundary_door.mojo, so no caller of today pays the extra export)
        # MEMBER_CAN_IMPORT (lane lack-a3): `_import`, the model file's read into an owned state
        return (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_NOTICES
                | MEMBER_CAN_IMPORT) | _slot_bits(call)
    if operation == MEMBER_OP_NEW:
        # the door's ten words, or THE C FORM's fifteen (the schema's derived word 10: the constructor's device given;
        # [11] store_centers, lane w520-s3a; [12] gen_min_span_tree, lane w530-t16; [13] algorithm and [14]
        # leaf_size, lane w749b)
        # (lane w997: THE C FORM's fifteen and, with metric_params, their tail: neighbors/metric_space.mojo THE WORDS)
        var count = call[].param_count if call[].param_count >= HDBSCAN_MEMBER_WORDS_C else HDBSCAN_MEMBER_WORDS
        var words = _words(call, count, "member")
        if Int(words[unsafe_offset=0]) != HDBSCAN_MEMBER_KIND:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: HDBSCAN member kind " + String(Int(words[unsafe_offset=0])) + " is not published")
        call[].state = _mint(words, count)
        return 0
    if operation == MEMBER_OP_FREE:
        var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        _release_owned(held, call)  # THE C FORM's one snapshot, on the query entry (none: one compare)
        _release(held, call)
        var gone = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        gone.clear_owned()  # (and the training rows it kept on the device, lane w1132b)
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        call[].classes = 0
        call[].out_cols = 1
        # (lane GENFIX3: the core's RESULT sizing, core/member_host_door.mojo `member_host_call_result`, asks with the
        # call's option words too: MEMBER_FIT_OPTIONS is not part of the operation asked)
        var asked = call[].flags & ~(MEMBER_FAMILY_QUERY | MEMBER_FIT_OPTIONS)
        call[].out_dtype = MEMBER_I32 if asked == MEMBER_OP_PREDICT else MEMBER_F32
        if (call[].flags & MEMBER_FAMILY_QUERY) != 0 and asked == MEMBER_OP_TRANSFORM and call[].state != 0:
            # THE C FORM: a membership query's width is the fitted state's n_clusters_ (its rows are the points', or
            # the fit's rows for all_points_membership_vectors), asked with the query (lane M-HDB SHARED NEED: the
            # sizing rule that asks the member)
            var asked_slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
            if not asked_slot[].fitted:
                # the query's own not-fitted words (the door's: hdbscan/hdbscan_admit.mojo; audit lane AUDIT-P3-M-HDB:
                # the member's generic NotFittedError text)
                raise Error(hdbscan_query_not_fitted(String("membership_vector") if call[].block == HDB_QUERY_MEMBERSHIP
                    else String("all_points_membership_vectors")))
            call[].out_cols = asked_slot[].clusters
            # lane GENFIX3 (AUDIT-W2-CORE "MEMBERS"): the rows too, so the core can size the X-less
            # all_points_membership_vectors (the fit's rows) and membership_vector (X's rows) in a RESULT
            call[].dst.rows = asked_slot[].rows if call[].block == HDB_QUERY_ALL_POINTS else call[].x.rows
            if asked_slot[].owned and not _host(call) and member_handoff_route(call[].route):
                member_second_there(call)  # (lane w1144) the memberships are left in a slot, from the state's snapshot
        elif (call[].flags & MEMBER_FAMILY_QUERY) != 0 and asked == MEMBER_OP_PREDICT and (
                call[].block == HDB_QUERY_CUT and call[].state != 0):
            var cut_slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
            if not cut_slot[].fitted:
                raise Error(hdbscan_query_not_fitted(String("dbscan_clustering")))
            call[].dst.rows = cut_slot[].rows  # (lane w1107) one label a row of the fit
        elif (asked == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) == 0 and call[].state != 0
                and _STORE.state(call[].state)[].owned and not _host(call) and member_handoff_route(call[].route)):
            # (lane w1132c) approximate_predict leaves its labels and its probabilities in two slots, from one run on the
            # state's snapshot (hdbscan/impl/detail/predict.mojo `approximate_predict_snapshot`)
            member_second_there(call)
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        if _door_fit(call):
            _fit(slot, call)
        else:
            _fit_owned(slot, call)
    elif operation == MEMBER_OP_TRANSFORM and (call[].flags & MEMBER_FAMILY_QUERY) != 0 and not (
            call[].block == HDB_QUERY_MEMBERSHIP or call[].block == HDB_QUERY_ALL_POINTS):
        # a C caller names a query by its word: only the two membership queries are TRANSFORM queries (the door's
        # family-local steps, the prediction data and the captures, are never a query)
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: HDBSCAN has no TRANSFORM query " + String(call[].block))
    elif operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0 and call[].block == HDB_QUERY_CUT:
        _cut_owned(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _query(slot, call, HDBSCAN_QUERY_APPROXIMATE)
    elif operation == MEMBER_OP_TRANSFORM and call[].block == HDB_PREDICTION:
        _prediction(slot, call)
    elif operation == MEMBER_OP_TRANSFORM and call[].block == HDB_FIT_CAPTURE:
        _fit_capture(slot, call)
    elif operation == MEMBER_OP_TRANSFORM and call[].block == HDB_PREDICTION_CAPTURE:
        _prediction_capture(slot, call)
    elif operation == MEMBER_OP_TRANSFORM and call[].block == HDB_QUERY_MEMBERSHIP:
        _query(slot, call, HDBSCAN_QUERY_MEMBERSHIP)
    elif operation == MEMBER_OP_TRANSFORM and call[].block == HDB_QUERY_ALL_POINTS:
        _query(slot, call, HDBSCAN_QUERY_ALL_POINTS)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_EST, operation)
    return 0


def hdbscan_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the Hdbscan family (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = _Call(unsafe_from_address=address)
        # (lane w1132) a hand-off X of a fit or of approximate_predict: its word stands in the call until the operation
        # answered (one compare for host rows); the member tests the rows itself, in the words of host rows
        var handed = MemberHanded(call, operation, _EST, True, True, True)
        # (lane w1132c) approximate_predict's two answers in slots, their words in the views' places; (lane w1144) a
        # membership query's one, and fit_predict's labels
        var left = MemberHandedDst(call, operation, _EST, True)
        var second = MemberHandedSecond(call)
        var word = 0
        try:
            if left.predicts and not left.open_codes(call):
                left.refuse(String(_EST), True)
            word = _hdbscan_member(operation, address)
        finally:
            second.close(call)
            left.close(call)
            handed.close(call)
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # (lock word; the first query's snapshot is published under it, first one wins: lane leftovers-a), the
            # resident registry (hdbscan/impl/detail/resident.mojo: its lock word), the API tables and contexts
            # (published once; used under the device-work lock). The "snapshots under the GIL" are copies of the
            # caller's own arrays, kept per state. So its C calls take no process lock.
            word |= MEMBER_GIL_FREE
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
