# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DBSCAN and KernelDensity as MEMBERS (core/member_abi.mojo, MEMBER-ABI-V2.md).

One entry, `density_member_v2`, named by the member route rows of both
columns. It runs the
family's existing typed RUN (`DBSCANNativeDriver`, core/dbscan_native_api.mojo:
fit, core count, core gather, the core-row queries and their resident copy)
over the DBSCAN entry of the `DeviceRoute` it is handed: `route.entry` is the
image's `dbscan_native_api_v1` entry, `route.flags` that entry's capability
word (`DBSCAN_CAP_*`, read once by the caller's UNPACK). For KernelDensity
`route.entry` is the image's `kde_native_api_v1` entry (core/kde_native_api.mojo
`KDENativeDriver`: prepare / release / query / resident query, the requests
of neighbors/neighbors_kde_run.mojo) and `route.flags` its `KDE_CAP_*` word.
No other route slot is read. No kernel is touched.

Kinds (MEMBER_OP_NEW word [0]): 1 DBSCAN (its `predict` serves only a fit
with prediction_data=True; otherwise it is the class's own refusal);
0 KernelDensity (fit, score_samples, score:
no predict; a grid search over its bandwidth scores it).

KernelDensity NEW parameters (Float64 words, 4): [0] 0, [1] bandwidth (a
float; a rule name is the class's own refusal), [2] kernel (0 'gaussian',
1 'tophat', 2 'epanechnikov', 3 'exponential', 4 'linear', 5 'cosine'),
[3] metric (0 'euclidean', 1 'l2', 2 'sqeuclidean', 3 'l1', 4 'cityblock',
5 'manhattan', 6 'chebyshev', 7 'cosine', 8 'minkowski'). metric_params
is the tail [8 ..] of neighbors/metric_space.mojo THE WORDS, given with the
names of the tables only (lane w849; [4 .. 7] are then 0). A kernel or metric
name outside these tables is -1 and its text follows (lane mf-clu6):
[4] the kernel name's byte count, [5] the metric name's, then each name's
UTF-8 bytes packed from a fresh word (core/cluster_member_words.mojo). The
names are built once at NEW and handed to the entry by name, as the class's
door hands them, so an unknown name meets the entry's own refusal. KernelDensity is LAZY: fit BORROWS X
and the sample weights (no copy: the class's own fit copies X into `_x` on
every fit), so THE CALLER KEEPS X AND THE WEIGHTS ALIVE AND UNCHANGED UNTIL
THIS STATE IS FREED OR REFITTED (the member ABI's view lifetime); the first
MEMBER_OP_EXPORT of the training block copies X (and the weights) into the
state once, and the state reads its own copy from then on. Weights are
checked as the class checks them (finite, none negative, one positive).
score_samples writes float32 log densities (rows x 1); score sets
`call.value` to their sum, folded by the entry (the class's `score`). A
state on a KDE_CAP_RESIDENT image uploads its training set once (first
query) and releases it at refit, import or free. Blocks by index: 0
`MEMBER_BLOCK_FAMILY + 4` float32 rows x features, the training rows;
1 `MEMBER_BLOCK_FAMILY + 5` float32 1 x rows, the weights (empty: none);
2 `MEMBER_BLOCK_SCALARS` float64 [rows, features]. An import needs 0 and 2.

DBSCAN MEMBER_OP_NEW parameters (Float64 words, 7 or 8): [0] 1, [1] eps,
[2] min_samples, [3] metric code (the estimator's `dbscan_metric_code`, or a
Minkowski power's word, neighbors/minkowski_cells.mojo;
'precomputed' reads X as the n x n distance matrix and is refused in the
door's words when it is not square or holds a negative distance), [4]
algorithm code (`dbscan_method_code`), [5] max_iterations (0 for None), [6]
max_mbytes_per_batch (0: the provider's own budget), [7] prediction_data
(0/1; absent: 1). The estimator's settings refuse prediction_data=True with
'precomputed', so a precomputed member never predicts (lane mf-clu6).
A clusterer, not a classifier: `y` is not read, `classes` is 0.

Views: X dense row-major host float32, BORROWED for the call (never copied:
the entry reads the caller's words; the fitted state keeps only the core
rows the class's `components_` keeps), admitted finite by the caller's
UNPACK. Sample weights (fit only) a dense host float32 vector
(MEMBER_CAN_SAMPLE_WEIGHT). No row or column index, no device-home view:
refused in words.

Outputs: predict writes int32 labels (rows x 1): the nearest core sample's
label within eps, -1 for noise, every row -1 when the fit found no core
sample. `call.fit_output = MEMBER_OP_PREDICT` writes the training labels
(`labels_`, fit_predict) in the fit call.

Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), in index order:
0 `MEMBER_BLOCK_FAMILY` int32 1 x rows, the training labels (empty after an
import that did not give them);
1 `MEMBER_BLOCK_FAMILY + 1` int32 1 x m, the core sample indices;
2 `MEMBER_BLOCK_FAMILY + 2` float32 m x features, the core rows (components);
3 `MEMBER_BLOCK_FAMILY + 3` int32 1 x m, the core rows' labels;
4 `MEMBER_BLOCK_SCALARS` float64 [n_iter, features].
An import needs blocks 1, 2, 3 and 4.

The fitted state is OWNED here, in a process-wide store of fixed chunks: a
slot never moves once minted, so an operation runs on its slot without the
store's lock (the lock covers mint, free and the handle lookup). A state on a
GPU image keeps its core rows resident after its first query (one upload per
fitted state, as the estimator's own resident owner), released at its next
fit, import or free. Serial by nature here: the store's bookkeeping.
"""
from core.abi.abi_reads import MEMBER_READS_SQUARE_FIT, MEMBER_READS_FIT_LABELS
from std.memory import ArcPointer, unsafe_memcpy
from cluster.dbscan_door_run import (
    dbscan_fit_request, dbscan_core_request, dbscan_check_x, dbscan_check_square, dbscan_check_distances,
)
from core.admitted_input import admitted_check_weights_f32
from core.admitted_refusals import admitted_finite_refuse, admitted_finite_wording
from core.host_finite_scan import host_all_finite_f32
from core.reference_query_admit import reference_query_finite
from core.cluster_member_words import member_words_byte_slots, member_words_take_text
from kde.kde_native_api import KDENativeDriver, KDE_CAP_RESIDENT, KDE_CAP_DEV_STORE
from core.abi.abi_core import MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MEMBER_SCOPE_NONE
from core.member_dtypes import MEMBER_I64
from core.member_scope_rows import MemberScopeRows, member_scope_rows, member_scope_rows_done
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT
from core.abi.abi_core import MEMBER_HOME_HANDOFF
from core.abi.abi_residency import MEMBER_DEVICE_DST_CODES, MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_W_FIT
from core.admitted_weights import WEIGHTS_WORDS_NEGATIVE
from core.member_handed_dst import MemberHandedDst, member_second_there
from core.io.io_enter import MemberHanded, member_handoff_fit, member_handoff_enter
from core.io.io_core import (
    MemberHandoff, member_handoff_free, member_handoff_new, member_handoff_route, member_x_word, member_handoff_finite,
    member_word_view,
)
from core.io.io_tests import member_handoff_marks, HANDED_NEGATIVE, HANDED_NONFINITE
from core.io.io_words import HANDED_W_NEGATIVE, HANDED_W_NONFINITE, HANDED_W_POSITIVE, member_handoff_weight_marks
# lane w1132b: a KernelDensity's training rows in a slot of the state's own
from core.arena_cache_run import arena_cache_free, arena_store_read
from core.entry_table import EntryRef, entry_ref_unresolved
from core.io.io_block import member_handoff_copy
# lane w1144: the first row of a slot
from core.io.io_fit_output import member_handoff_adopt
from core.io.io_inspection import member_handoff_part
from core.member_predict_dst import MemberLeft
from core.member_fold_x import (  # lane w1011: a tree fit's fold rows; audit w1011a: and their weights
    MemberFoldColumn, MemberFoldX, member_fold_column_close, member_fold_column_open, member_fold_x_close, member_fold_x_open,
)
from core.admitted_rows_gather import admitted_gather_rows_f32, ARG_OUT_OF_RANGE
from neighbors.neighbors_kde_run import (
    kde_fit_key, kde_prepare_request, kde_query_request, kde_resident_query, kde_refuse_unfitted, kde_refuse_features,
)
from dbscan.dbscan_native_api import (
    DBSCANNativeDriver, DBSCANFitWorkspace, DBSCANGatherRequest, DBSCANReferenceRequest, DBSCANQueryRequest,
    DBSCANResidentQuery, DBSCAN_CAP_FOLD_X, DBSCAN_CAP_RESIDENT, DBSCAN_CAP_DEV_STORE, dbscan_empty_labels,
)
from cluster.dbscan_door_run import DBSCAN_METRIC_COSINE, DBSCAN_METRIC_PRECOMPUTED
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_HOME_DEVICE, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT,
    MEMBER_OP_PREDICT, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_OP_SCORE, MEMBER_OP_SCORE_SAMPLES,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_SAMPLE_WEIGHT,
    MEMBER_CAN_SCORE, MEMBER_CAN_SCORE_SAMPLES, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX,
    MEMBER_IMPORT_DONE, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.abi.abi_core import MEMBER_BORROWS_FIT, MEMBER_EXPORT_OWN, MEMBER_FAMILY_QUERY
from core.abi.abi_core import MEMBER_X_UNTESTED
from core.sparse_admit import SPARSE_REACH, sparse_distances_from, sparse_distances_shown
from core.abi.abi_core import MEMBER_GIL_FREE
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from kde.kde_native_api import KDESampleRequest
from core.member_dtypes import MEMBER_ROWS_EMPTY
from neighbors.neighbors_kde_run import kde_query_finite_status
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import shared_slot_unlock
from cluster.resident_handle import resident_handle_keep, resident_handle_seen
from core.member_store import MemberStore
from checks.numerics import identical_pow64  # w520-s2: the bandwidth rules' power, the same bits on every host
# lane w709: metric_params, the rows of a fit and of a predict in the metric's space
from neighbors.metric_space import (
    MetricSpace, metric_space_take, metric_space_build, metric_space_overflow, MSPACE_TAIL, MSPACE_TAIL_VALUES,
    MSPACE_FORM_NONE,
)
from dbscan.dbscan_native_api import DBSCANSpaceRequest
# lane w849: KernelDensity's metric_params
from kde.kde_power_words import kde_is_power_metric, kde_metric_power, kde_power_metric
from neighbors.neighbors_entry_table import nb_metric_space_call
from neighbors.minkowski_cells import dbscan_is_minkowski, dbscan_minkowski_power
# lane w749b: algorithm='kd_tree' / 'ball_tree' of KernelDensity and DBSCAN through the one neighbour-search entry
from cluster.neighbor_search import (
    NeighborSearch, neighbor_density_walks, neighbor_search_drop, neighbor_tree_build, neighbor_tree_density,
    neighbor_tree_radius,
    NEIGHBOR_EXEC_ALL, NEIGHBOR_EXEC_ALGORITHM, NEIGHBOR_EXEC_COLUMN, NeighborHanded, neighbor_tree_radius_handed,
)
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST  # lane w997: the column whose tree answer stays on the device
# audit w997a: metric_params' moved rows left on the device for the fit; lane w1149: fit_predict's labels_, a constant label
from neighbors.handed_slot import HandedSlot, handed_attribute_home, handed_constant
from cluster.neighbor_words import (
    NEIGHBOR_ALGORITHM_BALL_TREE, NEIGHBOR_ALGORITHM_BRUTE, NEIGHBOR_ALGORITHM_KD_TREE, neighbor_algorithm_refuse,
    neighbor_pairwise_code, neighbor_tree_serves,
)
# DBSCAN under the metrics of pairwise_distances: their distances once a fit, read as a precomputed matrix
from core.pairwise_ask import PAIRWISE_METRIC_BASE, PairwiseAsk, pairwise_ask_of_words
from neighbors.impl.distance.detail.distance_cells import PD_METRIC_COUNT, pd_metric_name
from neighbors.square_distances import SquareDistances
from core.member_history import fit_option
from core.shared_slot import shared_slot_wait_lock
from neighbors.impl.distance.detail.distance_ops import DIST_L1, DIST_L2_SQRT_EXPANDED, DIST_LINF, DIST_LP_UNEXPANDED
from dbscan.dbscan_native_api import DBSCANGivenRequest, DBSCANLabelRequest

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _EST = "DBSCAN"
comptime _KIND_DBSCAN = 1
# The scope cache's family prefix of the estimators image's store (glm/estimators_store.mojo
# ESTIMATORS_STORE_PREFIX; not imported: that module is GPU-only), shared by KernelDensity and DBSCAN.
comptime _KDE_PREFIX = "estimators"
comptime _KIND_KDE = 0
comptime _BLOCK_TRAIN = MEMBER_BLOCK_FAMILY + 4
comptime _BLOCK_WEIGHTS = MEMBER_BLOCK_FAMILY + 5
# KernelDensity.sample's family-local query word (`call.block` of a PREDICT; core/schema/density.json query 70; lane
# P3-M-MIX; no export block takes it). Its option words (MEMBER_FIT_OPTIONS): [0] n_samples, [1] random_state (-1:
# None).
comptime KDE_SAMPLE = MEMBER_BLOCK_FAMILY + 6
#: w520-s2: KernelDensity's `bandwidth_` (by name only, not in the index walk): float64 1 x 1, the bandwidth the fit
#: used (the given float, or scikit-learn's 'scott' / 'silverman' rule of the fitted rows and features).
comptime _BLOCK_BANDWIDTH = MEMBER_BLOCK_FAMILY + 7
# scikit-learn's KernelDensity.sample draws from the 'gaussian' and 'tophat' kernels only and raises a bare
# NotImplementedError for the others (sklearn/neighbors/_kde.py `sample`); its words, with the reason named.
comptime KDE_SAMPLE_TEXT = ("NotImplementedError: KernelDensity.sample draws from the 'gaussian' and 'tophat' kernels "
    + "only, as scikit-learn's does")
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _BLOCK_LABELS = MEMBER_BLOCK_FAMILY
comptime _BLOCK_INDICES = MEMBER_BLOCK_FAMILY + 1
comptime _BLOCK_COMPONENTS = MEMBER_BLOCK_FAMILY + 2
comptime _BLOCK_CORE_LABELS = MEMBER_BLOCK_FAMILY + 3
# lane w997: DBSCAN's `execution_` (FAMILY + 4 .. + 8 are KernelDensity's blocks of this family), a view of
# `tree_report`; read by its number only, never walked by a save
comptime _BLOCK_EXECUTION = MEMBER_BLOCK_FAMILY + 9
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


struct DensityMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var kind: Int
    # KernelDensity: its words, the names built once at NEW, the training
    # rows and weights (borrowed addresses after a fit, else the state's own
    # copies below; 0: none) and their counts.
    var bandwidth: Float64
    # w520-s2: scikit-learn's bandwidth rule (0 a given float, 1 'scott', 2 'silverman': NEW word [1] -1 / -2),
    # resolved into `bandwidth` at every fit and import from the rows and features (`_kde_bandwidth_resolve`); the
    # value `bandwidth_` reads (`_BLOCK_BANDWIDTH`), one word
    var bandwidth_rule: Int
    var bandwidth_word: List[Float64]
    var kernel: String
    var kde_metric: String
    var train: Int
    # KernelDensity fitted on rows in a hand-off slot (lane w1132b): the state's own copy of them on the device, slot
    # `x_slot` of `x_store` (-1: none; `train` is its negative word, core/fold_x_word.mojo), which the resident fit is
    # prepared from; an export reads it home once (`_kde_own`). The next fit, import or free frees it.
    var x_slot: Int
    var x_store: EntryRef
    var w_slot: Int  # ... and of their sample weights, in the same store (-1: none; `weights` its negative word)
    var weights: Int
    var rows: Int
    var train_owned: List[Float32]
    var weights_owned: List[Float32]
    var eps: Float64
    var min_samples: Int
    var metric: Int
    var method: Int
    var cap: Int
    var budget: Int
    var predicting: Bool
    var fitted: Bool
    var features: Int
    # The resident core-row handle of a GPU image (-1: none minted).
    var handle: Int
    var labels: List[Int32]
    var indices: List[Int32]
    var components: List[Float32]
    var core_labels: List[Int32]
    var scalars: List[Float64]
    # DBSCAN's metric_params (lane w709): the values as given and the last map made from them. A fit moves its rows from
    # its own first row, a predict its core rows and queries from the first core row (`core_moved`, made at the first
    # predict of a fit or an import): each search compares rows moved alike
    var space: MetricSpace
    var core_moved: List[Float32]
    # (lane w1144) `core_moved` of a KernelDensity whose rows lie in a slot: the moved rows in another, the state's own
    var moved_there: List[ArcPointer[MemberLeft]]
    # THE TREE WORDS (lane w749b; cluster/neighbor_search.mojo). KernelDensity: `tree.algorithm` (0 the estimator's
    # own sum: 'auto' and 'brute'; 2 'kd_tree', 3 'ball_tree'), its leaf size, atol and rtol, taken at fit from the
    # FIT option words and kept in `tree_words` for the save walk (_BLOCK_KDE_TREE); the tree is built at the first
    # score that walks it (`_kde_tree_scores`, under `tree_lock`) and dropped at every fit, import and free.
    # DBSCAN: `tree.algorithm` from NEW word [4] (2, 3), its leaf size from the FIT option word 0; the tree lives
    # for the fit only.
    var tree: NeighborSearch
    var tree_lock: Int64
    var kde_atol: Float64
    var kde_rtol: Float64
    var tree_words: List[Float64]
    # DBSCAN's `execution_` (lane w997; _BLOCK_EXECUTION): the four execution words of the last fit's neighbourhood
    # search (cluster/neighbor_search.mojo NEIGHBOR_EXEC_*), kept here because a tree-word fit drops its tree, and
    # the search's own words with it, before its stages run
    var tree_report: List[Int32]
    # True from a fit made in this process to the state's next fit, import or free: `execution_` exists then
    var searched_fit: Bool
    # DBSCAN under a metric of pairwise_distances (`_pairwise_metric`): the metric and its keywords as its fit asks them
    var asked: PairwiseAsk

    def __init__(out self):
        self.asked = PairwiseAsk()
        self.tree_report = List[Int32](length=NEIGHBOR_EXEC_ALL, fill=Int32(0))
        self.searched_fit = False
        self.tree = NeighborSearch()
        self.tree_lock = 0
        self.kde_atol = 0.0
        self.kde_rtol = 0.0
        self.tree_words = List[Float64](length=4, fill=0.0)
        self.kind = -1
        self.bandwidth = 0.0
        self.bandwidth_rule = 0
        self.bandwidth_word = List[Float64](length=1, fill=0.0)
        self.kernel = String("")
        self.kde_metric = String("")
        self.train = 0
        self.x_slot = -1
        self.x_store = entry_ref_unresolved()
        self.w_slot = -1
        self.weights = 0
        self.rows = 0
        self.train_owned = List[Float32]()
        self.weights_owned = List[Float32]()
        self.eps = 0.0
        self.min_samples = 0
        self.metric = 0
        self.method = 0
        self.cap = 0
        self.budget = 0
        self.predicting = True
        self.fitted = False
        self.features = 0
        self.handle = -1
        self.labels = List[Int32]()
        self.indices = List[Int32]()
        self.components = List[Float32]()
        self.core_labels = List[Int32]()
        self.scalars = List[Float64]()
        self.space = MetricSpace()
        self.core_moved = List[Float32]()
        self.moved_there = List[ArcPointer[MemberLeft]]()

    def clear(mut self):
        self.fitted = False
        self.searched_fit = False
        self.core_moved = List[Float32]()
        self.moved_there = List[ArcPointer[MemberLeft]]()
        self.features = 0
        self.train = 0
        self.weights = 0
        self.rows = 0
        self.train_owned = List[Float32]()
        self.weights_owned = List[Float32]()
        self.labels = List[Int32]()
        self.indices = List[Int32]()
        self.components = List[Float32]()
        self.core_labels = List[Int32]()
        self.scalars = List[Float64]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# DensityMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's cleared lists are freed after the unlock; THE FIRST-QUERY RACE takes the same word through
# `lock_word()`). V3: the store became MemberStoreTable[DensityMemberSlot] (generation / live moved from the slot to
# the store's cell); name and version moved together.
# V4 (w520-s2): the slot's `bandwidth_rule` and `bandwidth_word` (KernelDensity's 'scott' / 'silverman', bandwidth_).
# V5 (lane w709): the slot's `space` and `core_moved` (DBSCAN's metric_params).
# V6 (lane w749b): the slot's `tree`, `tree_lock`, `kde_atol`, `kde_rtol` and `tree_words` (the tree words).
# V7 (lane w997): the slot's `tree_report` (DBSCAN's execution_), and the search's execution words are four.
# V8 (lane w1132b): the slot's `x_slot` and `x_store` (KernelDensity's training rows left on the device).
# V9 (lane w1132c): the slot's `w_slot` (their sample weights there too).
# V10 (lane w1144): the slot's `moved_there` (metric_params' moved rows there too).
# V11 (lane w1289c): the slot's `asked` (DBSCAN's metrics of pairwise_distances).
comptime _STORE = MemberStore[DensityMemberSlot, "MojolearnDensityMemberStoreV11", 11, "DBSCAN", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[DensityMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _Words = MutPointer[Float64, MutUntrackedOrigin]


def _pairwise_metric(metric: Int) -> Bool:
    """Whether a DBSCAN metric word is a metric of pairwise_distances the fit has no kernel of its own for
    (core/pairwise_ask.mojo PAIRWISE_METRIC_BASE + its PD_* code; a Minkowski power's word is far above them)."""
    return metric >= PAIRWISE_METRIC_BASE and metric < PAIRWISE_METRIC_BASE + PD_METRIC_COUNT


def _mint(words: _Words, count: Int) raises -> Int:
    """A new state holding the kind's parameter words (built here, outside the store's lock; a default state is
    clear, with no resident handle)."""
    var state = DensityMemberSlot()
    state.kind = Int(words[unsafe_offset=0])
    if state.kind == _KIND_KDE:
        state.bandwidth = words[unsafe_offset=1]
        if words[unsafe_offset=1] < 0.0:
            # w520-s2: 'scott' (-1) or 'silverman' (-2), resolved at fit (`_kde_bandwidth_resolve`)
            state.bandwidth_rule = Int(-words[unsafe_offset=1])
            state.bandwidth = 0.0
        if words[unsafe_offset=2] < 0.0 or words[unsafe_offset=3] < 0.0:
            var kernel_bytes = Int(words[unsafe_offset=4])
            var metric_at = 6 + member_words_byte_slots(kernel_bytes)
            state.kernel = (member_words_take_text(Int(words), 6, kernel_bytes) if words[unsafe_offset=2] < 0.0
                else _kde_kernel_name(Int(words[unsafe_offset=2])))
            state.kde_metric = (member_words_take_text(Int(words), metric_at, Int(words[unsafe_offset=5]))
                if words[unsafe_offset=3] < 0.0 else _kde_metric_name(Int(words[unsafe_offset=3])))
        else:
            state.kernel = _kde_kernel_name(Int(words[unsafe_offset=2]))
            state.kde_metric = _kde_metric_name(Int(words[unsafe_offset=3]))
            if count >= MSPACE_TAIL_VALUES:  # lane w849: metric_params, of 'minkowski' only (the schema's hook)
                state.space = metric_space_take(words, count, MSPACE_FORM_NONE)
                if words[unsafe_offset=MSPACE_TAIL + 2] != 0.0:
                    state.kde_metric = kde_power_metric(words[unsafe_offset=MSPACE_TAIL + 2])
    else:
        state.eps = words[unsafe_offset=1]
        state.min_samples = Int(words[unsafe_offset=2])
        state.metric = Int(words[unsafe_offset=3])
        state.method = Int(words[unsafe_offset=4])
        state.cap = Int(words[unsafe_offset=5])
        state.budget = Int(words[unsafe_offset=6])
        state.predicting = count < 8 or words[unsafe_offset=7] != 0.0
        if _pairwise_metric(state.metric):
            var given = List[Float64](capacity=count)
            for k in range(count):  # small-loop(the NEW words, once per construction)
                given.append(words[unsafe_offset=k])
            state.asked = pairwise_ask_of_words(given, state.metric, 0.0, MSPACE_TAIL)
        elif count > MSPACE_TAIL:
            state.space = metric_space_take(words, count, MSPACE_FORM_NONE)  # lane w709: metric_params
    return _STORE.mint(state^)


def _driver(call: _Call) -> DBSCANNativeDriver:
    return DBSCANNativeDriver(call[].route.entry.call)


def _kde_kernel_name(code: Int) raises -> String:
    var names: List[String] = ["gaussian", "tophat", "epanechnikov", "exponential", "linear", "cosine"]
    if code < 0 or code >= len(names):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: KernelDensity kernel code " + String(code) + " is not one of 0 .. 5")
    return names[code]


def _kde_metric_name(code: Int) raises -> String:
    var names: List[String] = ["euclidean", "l2", "sqeuclidean", "l1", "cityblock", "manhattan", "chebyshev",
        "cosine", "minkowski"]
    if code < 0 or code >= len(names):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: KernelDensity metric code " + String(code) + " is not one of 0 .. 8")
    return names[code]


# ---------------------------------------------------------------- KernelDensity's tree words (lane w749b)
# algorithm='kd_tree' / 'ball_tree' (AGENTS.md part 2 "A name runs what it names"; scikit-learn's KernelDensity
# builds that tree at fit and scores with `tree_.kernel_density(X, h, kernel, atol * N, rtol, return_log=True) -
# log(N)`). Here the tree is the one of cluster/space_tree*.mojo through the one neighbour-search entry
# (cluster/neighbor_search.mojo), with the estimator's leaf_size, metric and sample weights, on this library's
# column. WHAT ANSWERS A SCORE is the tree module's own rule of its kernel_density (`neighbor_density_walks`):
#   under a tolerance (atol or rtol above 0) on a tree large enough for a walk to pay, score_samples WALKS THE TREE
#   (`neighbor_tree_density`: a node beyond a compact kernel's support, or whose largest possible term is at most
#   the cut, is not read): an estimate within the tolerance, as scikit-learn's;
#   with atol = rtol = 0, and on a tree too small to walk, the tree's kernel_density is by definition this
#   estimator's own sum over the rows in the caller's order (audit w748a), so the estimator's score body answers
#   and no tree is built: the answer is bit for bit the brute-force one.
# `score` (the total) always sums the exact log densities, which meet every tolerance (the walk's answer has no
# device fold of its own; a host pass over the downloaded scores is not made).
# The four words reach the fit as FIT option words (the NEW words end in the names' text) and are saved as one
# block of the walk (_BLOCK_KDE_TREE), so a loaded model scores as it was fitted.
comptime _KDE_OPTION_ALGORITHM = 0
comptime _KDE_OPTION_LEAF_SIZE = 1
comptime _KDE_OPTION_ATOL = 2
comptime _KDE_OPTION_RTOL = 3
#: float64 1 x 4 [algorithm (2 'kd_tree', 3 'ball_tree'), leaf_size, atol, rtol]: the fourth and last block of a
#: tree-word KernelDensity state's save walk; a state on 'auto' / 'brute' walks its three blocks
comptime _BLOCK_KDE_TREE = MEMBER_BLOCK_FAMILY + 8


def _kde_tree_code(metric: String) -> Int:
    """The tree's distance code of a KernelDensity metric name, -1 where no tree searches it ('sqeuclidean' and
    'cosine' are not metrics of a tree; the bare name 'minkowski' is p = 2, another power has its own name,
    kde/kde_power_words.mojo)."""
    if metric == "euclidean" or metric == "l2" or metric == "minkowski":
        return DIST_L2_SQRT_EXPANDED
    if kde_is_power_metric(metric):
        return DIST_LP_UNEXPANDED
    if metric == "l1" or metric == "cityblock" or metric == "manhattan":
        return DIST_L1
    if metric == "chebyshev":
        return DIST_LINF
    return -1


def _kde_kernel_code(kernel: String) -> Int:
    """KernelDensity's kernel code of a name (0 'gaussian' .. 5 'cosine', the tree's own codes), -1 for another."""
    var names: List[String] = ["gaussian", "tophat", "epanechnikov", "exponential", "linear", "cosine"]
    for code in range(len(names)):  # small-loop(the six kernel names, once per fit or score call)
        if names[code] == kernel:
            return code
    return -1


def _kde_tree_words(slot: _Slot, call: _Call) raises -> List[Float64]:
    """A fit's tree words from its FIT option words: [algorithm, leaf_size, atol, rtol], all 0 for 'auto' / 'brute'
    (and for a caller that sends no option words: the estimator's own sum, as before this lane). A tree named with
    a metric its tree does not search is refused here by name, before the fit changes the state. Once per fit."""
    var words = List[Float64](length=4, fill=0.0)
    var algorithm = Int(fit_option(call, _KDE_OPTION_ALGORITHM))
    if algorithm != NEIGHBOR_ALGORITHM_KD_TREE and algorithm != NEIGHBOR_ALGORITHM_BALL_TREE:
        return words^
    if not neighbor_tree_serves(algorithm, _kde_tree_code(slot[].kde_metric)):
        neighbor_algorithm_refuse("KernelDensity", algorithm, slot[].kde_metric)
    var leaf = fit_option(call, _KDE_OPTION_LEAF_SIZE)
    words[0] = Float64(algorithm)
    words[1] = leaf if leaf >= 1.0 else 40.0
    words[2] = fit_option(call, _KDE_OPTION_ATOL)
    words[3] = fit_option(call, _KDE_OPTION_RTOL)
    return words^


def _kde_tree_take(slot: _Slot, words: List[Float64]) raises:
    """A fit's or an import's tree words into the state; the tree over the rows it replaces is dropped (a GPU
    library's releases its device words). One compare for a state that had no tree."""
    neighbor_search_drop(slot[].tree)
    var algorithm = Int(words[0])
    if algorithm != NEIGHBOR_ALGORITHM_KD_TREE and algorithm != NEIGHBOR_ALGORITHM_BALL_TREE:
        algorithm = NEIGHBOR_ALGORITHM_BRUTE
    slot[].tree.algorithm = algorithm
    slot[].tree.leaf_size = Int(words[1]) if words[1] >= 1.0 else 40
    slot[].kde_atol = words[2]
    slot[].kde_rtol = words[3]
    for i in range(4):  # small-loop(the four tree words)
        slot[].tree_words[i] = words[i]


def _kde_tree_scores(slot: _Slot, call: _Call, x: MemberScopeRows, dst: Int) raises:
    """score_samples of a tree-word state under a tolerance: the state's tree (built once, at the first such score
    since the fit or import, over the training rows and weights the state holds, under `tree_lock`: two threads'
    first scores build once), then `neighbor_tree_density` into the caller's buffer or hand-off slot. The training rows,
    the queries (lane w1144) and the weights (lane w1179) are host words or a slot's."""
    var d = slot[].features
    var queries = x.rows
    if (call[].flags & MEMBER_X_UNTESTED) != 0:
        admitted_finite_refuse(kde_query_finite_status(x.source, queries * d), "KernelDensity")
    var kind = slot[].tree.algorithm
    if not (slot[].tree.built and slot[].tree.built_kind == kind):
        var lock = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].tree_lock)))
        shared_slot_wait_lock(lock)
        try:
            if not (slot[].tree.built and slot[].tree.built_kind == kind):
                neighbor_tree_build(slot[].tree, "KernelDensity", kind, _kde_searched(slot), slot[].rows, d,
                                    _kde_tree_code(slot[].kde_metric),
                                    Float64(kde_metric_power(slot[].kde_metric, Float32(2.0))), slot[].weights)
        finally:
            shared_slot_unlock(lock)
    neighbor_tree_density(slot[].tree, "KernelDensity", x.source, queries, slot[].bandwidth,
                          _kde_kernel_code(slot[].kernel), slot[].kde_atol, slot[].kde_rtol, dst)


def _release_resident(slot: _Slot, call: _Call) raises:
    """Release the slot's resident copy (DBSCAN core rows, KernelDensity
    training set), before a new fit or import and at free."""
    if slot[].w_slot >= 0:  # (lane w1132c: and their sample weights, in the same store)
        var kept_w = slot[].w_slot
        slot[].w_slot = -1
        if slot[].weights < 0:
            slot[].weights = 0
        try:
            arena_cache_free(slot[].x_store, kept_w)
        except:
            pass  # (as the rows' below)
    if slot[].x_slot >= 0:  # (lane w1132b: the training rows a fit kept on the device)
        var kept = slot[].x_slot
        slot[].x_slot = -1
        if slot[].train < 0:
            slot[].train = 0
        try:
            arena_cache_free(slot[].x_store, kept)
        except:
            pass  # (FREE never raises; the store keeps the slot)
    if slot[].handle < 0:
        return
    var handle = slot[].handle
    slot[].handle = -1
    if slot[].kind == _KIND_KDE:
        KDENativeDriver(call[].route.entry.call).release(handle)
        return
    _ = _driver(call).release(handle)


def _resident_keep(slot: _Slot, call: _Call, handle: Int) raises:
    """THE FIRST-QUERY RACE (cluster/resident_handle.mojo): the slot keeps this handle, or another thread's; the copy it does
    not keep is released at once."""
    var spare = resident_handle_keep(_STORE.lock_word(), Int(Pointer(to=slot[].handle)), handle)
    if spare < 0:
        return
    if slot[].kind == _KIND_KDE:
        KDENativeDriver(call[].route.entry.call).release(spare)
        return
    _ = _driver(call).release(spare)


@always_inline
def _handle_seen(slot: _Slot) -> Int:
    return resident_handle_seen(Int(Pointer(to=slot[].handle)))


def _whole_x(call: _Call, what: String = _EST) raises:
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a " + what + " member reads no row or column index"
            + " (a fold is handed over as gathered host words)")
    if call[].x.home == MEMBER_HOME_DEVICE or not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + what + " member reads X as a dense host float32 view")


def _labels_out(call: _Call, rows: Int) raises:
    if not call[].dst.dense_host(MEMBER_I32):
        raise Error("TypeError: a DBSCAN member writes the label buffer as a dense host int32 view")
    if call[].dst.rows != rows or call[].dst.cols != 1:
        raise Error("ValueError: the label buffer holds " + String(rows) + " x 1 values")


def _dbscan_store_ok(slot: _Slot, call: _Call) -> Bool:
    """THE RESIDENT-STORE ROUTE of a DBSCAN call (lane vdf-scope-cluster4): the GPU image with its store
    (`DBSCAN_CAP_DEV_STORE`, the estimators image's transport entry in `route.second`), the caller's scope with
    X's pin, and a metric other than 'precomputed' (a fold of a precomputed matrix is not square: the gathered
    form keeps the door's refusal)."""
    return ((call[].route.flags & DBSCAN_CAP_DEV_STORE) != 0 and call[].route.has_second
        and call[].scope != MEMBER_SCOPE_NONE and call[].pin != 0
        # (nor a metric of pairwise_distances, whose distances are formed from the rows by that function)
        and slot[].metric != DBSCAN_METRIC_PRECOMPUTED and not _pairwise_metric(slot[].metric)
        # lane w709: with metric_params the rows are moved from the caller's host words
        and slot[].space.form == MSPACE_FORM_NONE
        # lane w749b: a tree-word fit reads host rows (the tree is built from them); one compare otherwise
        and slot[].method < NEIGHBOR_ALGORITHM_KD_TREE)


def _fit_reads_slot(slot: _Slot, call: _Call) -> Bool:
    """Whether this state's fit reads THE FOLD X WORD where it reads X's address (dbscan/estimator.mojo `dbscan_fit`,
    dbscan/core_device_impl.mojo `dbscan_core_gather`): a device image, whatever the state's metric (lane w1144: cosine's
    unit rows and metric_params' moved rows are made there too, `_space_first`). A tree is built from the slot as from host
    rows (audit w997a: a tree-word fit's X came home first). A precomputed matrix's sign is tested in the slot (lane w1025,
    `_fit_rows`)."""
    return (call[].route.flags & DBSCAN_CAP_FOLD_X) != 0


def _space_first(call: _Call, source: Int, rows: Int, d: Int, mut held: List[Float32]) raises -> Int:
    """The address of the first of the rows at `source`, which metric_params' map moves every row from
    (neighbors/metric_space.mojo `metric_space_build` reads its d numbers): the caller's own, or a hand-off slot's first d
    words in `held`. Only for a fit with metric_params."""
    if source >= 0:
        return source
    held = member_handoff_part(member_handoff_adopt(call[].route, member_word_view(source, rows, d)), 0, d)
    return Int(held.unsafe_ptr())


def _space_rows(slot: _Slot, call: _Call, rows_addr: Int, rows: Int, d: Int) raises -> List[Float32]:
    """`rows` x `d` float32 rows at `rows_addr` moved by the state's map (neighbors/metric_space.mojo; DBSCAN_METRIC_SPACE
    of the route's image). Only for a state with metric_params."""
    var moved = List[Float32](unsafe_uninit_length=max(rows * d, 1))  # every word written by the move
    _space_move(slot, call, rows_addr, Int(moved.unsafe_ptr()), rows, d)
    return moved^


def _space_move(slot: _Slot, call: _Call, rows_addr: Int, dst: Int, rows: Int, d: Int) raises:
    """`_space_rows`' move into the words at `dst`; either address may be a hand-off slot's negative word on a GPU
    route (lane w833; neighbors/metric_space_device.mojo)."""
    metric_space_overflow(_driver(call).metric_space(DBSCANSpaceRequest(rows_addr,
        Int(slot[].space.centre.unsafe_ptr()), Int(slot[].space.words.unsafe_ptr()), dst, rows, d, slot[].space.kind)))


def _space_power(slot: _Slot) -> Float64:
    """The Minkowski power of the kernel the state's metric runs: 1 the manhattan distance, 2 the euclidean, else the
    power its word carries (lane w709a)."""
    if dbscan_is_minkowski(slot[].metric):
        return Float64(dbscan_minkowski_power(slot[].metric))
    return 1.0 if slot[].metric == 1 else 2.0


def _space_core(slot: _Slot, call: _Call) raises:
    """The end of a fit or an import with metric_params and prediction_data: the core rows moved once, from the first
    of them, for every later predict; `components_` keeps the rows as given. One compare without metric_params."""
    slot[].core_moved = List[Float32]()
    var m = len(slot[].core_labels)
    if slot[].space.form == MSPACE_FORM_NONE or not slot[].predicting or m == 0:
        return
    var first = Int(slot[].components.unsafe_ptr())
    metric_space_build(slot[].space, _space_power(slot), slot[].features, first)
    slot[].core_moved = _space_rows(slot, call, first, m, slot[].features)


def _dbscan_rows(slot: _Slot, call: _Call, fit: Bool) raises -> MemberScopeRows:
    """The X of a DBSCAN fit or predict: the whole host view without a row index; with one (MEMBER_CAN_ROW_INDEX,
    lane vdf-scope-cluster4) a slot taken on the device out of the scope's one copy of X on the resident-store
    route (fit only), else the index's rows gathered on the host cores."""
    if call[].row_index.rows == 0:
        _whole_x(call)
        return MemberScopeRows(call[].x.data, call[].x.rows, call[].x.cols, False, List[Float32]())
    if call[].column_index.rows > 0 or call[].x.home == MEMBER_HOME_DEVICE:
        raise Error("TypeError: a DBSCAN member reads X as a dense host float32 view, no column index")
    # A predict takes the store form on a resident reference set (DBSCAN_CAP_RESIDENT), every metric (lane
    # vdf-scope-cluster7: cosine's unit query rows are made on the device copy, dbscan/labeled_reference_resident.mojo
    # `_cosine_unit_device`, in `cosine_unit_rows`' words).
    var store_ok = _dbscan_store_ok(slot, call) and (fit or (call[].route.flags & DBSCAN_CAP_RESIDENT) != 0)
    return member_scope_rows(call[], _KDE_PREFIX, store_ok, _EST)


def _fit_fold(slot: _Slot, call: _Call) raises:
    """A fold's fit UNDER A TREE WORD on a GPU library (lane w1011; its rows were gathered on the host's cores and went
    up twice, for the tree and for the core rows): the fold's rows are taken ON THE DEVICE out of the scope's one copy
    of X, or of one this call puts there (core/member_fold_x.mojo), into a slot, which the tree's build, its query and
    the core gather read by its word, as a hand-off X (`_fit_reads_slot`). The deferred finite test reads the slot. The
    slot is `fold`'s until the fit returned or raised. The weights are taken the same way through the same row numbers
    (audit w1011a; `weights`, a second slot, which DBSCAN's stages read by its word)."""
    var fold = MemberFoldX()
    var weights = MemberFoldColumn()
    var weights_word = 0
    var flags = call[].flags
    try:
        member_fold_x_open(call, fold, _EST)
        if (flags & MEMBER_X_UNTESTED) != 0:
            if not member_handoff_finite(call[].route, member_word_view(fold.word(), fold.rows, fold.cols)):
                raise Error("ValueError: Input X contains NaN or infinity (DBSCAN).")
            call[].flags = flags & ~MEMBER_X_UNTESTED
        if call[].weights.rows > 0:
            _weights_admit(call)
            member_fold_column_open(call, fold, MemberMatrix(call[].weights.data, call[].x.rows, 1), call[].weights_pin,
                                    call[].weights_pin_kept, weights, "sample_weight", _EST)
            weights_word = weights.word()
        _fit_rows(slot, call, MemberScopeRows(fold.word(), fold.rows, fold.cols, False, List[Float32]()), weights_word)
    finally:
        call[].flags = flags
        _fold_free(fold, weights)


def _fold_free(mut fold: MemberFoldX, mut weights: MemberFoldColumn) raises:
    """Both slots of `_fit_fold`, the second also when the first's release raises."""
    try:
        member_fold_column_close(fold, weights)
    finally:
        member_fold_x_close(fold)


def _weights_admit(call: _Call) raises:
    if not call[].weights.dense_host(MEMBER_F32):
        raise Error("TypeError: a DBSCAN member reads sample_weight as a dense host float32 view")
    if call[].weights.rows * call[].weights.cols != call[].x.rows:
        raise Error("ValueError: sample_weight and X have different numbers of rows")


def _fit(slot: _Slot, call: _Call) raises:
    if (call[].row_index.rows > 0 and slot[].method >= NEIGHBOR_ALGORITHM_KD_TREE and _fit_reads_slot(slot, call)
            and slot[].metric != DBSCAN_METRIC_PRECOMPUTED  # (its fold is not square: refused over the gathered rows)
            and call[].column_index.rows == 0 and member_handoff_route(call[].route)):
        _fit_fold(slot, call)
        return
    var x = _dbscan_rows(slot, call, True)
    try:
        _fit_rows(slot, call, x)
    finally:
        member_scope_rows_done(call[], x)


#: DBSCAN's leaf_size (lane w749b): the FIT option word 0 (core/schema/density.json), read by a tree-word fit
comptime _DBSCAN_OPTION_LEAF_SIZE = 0


def _fit_tree(slot: _Slot, call: _Call, searched: Int, weights: Int, labels_address: Int, core_address: Int,
              rows: Int, d: Int) raises -> Int:
    """DBSCAN.fit UNDER A TREE WORD (lane w749b; AGENTS.md part 2 "A name runs what it names"; scikit-learn's
    DBSCAN: `NearestNeighbors(radius=eps, algorithm=..., leaf_size=...).radius_neighbors(X)`, then the core test and
    the components). The tree of `slot[].method` is built over the fit's rows (`searched`: host rows, moved by
    metric_params where the state has them) with the fit's leaf_size, on this library's column, and ONE radius
    query of every row gives the CSR of the eps-neighbourhoods (cluster/neighbor_search.mojo
    `neighbor_tree_radius`: each row's neighbours ascending, the row itself among them; the radius search's own
    comparison, inclusive; no distance is asked for). The tree is dropped (it serves this fit only: predict reads
    the core rows). The search writes the row numbers in the stages' int32 itself (audit w761: int64 words were
    narrowed on the host's cores, on a GPU library too), and DBSCAN's remaining stages run on the column
    (DBSCAN_FIT_GIVEN: dbscan/impl/given_neighbors.mojo, dbscan/host/dbscan_oracle.mojo `host_dbscan_fit_given`).

    A tree serves 'euclidean', 'manhattan' and 'minkowski' (and the two metric_params metrics, searched as
    euclidean over moved rows); 'cosine' and 'precomputed' are refused by name. Returns the propagation passes."""
    var kind = slot[].method
    var code = -1
    var power = 2.0
    if dbscan_is_minkowski(slot[].metric):
        code = DIST_LP_UNEXPANDED
        power = Float64(dbscan_minkowski_power(slot[].metric))
    elif slot[].metric == 0:
        code = DIST_L2_SQRT_EXPANDED
    elif slot[].metric == 1:
        code = DIST_L1
    elif _pairwise_metric(slot[].metric) and len(slot[].asked.values) == 0:
        code = neighbor_pairwise_code(slot[].metric - PAIRWISE_METRIC_BASE, False)
    if not neighbor_tree_serves(kind, code):
        var name = String("precomputed") if slot[].metric == DBSCAN_METRIC_PRECOMPUTED else String("cosine")
        if _pairwise_metric(slot[].metric):
            name = pd_metric_name(slot[].metric - PAIRWISE_METRIC_BASE)
        neighbor_algorithm_refuse(_EST, kind, name)
    var leaf = Int(fit_option(call, _DBSCAN_OPTION_LEAF_SIZE))
    slot[].tree.algorithm = kind
    slot[].tree.leaf_size = leaf if leaf >= 1 else 30
    neighbor_tree_build(slot[].tree, _EST, kind, searched, rows, d, code, power, home=False)
    var radius = slot[].eps  # the tree's radius: one word for both columns' queries
    var n_iter: Int
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var starts = List[Int32]()
        var cols = List[Int32]()
        var dist = List[Float32]()
        var edges = neighbor_tree_radius[DType.int32](slot[].tree, _EST, searched, rows, radius, False, False, starts,
                                                      cols, dist)
        _tree_report(slot)
        neighbor_search_drop(slot[].tree)
        n_iter = _driver(call).fit_given(DBSCANGivenRequest(Int(starts.unsafe_ptr()), Int(cols.unsafe_ptr()),
            labels_address, weights, core_address, rows, d, edges, slot[].min_samples, slot[].cap, slot[].metric,
            slot[].eps))
        _ = len(starts) + len(cols)  # read by the fit through their addresses
    else:
        # THE NEIGHBOURHOODS STAY ON THE DEVICE (lane w997; OPEN_WORK E2 (1)): the tree's CSR is left in two slots
        # of the device and the stages read them there (dbscan/impl/given_neighbors.mojo), so nothing is brought
        # down between the search and the labels (before: two host lists filled by two downloads, then uploaded
        # again by the stages; four address casts, gone). `handed` OWNS the slots: it is named after the stages
        # returned, and it frees them whichever way this function ends.
        var handed = NeighborHanded()
        neighbor_tree_radius_handed(slot[].tree, _EST, searched, rows, radius, handed)
        _tree_report(slot)
        neighbor_search_drop(slot[].tree)
        n_iter = _driver(call).fit_given(DBSCANGivenRequest(handed.starts, handed.ids, labels_address, weights,
            core_address, rows, d, handed.pairs, slot[].min_samples, slot[].cap, slot[].metric, slot[].eps))
        _ = handed^  # the stages' copies out of the slots ended at their own wait: freed here
    return n_iter


def _tree_report(slot: _Slot):
    """DBSCAN's `execution_` (lane w997): the tree search's four execution words (cluster/neighbor_search.mojo
    NEIGHBOR_EXEC_*) copied into the state before the fit's tree is dropped, which clears the search's own. Four
    stores a tree-word fit."""
    for i in range(NEIGHBOR_EXEC_ALL):  # small-loop(four words, once a fit)
        slot[].tree_report[i] = slot[].tree.execution[i]


def _fit_rows(slot: _Slot, call: _Call, x: MemberScopeRows, weights_word: Int = 0) raises:
    """The fit over `x`: host rows (the caller's whole X or a gathered fold) through DBSCAN_FIT /
    DBSCAN_CORE_GATHER, or a resident slot through their store forms (the same kernels on the same words: the
    same labels, core mask and core arrays). `weights_word`: the slot `_fit_fold` took the fold's weights into, admitted
    there; 0: the call's weights are read here."""
    var output = call[].fit_output
    var rows = x.rows
    var d = x.cols
    if output == MEMBER_OP_PREDICT:
        _labels_out(call, rows)
    elif output != 0:
        member_unsupported(_EST, output)
    # a sparse matrix of distances (core/sparse_admit.mojo): a pair it does not store is beyond every radius
    var graph = slot[].metric == DBSCAN_METRIC_PRECOMPUTED and sparse_distances_from(call[].flags)
    var eps = min(slot[].eps, SPARSE_REACH) if graph else slot[].eps
    # metric='precomputed': the door's square and sign refusals, before the
    # weights as `_dbscan_fit` makes them (the caller admitted X finite, so
    # the finite scan is not repeated). A resident slot is never precomputed.
    # MEMBER_X_UNTESTED (the C entry, `member_host_x_flags`; lane old-python-core r2 F11): the caller has not
    # scanned X, so `dbscan_check_x` makes the old door's finite scan first, in its words (origin/main
    # cluster/dbscan_door_run.mojo:70-75, `admitted=False`); one parallel scan per fit, only on that path.
    if x.source < 0 and slot[].metric == DBSCAN_METRIC_PRECOMPUTED:
        # (lane w1025) a hand-off slot's matrix: `dbscan_check_x`'s three refusals in its order, the finite test and the
        # sign from one pass over the slot (audit w1025a: they were two launches)
        var marks = member_handoff_marks(call[].route, member_word_view(x.source, rows, d))
        var not_finite = (marks & HANDED_NONFINITE) != 0  # (a bit of the pass's answer, no flag of the call)
        if not_finite and (call[].flags & MEMBER_X_UNTESTED) != 0:
            raise Error("ValueError: Input X contains NaN or infinity (DBSCAN).")
        dbscan_check_square(rows, d)
        dbscan_check_distances((marks & HANDED_NEGATIVE) != 0)
    elif not x.resident:
        dbscan_check_x(x.source, rows, d, (call[].flags & MEMBER_X_UNTESTED) == 0, slot[].metric)
    var weights = weights_word
    var weight_rows = List[Float32]()
    if weights_word == 0 and call[].weights.rows > 0:
        _weights_admit(call)
        weights = call[].weights.data
        if call[].row_index.rows > 0:
            # The fold's weights: the index's rows of the caller's vector, gathered on the host cores.
            weight_rows = List[Float32](unsafe_uninit_length=max(rows, 1))
            _kde_gather(call, call[].weights.data, 1, Int(weight_rows.unsafe_ptr()), _EST)
            weights = Int(weight_rows.unsafe_ptr())
    _release_resident(slot, call)
    slot[].clear()
    slot[].labels = List[Int32](length=rows, fill=0)
    var workspace = DBSCANFitWorkspace(rows)
    var driver = _driver(call)
    var labels_address = Int(slot[].labels.unsafe_ptr())
    # (lane w1144) fit_predict's hand-off dst: the fit leaves its labels there, and the state's host words (labels_, the core
    # rows' gather) are read out of it: the one download a fit makes of them
    var left = output == MEMBER_OP_PREDICT and call[].dst.data < 0
    var answer_address = call[].dst.data if left else labels_address
    # lane w709: with metric_params the fit reads the moved rows (host rows: `_dbscan_store_ok`); the core rows below
    # are gathered from X as given
    var held = List[Float32]()
    var held_slot = HandedSlot()
    var searched = x.source
    if slot[].space.form != MSPACE_FORM_NONE:
        var first = List[Float32]()
        metric_space_build(slot[].space, _space_power(slot), d, _space_first(call, x.source, rows, d, first))
        _ = len(first)  # read through its address above
        var word = 0
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            # audit w997a: the fit's entries read a slot's word where they read X's address (`_fit_reads_slot`), so on
            # a GPU the moved rows stay there, in a slot OWNED HERE (they came down and went up again)
            if (call[].route.flags & DBSCAN_CAP_FOLD_X) != 0 and member_handoff_route(call[].route):
                word = held_slot.make(call[].route, rows, d)
                _space_move(slot, call, x.source, word, rows, d)
        if word == 0:
            held = _space_rows(slot, call, x.source, rows, d)
            word = Int(held.unsafe_ptr())
        searched = word
    var n_iter: Int
    if slot[].method >= NEIGHBOR_ALGORITHM_KD_TREE:
        # lane w749b: algorithm='kd_tree' / 'ball_tree' (NEW word [4] 2 / 3): the neighbourhoods are the tree's, the
        # remaining stages the column's (`_fit_tree`). One compare for 'auto', 'rbc' and 'brute', whose fused fit
        # below is the call it was
        n_iter = _fit_tree(slot, call, searched, weights, answer_address, workspace.address(), rows, d)
    else:
        # a metric of pairwise_distances the fit has no kernel of its own for: that function's distances, once, on the
        # column the fit runs on, read as a precomputed matrix. One compare a fit for every other metric
        var square = SquareDistances()
        var width = d
        var measured = slot[].metric
        if _pairwise_metric(measured):
            searched = square.form(call[].route, x.source, rows, d, slot[].asked)
            width = rows
            measured = DBSCAN_METRIC_PRECOMPUTED
        var request = dbscan_fit_request(searched, answer_address, weights, workspace.address(), rows, width,
            slot[].min_samples, slot[].budget, slot[].cap, slot[].method, measured, eps)
        n_iter = driver.fit_store(request) if x.resident else driver.fit(request)
        _ = square^  # (the fit returned: it read them)
        # lane w997, `execution_` of a fused fit: it ran on this library's column; the brute-force pass (0) or the
        # ball cover (1) found the neighbourhoods inside the runner (the method word is the report's); no tree, and
        # nothing of a search's answer to bring anywhere. Four stores a fit.
        slot[].tree_report[NEIGHBOR_EXEC_COLUMN] = Int32(1)
        slot[].tree_report[NEIGHBOR_EXEC_ALGORITHM] = Int32(slot[].method)
        slot[].tree_report[2] = Int32(0)
        slot[].tree_report[3] = Int32(0)
    _ = held^  # the moved rows, read by the fit (its device copy of the slot was waited for inside it)
    _ = held_slot^
    _ = weight_rows^
    if left:
        handed_attribute_home(call[].route, answer_address, rows, labels_address)
    # The class's own count and gather passes, in its order.
    var m = driver.core_count(dbscan_core_request(x.source, labels_address, workspace.address(), rows, d))
    slot[].indices = List[Int32](length=m, fill=0)
    slot[].components = List[Float32](length=m * d, fill=0.0)
    slot[].core_labels = List[Int32](length=m, fill=0)
    var gather = DBSCANGatherRequest(x.source, labels_address, workspace.address(),
        Int(slot[].indices.unsafe_ptr()), Int(slot[].components.unsafe_ptr()), Int(slot[].core_labels.unsafe_ptr()),
        rows, d, m)
    _ = driver.core_gather_store(gather) if x.resident else driver.core_gather(gather)
    if graph:
        sparse_distances_shown(slot[].components)
    _ = workspace^
    var scalars: List[Float64] = [Float64(n_iter), Float64(d)]
    slot[].scalars = scalars^
    slot[].features = d
    _space_core(slot, call)  # lane w709
    slot[].fitted = True
    slot[].searched_fit = True  # lane w997: `execution_` reads this fit's search
    if output == MEMBER_OP_PREDICT and not left:
        unsafe_memcpy(dest=_I32P(unsafe_from_address=call[].dst.data), src=slot[].labels.unsafe_ptr(), count=rows)


def _predict(slot: _Slot, call: _Call) raises:
    if not slot[].fitted:
        # scikit-learn's NotFittedError, as every estimator's method before fit (the words had no error type)
        raise Error("NotFittedError: This DBSCAN instance is not fitted yet. Call 'fit' with appropriate arguments "
            + "before using predict.")
    if not slot[].predicting:
        # The class's own refusal (bindings/dbscan_public_native_unpack.mojo
        # `dbscan_predict_components`), now with its error type and without the internal note number
        raise Error("ValueError: DBSCAN.predict: prediction data was not stored. Fit with "
                    + "DBSCAN(prediction_data=True), which keeps the core samples this rule needs")
    var x = _dbscan_rows(slot, call, False)
    try:
        _predict_rows(slot, call, x)
    finally:
        member_scope_rows_done(call[], x)


def _predict_rows(slot: _Slot, call: _Call, x: MemberScopeRows) raises:
    """The predict over query rows `x`: host rows (the caller's whole X or a gathered fold), or a slot of the
    resident store (a fold's test rows taken on the device) read by DBSCAN_RESIDENT_QUERY_STORE against the
    resident reference set: the same kernel on the same words, the same labels."""
    var queries = x.rows
    var d = slot[].features
    if x.cols != d:
        raise Error("ValueError: DBSCAN.predict: X has " + String(x.cols) + " features, the fit had "
            + String(d))
    if (call[].flags & MEMBER_X_UNTESTED) != 0 and not x.resident:
        # the old query admission's finite test after its width check (origin/main bindings/cluster_native_door.mojo
        # `_reference_queries`; lane old-python-core r2 F11): the C entry hands X untested; once per predict
        reference_query_finite(x.source, queries * d, "DBSCAN.predict")
    _labels_out(call, queries)
    var m = len(slot[].core_labels)
    if m == 0 and call[].dst.data < 0:
        # (lane w1144) every label -1 with no run: the constant into the caller's slot, made there (lane w1149)
        handed_constant(call[].route, call[].dst.data, queries, Int32(-1))
        return
    if m == 0:
        dbscan_empty_labels(call[].dst.data, queries)
        return
    if _pairwise_metric(slot[].metric):
        # lane w1289d: the queries' distances to the core rows, that function's, then the nearest within eps
        # (dbscan/given_distances.mojo), on this library's column
        var between = SquareDistances()
        var distances = between.between(call[].route, x.source, queries, d, Int(slot[].components.unsafe_ptr()), m,
                                        slot[].asked)
        _ = _driver(call).label_given(DBSCANLabelRequest(distances, Int(slot[].core_labels.unsafe_ptr()), call[].dst.data,
            queries, m, slot[].eps))
        _ = between^  # (the labels' run read it, and waited)
        return
    # lane w709: with metric_params the moved core rows and the queries moved alike; one compare otherwise
    var core = Int(slot[].components.unsafe_ptr())
    var source = x.source
    var held = List[Float32]()
    var moved = MemberHandoff()
    if slot[].space.form != MSPACE_FORM_NONE:
        core = Int(slot[].core_moved.unsafe_ptr())
        if x.source < 0:
            # a hand-off slot (lane w833), moved into a slot of this call, freed below
            moved = member_handoff_new(call[].route, queries, d)
            source = member_x_word(moved.view())
        else:
            held = _space_rows(slot, call, x.source, queries, d)
            source = Int(held.unsafe_ptr())
    try:
        if moved.given():
            _space_move(slot, call, x.source, source, queries, d)
        _predict_moved(slot, call, x.resident, core, source, queries)
    finally:
        if moved.given():
            member_handoff_free(moved)
    _ = len(held)  # the moved queries, read by the query above


def _predict_moved(slot: _Slot, call: _Call, on_store: Bool, core: Int, source: Int, queries: Int) raises:
    """`_predict_rows`' query of the `queries` rows at `source` (host rows, a store slot with `on_store`, or a hand-off
    slot's negative word) against the core rows at `core`."""
    var driver = _driver(call)
    var d = slot[].features
    var m = len(slot[].core_labels)
    var held = _handle_seen(slot)
    if held < 0 and (call[].route.flags & DBSCAN_CAP_RESIDENT) != 0:
        _resident_keep(slot, call, driver.prepare(DBSCANReferenceRequest(core,
            Int(slot[].indices.unsafe_ptr()), Int(slot[].core_labels.unsafe_ptr()), m, d, slot[].metric)))
        held = _handle_seen(slot)
    if held >= 0:
        var request = DBSCANResidentQuery(source, call[].dst.data, held, queries, d, slot[].metric, True,
            slot[].eps)
        _ = driver.resident_store(request) if on_store else driver.resident(request)
        return
    if on_store or source < 0:
        raise Error("RuntimeError: a DBSCAN member's resident query rows need a resident reference set")
    # The class's own scratch for the unused chosen reference (one per query).
    var chosen = List[Int32](length=queries, fill=0)
    _ = driver.query(DBSCANQueryRequest(core, Int(slot[].indices.unsafe_ptr()),
        Int(slot[].core_labels.unsafe_ptr()), source, call[].dst.data, Int(chosen.unsafe_ptr()), m,
        queries, d, slot[].metric, True, slot[].eps))
    _ = chosen^


# ---------------------------------------------------------------- KernelDensity
def _kde_bandwidth_resolve(slot: _Slot):
    """w520-s2 (scikit-learn 1.9.1 sklearn/neighbors/_kde.py `fit`): the bandwidth of a rule, from the fitted rows n
    and features d: 'scott' n ** (-1 / (d + 4)), 'silverman' (n * (d + 2) / 4) ** (-1 / (d + 4)) (the rows count
    whatever the sample weights, as scikit-learn's); a given float is kept. The power is the core's portable one
    (`identical_pow64`), so every column computes the same bits. Once per fit or import; `bandwidth_word` is what
    `bandwidth_` reads."""
    if slot[].bandwidth_rule != 0:
        var n = Float64(slot[].rows)
        var d = Float64(slot[].features)
        var base = n if slot[].bandwidth_rule == 1 else n * (d + 2.0) / 4.0
        slot[].bandwidth = identical_pow64(base, -1.0 / (d + 4.0))
    slot[].bandwidth_word[0] = slot[].bandwidth


# KernelDensity's weights of a Minkowski distance, metric_params={'w': ...} (lane w849): the training rows and every
# query's are moved once by the neighbours' one map (neighbors/metric_space.mojo) and the unchanged kernels sum over the
# moved rows. The rows as given stay the state's (the export, the file, `sample`, which scikit-learn draws in the
# original space). The move runs on the route's column, by the neighbours provider in `third`
# (cluster/member_route_rows_fam2d.mojo). A state without weights pays one compare a call.


@always_inline
def _kde_searched(slot: _Slot) -> Int:
    """The address of the training rows a score sums over: a host address, or a slot's word."""
    if slot[].space.on() and len(slot[].moved_there) > 0:  # (lane w1144: moved where the fit's slot lies)
        return member_x_word(slot[].moved_there[0][].slot.view())
    return Int(slot[].core_moved.unsafe_ptr()) if slot[].space.on() else slot[].train


def _kde_space_fit(slot: _Slot, call: _Call) raises:
    """The end of a fit or an import: the map (its refusal of a wrong count of weights) and the moved rows."""
    slot[].core_moved = List[Float32]()
    slot[].moved_there = List[ArcPointer[MemberLeft]]()
    if slot[].space.form == MSPACE_FORM_NONE:
        return
    var first = List[Float32]()
    metric_space_build(slot[].space, Float64(kde_metric_power(slot[].kde_metric, Float32(2.0))), slot[].features,
                       _space_first(call, slot[].train, slot[].rows, slot[].features, first))
    _ = len(first)  # read through its address above
    if slot[].train < 0:  # (lane w1144) rows kept in a slot are moved into another of the state's own
        slot[].moved_there.append(ArcPointer(_kde_space_there(slot, call, slot[].train, slot[].rows)))
        return
    slot[].core_moved = _kde_space_rows(slot, call, slot[].train, slot[].rows)


def _kde_space_there(slot: _Slot, call: _Call, word: Int, rows: Int) raises -> MemberLeft:
    """The rows of the slot the negative word `word` names, moved on the device into a fresh slot, its owner's."""
    var there = MemberLeft(member_handoff_new(call[].route, rows, slot[].features))
    _kde_space_move(slot, call, word, member_x_word(there.slot.view()), rows)
    return there^


def _kde_space_move(slot: _Slot, call: _Call, rows_addr: Int, dst: Int, rows: Int) raises:
    metric_space_overflow(nb_metric_space_call(call[].route.third.call, rows_addr,
        Int(slot[].space.centre.unsafe_ptr()), Int(slot[].space.words.unsafe_ptr()), dst, rows,
        slot[].features, slot[].space.kind))


def _kde_space_rows(slot: _Slot, call: _Call, rows_addr: Int, rows: Int) raises -> List[Float32]:
    var moved = List[Float32](unsafe_uninit_length=max(rows * slot[].features, 1))  # every word written by the move
    _kde_space_move(slot, call, rows_addr, Int(moved.unsafe_ptr()), rows)
    return moved^


def _kde_fit(slot: _Slot, call: _Call) raises:
    """`KernelDensity.fit`: the weights checks, then the training set is the
    borrowed view (no copy). Under a row index: `_kde_fit_indexed`."""
    if call[].row_index.rows > 0:
        _kde_fit_indexed(slot, call)
        return
    _whole_x(call, "KernelDensity")
    if call[].fit_output != 0:
        member_unsupported("KernelDensity", call[].fit_output)
    var rows = call[].x.rows
    var d = call[].x.cols
    _kde_x_finite(call, call[].x.data, rows * d)
    var weights = 0
    if call[].weights.rows > 0:
        if not call[].weights.dense_host(MEMBER_F32):
            raise Error("TypeError: a KernelDensity member reads sample_weight as a dense host float32 view")
        if call[].weights.rows * call[].weights.cols != rows:
            raise Error("sample_weight.shape == (" + String(call[].weights.rows * call[].weights.cols)
                + ",), expected (" + String(rows) + ",)!")
        if call[].weights.data < 0:  # (lane w1132c: the word of a slot, `_kde_fit_handed`)
            _kde_weights_check_there(call)
        else:
            _kde_weights_check(_F32P(unsafe_from_address=call[].weights.data), rows)
        weights = call[].weights.data
    var tree_words = _kde_tree_words(slot, call)  # lane w749b: the fit's tree words (a refusal leaves the last fit)
    _release_resident(slot, call)
    slot[].clear()
    _kde_tree_take(slot, tree_words)
    slot[].train = call[].x.data
    slot[].weights = weights
    slot[].rows = rows
    slot[].features = d
    var scalars: List[Float64] = [Float64(rows), Float64(d)]
    slot[].scalars = scalars^
    _kde_bandwidth_resolve(slot)
    _kde_space_fit(slot, call)
    slot[].fitted = True


def _kde_fit_handed(slot: _Slot, call: _Call) raises:
    """`_kde_fit` on rows in a caller's hand-off slot (lane w1132b): tested finite there, copied device to device into a
    slot of the state's own, and the resident fit prepared from it at the first query; sample weights in a slot beside
    them the same way (lane w1132c). A tree (algorithm='kd_tree' / 'ball_tree') is built from that slot at the first score
    that walks it, and metric_params' map moves its rows into another (lane w1144: both read the rows home). Once per fit."""
    var saved = member_handoff_fit(call, "KernelDensity", admitted_finite_wording("KernelDensity", "X"))
    try:
        var own = MemberLeft(member_handoff_copy(call[].route, saved.x))
        var own_w = MemberLeft(MemberHandoff())
        call[].x = MemberMatrix(member_x_word(own.slot.view()), saved.x.rows, saved.x.cols)
        if saved.w_there:
            own_w = MemberLeft(member_handoff_copy(call[].route, saved.weights))
            call[].weights = MemberMatrix(member_x_word(own_w.slot.view()), saved.weights.rows, saved.weights.cols)
        _kde_fit(slot, call)
        slot[].x_slot = own.slot.slot
        slot[].x_store = own.slot.store
        slot[].w_slot = own_w.slot.slot
        own.slot.slot = -1  # (the state's from here: this value's end frees nothing)
        own_w.slot.slot = -1
    finally:
        saved.restore(call)


def _kde_x_finite(call: _Call, address: Int, count: Int) raises:
    """KernelDensity.fit's X finite test (old-python-core r2 F14; the old doors' refusal at fit, before the weights:
    bindings/host_kde_fit_native_door.mojo:371-374, the GPU door bindings/kde_public_native_unpack.mojo:128,134 in
    `admitted_finite_wording("KernelDensity", "X")`). Only when the caller hands X untested (MEMBER_X_UNTESTED: the C
    entry, `member_host_x_flags`); one parallel host scan per fit, over the training rows (the score's query scan,
    lane F11, is over other rows: nothing is scanned twice)."""
    if (call[].flags & MEMBER_X_UNTESTED) == 0 or count <= 0:
        return
    if not host_all_finite_f32(_F32P(unsafe_from_address=address), count):
        raise Error(admitted_finite_wording("KernelDensity", "X"))


def _kde_weights_check(w: _F32P, rows: Int) raises:
    if not host_all_finite_f32(w, rows):
        raise Error("Input sample_weight contains NaN or infinity.")
    # The class's parallel sign test (a vector weight is not written).
    if not admitted_check_weights_f32(w, w, rows, False):
        raise Error("Sample weights must contain at least one non-zero number.")


def _kde_weights_check_there(call: _Call) raises:
    """`_kde_weights_check` of weights in a slot: the same three tests in one pass on the device, in the same order and
    words (`admitted_check_weights_f32` refuses a negative weight before it answers that none is above zero)."""
    var marks = member_handoff_weight_marks(call[].route, call[].weights)
    if (marks & HANDED_W_NONFINITE) != 0:
        raise Error("Input sample_weight contains NaN or infinity.")
    if (marks & HANDED_W_NEGATIVE) != 0:
        raise Error(WEIGHTS_WORDS_NEGATIVE)
    if (marks & HANDED_W_POSITIVE) == 0:
        raise Error("Sample weights must contain at least one non-zero number.")


def _kde_gather(call: _Call, base: Int, width: Int, dst: Int, est: String = "KernelDensity") raises:
    """Rows `call.row_index` of the host base at `base` (`call.x.rows` rows of `width` words) into `dst`, in row
    tasks across the host's cores; an index outside X is refused."""
    var index = call[].row_index
    var status: Int
    if index.dtype == MEMBER_I32:
        status = admitted_gather_rows_f32[DType.int32](base, call[].x.rows, width, index.data, index.rows, dst)
    else:
        status = admitted_gather_rows_f32[DType.int64](base, call[].x.rows, width, index.data, index.rows, dst)
    if status == ARG_OUT_OF_RANGE:
        raise Error("IndexError: a " + est + " member's row index holds a row outside X's "
            + String(call[].x.rows) + " rows")


def _kde_store_ok(slot: _Slot, call: _Call) -> Bool:
    """THE RESIDENT-STORE ROUTE of a KernelDensity call (lane vdf-scope-cluster2b): the GPU image with its store
    (`KDE_CAP_DEV_STORE`, the transport entry in `route.second`), a resident image (`KDE_CAP_RESIDENT`) and the
    caller's scope with X's pin. Every metric: the cosine zero-row rule and the sqeuclidean bound run on the
    device over the slot (kde/resident_fit.mojo `kde_device_row_rules`, lane vdf-scope-cluster4)."""
    var flags = call[].route.flags
    return ((flags & KDE_CAP_DEV_STORE) != 0 and (flags & KDE_CAP_RESIDENT) != 0 and call[].route.has_second
        and call[].scope != MEMBER_SCOPE_NONE and call[].pin != 0
        # lane w849: with metric_params weights the rows are moved from the caller's host words
        and slot[].space.form == MSPACE_FORM_NONE
        # lane w749b: a tree-word state reads host rows (the tree's queries go up from them); one compare otherwise
        and slot[].tree.algorithm == NEIGHBOR_ALGORITHM_BRUTE)


def _kde_fit_indexed(slot: _Slot, call: _Call) raises:
    """`KernelDensity.fit` over the rows of a host row index (MEMBER_CAN_ROW_INDEX, lane vdf-scope-cluster2b). The
    state OWNS its training rows here (gathered on the host cores, and the weights' rows likewise), so nothing is
    borrowed past the call. On the resident-store route the same rows are also taken ON THE DEVICE out of the
    scope's one copy of X and prepared from that slot at once (`prepare_store`: no upload of the fold); the
    prepared handle holds the same words the first query would have uploaded, so the same bits."""
    if call[].fit_output != 0:
        member_unsupported("KernelDensity", call[].fit_output)
    if call[].column_index.rows > 0 or call[].x.home == MEMBER_HOME_DEVICE:
        raise Error("TypeError: a KernelDensity member reads X as a dense host float32 view, no column index")
    if not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a KernelDensity member reads X as a dense host float32 view")
    var index = call[].row_index
    if index.home == MEMBER_HOME_DEVICE or (index.dtype != MEMBER_I32 and index.dtype != MEMBER_I64):
        raise Error("TypeError: a KernelDensity member reads a host int32 or int64 row index")
    var rows = index.rows
    var d = call[].x.cols
    # The state's own training rows: the index's rows of X, gathered on the host cores, first (F14: their finite
    # test comes before the weights' checks, in the old door's order).
    var train_owned = List[Float32](unsafe_uninit_length=max(rows * d, 1))
    _kde_gather(call, call[].x.data, d, Int(train_owned.unsafe_ptr()))
    _kde_x_finite(call, Int(train_owned.unsafe_ptr()), rows * d)
    var weights = List[Float32]()
    if call[].weights.rows > 0:
        if not call[].weights.dense_host(MEMBER_F32):
            raise Error("TypeError: a KernelDensity member reads sample_weight as a dense host float32 view")
        if call[].weights.rows * call[].weights.cols != call[].x.rows:
            raise Error("sample_weight.shape == (" + String(call[].weights.rows * call[].weights.cols)
                + ",), expected (" + String(call[].x.rows) + ",)!")
        weights = List[Float32](unsafe_uninit_length=max(rows, 1))
        _kde_gather(call, call[].weights.data, 1, Int(weights.unsafe_ptr()))
        _kde_weights_check(_F32P(unsafe_from_address=Int(weights.unsafe_ptr())), rows)
    var tree_words = _kde_tree_words(slot, call)  # lane w749b: the fit's tree words (a refusal leaves the last fit)
    _release_resident(slot, call)
    slot[].clear()
    _kde_tree_take(slot, tree_words)
    slot[].train_owned = train_owned^
    slot[].train =Int(slot[].train_owned.unsafe_ptr()) if rows > 0 else 0
    if call[].weights.rows > 0:
        slot[].weights_owned = weights^
        slot[].weights = Int(slot[].weights_owned.unsafe_ptr())
    slot[].rows = rows
    slot[].features = d
    var scalars: List[Float64] = [Float64(rows), Float64(d)]
    slot[].scalars = scalars^
    _kde_bandwidth_resolve(slot)
    _kde_space_fit(slot, call)
    slot[].fitted = True
    if not _kde_store_ok(slot, call):
        return
    var device = member_scope_rows(call[], _KDE_PREFIX, True, "KernelDensity")
    try:
        var key = kde_fit_key(device.source, rows, d, slot[].weights, slot[].kernel, slot[].kde_metric,
            slot[].bandwidth)
        slot[].handle = KDENativeDriver(call[].route.entry.call).prepare_store(
            kde_prepare_request(key, slot[].weights != 0))
    finally:
        member_scope_rows_done(call[], device)


def _kde_scores(slot: _Slot, call: _Call, want_total: Bool) raises:
    """`KernelDensity._scores`: the resident training set of a
    KDE_CAP_RESIDENT image (prepared once per fitted state), else the direct
    query over the state's training rows. Under a row index (lane
    vdf-scope-cluster2b) the queries are the index's rows: taken on the device
    out of the scope's one copy of X on the resident-store route
    (`resident_store`, no upload), else gathered on the host cores."""
    if not slot[].fitted:
        kde_refuse_unfitted()
    var x = _kde_query_rows(slot, call)
    try:
        if slot[].space.on() and x.rows > 0 and x.cols == slot[].features:
            # (a hand-off slot's queries were tested finite on the device before the call: `MemberHanded`)
            if (call[].flags & MEMBER_X_UNTESTED) != 0 and x.source > 0:
                admitted_finite_refuse(kde_query_finite_status(x.source, x.rows * x.cols), "KernelDensity")
            if x.source < 0:  # (lane w1144) a slot's queries moved into a slot of this call
                var there = _kde_space_there(slot, call, x.source, x.rows)
                _kde_scores_rows(slot, call, MemberScopeRows(member_x_word(there.slot.view()), x.rows, x.cols, False,
                                                             List[Float32]()), want_total)
                _ = there^  # the scores returned: its rows are read
                return
            var moved = _kde_space_rows(slot, call, x.source, x.rows)
            _kde_scores_rows(slot, call, MemberScopeRows(Int(moved.unsafe_ptr()), x.rows, x.cols, False,
                                                         List[Float32]()), want_total)
            _ = moved^
        else:
            _kde_scores_rows(slot, call, x, want_total)
    finally:
        member_scope_rows_done(call[], x)


def _kde_query_rows(slot: _Slot, call: _Call) raises -> MemberScopeRows:
    if call[].row_index.rows == 0:
        _whole_x(call, "KernelDensity")
        return MemberScopeRows(call[].x.data, call[].x.rows, call[].x.cols, False, List[Float32]())
    if call[].column_index.rows > 0 or call[].x.home == MEMBER_HOME_DEVICE:
        raise Error("TypeError: a KernelDensity member reads X as a dense host float32 view, no column index")
    return member_scope_rows(call[], _KDE_PREFIX, _kde_store_ok(slot, call), "KernelDensity")


def _kde_scores_rows(slot: _Slot, call: _Call, x: MemberScopeRows, want_total: Bool) raises:
    var d = slot[].features
    if x.cols != d:
        kde_refuse_features(String(x.cols), String(d))
    var queries = x.rows
    var scratch = List[Float32]()
    var dst = 0
    if want_total:
        if call[].weights.rows > 0:
            raise Error("TypeError: the score of a KernelDensity member counts every row once (no sample_weight)")
        # The entry writes the per-row scores beside the total (the class's
        # door allocates the same buffer per call).
        scratch = List[Float32](length=queries, fill=0.0)
        dst = Int(scratch.unsafe_ptr()) if queries > 0 else 0
    else:
        if not call[].dst.dense_host(MEMBER_F32):
            raise Error("TypeError: a KernelDensity member writes score_samples as a dense host float32 view")
        if call[].dst.rows != queries or call[].dst.cols != 1:
            raise Error("ValueError: the score buffer holds " + String(queries) + " x 1 values")
        # (lane w1132c) below 0: a hand-off slot's word (`MemberHandedDst`), read by the resident scores' one download
        # (kde/resident_fit.mojo `_kde_resident_tail`) or by a tree's walk (cluster/space_tree_device.mojo, lane w1144)
        dst = call[].dst.data
        # lane w749b: algorithm='kd_tree' / 'ball_tree' under a tolerance walks the tree (the note above
        # `_kde_tree_words`); one compare for a state on 'auto' / 'brute', which runs the body it ran
        if (slot[].tree.algorithm != NEIGHBOR_ALGORITHM_BRUTE and not x.resident and queries > 0
                and _kde_kernel_code(slot[].kernel) >= 0
                and neighbor_density_walks(slot[].rows, d, slot[].tree.leaf_size, slot[].kde_atol,
                                           slot[].kde_rtol)):
            _kde_tree_scores(slot, call, x, dst)
            return
    var driver = KDENativeDriver(call[].route.entry.call)
    var has_weights = slot[].weights != 0
    var held = _handle_seen(slot)
    if held < 0 and (call[].route.flags & KDE_CAP_RESIDENT) != 0:
        var key = kde_fit_key(_kde_searched(slot), slot[].rows, d, slot[].weights, slot[].kernel, slot[].kde_metric,
            slot[].bandwidth)
        _resident_keep(slot, call, driver.prepare(kde_prepare_request(key, has_weights)))
        held = _handle_seen(slot)
    var total = Float64(0)
    if held >= 0:
        var status = List[Int32](length=1, fill=Int32(0))
        var request = kde_resident_query(held, x.source, dst, Int(status.unsafe_ptr()),
            queries, d, slot[].bandwidth, want_total, slot[].kernel, slot[].kde_metric)
        # (a negative source: a hand-off slot's word, lane w833)
        total = driver.resident_store(request) if x.resident or x.source < 0 else driver.resident(request)
        admitted_finite_refuse(Int(status[0]), "KernelDensity")
        _ = status^
    else:
        if (call[].flags & MEMBER_X_UNTESTED) != 0 and not x.resident:
            # The class's host route tested its queries with one parallel scan before the entry's own checks
            # (bindings/kde_public_native_pack.mojo `_kde_scores`, lane typed-core-L4 wave 5: its public adapter
            # hands them untested); the resident route's entry tests them behind its upload (the status above).
            admitted_finite_refuse(kde_query_finite_status(x.source, queries * d), "KernelDensity")
        total = driver.query(kde_query_request(_kde_searched(slot), x.source, slot[].weights, dst, slot[].rows,
            queries, d, slot[].bandwidth, has_weights, want_total, slot[].kernel, slot[].kde_metric))
    _ = scratch^
    if want_total:
        call[].value = total


def _kde_sample_count(call: _Call) -> Int:
    """sample's n_samples: option word 0, else its default 1 (one word read, once per call or sizing)."""
    if call[].param_count >= 1 and call[].params:
        return Int(_Words(unsafe_from_address=call[].params)[unsafe_offset=0])
    return 1


def _kde_sample_draws(slot: _Slot) -> Bool:
    """The kernels scikit-learn's sample draws from (KDE_SAMPLE_TEXT for the others)."""
    return slot[].kernel == "gaussian" or slot[].kernel == "tophat"


def _kde_sample(slot: _Slot, call: _Call) raises:
    """`KernelDensity.sample(n_samples=1, random_state=None)` (scikit-learn's, sklearn/neighbors/_kde.py): the
    fitted check, the kernel (gaussian and tophat only, KDE_SAMPLE_TEXT), then n_samples rows of the training
    features drawn into `call.dst` (n_samples x features float32, sized by the caller from n_samples). random_state
    None is the fixed seed (core/seed_none.mojo SEED_NONE_SAMPLER: the same draws at every call, where scikit-learn's
    global generator gives new ones); an int seeds the draws (option word 1). X is not read. The draws go through the
    image's KDE entry (KDE_SAMPLE, every draw kde/kde_sample.mojo's one body, a pure function of the seed and the
    draw's index): the host image over the host training rows across the host's cores; the GPU image ON THE DEVICE
    over its resident fit (prepared here as score_samples prepares it, once per fit), so no host step runs inside a GPU sample.
    n_samples 0 answers scikit-learn's (0, features) (sized MEMBER_ROWS_EMPTY). Nothing an existing call runs is
    touched: fit, score_samples and score are unchanged."""
    if not slot[].fitted:
        kde_refuse_unfitted()
    if not _kde_sample_draws(slot):
        raise Error(KDE_SAMPLE_TEXT)
    var n = _kde_sample_count(call)
    if n < 0:
        raise Error("ValueError: negative dimensions are not allowed")  # numpy's words for size=n_samples < 0
    var d = slot[].features
    var rows = slot[].rows
    if n == 0 or d == 0:
        return  # scikit-learn's (0, d) answer: nothing to write
    if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != n or call[].dst.cols != d:
        raise Error("ValueError: the sample buffer holds " + String(n) + " x " + String(d) + " float32 values")
    var seed: UInt64
    var given = -1
    if call[].param_count >= 2 and call[].params:
        given = Int(_Words(unsafe_from_address=call[].params)[unsafe_offset=1])
    if given < 0:
        seed = seed_of_none(SEED_NONE_SAMPLER, "KernelDensity.sample")
    else:
        seed = UInt64(given)
    var seed_lo = Int(seed & UInt64(0xFFFFFFFF))
    var seed_hi = Int(seed >> UInt64(32))
    var driver = KDENativeDriver(call[].route.entry.call)
    _kde_weights_own(slot)  # (weights left on the device: their cumulative sums are made on the host)
    var has_weights = slot[].weights != 0
    if slot[].space.on() and (call[].route.flags & KDE_CAP_RESIDENT) != 0:
        # lane w849: the resident fit holds the moved rows; the draws are from the rows as given, uploaded for this call
        var given_rows = driver.prepare(kde_prepare_request(kde_fit_key(slot[].train, rows, d, slot[].weights,
            slot[].kernel, slot[].kde_metric, slot[].bandwidth), has_weights))
        try:
            driver.sample(KDESampleRequest(given_rows, slot[].train, slot[].weights, call[].dst.data, rows, d, n,
                seed_lo, seed_hi, slot[].kernel == "gaussian", slot[].bandwidth))
        finally:
            driver.release(given_rows)
        return
    var held = _handle_seen(slot)
    if held < 0 and (call[].route.flags & KDE_CAP_RESIDENT) != 0:
        # the GPU image: its resident fit, prepared once per fit as `_kde_scores_rows` prepares it
        var key = kde_fit_key(slot[].train, rows, d, slot[].weights, slot[].kernel, slot[].kde_metric,
            slot[].bandwidth)
        _resident_keep(slot, call, driver.prepare(kde_prepare_request(key, has_weights)))
        held = _handle_seen(slot)
    driver.sample(KDESampleRequest(held, slot[].train, slot[].weights, call[].dst.data, rows, d, n,
        seed_lo, seed_hi, slot[].kernel == "gaussian", slot[].bandwidth))


def _kde_weights_own(slot: _Slot) raises:
    """The sample weights a state keeps on the device alone (`w_slot`; lane w1132c), read home once, for an export of
    them or a sample, whose cumulative weights are a host prefix sum (kde/kde_sample.mojo). One compare otherwise."""
    if slot[].weights >= 0:
        return
    var words = List[Float32](length=max(slot[].rows, 1), fill=0.0)
    arena_store_read(slot[].x_store, slot[].w_slot, Int(words.unsafe_ptr()), slot[].rows)
    slot[].weights_owned = words^
    slot[].weights = Int(slot[].weights_owned.unsafe_ptr())


def _kde_own(slot: _Slot, asked: Bool) raises:
    """Copy the borrowed training rows and weights into the state, once
    (the class's fit snapshot); the state reads its own copies from then on.
    A resident copy holds the same words and stays. Rows and weights the
    state keeps on the device (`x_slot`, `w_slot`) borrow nothing: they come
    home when an export reads them (`asked`), once and together (a resident
    fit is prepared from both here or both there, or from rows there and
    weights here)."""
    if asked:
        _kde_weights_own(slot)
    var count = slot[].rows * slot[].features
    if slot[].train < 0:
        if asked:
            var words = List[Float32](length=max(count, 1), fill=0.0)
            arena_store_read(slot[].x_store, slot[].x_slot, Int(words.unsafe_ptr()), count)
            slot[].train_owned = words^
            slot[].train = Int(slot[].train_owned.unsafe_ptr())
    elif slot[].train != 0 and slot[].train != Int(slot[].train_owned.unsafe_ptr()):
        slot[].train_owned = List[Float32](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=slot[].train_owned.unsafe_ptr(), src=_F32P(unsafe_from_address=slot[].train),
                count=count)
        slot[].train = Int(slot[].train_owned.unsafe_ptr()) if count > 0 else 0
    if slot[].weights > 0 and slot[].weights != Int(slot[].weights_owned.unsafe_ptr()):
        slot[].weights_owned = List[Float32](length=slot[].rows, fill=0.0)
        unsafe_memcpy(dest=slot[].weights_owned.unsafe_ptr(), src=_F32P(unsafe_from_address=slot[].weights),
            count=slot[].rows)
        slot[].weights = Int(slot[].weights_owned.unsafe_ptr())


def _kde_export(slot: _Slot, call: _Call) raises:
    if not slot[].fitted:
        raise Error("NotFittedError: This KernelDensity instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    if (call[].flags & MEMBER_EXPORT_OWN) != 0:
        # THE LIFETIME RULE: the rows and the weights, once; no view is answered.
        _kde_own(slot, False)
        return
    var block = call[].block
    # lane w749b: a tree-word state walks its tree words last (_BLOCK_KDE_TREE); one compare otherwise
    var walked = 3 + (1 if slot[].tree.algorithm != NEIGHBOR_ALGORITHM_BRUTE else 0)
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= walked:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KernelDensity member has " + String(walked) + " fitted blocks")
        if block == 3:
            block = _BLOCK_KDE_TREE
        else:
            block = MEMBER_BLOCK_SCALARS if block == 2 else (_BLOCK_TRAIN if block == 0 else _BLOCK_WEIGHTS)
    _kde_own(slot, block == _BLOCK_TRAIN)
    if block == _BLOCK_WEIGHTS:
        _kde_weights_own(slot)
    if block == _BLOCK_KDE_TREE:
        call[].dst = MemberMatrix(Int(slot[].tree_words.unsafe_ptr()), 1, 4, MEMBER_F64)
    elif block == _BLOCK_TRAIN:
        call[].dst = MemberMatrix(slot[].train, slot[].rows if slot[].train != 0 else 0, slot[].features)
    elif block == _BLOCK_WEIGHTS:
        call[].dst = MemberMatrix(slot[].weights, 1 if slot[].weights != 0 else 0,
            slot[].rows if slot[].weights != 0 else 0)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 2, MEMBER_F64)
    elif block == _BLOCK_BANDWIDTH and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        call[].dst = MemberMatrix(Int(slot[].bandwidth_word.unsafe_ptr()), 1, 1, MEMBER_F64)  # w520-s2: bandwidth_
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KernelDensity member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = walked


def _kde_import(slot: _Slot, call: _Call) raises:
    var block = call[].block
    if block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        _release_resident(slot, call)
        slot[].fitted = False
    var count = call[].x.rows * call[].x.cols
    if block == _BLOCK_TRAIN or block == _BLOCK_WEIGHTS:
        if count > 0 and not call[].x.dense_host(MEMBER_F32):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the KernelDensity blocks are dense host float32 matrices")
        var values = List[Float32](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=values.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        neighbor_search_drop(slot[].tree)  # lane w749b: a tree over the rows or weights this block replaces
        if block == _BLOCK_TRAIN:
            slot[].train_owned = values^
            slot[].train = Int(slot[].train_owned.unsafe_ptr()) if count > 0 else 0
            slot[].rows = call[].x.rows
            slot[].features = call[].x.cols
        else:
            slot[].weights_owned = values^
            slot[].weights = Int(slot[].weights_owned.unsafe_ptr()) if count > 0 else 0
    elif block == _BLOCK_KDE_TREE:
        # lane w749b: the tree words of a tree-word state (the walk's last block); the tree is built at the first
        # score that walks it
        if not call[].x.dense_host(MEMBER_F64) or count != 4:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the KernelDensity tree block is four host float64 words (algorithm, leaf_size, "
                + "atol, rtol)")
        var given = _Words(unsafe_from_address=call[].x.data)
        var words: List[Float64] = [given[unsafe_offset=0], given[unsafe_offset=1], given[unsafe_offset=2], given[unsafe_offset=3]]
        var algorithm = Int(words[0])
        if ((algorithm == NEIGHBOR_ALGORITHM_KD_TREE or algorithm == NEIGHBOR_ALGORITHM_BALL_TREE)
                and not neighbor_tree_serves(algorithm, _kde_tree_code(slot[].kde_metric))):
            neighbor_algorithm_refuse("KernelDensity", algorithm, slot[].kde_metric)
        _kde_tree_take(slot, words)
    elif block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or count != 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the KernelDensity scalars block is two host float64 words (rows, features)")
        var source = _Words(unsafe_from_address=call[].x.data)
        var scalars: List[Float64] = [source[unsafe_offset=0], source[unsafe_offset=1]]
        slot[].scalars = scalars^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KernelDensity member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if (slot[].train == 0 or slot[].rows <= 0 or slot[].features <= 0 or len(slot[].scalars) != 2
            or (slot[].weights != 0 and len(slot[].weights_owned) != slot[].rows)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted KernelDensity state needs its training rows and scalars blocks")
    _kde_bandwidth_resolve(slot)
    _kde_space_fit(slot, call)
    slot[].fitted = True


def _i32_view(values: List[Int32]) -> MemberMatrix:
    var count = len(values)
    return MemberMatrix(Int(values.unsafe_ptr()) if count > 0 else 0, 1 if count > 0 else 0, count, MEMBER_I32)


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block. The slot owns the words; they stay valid
    until this state's next fit, import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: This DBSCAN instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > 4:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a DBSCAN member has five fitted blocks")
        block = MEMBER_BLOCK_SCALARS if block == 4 else MEMBER_BLOCK_FAMILY + block
    if block == _BLOCK_LABELS:
        call[].dst = _i32_view(slot[].labels)
    elif block == _BLOCK_INDICES:
        call[].dst = _i32_view(slot[].indices)
    elif block == _BLOCK_CORE_LABELS:
        call[].dst = _i32_view(slot[].core_labels)
    elif block == _BLOCK_COMPONENTS:
        var m = len(slot[].core_labels)
        call[].dst = MemberMatrix(Int(slot[].components.unsafe_ptr()) if m > 0 else 0, m, slot[].features)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 2, MEMBER_F64)
    elif block == _BLOCK_EXECUTION and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # lane w997: `execution_`, a view of the state's four int32 words about the last fit's neighbourhood search
        # (not one of the five blocks a save walks: a loaded model has searched nothing)
        if not slot[].searched_fit:
            raise Error("AttributeError: 'DBSCAN' object has no attribute 'execution_'")
        call[].dst = MemberMatrix(Int(slot[].tree_report.unsafe_ptr()), 1, NEIGHBOR_EXEC_ALL, MEMBER_I32)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a DBSCAN member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = 5


def _take_i32(call: _Call, what: String) raises -> List[Int32]:
    var count = call[].x.rows * call[].x.cols
    if count > 0 and not call[].x.dense_host(MEMBER_I32):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the DBSCAN " + what + " block is a dense host int32 vector")
    var values = List[Int32](length=count, fill=0)
    if count > 0:
        unsafe_memcpy(dest=values.unsafe_ptr(), src=_I32P(unsafe_from_address=call[].x.data), count=count)
    return values^


def _import(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var block = call[].block
    if block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        _release_resident(slot, call)
        slot[].fitted = False
    slot[].searched_fit = False  # lane w997: a loaded model has searched nothing (no `execution_`)
    if block == _BLOCK_LABELS:
        slot[].labels = _take_i32(call, "labels")
    elif block == _BLOCK_INDICES:
        slot[].indices = _take_i32(call, "core sample indices")
    elif block == _BLOCK_CORE_LABELS:
        slot[].core_labels = _take_i32(call, "core labels")
    elif block == _BLOCK_COMPONENTS:
        var count = call[].x.rows * call[].x.cols
        if count > 0 and not call[].x.dense_host(MEMBER_F32):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the DBSCAN components block is a dense host float32 matrix")
        slot[].components = List[Float32](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=slot[].components.unsafe_ptr(),
                src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=call[].x.data), count=count)
    elif block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the DBSCAN scalars block is two host float64 words (n_iter, features)")
        var source = _Words(unsafe_from_address=call[].x.data)
        var scalars: List[Float64] = [source[unsafe_offset=0], source[unsafe_offset=1]]
        slot[].scalars = scalars^
        slot[].features = Int(source[unsafe_offset=1])
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a DBSCAN member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var m = len(slot[].core_labels)
    if (slot[].features <= 0 or len(slot[].scalars) != 2 or len(slot[].indices) != m
            or len(slot[].components) != m * slot[].features):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted DBSCAN state needs its core indices, core rows, core labels and"
            + " scalars blocks")
    _space_core(slot, call)  # lane w709
    slot[].fitted = True


def _density_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_SQUARE_FIT | MEMBER_READS_FIT_LABELS
        # No MEMBER_CAN_TEST_ROWS: X is admitted finite by the caller (the
        # DBSCAN and KDE entries do not test it; only KDE weights are checked here).
        var dbscan = MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_SAMPLE_WEIGHT
        # MEMBER_CAN_ROW_INDEX (lane vdf-scope-cluster4): a DBSCAN call reads a host row index (its fold gathered on
        # the host cores); MEMBER_CAN_SCOPE on the GPU image's route with the estimators store, where a search's
        # fit folds are taken on the device out of one copy of X (`_dbscan_store_ok`).
        dbscan |= MEMBER_CAN_ROW_INDEX
        if (call[].route.flags & DBSCAN_CAP_DEV_STORE) != 0 and call[].route.has_second:
            dbscan |= MEMBER_CAN_SCOPE
        # MEMBER_BORROWS_FIT: a fitted KernelDensity state reads the caller's
        # X and weights until an export (or MEMBER_EXPORT_OWN) copied them.
        # DBSCAN owns its state (its core rows are gathered at fit).
        # MEMBER_CAN_ROW_INDEX (lane vdf-scope-cluster2b): a KernelDensity call reads a host row index (its fit
        # then owns the gathered rows); MEMBER_CAN_SCOPE only on the GPU image's route with its resident store,
        # where a search's folds are taken on the device out of one copy of X.
        var kde = (MEMBER_CAN_FIT | MEMBER_CAN_SCORE_SAMPLES | MEMBER_CAN_SCORE | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
            | MEMBER_CAN_SAMPLE_WEIGHT | MEMBER_BORROWS_FIT | MEMBER_CAN_ROW_INDEX)
        if ((call[].route.flags & KDE_CAP_DEV_STORE) != 0 and (call[].route.flags & KDE_CAP_RESIDENT) != 0
                and call[].route.has_second):
            kde |= MEMBER_CAN_SCOPE
        # A HAND-OFF X (lane w833, `MemberHanded` in the ABI entry): DBSCAN's predict on a resident reference set, whose
        # query upload reads the slot's word, and KernelDensity's scores on a resident image (its store form, or the tree)
        if member_handoff_route(call[].route):
            if (call[].route.flags & DBSCAN_CAP_RESIDENT) != 0:
                dbscan |= MEMBER_DEVICE_X_PREDICT
            if (call[].route.flags & KDE_CAP_DEV_STORE) != 0 and (call[].route.flags & KDE_CAP_RESIDENT) != 0:
                kde |= MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_X_FIT  # (lane w1132b: `_kde_fit_handed`)
        if call[].state != 0:
            var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
            if (slot[].kind == _KIND_DBSCAN and _fit_reads_slot(slot, call) and member_handoff_route(call[].route)):
                # (lane w928; it gathers its core rows and keeps none of X) and the sample weights beside X, which the
                # stages upload by a slot's word as a fold's (`_fit_fold`; dbscan/estimator.mojo)
                dbscan |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_W_FIT
                if (dbscan & MEMBER_DEVICE_X_PREDICT) != 0:
                    # a predict's labels in an int32 slot (dbscan/labeled_reference_resident.mojo), and (lane w1144)
                    # fit_predict's (`_fit_rows`), so a state that is not fitted says it too
                    dbscan |= MEMBER_DEVICE_DST_CODES
            if slot[].kind != _KIND_KDE:
                return dbscan
            if (kde & MEMBER_DEVICE_X_FIT) != 0:
                # (lane w1132c) and the fit's sample weights beside its rows (`_kde_fit_handed`), and, of a fitted state (a
                # tree's too: lane w1144), score_samples' float32 answer in a slot (core/member_host_door.mojo `member_answers_there`)
                kde |= MEMBER_DEVICE_W_FIT
                if slot[].fitted:
                    kde |= MEMBER_DEVICE_DST_PREDICT
            return kde
        return dbscan | (kde & ~MEMBER_DEVICE_X_FIT)  # (a DBSCAN fit answers that bit with its state alone)
    if operation == MEMBER_OP_NEW:
        if not call[].params or call[].param_count < 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a density member's first parameter word is its kind")
        var words = _Words(unsafe_from_address=call[].params)
        var kind = Int(words[unsafe_offset=0])
        if kind == _KIND_KDE:
            var want = 4
            if call[].param_count >= 4 and (words[unsafe_offset=2] < 0.0 or words[unsafe_offset=3] < 0.0):
                # A name outside the tables: its two byte counts, then its bytes.
                want = 6
                if call[].param_count >= 6:
                    want += (member_words_byte_slots(Int(words[unsafe_offset=4]) if words[unsafe_offset=2] < 0.0 else 0)
                        + member_words_byte_slots(Int(words[unsafe_offset=5]) if words[unsafe_offset=3] < 0.0 else 0))
            if call[].param_count != want and (want != 4 or call[].param_count < MSPACE_TAIL_VALUES):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KernelDensity member takes four parameter words (kind, bandwidth,"
                    + " kernel, metric), and a name's byte words after them when its code is -1, or metric_params'"
                    + " tail when it is given")
            # (lane w695) -1 'scott' and -2 'silverman' are the rules the fit resolves (`_kde_bandwidth_resolve`, served
            # since 9a24b56d18, which left this check refusing them: the first verify run, local-units-r9,
            # identity.kde-linear-cosine refused "bandwidth must be positive, got -1.0"); any other value is a width
            if not (words[unsafe_offset=1] > 0.0 or words[unsafe_offset=1] == -1.0 or words[unsafe_offset=1] == -2.0):
                raise Error("ValueError: bandwidth must be positive, got " + String(words[unsafe_offset=1]))
        elif kind == _KIND_DBSCAN:
            if call[].param_count != 7 and call[].param_count != 8 and call[].param_count < MSPACE_TAIL_VALUES:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a DBSCAN member takes seven or eight parameter words (kind, eps,"
                    + " min_samples, metric, algorithm, max_iterations, max_mbytes_per_batch[, prediction_data]),"
                    + " then metric_params' tail when it is given")
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: density member kind " + String(kind) + " is not published")
        call[].state = _mint(words, call[].param_count)
        return 0
    if operation == MEMBER_OP_FREE:
        var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        try:
            neighbor_search_drop(held[].tree)  # lane w749b: a GPU library's tree releases its device words
            _release_resident(held, call)
        finally:
            _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        call[].out_cols = 1
        call[].classes = 0
        if (call[].flags & MEMBER_FAMILY_QUERY) != 0 and call[].block == KDE_SAMPLE:
            # KernelDensity.sample's sizing (lane GENFIX3; core/member_host_door.mojo `member_host_call_result`):
            # n_samples x features float32 (option word 0, its default 1; the fitted features); a call the sample
            # refuses (unfitted, another kernel, n_samples < 0) is sized 1 x 1: it refuses before it writes
            call[].dst.rows = 1
            call[].out_dtype = MEMBER_F32
            if call[].state != 0:
                var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
                var n = _kde_sample_count(call)
                if held[].kind == _KIND_KDE and held[].fitted and _kde_sample_draws(held) and n >= 0:
                    # (n_samples 0: scikit-learn's (0, features) answer, an empty field: MEMBER_ROWS_EMPTY)
                    call[].dst.rows = n if n > 0 else MEMBER_ROWS_EMPTY
                    call[].out_cols = held[].features
                    if (call[].route.flags & KDE_CAP_RESIDENT) != 0 and member_handoff_route(call[].route):
                        member_second_there(call)  # (the draws in a slot of a caller that keeps them there)
            return 0
        # The kind: the state's, else NEW word 0. DBSCAN predict: int32
        # labels; KernelDensity score_samples: float32 log densities.
        var which = -1
        if call[].state != 0:
            which = _Slot(unsafe_from_address=_STORE.lookup(call[].state))[].kind
        elif call[].params and call[].param_count >= 1:
            which = Int(_Words(unsafe_from_address=call[].params)[unsafe_offset=0])
        if which == _KIND_DBSCAN and call[].flags == MEMBER_OP_PREDICT:
            call[].out_dtype = MEMBER_I32
        elif which == _KIND_KDE and call[].flags == MEMBER_OP_SCORE_SAMPLES:
            call[].out_dtype = MEMBER_F32
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    if slot[].kind == _KIND_KDE:
        if operation == MEMBER_OP_PREDICT and call[].block == KDE_SAMPLE:
            # KernelDensity.sample (scikit-learn's: `_kde_sample`); was refused "not implemented" on every path
            _kde_sample(slot, call)
            return 0
        if operation == MEMBER_OP_FIT and call[].x.home == MEMBER_HOME_HANDOFF:
            _kde_fit_handed(slot, call)
        elif operation == MEMBER_OP_FIT:
            _kde_fit(slot, call)
        elif operation == MEMBER_OP_SCORE_SAMPLES:
            _kde_scores(slot, call, False)
        elif operation == MEMBER_OP_SCORE:
            _kde_scores(slot, call, True)
        elif operation == MEMBER_OP_EXPORT:
            _kde_export(slot, call)
        elif operation == MEMBER_OP_IMPORT:
            _kde_import(slot, call)
        else:
            member_unsupported("KernelDensity", operation)
        return 0
    if operation == MEMBER_OP_FIT and call[].x.home == MEMBER_HOME_HANDOFF:
        # (audit w1025a) a precomputed matrix is tested once, with its sign (`_fit_rows`)
        var saved = member_handoff_enter(call, _EST, True) if slot[].metric == DBSCAN_METRIC_PRECOMPUTED else (
            member_handoff_fit(call, _EST, String("ValueError: Input X contains NaN or infinity (DBSCAN).")))
        try:
            _fit(slot, call)
        finally:
            saved.restore(call)
    elif operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _predict(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_EST, operation)
    return 0


def density_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the Density family (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = _Call(unsafe_from_address=address)
        var handed = MemberHanded(call, operation, "Density")
        var left = MemberHandedDst(call, operation)  # (one compare for a host dst)
        var word = 0
        try:
            if left.given and (operation == MEMBER_OP_SCORE_SAMPLES  # (KernelDensity's; lane w1132c)
                               or (operation == MEMBER_OP_PREDICT and call[].block == KDE_SAMPLE
                                   and (call[].flags & MEMBER_FAMILY_QUERY) != 0)):  # (and its draws)
                left.open_slot(call)
            elif left.given and not left.open_codes(call):  # (a DBSCAN predict's labels in an int32 slot)
                left.refuse(_EST, True)
            word = _density_member(operation, address)
        finally:
            left.close(call)
            handed.close(call)
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # (lock word), the labeled-reference resident registry (dbscan/labeled_reference_resident.mojo: its lock
            # word), the arena cache and the estimators / fold stores (locked), the API tables and contexts (published
            # once; used under the device-work lock). So DBSCAN's and KernelDensity's C calls take no process lock.
            word |= MEMBER_GIL_FREE
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
