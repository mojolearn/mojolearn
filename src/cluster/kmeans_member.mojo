# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""KMeans as a MEMBER (core/member_abi.mojo, MEMBER-ABI-V2.md).

One entry, `kmeans_member_v2`, handed by the KMeans route rows
(cluster/member_route_rows_kmeans.mojo; the old bindings' images published it
through `kmeans_member_publish`, removed with their RUN halves:
core/mojolearn_run.mojo and the publisher are recoverable at a115eb634e). It runs the
family's existing typed RUN (`KMeansNativeDriver`, core/kmeans_native_api.mojo)
over the KMeans entry of the `DeviceRoute` it is handed: `route.entry` is the
KMeans native entry of the member's image, `route.flags` that entry's
capability word (`KMEANS_CAP_*`, read once by the caller's UNPACK). No other
route slot is read. No kernel is touched.

MEMBER_OP_NEW parameters (Float64 words, 8, or more for explicit starting
centers): [0] n_clusters, [1] init (0 'k-means++', 1 'random', 2 explicit
starting centers), [2] n_init, [3] max_iter, [4] tol,
[5] random_state as the BITS of an int64 (exact for every seed:
`bitcast[DType.float64](Int64(seed))`), [6] metric (0 'euclidean' /
'l2_expanded', 1 'l2_sqrt_expanded'), [7] oversampling_factor.
With init 2 (lane mf-clu6) the starting centers follow as DATA read once at
the caller's UNPACK: [8] 1 given / 0 absent (init code 2 given
without an array; lane w520-s3: init_centroids and the spelling 'array' removed), [9] their rows, [10] their columns, then their float32
words packed two per word (core/cluster_member_words.mojo). The fit raises
the class's own door's refusals in its order (bindings/kmeans_native_pack.mojo
`_kmeans_fit`): n_clusters above the rows, the absent centers, their shape
against (n_clusters, features of X), a NaN or an infinity in them; then it
copies them into the state's centers, which the kernel refines in place.
Kind 0 KMeans (a clusterer, not a classifier: `y` is not read, `classes` 0).

Views: X dense row-major host float32; sample weights a host float32 vector
(MEMBER_CAN_SAMPLE_WEIGHT; negative weights are the estimator's own rule).
A HOST-home X with a host int32 / int64 `row_index` (a caller's host
fold or drawn rows: MEMBER_CAN_ROW_INDEX) is gathered here
once per call, rows (and the weights' rows) in row tasks across the host's
cores (core/admitted_rows_gather.mojo), then runs the host route as gathered
host words would (lane fx-audit 7); inside a resident scope on the fold image
it runs the device fold instead (`_scoped_indexed`), weighted or not. A
column index or a device view on a host image: refused in words.
X is tested finite by the kernel over its own upload (fit and every query,
host and device images: `test_finite` is always set); a NaN or an infinity is
refused in admit_x's wording. Given sample weights are scanned here (one
parallel host scan) and refused in the estimator's words, so the kind has
MEMBER_CAN_TEST_ROWS: a caller makes no finite scan of X for it.

Outputs: predict writes the cluster ids as int32 (MEMBER_I32, rows x 1);
transform writes float32 Euclidean distances (rows x n_clusters), whatever the model's metric.
`call.fit_output = MEMBER_OP_PREDICT` writes the training labels in the fit
call (fit_predict); `MEMBER_OP_TRANSFORM` writes the fitted rows' distances
(fit_transform: one fused call where the image has it, `KMEANS_CAP_JOINT`).
Score (MEMBER_OP_SCORE, lane mf-kmeans5): `call.value` = scikit-learn's
`KMeans.score(X, sample_weight)`, minus the inertia of X on the state's
centers: the image's KMEANS_SCORE op, the fit's post-loop cost over the given
rows (weights optional, MEMBER_CAN_WEIGHTED_SCORE; a device fold gathers its
weights on the device), on the resident centers of a GPU image as a query is.

Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), in index order:
0 `MEMBER_BLOCK_FAMILY` float32 n_clusters x features, the centers;
1 `MEMBER_BLOCK_SCALARS` float64 [inertia, n_iter, sum_scale, weight_scale];
2 `MEMBER_BLOCK_FAMILY + 1` int32 1 x rows, the training labels (empty after
an import that did not give them); then, only when the fit kept one
(store_history=True, the FIT option word 0; lane w530-t11), 3
`MEMBER_BLOCK_HISTORY` float64 iterations x 3, one row per Lloyd iteration of
every restart [the iteration's centre shift (the stopping test's number), the
restart's index, the restart's final inertia] (lane w530-t11b; was one row per
restart). An import needs the first two.
By name only (not counted, not saved): `MEMBER_BLOCK_FAMILY + 2` float64
[iterations, milliseconds], the last fit's loop (`KMeans.fit_loop_`; empty
after an import).

The fitted state is OWNED here, in a process-wide store of fixed chunks: a
slot never moves once minted, so an operation runs on its slot without the
store's lock (the lock covers mint, free and the handle lookup). A state on a
GPU image keeps its centers resident after its first query (one upload per
fitted state, as the estimator's own resident holder), released at its next
fit, import or free. Serial by nature here: the store's bookkeeping.
"""
from core.abi.abi_reads import MEMBER_READS_FIT_LABELS
from std.memory import bitcast, unsafe_memcpy
from core.admitted_refusals import admitted_finite_refuse, door_rows_refuse
from cluster.kmeans_native_api import (
    KMeansNativeDriver, KMeansFitRequest, KMeansFitResult, KMeansQueryRequest, KMeansScoreRequest, KMeansFoldStore,
    KMEANS_CAP_JOINT, KMEANS_CAP_RESIDENT, KMEANS_CAP_FOLD,
)
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_HOME_DEVICE, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT,
    MEMBER_OP_PREDICT, MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_OP_SCORE,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_SCORE,
    MEMBER_CAN_WEIGHTED_SCORE, MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_CAN_DEVICE_VIEWS, MEMBER_CAN_ROW_INDEX,
    MEMBER_CAN_TEST_ROWS, MEMBER_HOME_HOST, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX,
    MEMBER_IMPORT_DONE, MEMBER_BLOCK_HISTORY, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.fit_history import FitHistory
from core.member_history import history_asked, history_export, history_import, history_walk_count
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from cluster.resident_handle import resident_handle_keep, resident_handle_seen
from core.member_store import MemberStore
from core.host_finite_scan import host_all_finite_f32
from core.cluster_member_words import member_words_take_f32, member_words_f32_slots
from core.admitted_rows_gather import admitted_gather_rows_f32, ARG_OUT_OF_RANGE
from core.abi.abi_core import MEMBER_CAN_SCOPE, MEMBER_SCOPE_NONE
from core.abi.abi_residency import MEMBER_DEVICE_X_PREDICT
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT
from core.abi.abi_core import MEMBER_HOME_HANDOFF
from core.abi.abi_residency import MEMBER_DEVICE_X_TRANSFORM, MEMBER_DEVICE_DST_TRANSFORM  # lane w1042
from core.abi.abi_residency import MEMBER_DEVICE_DST_CODES  # lane w1132b: a predict's cluster numbers in a slot
from core.io.io_enter import MemberHanded, member_handoff_enter
from core.io.io_core import member_handoff_finite, member_handoff_route, member_word_view
from core.abi.abi_residency import MEMBER_DEVICE_W_FIT  # lane w1132b: a fit's sample weights in a slot
from core.member_handed_dst import MemberHandedDst
from core.abi.abi_core import MEMBER_GIL_FREE
from core.host_parallel import host_widen_index_i64
# lane vdf-scope-cluster (2026-11-24): the scope's per-family store (lane vdf-scope-run,
# core/arena_cache_run.mojo) on the fold image's store (core/kmeans_fold_transport.mojo).
from cluster.kmeans_fold_transport import kmeans_fold_store_ref, KMEANS_FOLD_PREFIX
from core.arena_cache_run import arena_scope_store_put, arena_cache_put, arena_cache_free
# lane w1443: several KMeans members fitted by one request (`_fit_members`)
from cluster.kmeans_members_types import KMEANS_MEMBER_FITTED, KMeansMembers, KMeansScoreMembers
from cluster.kmeans_native_api import KMEANS_CAP_MEMBERS
from core.abi.abi_reads import MEMBER_READS_SCORE_MEMBERS  # lane w1445 (`_score_members`)
from core.abi.abi_members import (
    MEMBER_FIT_MEMBERS, MEMBERS_FITTED, MembersAt, member_members_answer, member_members_call, member_members_of,
    member_members_refuse,
)
from core.abi.abi_reads import MEMBER_READS_MEMBERS
from core.io.io_enter import MemberHandoffSaved

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _EST = "KMeans"
comptime _WORDS = 8
comptime _INIT_START = 2
comptime _START_AT = 11
comptime _BLOCK_CENTERS = MEMBER_BLOCK_FAMILY
comptime _BLOCK_LABELS = MEMBER_BLOCK_FAMILY + 1
# The last fit's loop (`KMeans.fit_loop_`): float64 [iterations, milliseconds],
# exported by name only (not a saved block: not counted by MEMBER_BLOCK_BY_INDEX).
comptime _BLOCK_LOOP = MEMBER_BLOCK_FAMILY + 2
# store_history (lane w530-t11): the FIT option word 0 (core/schema/kmeans.json "pack": {"fit_option": 0}), read once
# per fit; one row per Lloyd iteration of every restart, 3 columns [centre shift, restart, the restart's final
# inertia] (lane w530-t11b; cluster/impl/detail/kmeans.mojo, cluster/host/kmeans_oracle.mojo)
comptime _FIT_OPTION_HISTORY = 0
comptime _HISTORY_COLUMNS = 3


struct KMeansMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var clusters: Int
    var init: Int
    var restarts: Int
    var iterations: Int
    var seed: Int
    var metric: Int
    var tolerance: Float64
    var oversampling: Float64
    var fitted: Bool
    var features: Int
    # The resident center handle of a GPU image (-1: none minted).
    var handle: Int
    var centers: List[Float32]
    var labels: List[Int32]
    var scalars: List[Float64]
    # The last fit's loop [iterations, milliseconds] (empty: none recorded).
    var loop: List[Float64]
    # Explicit starting centers (init 2, lane mf-clu6): given, shape, words.
    var start_given: Bool
    var start_rows: Int
    var start_cols: Int
    var start: List[Float32]
    # store_history (lane w530-t11): one row per Lloyd iteration of every n_init restart, MEMBER_BLOCK_HISTORY
    var history: FitHistory

    def __init__(out self):
        self.clusters = 0
        self.init = 0
        self.restarts = 1
        self.iterations = 0
        self.seed = 0
        self.metric = 0
        self.tolerance = 0.0
        self.oversampling = 0.0
        self.fitted = False
        self.features = 0
        self.handle = -1
        self.centers = List[Float32]()
        self.labels = List[Int32]()
        self.scalars = List[Float64]()
        self.loop = List[Float64]()
        self.start_given = False
        self.start_rows = 0
        self.start_cols = 0
        self.start = List[Float32]()
        self.history = FitHistory()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# KMeansMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's cleared lists are freed after the unlock; THE FIRST-QUERY RACE takes the same word through
# `lock_word()`). V4: the store became MemberStoreTable[KMeansMemberSlot] (generation / live moved from the slot to the
# store's cell); name and version moved together.
# V3 (audit XC, wave 6): KMeansMemberSlot gained `loop` this wave (THE RULE, core/shared_slot.mojo).
# V5 (lane w530-t11): KMeansMemberSlot gained `history` (store_history).
comptime _STORE = MemberStore[KMeansMemberSlot, "MojolearnKMeansMemberStoreV5", 5, "KMeans", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[KMeansMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(words: MutPointer[Float64, MutUntrackedOrigin], count: Int) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock; a default state is unfitted
    with no resident handle and no starting centers)."""
    var state = KMeansMemberSlot()
    state.clusters = Int(words[unsafe_offset=0])
    state.init = Int(words[unsafe_offset=1])
    state.restarts = Int(words[unsafe_offset=2])
    state.iterations = Int(words[unsafe_offset=3])
    state.tolerance = words[unsafe_offset=4]
    state.seed = Int(bitcast[DType.int64](words[unsafe_offset=5]))
    state.metric = Int(words[unsafe_offset=6])
    state.oversampling = words[unsafe_offset=7]
    if state.init == _INIT_START and count > _WORDS:
        state.start_given = words[unsafe_offset=8] != 0.0
        state.start_rows = Int(words[unsafe_offset=9])
        state.start_cols = Int(words[unsafe_offset=10])
        state.start = member_words_take_f32(Int(words), _START_AT, state.start_rows * state.start_cols)
    return _STORE.mint(state^)


def _release_resident(slot: _Slot, call: _Call) raises:
    """Release the slot's resident centers (a GPU image's handle), before a
    new fit or import and at free."""
    if slot[].handle < 0:
        return
    var handle = slot[].handle
    slot[].handle = -1
    KMeansNativeDriver(call[].route.entry.call).release(handle)


def _resident_keep(slot: _Slot, driver: KMeansNativeDriver, handle: Int) raises:
    """THE FIRST-QUERY RACE (cluster/resident_handle.mojo): the slot keeps this handle, or another thread's; the copy it does
    not keep is released at once."""
    var spare = resident_handle_keep(_STORE.lock_word(), Int(Pointer(to=slot[].handle)), handle)
    if spare >= 0:
        driver.release(spare)


@always_inline
def _handle_seen(slot: _Slot) -> Int:
    return resident_handle_seen(Int(Pointer(to=slot[].handle)))


def _fold(call: _Call) raises -> KMeansFoldStore:
    """The device fold of X (the device-home views `_scoped_indexed` alone
    makes: X, its int64 row index and, when given, the whole weight vector, in
    one store of an image with the fold entry), or an inactive store for a
    whole dense host X. Every other view is refused in words."""
    if call[].column_index.rows > 0:
        raise Error("TypeError: a KMeans member reads every column of X (no column index)")
    if call[].x.home != MEMBER_HOME_DEVICE:
        # A host row index never reaches here: `_host_indexed` gathered it.
        if not call[].x.dense_host(MEMBER_F32):
            raise Error("TypeError: a KMeans member reads X as a dense host float32 view")
        return KMeansFoldStore()
    # THE WEIGHTED FOLD (lane vdf-scope-cluster2a): the whole weight
    # vector resident in the same store, gathered by the same index on
    # the device (its finite test there, refused in the estimator's words).
    var weights_slot = call[].weights.data if call[].weights.rows > 0 else -1
    return KMeansFoldStore(call[].x.data, call[].x.rows, call[].row_index.data, weights_slot)


def _rows(call: _Call, fold: KMeansFoldStore) -> Int:
    return call[].row_index.rows if fold.active() else call[].x.rows


def _refuse(finite: Int, range_error: Int, fold: KMeansFoldStore) raises:
    if fold.active():
        door_rows_refuse(finite, range_error, _EST, fold.rows)
    else:
        admitted_finite_refuse(finite, _EST)


struct _Kept(Movable):
    """One member's fit, made ready by `_fit` and NOT run (lane w1443, `_fit_members`): the lone fit's own request, whose
    addresses name the state's words and its group's views."""
    var ready: Bool
    var request: KMeansFitRequest

    def __init__(out self):
        self.ready = False
        self.request = KMeansFitRequest(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, False, 0.0, 0.0, KMeansFoldStore())


def _fit_done(slot: _Slot, cols: Int, result: KMeansFitResult):
    """What `_fit` keeps of a fit's result words. One body for a lone fit and for a member of a request of several."""
    slot[].features = cols
    slot[].scalars = List[Float64](length=4, fill=0.0)
    slot[].scalars[0] = result.inertia
    # n_iter_: the kernel answers max_iter + 1 for a fit max_iter cut (cuVS' loop variable); the iterations run are max_iter
    slot[].scalars[1] = Float64(min(result.iterations, slot[].iterations))
    slot[].scalars[2] = result.sum_scale
    slot[].scalars[3] = result.weight_scale
    slot[].loop = List[Float64](length=2, fill=0.0)
    slot[].loop[0] = Float64(result.loop.iterations)
    slot[].loop[1] = result.loop.milliseconds()
    slot[].fitted = True


def _fit(slot: _Slot, call: _Call, gather: Int = 0) raises:
    """`gather` (lane w1443): 0, a fit. Else the address of a `_Kept`: the fit is made ready by every statement below and
    its request is KEPT there, not run (`_fit_members`). One compare a lone fit."""
    var fold = _fold(call)
    var output = call[].fit_output
    if output != 0 and output != MEMBER_OP_PREDICT and output != MEMBER_OP_TRANSFORM:
        member_unsupported(_EST, output)
    var rows = _rows(call, fold)
    var cols = call[].x.cols
    var k = slot[].clusters
    if k > rows:
        raise Error("mojolearn: n_clusters=" + String(k) + " exceeds n_samples=" + String(rows))
    if slot[].init == _INIT_START:
        _start_check(slot, k, cols)
    var weights = _weights(call, fold, rows, "fit")
    var weight_count = rows if (weights != 0 or fold.weights >= 0) else 0
    var distances = 0
    # (audit w1151a) a session's fit_predict: the caller's slot of int32 words (`open_codes` made it its word), which the entry
    # writes from the labels' own device words; 0 for a host dst, copied from the state's below
    var labels_there = min(call[].dst.data, 0) if output == MEMBER_OP_PREDICT else 0
    var joint = (output == MEMBER_OP_TRANSFORM and not fold.active()
        and (call[].route.flags & KMEANS_CAP_JOINT) != 0)
    if output == MEMBER_OP_PREDICT:
        _destination(call, rows, 1, MEMBER_I32, "the label buffer")
    elif output == MEMBER_OP_TRANSFORM:
        _destination(call, rows, k, MEMBER_F32, "the distance buffer")
        if joint:
            distances = call[].dst.data
    _release_resident(slot, call)
    slot[].fitted = False
    slot[].centers = List[Float32](length=k * cols, fill=0.0)
    if slot[].init == _INIT_START:
        # A COPY, as the door's: the kernel refines the centers in place and
        # the state's starting words serve its next fit.
        unsafe_memcpy(dest=slot[].centers.unsafe_ptr(), src=slot[].start.unsafe_ptr(), count=k * cols)
    slot[].labels = List[Int32](length=rows, fill=0)
    # store_history (lane w530-t11): one read of the option per fit; one row per Lloyd iteration of every restart
    # (n_init x max_iter rows at most; lane w530-t11b)
    var history = 0
    slot[].history.clear()
    if history_asked(call, _FIT_OPTION_HISTORY) and not fold.active():
        slot[].history.begin(_HISTORY_COLUMNS, max(slot[].restarts, 1) * max(slot[].iterations, 1))
        history = slot[].history.address()
    var request = KMeansFitRequest(0 if fold.active() else call[].x.data, Int(slot[].centers.unsafe_ptr()),
        Int(slot[].labels.unsafe_ptr()), weights, distances, rows, cols, k, weight_count, slot[].iterations,
        slot[].seed, slot[].restarts, slot[].init, slot[].metric, True, slot[].tolerance,
        slot[].oversampling, fold, history, labels_there)
    if gather != 0:
        var kept = MutPointer[_Kept, MutUntrackedOrigin](unsafe_from_address=gather)
        kept[].request = request.copy()
        kept[].ready = True
        return
    var result = KMeansNativeDriver(call[].route.entry.call).fit(request)
    _refuse(result.finite, result.range_error, fold)
    _fit_done(slot, cols, result)
    if output == MEMBER_OP_PREDICT and labels_there == 0:
        # The kernel's labels are the state's (labels_ block); the caller's
        # buffer gets one copy of the int32 ids (a slot has them: `labels_there`).
        unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=call[].dst.data),
            src=slot[].labels.unsafe_ptr(), count=rows)
    elif output == MEMBER_OP_TRANSFORM and not joint:
        _query(slot, call, True)


def _start_check(slot: _Slot, k: Int, cols: Int) raises:
    """The class's own refusals of explicit starting centers, its words and
    order (bindings/kmeans_native_pack.mojo `_kmeans_fit`): absent, shape
    against (n_clusters, features of X), then a NaN or an infinity."""
    if not slot[].start_given:
        raise Error("mojolearn: init code 2 needs the starting centers: give them as an array, init=<(n_clusters, n_features) array>")
    if slot[].start_rows != k or slot[].start_cols != cols:
        raise Error("mojolearn: the starting centers given as init must be (" + String(k) + ", " + String(cols) + "), got ("
            + String(slot[].start_rows) + ", " + String(slot[].start_cols) + ")")
    if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(slot[].start.unsafe_ptr())),
            k * cols):
        raise Error("Input init contains NaN or infinity (" + String(_EST) + ").")


def _weights(call: _Call, fold: KMeansFoldStore, rows: Int, what: String) raises -> Int:
    """The address of the call's host float32 sample weights (0: none),
    admitted for the fit or the score in the estimator's words."""
    if call[].weights.rows <= 0:
        return 0
    if fold.active():
        return 0  # the fold's weights are its store slot (`_fold`)
    if not call[].weights.dense_host(MEMBER_F32):
        raise Error("TypeError: a KMeans member reads sample_weight as a dense host float32 view")
    if call[].weights.rows != rows or call[].weights.cols != 1:
        raise Error("ValueError: sample_weight and X have different numbers of rows")
    # a slot's weights (`member_handoff_enter` made them its word; lane w1132b) are tested where they lie
    var finite = member_handoff_finite(call[].route, member_word_view(call[].weights.data, rows, 1)) if (
        call[].weights.data < 0) else host_all_finite_f32(
            MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=call[].weights.data), rows)
    if not finite:
        # The estimator's own words (bindings/admitted_family_door.mojo FAMILY_NONFINITE_WEIGHTS).
        raise Error("Input sample_weight contains NaN or infinity.")
    return call[].weights.data


def _destination(call: _Call, rows: Int, cols: Int, dtype: Int, what: String) raises:
    if not call[].dst.dense_host(dtype):
        raise Error("TypeError: a KMeans member writes " + what + " as a dense host "
            + (String("int32") if dtype == MEMBER_I32 else String("float32")) + " view")
    if call[].dst.rows != rows or call[].dst.cols != cols:
        raise Error("ValueError: " + what + " holds " + String(rows) + " x " + String(cols) + " values")


def _query(slot: _Slot, call: _Call, transform: Bool) raises:
    if not slot[].fitted:
        raise Error("RuntimeError: this estimator is not fitted yet")
    var fold = _fold(call)
    var rows = _rows(call, fold)
    var k = slot[].clusters
    if call[].x.cols != slot[].features:
        raise Error("mojolearn: X has " + String(call[].x.cols) + " features, KMeans was fitted with "
            + String(slot[].features))
    if transform:
        _destination(call, rows, k, MEMBER_F32, "the distance buffer")
    else:
        _destination(call, rows, 1, MEMBER_I32, "the label buffer")
    var driver = KMeansNativeDriver(call[].route.entry.call)
    # A fold query uploads the host centers on the store's context (as the
    # estimator's own door); a whole query on a GPU image reads the state's
    # resident copy, minted once at the first query.
    var seen = _handle_seen(slot)
    if not fold.active() and seen < 0 and (call[].route.flags & KMEANS_CAP_RESIDENT) != 0:
        _resident_keep(slot, driver, driver.prepare(Int(slot[].centers.unsafe_ptr()), k, slot[].features))
        seen = _handle_seen(slot)
    var handle = -1 if fold.active() else seen
    var request = KMeansQueryRequest(0 if fold.active() else call[].x.data, Int(slot[].centers.unsafe_ptr()),
        call[].dst.data, rows, slot[].features, k, slot[].metric, True, transform, handle, fold)
    var result = driver.query(request)
    _refuse(result.finite, result.range_error, fold)


def _score(slot: _Slot, call: _Call) raises:
    """MEMBER_OP_SCORE: `call.value` = minus the inertia of the call's X on
    the state's centers (scikit-learn's `KMeans.score`; `y` is not read).
    The image's KMEANS_SCORE op over the same three homes as `_query`."""
    if (call[].flags & MEMBER_FIT_MEMBERS) != 0:  # (lane w1445: one bit test a score; 0 of every lone score)
        _score_members(call)
        return
    if not slot[].fitted:
        raise Error("RuntimeError: this estimator is not fitted yet")
    var fold = _fold(call)
    var rows = _rows(call, fold)
    var k = slot[].clusters
    if call[].x.cols != slot[].features:
        raise Error("mojolearn: X has " + String(call[].x.cols) + " features, KMeans was fitted with "
            + String(slot[].features))
    var weights = _weights(call, fold, rows, "score")
    var weight_count = rows if (weights != 0 or fold.weights >= 0) else 0
    var driver = KMeansNativeDriver(call[].route.entry.call)
    var seen = _handle_seen(slot)
    if not fold.active() and seen < 0 and (call[].route.flags & KMEANS_CAP_RESIDENT) != 0:
        _resident_keep(slot, driver, driver.prepare(Int(slot[].centers.unsafe_ptr()), k, slot[].features))
        seen = _handle_seen(slot)
    var handle = -1 if fold.active() else seen
    var request = KMeansScoreRequest(0 if fold.active() else call[].x.data, Int(slot[].centers.unsafe_ptr()),
        weights, rows, slot[].features, k, weight_count, slot[].metric, True, handle, fold)
    var result = driver.score(request)
    _refuse(result.finite, result.range_error, fold)
    call[].value = -result.inertia


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block. The slot owns the words; they stay valid
    until this state's next fit, import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: This KMeans instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    var count = 3 + history_walk_count(slot[].history)  # a kept history is the walk's last block (lane w530-t11)
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KMeans member has " + String(count) + " fitted blocks")
        block = _BLOCK_CENTERS if block == 0 else (MEMBER_BLOCK_SCALARS if block == 1 else (
            _BLOCK_LABELS if block == 2 else MEMBER_BLOCK_HISTORY))
    if block == MEMBER_BLOCK_HISTORY:
        history_export(slot[].history, call)  # store_history's rows; rows 0 without it (history_ None)
        call[].out_cols = count
        return
    if block == _BLOCK_CENTERS:
        call[].dst = MemberMatrix(Int(slot[].centers.unsafe_ptr()), slot[].clusters, slot[].features)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == _BLOCK_LOOP:
        var words = len(slot[].loop)
        call[].dst = MemberMatrix(Int(slot[].loop.unsafe_ptr()) if words > 0 else 0, 1 if words > 0 else 0,
            words, MEMBER_F64)
    elif block == _BLOCK_LABELS:
        var count = len(slot[].labels)
        call[].dst = MemberMatrix(Int(slot[].labels.unsafe_ptr()) if count > 0 else 0, 1 if count > 0 else 0,
            count, MEMBER_I32)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KMeans member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = count


def _import(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state. The
    walk's first block (the centers, of a load) forgets a history; a saved one
    comes last (MEMBER_BLOCK_HISTORY)."""
    if call[].block == MEMBER_BLOCK_HISTORY:
        history_import(slot[].history, call)
    elif call[].block == _BLOCK_CENTERS:
        if not call[].x.dense_host(MEMBER_F32):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the KMeans centers block is a dense host float32 matrix")
        if call[].x.rows != slot[].clusters:
            raise Error("ValueError: the fitted centers have " + String(call[].x.rows)
                + " rows, n_clusters is " + String(slot[].clusters))
        # fix-py audit (schema kmeans.json cluster_centers_ "assignable"; core/member_schema_run.mojo
        # `schema_attribute_assign` imports ONE block into a FITTED state, flags 0): an assignment keeps the state fitted
        # with the new centers, its labels_, inertia and loop words as they were (scikit-learn's attribute assignment
        # touches nothing else). Everything a query derives from the centers is derived at the query from
        # `slot.centers`: the GPU image's resident copy is released here and minted again from the new centers at the
        # next query (`_query` / `_score`: `driver.prepare`), so the next predict / transform / score uses them. A
        # model load imports into an unfitted state and is unchanged. One Bool read per import
        var assigned = slot[].fitted and (call[].flags & MEMBER_IMPORT_DONE) == 0
        if assigned and call[].x.cols != slot[].features:
            raise Error("ValueError: the assigned centers have " + String(call[].x.cols) + " features, KMeans was "
                + "fitted with " + String(slot[].features))
        _release_resident(slot, call)
        var count = call[].x.rows * call[].x.cols
        slot[].centers = List[Float32](length=count, fill=0.0)
        unsafe_memcpy(dest=slot[].centers.unsafe_ptr(),
            src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=call[].x.data), count=count)
        if assigned:
            return
        slot[].fitted = False
        slot[].features = call[].x.cols
        slot[].labels = List[Int32]()
        slot[].loop = List[Float64]()
        slot[].history.clear()  # a load: a model saved without a history keeps none
    elif call[].block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 4:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the KMeans scalars block is four host float64 words"
                + " (inertia, n_iter, sum_scale, weight_scale)")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        slot[].scalars = List[Float64](length=4, fill=0.0)
        for i in range(4):  # driver-loop: four scalar words
            slot[].scalars[i] = source[unsafe_offset=i]
    elif call[].block == _BLOCK_LABELS:
        var count = call[].x.rows * call[].x.cols
        # a state that holds no labels (an import without them) exports the block empty: its SAVE walk carries it
        # so, and the restore takes it so (lane SFIX-RESTORE)
        if count > 0 and not call[].x.dense_host(MEMBER_I32):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the KMeans labels block is a host int32 vector")
        slot[].labels = List[Int32](length=count, fill=0)
        if count > 0:
            unsafe_memcpy(dest=slot[].labels.unsafe_ptr(),
                src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=call[].x.data), count=count)
    elif call[].block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KMeans member has no fitted block " + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    # By division too (R3-SAVE): `clusters` is the NEW word of a pickled n_clusters; a wrapped product is no match.
    if (slot[].features == 0 or len(slot[].centers) != slot[].clusters * slot[].features
            or len(slot[].centers) // slot[].features != slot[].clusters or len(slot[].scalars) != 4):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted KMeans state needs its centers and scalars blocks")
    slot[].fitted = True


def _capabilities(call: _Call) -> Int:
    var mask = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
        | MEMBER_CAN_SAMPLE_WEIGHT | MEMBER_CAN_TEST_ROWS | MEMBER_CAN_SCORE | MEMBER_CAN_WEIGHTED_SCORE)
    if (call[].route.flags & KMEANS_CAP_FOLD) != 0:
        # SCOPE (lane vdf-scope-cluster): on the fold image a pinned host X under a host row index is kept
        # resident in the caller's scope (the fold store kind) and every fold is taken on the device.
        mask |= MEMBER_CAN_DEVICE_VIEWS | MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE
    if member_handoff_route(call[].route):
        # predict and score upload X with `fold_x_fill` (lane w833; cluster/resident_centers.mojo, cluster/estimator.mojo)
        # and test it there: a hand-off slot too (`MemberHanded` in the ABI entry); a fit as well (lane w928), which keeps
        # its centers and no row; lane w1042: a transform too, which leaves its distances in a hand-off dst where it
        # downloaded them (cluster/estimator.mojo `kmeans_transform_device`)
        mask |= MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_X_FIT
        mask |= MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM
        # (lane w1132b) a predict's cluster numbers too, in an int32 slot (cluster/resident_centers.mojo, cluster/estimator.mojo)
        mask |= MEMBER_DEVICE_DST_CODES
        # and a fit's sample weights beside X (cluster/estimator.mojo `kmeans_fit`)
        mask |= MEMBER_DEVICE_W_FIT
    return mask


def _gather_host(source: MemberMatrix, index: MemberMatrix, width: Int, mut dst: List[Float32]) raises:
    # Rows `index` of the dense host float32 `source` (`width` words a row)
    # into `dst`, in row tasks across the host's cores. Non-finite words are
    # the operation's own test (TEST_ROWS); an index outside X is refused.
    var rows = index.rows
    dst = List[Float32](unsafe_uninit_length=max(rows * width, 1))
    var status: Int
    if index.dtype == MEMBER_I64:
        status = admitted_gather_rows_f32[DType.int64](source.data, source.rows, width, index.data, rows,
                                                       Int(dst.unsafe_ptr()))
    else:
        status = admitted_gather_rows_f32[DType.int32](source.data, source.rows, width, index.data, rows,
                                                       Int(dst.unsafe_ptr()))
    if status == ARG_OUT_OF_RANGE:
        raise Error("IndexError: a KMeans member's row index holds a row outside X's " + String(source.rows)
            + " rows")


struct _ScopedFold(Movable):
    """What `_scope_open` put in the fold store for one call, and the caller's views, which `_scope_close` puts back."""
    var x: MemberMatrix
    var weights: MemberMatrix
    var index: MemberMatrix
    var index_id: Int  # -1: nothing was opened
    var weights_id: Int
    var weights_owned: Bool

    def __init__(out self, call: _Call):
        self.x = call[].x
        self.weights = call[].weights
        self.index = call[].row_index
        self.index_id = -1
        self.weights_id = -1
        self.weights_owned = False


def _scope_close(call: _Call, held: _ScopedFold) raises:
    """The caller's views back, and the slots this call owns freed."""
    call[].x = held.x
    call[].row_index = held.index
    call[].weights = held.weights
    if held.index_id < 0:
        return
    var store = kmeans_fold_store_ref(call[].route.mode, call[].route.vendor)
    arena_cache_free(store, held.index_id)
    if held.weights_owned:
        arena_cache_free(store, held.weights_id)


def _scoped_indexed(slot: _Slot, call: _Call, operation: Int) raises:
    """An operation over THE SCOPED FOLD (`_scope_open`), the caller's views restored whether it returns or raises."""
    var held = _ScopedFold(call)
    _scope_open(call, held)
    try:
        if operation == MEMBER_OP_FIT:
            _fit(slot, call)
        elif operation == MEMBER_OP_SCORE:
            _score(slot, call)
        else:
            _query(slot, call, operation == MEMBER_OP_TRANSFORM)
    finally:
        _scope_close(call, held)


def _scope_open(call: _Call, mut held: _ScopedFold) raises:
    """THE SCOPED FOLD (MEMBER_CAN_SCOPE, lane vdf-scope-cluster; weighted: lane vdf-scope-cluster2a): a FIT / PREDICT / TRANSFORM / SCORE
    over a pinned host X with a host row index, inside the caller's resident scope, on the fold image. The whole X
    is found in (or put once into) the scope's fold-store cache, so every fold and candidate of one search reads ONE
    upload (`call.pin_kept` = 1 the moment the cache keeps the caller's pin: THE PIN RULE); the fold's int64 row
    numbers are put for this call only (rows x 8 bytes) and freed after it; the operation then runs the image's
    fold kernels (cluster/kmeans_fold.mojo) exactly as a device-home fold, which gather the same rows in the same
    order as `_gather_host`: same bytes as the host-index path and the CPU column (the kernels test finite words
    and the index range over the gather, refused in the door's words). `held`: what was put and the caller's views, for
    `_scope_close` (lane w1443: the two halves of what was one function, so that the members of a fold share one
    opening). A refusal leaves the call's views as they were."""
    var index = call[].row_index
    var x = call[].x
    var weights = call[].weights
    var n = index.rows
    if weights.rows > 0 and (not weights.dense_host(MEMBER_F32) or weights.cols != 1 or weights.rows != x.rows):
        raise Error("TypeError: a KMeans member reads sample_weight as a dense host float32 view of X's rows")
    var store = kmeans_fold_store_ref(call[].route.mode, call[].route.vendor)
    var put = arena_scope_store_put(call[].scope, store, KMEANS_FOLD_PREFIX, x.data, x.rows * x.cols, call[].pin)
    if put.pinned:
        call[].pin_kept = 1
    # THE WEIGHTED FOLD (lane vdf-scope-cluster2a): the whole weight vector,
    # gathered on the device by the fold's index, beside X's rows. THE
    # PER-INPUT PINS (lane vdf-scope-pins): with the weights' own token it is
    # found in (or put once into) the same scope cache as X, kept resident for
    # every fold and candidate (`call.weights_pin_kept` = 1 the moment the
    # cache keeps it); without one it is put for this call and freed after.
    var weights_id = -1
    var weights_owned = False
    if weights.rows > 0:
        if call[].weights_pin != 0 and call[].scope != MEMBER_SCOPE_NONE:
            var wput = arena_scope_store_put(call[].scope, store, KMEANS_FOLD_PREFIX, weights.data, x.rows,
                                             call[].weights_pin)
            if wput.pinned:
                call[].weights_pin_kept = 1
            weights_id = wput.store_id
        else:
            weights_id = arena_cache_put(store, weights.data, x.rows)
            weights_owned = True
    var wide = List[Int64]()
    var index_address = index.data
    if index.dtype == MEMBER_I32:
        wide = List[Int64](unsafe_uninit_length=max(n, 1))
        host_widen_index_i64(index.data, Int(wide.unsafe_ptr()), n)
        index_address = Int(wide.unsafe_ptr())
    var index_id = arena_cache_put(store, index_address, 2 * n)  # int64 rows: two 4-byte words each
    _ = wide^  # the put waited for its copy: the host words may go
    var device_x = MemberMatrix(put.store_id, x.rows, x.cols)
    device_x.home = MEMBER_HOME_DEVICE
    var device_index = MemberMatrix(index_id, n, 1, MEMBER_I64)
    device_index.home = MEMBER_HOME_DEVICE
    call[].x = device_x
    call[].row_index = device_index
    if weights_id >= 0:
        var device_weights = MemberMatrix(weights_id, x.rows, 1)
        device_weights.home = MEMBER_HOME_DEVICE
        call[].weights = device_weights
    held.index_id = index_id
    held.weights_id = weights_id
    held.weights_owned = weights_owned


def _index_check(call: _Call) raises:
    """The refusals of a host row index and of the X it indexes."""
    var index = call[].row_index
    if index.home != MEMBER_HOME_HOST or index.data == 0 or index.cols != 1 or (
            index.dtype != MEMBER_I64 and index.dtype != MEMBER_I32):
        raise Error("TypeError: a KMeans member reads a host row index as one host int32 or int64 column")
    if not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a KMeans member reads X as a dense host float32 view")


@always_inline
def _index_scoped(call: _Call) -> Bool:
    """The indexed rows are taken on the device out of X resident in the caller's scope (`_scope_open`)."""
    return (call[].scope != MEMBER_SCOPE_NONE and call[].pin != 0
            and (call[].route.flags & KMEANS_CAP_FOLD) != 0)


def _host_rows(call: _Call, mut x_rows: List[Float32], mut w_rows: List[Float32]) raises:
    """The indexed rows of a host X, and of the weights, gathered into the caller's two lists; the call then reads them
    whole. A refusal leaves the call's views as they were."""
    var index = call[].row_index
    var x = call[].x
    var weights = call[].weights
    _gather_host(x, index, x.cols, x_rows)
    if weights.rows > 0:
        if not weights.dense_host(MEMBER_F32) or weights.cols != 1 or weights.rows != x.rows:
            raise Error("TypeError: a KMeans member reads sample_weight as a dense host float32 view of X's rows")
        _gather_host(weights, index, 1, w_rows)
    call[].x = MemberMatrix(Int(x_rows.unsafe_ptr()), index.rows, x.cols)
    if weights.rows > 0:
        call[].weights = MemberMatrix(Int(w_rows.unsafe_ptr()), index.rows, 1)
    call[].row_index = MemberMatrix()


def _host_indexed(slot: _Slot, call: _Call, operation: Int) raises:
    """FIT / PREDICT / TRANSFORM / SCORE over a host-home X with a host row index:
    the indexed rows of X (and of the weights) gathered once into this call's
    own words, the plain host route run on them, the caller's views restored
    (whether the operation returns or raises)."""
    _index_check(call)
    if _index_scoped(call):
        _scoped_indexed(slot, call, operation)
        return
    var x = call[].x
    var weights = call[].weights
    var index = call[].row_index
    var x_rows = List[Float32]()
    var w_rows = List[Float32]()
    _host_rows(call, x_rows, w_rows)
    try:
        if operation == MEMBER_OP_FIT:
            _fit(slot, call)
        elif operation == MEMBER_OP_SCORE:
            _score(slot, call)
        else:
            _query(slot, call, operation == MEMBER_OP_TRANSFORM)
    finally:
        call[].x = x
        call[].weights = weights
        call[].row_index = index
    # The gathered words outlive the operation above.
    _ = x_rows^
    _ = w_rows^


# ---------------------------------------------------------------- several members in one request (lane w1443)
#: How a member's call names its rows (`_members_shape`), by the entry's three forms (`_kmeans_member`): X in a hand-off
#: slot; the whole host X and a host row index; host rows as they are
comptime _KM_HANDED = 0
comptime _KM_INDEXED = 1
comptime _KM_WHOLE = 2


def _members_shape(call: _Call) -> Int:
    """Whether `_fit_members` fits this member, and by which form (_KM_*): a KMeans fit with no fit output and no stored
    history, over host rows, a host row index or a slot. -1: anything else (its lone fit's). No word of the call or the
    state is changed."""
    try:
        if call[].fit_output != 0 or call[].column_index.rows > 0 or history_asked(call, _FIT_OPTION_HISTORY):
            return -1
    except:
        return -1
    if call[].x.home == MEMBER_HOME_HANDOFF:
        return _KM_HANDED if call[].row_index.rows == 0 else -1
    if call[].x.home == MEMBER_HOME_DEVICE or not call[].x.dense_host(MEMBER_F32):
        return -1
    return _KM_INDEXED if call[].row_index.rows > 0 else _KM_WHOLE


@always_inline
def _view_same(a: MemberMatrix, b: MemberMatrix) -> Bool:
    """Two views name the same words in the same layout."""
    return (a.data == b.data and a.rows == b.rows and a.cols == b.cols and a.stride == b.stride and a.offset == b.offset
        and a.dtype == b.dtype and a.home == b.home)


def _members_alike(a: _Call, b: _Call) -> Bool:
    """Two members' calls name the same rows and sample weights by the same words, and their rows are taken alike (one
    fold's candidates). Two dozen compares."""
    return (_view_same(a[].x, b[].x) and _view_same(a[].row_index, b[].row_index) and _view_same(a[].weights, b[].weights)
        and a[].scope == b[].scope and a[].flags == b[].flags and _index_scoped(a) == _index_scoped(b))


@no_inline
def _kmeans_members_request(entry: KMeansNativeDriver, mut km: KMeansMembers) raises -> Int:
    """KMEANS_FIT_MEMBERS of the route's entry. Out of line, so that `km` is real memory across the entry's call: the
    entry writes its statuses, results, `waits` and `queued` through the address."""
    return entry.fit_members(Int(MutPointer(to=km)))


def _fit_members(carrier: _Call) raises:
    """MEMBER_FIT_MEMBERS (core/abi/abi_members.mojo): the fits of several KMeans members by ONE request of the KMeans
    entry (KMEANS_FIT_MEMBERS, cluster/kmeans_members.mojo: a fold's rows, scales and norms made once; the members'
    Lloyd loops in rounds, each stopping on its own test), each member's words its lone fit's.

    WHICH MEMBERS: `_members_shape`. Every other is left MEMBERS_ALONE, untouched, for its lone fit.
    THE FOLD GROUPS: `_members_alike`. A group's rows are made ready ONCE on its first member's call by the statements
    the entry runs for its form (a hand-off X entered; `_scope_open`; `_host_rows`), and every member is then made ready
    by `_fit` ITSELF over those views (`gather`: every statement of a lone fit up to its request, which is kept and not
    run). So a member's request is the lone fit's own.
    WHAT A MEMBER IS ANSWERED: FITTED, its state as `_fit` leaves it (`_fit_done`); ALONE, where making it or its group's
    rows ready refused, or where the entry did not serve the request or said so of the member (each lone fit refuses in
    its own words, or fits with the device to itself); FAILED where a fold's slots were not freed.
    THE ROOM: the entry's queues hold the rows on the device (core/device_room.mojo); here a group holds its index, or
    host rows.
    Never refuses the whole request. Cost: one request; per group one opening; per member the lone fit's own
    preparation and three store lookups."""
    var request = member_members_of(carrier)
    var count = request[].count
    var group_of = List[Int](length=count, fill=-1)
    var shapes = List[Int](length=count, fill=-1)
    var leads = List[Int]()  # per group: its first member
    for i in range(count):  # driver-loop: over the members (which the request fits, and whose rows they share)
        var call = member_members_call(request, i)
        var shape = _members_shape(call)
        if shape < 0:
            continue
        shapes[i] = shape
        var group = -1
        for k in range(len(leads)):  # driver-loop: over the groups so far (a set's folds)
            if _members_alike(member_members_call(request, leads[k]), call):
                group = k
                break
        if group < 0:
            leads.append(i)
            group = len(leads) - 1
        group_of[i] = group
    var groups = len(leads)
    if groups == 0:
        return
    var opened = List[_ScopedFold](capacity=groups)  # per group: its first member's views, and the slots it opened
    var saved = List[MemberHandoffSaved](capacity=groups)
    var entered = List[Bool](length=groups, fill=False)
    var ready = List[Bool](length=groups, fill=False)
    var taken_x = List[List[Float32]](capacity=groups)
    var taken_w = List[List[Float32]](capacity=groups)
    var kept = List[_Kept](capacity=count)
    var order = List[Int](capacity=count)  # the request's members, by their numbers in the caller's
    var km = KMeansMembers()
    for g in range(groups):  # driver-loop: over the fold groups (their rows, once each; then their members)
        var first = leads[g]
        var lead = member_members_call(request, first)
        var held = _ScopedFold(lead)
        var keep = MemberHandoffSaved(lead[].x, lead[].flags)
        var x_rows = List[Float32]()
        var w_rows = List[Float32]()
        try:
            if shapes[first] == _KM_HANDED:
                keep = member_handoff_enter(lead, _EST, True)
                entered[g] = True
            elif shapes[first] == _KM_INDEXED:
                _index_check(lead)
                if _index_scoped(lead):
                    _scope_open(lead, held)
                else:
                    _host_rows(lead, x_rows, w_rows)
            ready[g] = True
        except:
            pass  # (MEMBERS_ALONE: the group's members' lone fits say what is refused, or fit with the device to themselves)
        # the group's views, as its first member's call holds them to the request's end; each member is made ready over
        # them
        var gx = lead[].x
        var gw = lead[].weights
        var gindex = lead[].row_index
        var gflags = lead[].flags
        var begun = False
        if ready[g]:
            for i in range(first, count):  # driver-loop: over the members (this group's, in the caller's order)
                if group_of[i] != g:
                    continue
                var call = member_members_call(request, i)
                var cx = call[].x
                var cw = call[].weights
                var cindex = call[].row_index
                var cflags = call[].flags
                call[].x = gx
                call[].weights = gw
                call[].row_index = gindex
                call[].flags = gflags
                kept.append(_Kept())
                var j = len(kept) - 1
                try:
                    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
                    _fit(slot, call, Int(Pointer(to=kept[j])))
                except:
                    kept[j].ready = False  # (MEMBERS_ALONE: its lone fit raises its own words)
                if i != first:
                    call[].x = cx
                    call[].weights = cw
                    call[].row_index = cindex
                    call[].flags = cflags
                if not kept[j].ready:
                    continue  # (its place in `kept` stays, unread)
                if not begun:
                    km.fold()
                    begun = True
                km.member(kept[j].request.copy())
                order.append(i)
        opened.append(held^)
        saved.append(keep)
        taken_x.append(x_rows^)
        taken_w.append(w_rows^)
    # ONE request of the entry: every group and member in its rounds
    var served = 1
    if len(order) > 0:
        try:
            served = _kmeans_members_request(KMeansNativeDriver(carrier[].route.entry.call), km)
        except:
            served = 1  # (each member's lone fit says what the entry refused)
    for r in range(len(order)):  # driver-loop: over the request's members (their fitted states)
        if served != 0 or km.status[r] != KMEANS_MEMBER_FITTED:
            continue  # MEMBERS_ALONE: its lone fit
        var i = order[r]
        try:
            var slot = _Slot(unsafe_from_address=_STORE.lookup(member_members_call(request, i)[].state))
            _fit_done(slot, km.requests[r].features, km.results[r])
            member_members_answer(request, i, MEMBERS_FITTED)
        except error:
            member_members_refuse(request, i, String(error))
    # the groups' rows given back (after the request's waits: its rounds read them)
    for g in range(groups):  # driver-loop: over the fold groups (their slots freed, their calls put back)
        var lead = member_members_call(request, leads[g])
        if entered[g]:
            saved[g].restore(lead)
            continue
        try:
            _scope_close(lead, opened[g])
        except error:
            for i in range(count):  # driver-loop: over the members (that group's, with its lone fit's words)
                if group_of[i] == g:
                    member_members_refuse(request, i, String(error))
    request[].waits += km.waits
    request[].queued = max(request[].queued, km.queued)
    # read through their addresses by the request above
    _ = len(kept)
    _ = len(taken_x)
    _ = len(taken_w)
    _ = len(km.status)


# ---------------------------------------------------------------- several members' own scores (lane w1445)
def _scores_shape(call: _Call) -> Int:
    """Whether `_score_members` scores this member, and by which form (_KM_*): a fitted KMeans over rows of its own width,
    host rows, a host row index or a slot. -1: anything else (its lone score's). One store lookup; nothing is changed."""
    try:
        var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        if not slot[].fitted or slot[].features != call[].x.cols:
            return -1
    except:
        return -1
    if call[].column_index.rows > 0 or call[].x.rows <= 0:
        return -1
    if call[].x.home == MEMBER_HOME_HANDOFF:
        return _KM_HANDED if call[].row_index.rows == 0 else -1
    if call[].x.home == MEMBER_HOME_DEVICE or not call[].x.dense_host(MEMBER_F32):
        return -1
    return _KM_INDEXED if call[].row_index.rows > 0 else _KM_WHOLE


def _score_members(carrier: _Call) raises:
    """MEMBER_OP_SCORE of several KMeans members (core/abi/abi_members.mojo THE SCORES): the members that read the same rows
    and weights under one metric (a wave's candidates over one side of one fold) by ONE request of the KMeans entry
    (KMEANS_SCORE_MEMBERS, cluster/kmeans_members.mojo `kmeans_score_members_device`, which says why each bit is the lone
    score's). ALONE: a member `_scores_shape` leaves out, a group of one, and every member of a group whose rows or weights
    were refused or that the entry did not serve (its lone score answers, or refuses in its own words)."""
    var request = member_members_of(carrier)
    var count = request[].count
    var group_of = List[Int](length=count, fill=-1)
    var shapes = List[Int](length=count, fill=-1)
    var leads = List[Int]()
    var sizes = List[Int]()
    for i in range(count):  # driver-loop: over the members (which the request scores, and whose rows they share)
        var call = member_members_call(request, i)
        shapes[i] = _scores_shape(call)
        if shapes[i] < 0:
            continue
        var metric = _Slot(unsafe_from_address=_STORE.lookup(call[].state))[].metric
        var group = -1
        for k in range(len(leads)):  # driver-loop: over the groups so far (a wave's sides)
            var lead = member_members_call(request, leads[k])
            if _members_alike(lead, call) and _Slot(unsafe_from_address=_STORE.lookup(lead[].state))[].metric == metric:
                group = k
                break
        if group < 0:
            leads.append(i)
            sizes.append(0)
            group = len(leads) - 1
        group_of[i] = group
        sizes[group] += 1
    for k in range(len(leads)):  # driver-loop: over the groups (one request of the entry each)
        if sizes[k] < 2:
            continue
        var members = List[Int](capacity=sizes[k])
        for i in range(leads[k], count):  # small-loop(the members of this group)
            if group_of[i] == k:
                members.append(i)
        _score_group(request, shapes[leads[k]], members)


@no_inline
def _kmeans_scores_request(entry: KMeansNativeDriver, mut km: KMeansScoreMembers) raises -> Int:
    """KMEANS_SCORE_MEMBERS of the route's entry. Out of line, so that `km` is real memory across the entry's call."""
    return entry.score_members(Int(MutPointer(to=km)))


def _score_group(request: MembersAt, shape: Int, members: List[Int]) raises:
    """One group of `_score_members`: `members`, by their numbers in the request, the first one's call named for the group's
    rows, by the form `shape`. Raises only where the group's slots were not freed (the operation's refusal)."""
    var lead = member_members_call(request, members[0])
    var held = _ScopedFold(lead)
    var keep = MemberHandoffSaved(lead[].x, lead[].flags)
    var entered = False
    var x_rows = List[Float32]()
    var w_rows = List[Float32]()
    try:
        if shape == _KM_HANDED:
            keep = member_handoff_enter(lead, _EST, True)
            entered = True
        elif shape == _KM_INDEXED:
            _index_check(lead)
            if _index_scoped(lead):
                _scope_open(lead, held)
            else:
                _host_rows(lead, x_rows, w_rows)
        # `_score`'s statements before its request
        var fold = _fold(lead)
        var rows = _rows(lead, fold)
        var weights = _weights(lead, fold, rows, "score")
        var weight_count = rows if (weights != 0 or fold.weights >= 0) else 0
        var metric = _Slot(unsafe_from_address=_STORE.lookup(lead[].state))[].metric
        var km = KMeansScoreMembers(KMeansScoreRequest(0 if fold.active() else lead[].x.data, 0, weights, rows, lead[].x.cols,
            0, weight_count, metric, True, -1, fold))
        for t in range(len(members)):  # driver-loop: over the group's members (their centers)
            var slot = _Slot(unsafe_from_address=_STORE.lookup(member_members_call(request, members[t])[].state))
            km.model(Int(slot[].centers.unsafe_ptr()), slot[].clusters)
        var served = _kmeans_scores_request(KMeansNativeDriver(lead[].route.entry.call), km)
        if served == 0 and km.finite == 0 and km.range_error == 0 and km.weights_finite == 0:
            request[].waits += km.waits
            request[].queued = max(request[].queued, len(members))
            for t in range(len(members)):  # driver-loop: over the group's members (their scores)
                member_members_call(request, members[t])[].value = -km.inertias[t]
                member_members_answer(request, members[t], MEMBERS_FITTED)
    except:
        pass  # (MEMBERS_ALONE: each lone score answers, or refuses in its own words)
    if entered:
        keep.restore(lead)
    else:
        _scope_close(lead, held)
    _ = len(x_rows)  # the group's rows, read by the request above
    _ = len(w_rows)


def _kmeans_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_FIT_LABELS
        if call[].state != 0 and (call[].route.flags & KMEANS_CAP_MEMBERS) != 0:
            # (lane w1443) KIND-EXACT, of a live state on a route whose image serves it (an identical NVIDIA or AMD one):
            # several members in one request (`_fit_members`)
            call[].reads |= MEMBER_READS_MEMBERS | MEMBER_READS_SCORE_MEMBERS  # (lane w1445: and their scores)
        # MEMBER_GIL_FREE (THE GIL RULE; lane lock-device, 2026-12-09, trace in
        # ~/mojolearn-evidence/briefs-20261209/lock-device-RESULT.md "clustering"): the process-wide state KMeans
        # reaches is this store (its lock word), the resident centers registry (cluster/resident_centers.mojo, lock
        # word), the arena cache (core/arena_cache_run.mojo, lock), the fold transport (its entry holds the device-work
        # lock) and the image's API tables (written once); the resident handle words are the state's own (one state,
        # one thread). So its C calls take no process lock.
        return _capabilities(call) | MEMBER_GIL_FREE
    if operation == MEMBER_OP_NEW:
        if call[].param_count < _WORDS or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KMeans member takes eight parameters (n_clusters, init, n_init, max_iter,"
                + " tol, random_state, metric, oversampling_factor)")
        var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if words[unsafe_offset=0] < 1.0:
            raise Error("ValueError: n_clusters must be at least 1, got " + String(Int(words[unsafe_offset=0])))
        # init and metric codes pass to the kernel as the estimator's own door
        # passes them (an integer `init` / `metric` is the kernel's code, its
        # names are refused at UNPACK: bindings/kmeans_native_unpack.mojo);
        # public adapter, wave 4: the member was brought to the door's rule.
        var want = _WORDS
        if words[unsafe_offset=1] == Float64(_INIT_START):
            if call[].param_count < _START_AT:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: explicit KMeans starting centers need their given, rows and columns words")
            want = _START_AT + member_words_f32_slots(Int(words[unsafe_offset=9]) * Int(words[unsafe_offset=10]))
        if call[].param_count != want:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this KMeans member takes " + String(want) + " parameter words, got "
                + String(call[].param_count))
        call[].state = _mint(words, call[].param_count)
        return 0
    if operation == MEMBER_OP_FREE:
        var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        try:
            _release_resident(held, call)
        finally:
            _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        var clusters = 0
        if call[].state != 0:
            clusters = _Slot(unsafe_from_address=_STORE.lookup(call[].state))[].clusters
        elif call[].params and call[].param_count >= _WORDS:
            clusters = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)[unsafe_offset=0])
        call[].out_cols = clusters if call[].flags == MEMBER_OP_TRANSFORM else 1
        call[].classes = 0
        # predict: int32 cluster ids; transform: float32 distances.
        if call[].flags == MEMBER_OP_PREDICT:
            call[].out_dtype = MEMBER_I32
        elif call[].flags == MEMBER_OP_TRANSFORM:
            call[].out_dtype = MEMBER_F32
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    if ((operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_TRANSFORM
            or operation == MEMBER_OP_SCORE)
            and call[].x.home != MEMBER_HOME_DEVICE and call[].row_index.rows > 0):
        _host_indexed(slot, call, operation)
    elif (operation == MEMBER_OP_FIT or operation == MEMBER_OP_TRANSFORM) and call[].x.home == MEMBER_HOME_HANDOFF:
        # the operation's one upload copies the slot and tests the words there, in the words of a host X
        var saved = member_handoff_enter(call, _EST, True)
        try:
            if operation == MEMBER_OP_FIT:
                _fit(slot, call)
            else:
                _query(slot, call, True)
        finally:
            saved.restore(call)
    elif operation == MEMBER_OP_FIT and (call[].flags & MEMBER_FIT_MEMBERS) != 0:  # (one bit test a fit; 0 of every lone fit)
        # the carrier names no X and no index, so it passes the two forms above; here and not in `_fit`, which `_fit_members`
        # calls: no function calls itself in a circle
        _fit_members(call)
    elif operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _query(slot, call, False)
    elif operation == MEMBER_OP_TRANSFORM:
        _query(slot, call, True)
    elif operation == MEMBER_OP_SCORE:
        _score(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_EST, operation)
    return 0


def kmeans_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of KMeans (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = _Call(unsafe_from_address=address)
        var dst = MemberHandedDst(call, operation, "KMeans", True)  # (lane w1042; one compare for a host dst)
        var word = 0
        try:
            if dst.predicts and not dst.open_codes(call):
                dst.refuse(_EST, True)  # (a predict's cluster numbers in a slot of float32 rows)
            var handed = MemberHanded(call, operation, "KMeans", True)
            try:
                word = _kmeans_member(operation, address)
            finally:
                handed.close(call)
        finally:
            dst.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


# REMOVED (audit lane w80a-misc, 2026-12-14): `kmeans_member_publish`, the member-table publication of this entry by
# the old bindings' images (module note). Nothing called it; the KMeans route rows hand `kmeans_member_v2` as an
# EntryRef (cluster/member_route_rows_kmeans.mojo). Recoverable at a115eb634e.
