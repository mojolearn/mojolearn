# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""IsolationForest as a MEMBER (core/member_abi.mojo; family 18,
`MEMBER_FAMILY_ISOLATION_FOREST`).

One entry, `isolation_forest_member_v2`, published by each svm image
(`_mojolearn_svm` on a GPU vendor, `_mojolearn_svm_host` on the CPU column)
beside its iforest entry. It runs the family's typed RUN, the iforest entry of
core/iforest_entry.mojo, through the route slot it is handed: `entry` = that
image's iforest entry (the caller's admit resolves it from the estimator's
tier). No kernel is touched; the fit and the scores are the estimator's own
(`fit` is one fresh forest scored on one row and kept resident under its
token, as the estimator's door does; `fit_output` PREDICT / DECISION /
SCORE_SAMPLES is its `fit_predict`: one fresh forest that scores X).

MEMBER_OP_NEW parameters (Float64 words, 14; 13 without the last): [0] kind (0 IsolationForest),
[1] n_estimators, [2] max_samples mode (0 'auto', 1 an int, 2 a fraction),
[3] max_samples int, [4] max_samples fraction, [5] max_depth (-1 None),
[6] max_features mode (0 a fraction, 1 an int), [7] max_features int,
[8] max_features fraction, [9] bootstrap (0 / 1), [10] random_state (None 0),
[11] contamination 'auto' (0 / 1), [12] contamination (read when [11] is 0),
[13] warm_start (0 / 1; THE WARM START above `_warm_fit`).
The words are the ones the estimator's own parameter checks resolve; the
admit runs those checks.

Views: X dense host row-major float32 (fit and every query). FIT reads no y
(the estimator takes none): a given y view is refused. Its sample weights are
one dense host float32 column (SAMPLE WEIGHTS above `_weighted_fit`). PREDICT writes host int32 labels (1 inlier, -1 outlier);
DECISION and SCORE_SAMPLES write host float32, or float64 where the image
writes the float64 scores itself (IF_CAP_SCORES_F64 on the resident route).
Row and column indexes and device-home views are refused.

THE TRAINING VIEW IS BORROWED, NOT COPIED (ADDED 18:35Z): the forest is keyed
on the training matrix's address and a resident forest the store evicted (or
an image without the resident route, which refits per call) refits from it,
so the caller keeps X alive until FREE, exactly as the estimator keeps the
caller's float32 X as `_x`. FREE drops the resident forest (IF_OP_RELEASE).

DEVICE PLAN (item 28): the family's admit reads the public thread's plan
once (`device_plan_current("MOJOLEARN_IFOREST_DEVICE_COUNT")`) into
`plan.devices`; FIT copies `call.devices` (device ids, rank order) into the
slot, and every run of that state (the fit, a refit after eviction, the
export) hands them to the image (IF_P_DEVICES / IF_P_DEVICE_COUNT): more
than one id runs the estimator's whole-tree shards over exactly those
devices; none or one is `single` (IF_P_SINGLE), the route's device. The
member asks no thread plan and no environment variable, so a caller's worker
thread runs on the plan the public thread had.

FITTED-STATE BLOCKS (EXPORT / IMPORT, index order):
  0 MEMBER_BLOCK_SCALARS float64 1 x 3: offset_, max_samples_, n_features_in_;
  1 MEMBER_BLOCK_FAMILY + 0 int32 1 x (trees + 1): offsets (tree t's first node);
  2 MEMBER_BLOCK_FAMILY + 1 int32 1 x nodes: feature (< 0 marks a leaf);
  3 MEMBER_BLOCK_FAMILY + 2 float32 1 x nodes: threshold (a leaf's path length);
  4 MEMBER_BLOCK_FAMILY + 3 int32 1 x nodes: left (tree-local node ids);
  5 MEMBER_BLOCK_FAMILY + 4 int32 1 x nodes: right.
The compact saved form of isolation_forest/forest_io.mojo (`save()`'s
`_if_forest`). EXPORT of a fitted state reads it out of the image once
(IF_OP_EXPORT, the resident forest the scores use) into lists the slot
owns; the views stay valid until the state's next fit, import or free.
IMPORT copies the five arrays in; an imported state scores through
IF_OP_FOREST_RUN (uploaded once, then resident under its own token): the
same kernels as a fitted one, so the same bits.
BY NAME ONLY (never in the index walk, never imported): `MEMBER_BLOCK_FAMILY
+ 5` float64 1 x 5, the FIT WORDS: offset_, max_samples_, n_features_in_ and
the last fit's two loop words (`fit_loop_`: iterations and nanoseconds the
image wrote through IF_A_LOOP; -1 -1 when it wrote none, and after an
import). Read from the slot: NO read-out of the forest (the public fit's
PACK, which writes `offset_` and `max_samples_` and keeps the forest on the
device).

The member state lives in a process-wide store of fixed chunks: a slot never
moves once minted, so a call runs on its slot without the store's lock; the
lock covers mint, free and the handle lookup. Members are independent; the
image entry is thread-safe (its resident store holds its own lock), so a
caller runs one handle per worker. Serial by nature here: the store's
bookkeeping.
"""
from core.abi.abi_reads import MEMBER_READS_FIT_LABELS, MEMBER_READS_SCORES_EXACT
from std.memory import unsafe_memcpy, bitcast
from core.entry_table import EntryRef, entry_ref_unresolved, entry_ref_vendor
from core.device_work_lock import DeviceWorkHold, device_work_at
from core.fit_loop_clock import FitLoop
from checks.numerics import identical_mul64
from isolation_forest.checks.if_oracle import if_tree_sample, if_tree_features
from isolation_forest.checks.if_oracle import oracle_tree_words  # lane w1101b: a tree's missing sides
from isolation_forest.impl.missing_word import IF_SIDE_LEFT, if_word_column, if_word_side  # lane w1101b
from core.member_dtypes import MEMBER_U8  # lane w1101b: the missing sides of an estimators_ item, one byte a node
from ensemble.forest_member_flags import fm_saved_words
from isolation_forest.iforest_entry import (
    IFForestRunRequest, IFForestSpans, IFRunRequest, IF_CAP_RESIDENT, IF_CAP_SCORES_F64, IF_CAP_SLOT_X, IF_CAP_FIT_SLOT_X, IF_EXPORT_INFO,
    IF_WANT_QUANTILE, if_entry_caps, if_entry_export, if_entry_forest_run, if_entry_release, if_entry_run,
)
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_DECISION, MEMBER_OP_SCORE_SAMPLES, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT,
    MEMBER_CAN_PREDICT, MEMBER_CAN_DECISION, MEMBER_CAN_SCORE_SAMPLES, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, member_call_from_spans,
    member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.abi.abi_core import MEMBER_BORROWS_FIT, MEMBER_EXPORT_OWN, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE
from core.abi.abi_residency import (
    MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_DST_CODES, MEMBER_DEVICE_DST_PREDICT,
    MEMBER_PROBA_F32_EXACT,
)
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import MemberLeft, member_call_at
from core.io.io_enter import MemberHanded
from core.io.io_block import member_handoff_copy
from core.io.io_tests import member_handoff_infinite
from core.io.io_core import MemberHandoff, member_handoff_new, member_handoff_route, member_word_view, member_x_word
from core.abi.abi_core import MEMBER_GIL_FREE
from core.member_refusals import member_not_fitted, member_weight_rows
from ensemble.bag_draws import bag_draw_rows_there, bag_draw_units, bag_draw_weighted, bag_weights, forest_draw_rows_there
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.abi.abi_core import MEMBER_CAN_NOTICES, MEMBER_BLOCK_NOTICES  # lane w707a: the warm start's UserWarning
from core.member_notices import member_notice_add, MEMBER_NOTICE_WORDS
from core.member_notice_code_warm_start import MEMBER_NOTICE_WARM_NO_TREES
from core.member_fold_x import (
    MemberFoldX, member_fold_x_open, member_fold_x_finish, member_fold_index, member_fold_take_f32,
    member_fold_store_ready,
)
from core.arena_cache_run import arena_cache_free
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import shared_slot_lock, shared_slot_unlock, shared_slot_wait_lock
from core.member_store import MemberStore
from std.atomic import Atomic, Ordering

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _NAME = "IsolationForest"
comptime _WANT_SCORE_SAMPLES = 0
comptime _WANT_DECISION = 1
comptime _WANT_PREDICT = 2
comptime _WANT_WIDE_BASE = 3
# No MEMBER_CAN_TEST_ROWS: only images with IF_CAP_DEVICE_SCAN test the
# training X, and the host image's queries are not scanned; the caller's
# admission scans. No y (the estimator takes none).
# MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE (lane vdf-scope-trees2b): on a route
# whose image scores a fold slot query (IF_CAP_SLOT_X; `_fold_caps`), the fold
# route `_fold_op`.
comptime _CAPS = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_DECISION | MEMBER_CAN_SCORE_SAMPLES
                  | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_NOTICES)
comptime _BLOCKS = 6
comptime _B_OFFSETS = MEMBER_BLOCK_FAMILY
comptime _B_FEATURE = MEMBER_BLOCK_FAMILY + 1
comptime _B_THRESHOLD = MEMBER_BLOCK_FAMILY + 2
comptime _B_LEFT = MEMBER_BLOCK_FAMILY + 3
comptime _B_RIGHT = MEMBER_BLOCK_FAMILY + 4
comptime _B_FIT_WORDS = MEMBER_BLOCK_FAMILY + 5
#: `fit_loop_` (lane M-TREES, pass 3), float64 1 x 2 [iterations, milliseconds], by name only (`_export`)
comptime _B_FIT_LOOP_MS = MEMBER_BLOCK_FAMILY + 6


struct IsolationForestMemberForest(Copyable, Defaultable, Movable):
    """The compact forest a state exported or imported (the slot owns it)."""

    var scalars: List[Float64]
    var offsets: List[Int32]
    var feature: List[Int32]
    var threshold: List[Float32]
    var left: List[Int32]
    var right: List[Int32]

    def __init__(out self):
        self.scalars = List[Float64]()
        self.offsets = List[Int32]()
        self.feature = List[Int32]()
        self.threshold = List[Float32]()
        self.left = List[Int32]()
        self.right = List[Int32]()

    def count(self, index: Int) -> Int:
        """The element count of forest array `index` (0 offsets .. 4 right)."""
        if index == 0:
            return len(self.offsets)
        if index == 1:
            return len(self.feature)
        if index == 2:
            return len(self.threshold)
        if index == 3:
            return len(self.left)
        return len(self.right)

    def address(self, index: Int) -> Int:
        """The address of forest array `index` (0 offsets .. 4 right)."""
        if index == 0:
            return Int(self.offsets.unsafe_ptr())
        if index == 1:
            return Int(self.feature.unsafe_ptr())
        if index == 2:
            return Int(self.threshold.unsafe_ptr())
        if index == 3:
            return Int(self.left.unsafe_ptr())
        return Int(self.right.unsafe_ptr())

    def spans(self) -> IFForestSpans:
        return IFForestSpans(self.address(0), self.address(1), self.address(2), self.address(3),
                             self.address(4), self.count(0) - 1, self.count(1))


struct IsolationForestMemberSlot(Copyable, Defaultable, Movable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var words: IFRunRequest
    """The knobs from NEW; addresses, shapes and the resident form per call."""
    var entry: EntryRef
    """The iforest entry the fit ran through (FREE releases through it)."""
    var fitted: Bool
    var resident: Bool
    var wide: Bool
    var token: Int
    var train: Int
    var n_train: Int
    var n_features: Int
    var offset: Float64
    var max_samples: Int
    #: (lane w520-s4a) the fit's row count, kept for estimators_samples_ (0: an imported state), and the words one
    #: draw-list or by-name scalars read hands out
    var fit_rows: Int
    var draw_words: List[Float64]
    var draw_list: List[Int32]
    var draw_f32: List[Float32]
    #: (lane w1101b) the missing sides one estimators_ item's read hands out (one byte a node, 1: a NaN goes left)
    var draw_bytes: List[UInt8]
    var info: List[Float64]
    var scratch: List[Float32]
    var imported: Bool
    """True: the state holds a saved forest (IMPORT), no training view."""
    var forest: IsolationForestMemberForest
    """The compact forest (IMPORT's copy, or EXPORT's read-out; empty until then)."""
    var devices: List[Int]
    """The device ids of the last FIT's `call.devices` (rank order; empty or
    one id: the route's one device)."""
    var fold_train: List[Float32]
    """The fold's training rows of a FIT over a row index (`_fold_op`): the
    state's training view then (the forest is keyed on it and refits from
    it), owned here because the caller's view is the whole X."""
    var loop: List[Int]
    """The last fresh run's two loop words (IF_A_LOOP: iterations,
    nanoseconds; -1 until the image writes them)."""
    var fit_words: List[Float64]
    """The FIT WORDS block's storage (`_B_FIT_WORDS`), written at its EXPORT."""
    var token_ready: Int64
    """1 once an IMPORTED state's first resident score has uploaded its forest and kept the token (read with
    acquire); `run_lock` the slot's own lock word for that one first run (wave 5 audit A3b: concurrent first
    scores, the GIL released, each uploaded the forest under a new token and one token was never released;
    the door's side record released a replaced token). Reset wherever the token is reset. `run_lock` also
    serializes `_token_adopt` (wave 5 lane L3c): a resident run of a fitted or imported state that came back
    under a new token installs it, or releases its duplicate, under this lock word."""
    var run_lock: Int64
    var readout_ready: Int64
    """THE READ-OUT ONCE (w7 round 3 R3-TREE): 1 once a FITTED state's compact forest (`_read_out`, EXPORT) is
    installed in `forest` (acquire / release); the read-out runs with the GIL released (the door's pickle / save
    export), so two exports of one state at once each build their own forest on their own frame and the first
    to take `run_lock` installs it (the other's is dropped): `forest` is written once and never replaced under a
    reader. Reset wherever `forest` is reset (NEW, FIT, IMPORT, FREE)."""
    var fold_store: EntryRef
    var fold_slot: Int
    """The fold slot of a device FIT over a row index (lane vdf-scope-trees4;
    -1: none): the fold's training rows taken ON THE DEVICE into the x_prep
    store `fold_store`, the state's training word (`train` =
    `fold_x_word(fold_slot)`) for the state's life, so a refit after an
    eviction and the export's refit read it there. Freed at the state's next
    fit, import or FREE."""
    var warm: Bool
    """`warm_start` (NEW word 13): a fit of a fitted state keeps its trees (`_warm_fit`)."""
    var notices: List[Float64]
    """The last fit's notices (core/member_notices.mojo; `MEMBER_BLOCK_NOTICES` by name)."""
    var weights: List[Float32]
    """The last fit's sample_weight, one a row (empty: an unweighted fit or an imported state), for estimators_samples_."""

    def __init__(out self):
        self.words = IFRunRequest()
        self.entry = entry_ref_unresolved()
        self.warm = False
        self.notices = List[Float64]()
        self.weights = List[Float32]()
        self.fitted = False
        self.resident = False
        self.wide = False
        self.token = 0
        self.train = 0
        self.n_train = 0
        self.n_features = 0
        self.offset = -0.5
        self.max_samples = 0
        self.fit_rows = 0
        self.draw_words = List[Float64]()
        self.draw_list = List[Int32]()
        self.draw_f32 = List[Float32]()
        self.draw_bytes = List[UInt8]()
        self.info = List[Float64](length=IF_EXPORT_INFO, fill=0.0)
        self.scratch = List[Float32](length=1, fill=0.0)
        self.imported = False
        self.forest = IsolationForestMemberForest()
        self.devices = List[Int]()
        self.fold_train = List[Float32]()
        self.loop = List[Int](length=2, fill=-1)
        self.fit_words = List[Float64]()
        self.token_ready = 0
        self.run_lock = 0
        self.readout_ready = 0
        self.fold_store = entry_ref_unresolved()
        self.fold_slot = -1


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# IsolationForestMemberStore / _slot_address / _lookup (its release's five out-words) and the store half of _mint
# (same lock, same handle words, same refusals; FREE's state comes back from `release` and its resident forest, fold
# slot and compact forest are freed after the unlock, `_release_slot`). V7: the store became
# MemberStoreTable[IsolationForestMemberSlot] (generation / live moved from the slot to the store's cell); name and
# version moved together.
# V4 (wave 5 audit A3b): the slot gained `token_ready` / `run_lock` (core/shared_slot.mojo THE RULE).
# V6 (lane R3-TREE, wave 7 round 3): the slot gained `readout_ready` (THE READ-OUT ONCE).
# V9 (lane w707a): the slot gained `warm` / `notices` (THE WARM START) and its run words `tree_start`.
# V10 (lane w1101b): the slot gained `draw_bytes` (the missing sides of an estimators_ item); and, in the same
# V10 (audit w1103a, merged before either was recorded), the slot's forest lost `lent` / `lent_counts` (no caller lent
# a forest).
# V11 (lane w1373): the slot gained `weights` (SAMPLE WEIGHTS) and its run words `drawn`.
comptime _STORE = MemberStore[IsolationForestMemberSlot, "MojolearnIsolationForestMemberStoreV11", 11, "IsolationForest", _CHUNK, _INDEX_SPAN]


def _mint(words: IFRunRequest, warm: Bool) raises -> Int:
    """A new state holding the run words (built here, outside the store's lock; a default state is unfitted, with no
    resident forest, no fold rows and no fold slot)."""
    var state = IsolationForestMemberSlot()
    state.words = words.copy()
    state.warm = warm
    return _STORE.mint(state^)


def _release_slot(mut state: Int) raises:
    """FREE: the state comes back from the store (`release`, refused as before with `state` left as it was); `state`
    (the call's word) is zeroed at once, before the frees, as the old FREE zeroed it right after its release; its
    resident forest (when resident), its fold slot and its compact forest are freed after the store's unlock, as the
    old `_lookup(handle, True, ...)` handed them out to be freed after its unlock. Once per free."""
    var gone = _STORE.release(state)
    state = 0  # (audit store-rollout) a raising resident release leaves the call's word 0, as before
    if gone.resident and gone.token != 0:
        if_entry_release(gone.entry, gone.token)
    if gone.fold_slot >= 0:
        arena_cache_free(gone.fold_store, gone.fold_slot)  # the state's fold rows (lane vdf-scope-trees4)


def _whole(call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: an " + _NAME + " member reads whole host views (no row or column index)")


# ---- THE FOLD ROUTE (lane vdf-scope-trees2b, 2026-11-24): MEMBER_CAN_ROW_INDEX
# and MEMBER_CAN_SCOPE (core/member_fold_x.mojo, the pattern of
# glm/linear_member.mojo `_fold_op`). The caller hands the WHOLE host X, the
# fold's row numbers and, inside a `resident()` scope, the scope and X's pin.
# PREDICT / DECISION / SCORE_SAMPLES of a fitted (not imported) one-device
# state: X kept resident in the scope's x_prep cache (or a slot this call
# owns), the fold's rows taken ON THE DEVICE and copied by the scoring's query
# upload into its own buffer (isolation_forest/impl/isolation_forest.mojo
# `_upload_rowmajor_query_device`, IF_CAP_SLOT_X): the rows never visit the
# host. FIT: the forest is keyed on, and refits after an eviction from, its
# training view, which the state must therefore own. Lane vdf-scope-trees4: on
# an image with IF_CAP_FIT_SLOT_X (any device plan: lane vdf2-tail2, each
# tree owner fills its copy from the slot on its own device) the fold's rows are
# taken ON THE DEVICE into a fold slot the STATE keeps (`fold_slot`, freed at
# its next fit, import or FREE), and the fit, a refit after an eviction and the
# export's refit read that slot as their training word (one device-to-device
# copy into the fit's upload). Otherwise (an image without the bit) the fold's rows are taken on the host (`member_fold_take_f32`, row
# chunks across the host's cores, as the caller's gather did) into
# `fold_train`, uploaded by the fit as before.
# An imported state scores through IF_OP_FOREST_RUN (host rows, taken
# likewise). Same bytes either way (a byte copy of the same rows in the same
# order: no bit moves).


def _route_slot_x(call: MutPointer[MemberCall, MutUntrackedOrigin]) -> Bool:
    """Whether the route's image scores a fold slot query and ships the
    x_prep family store (asked with the capabilities, once per member class
    at the caller's UNPACK)."""
    try:
        if (if_entry_caps(call[].route.entry) & IF_CAP_SLOT_X) == 0:
            return False
    except:
        return False
    return member_fold_store_ready(call)


def _fits_there(call: MutPointer[MemberCall, MutUntrackedOrigin]) -> Bool:
    """Whether this state's fit reads its training rows from a slot (`_fold_op`'s own condition, asked of a hand-off X too
    since lane w1132): the image's bits and the store. (Lane w1144: a warm start of a fitted state too, whose new trees,
    quantile and scores read X through the uploads that take a slot's word.) Once per capability question and per fit."""
    try:
        var caps = if_entry_caps(call[].route.entry)
        if (caps & IF_CAP_FIT_SLOT_X) == 0 or (caps & IF_CAP_RESIDENT) == 0 or not member_fold_store_ready(call):
            return False
        # (IF_CAP_SLOT_X: a warm start's quantile and scores)
        return call[].state != 0 and (not _STORE.state(call[].state)[].warm or (caps & IF_CAP_SLOT_X) != 0)
    except:
        return False


def _fit_handed(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin],
                call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    """FIT on rows in a caller's hand-off slot (`call.x` its word, `MemberHanded`; lane w1132): the rows are copied device to
    device into a slot of the state's own, which is its training word from then on, as a fold's is (`_fold_op`), so nothing
    of the state reads the caller's slot after the fit. The image tests the rows it copies. Before, they came home."""
    if not _fits_there(call):
        raise Error("TypeError: an " + _NAME + " member's fit reads host rows on this route")
    if slot[].warm and slot[].fitted:
        _fit(slot, call)  # (lane w1144: a warm fit's state owns its forest and reads no row of X after it: no copy)
        return
    var given = call[].x
    var own = MemberLeft(member_handoff_copy(call[].route, given))
    call[].x = MemberMatrix(member_x_word(own.slot.view()), given.rows, given.cols)  # (the ABI entry restores the view)
    _fit(slot, call)
    if slot[].imported:
        return  # (lane w1373) a weighted fit's state owns its forest and reads no row after it: the copy ends here
    slot[].fold_store = own.slot.store
    slot[].fold_slot = own.slot.slot
    own.slot.slot = -1  # (the state's from here: this value's end frees nothing)


def _fold_caps(call: MutPointer[MemberCall, MutUntrackedOrigin]) -> Int:
    if _route_slot_x(call):
        # a hand-off X too (lane w833): every query, a saved forest's too, goes up through `_upload_rowmajor_query_device`,
        # which reads the slot's word and tests its words (`MemberHanded` in the ABI entry); its float32 scores
        # are left in a hand-off dst the same way (lane w1041, `MemberHandedDst` there)
        # (lane w1132c: MEMBER_PROBA_F32_EXACT, the public float64 scores are those float32 words widened: `_scores_widen`,
        # isolation_forest/impl/isolation_forest.mojo `score_samples_into_f64`)
        return (MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE | MEMBER_DEVICE_X_PREDICT | MEMBER_PROBA_F32_EXACT
                | MEMBER_DEVICE_DST_PREDICT | MEMBER_DEVICE_DST_CODES) | (MEMBER_DEVICE_X_FIT if _fits_there(call) else 0)
    return 0


def _fold_op(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin],
             call: MutPointer[MemberCall, MutUntrackedOrigin], operation: Int) raises:
    """FIT / PREDICT / DECISION / SCORE_SAMPLES over the rows `call.row_index`
    of the WHOLE host X (the fold route above). The call's views are
    restored before this returns or raises."""
    if call[].column_index.rows > 0:
        raise Error("TypeError: an " + _NAME + " member reads no column index")
    var x = call[].x
    var index = call[].row_index
    var fold = MemberFoldX()
    var device: Bool
    if operation == MEMBER_OP_FIT:
        # lane vdf-scope-trees4: the fit's training rows stay on the device
        # (IF_CAP_FIT_SLOT_X); on a multi-device plan too (lane vdf2-tail2:
        # every tree owner fills its copy from the slot with `fold_x_fill`)
        # (lane w1144: a warm fit's too; it keeps no training view)
        device = _fits_there(call)
    else:
        device = (slot[].fitted and not slot[].imported and _route_slot_x(call))
    var host_x = List[Float32]()
    var weights = call[].weights
    var host_w = List[Float32]()
    var failure = String("")
    try:
        _x(x, "X")
        if device:
            member_fold_x_open(call, fold, _NAME)
            call[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
        else:
            member_fold_index(call, fold, _NAME)
            host_x = List[Float32](unsafe_uninit_length=max(fold.rows * fold.cols, 1))
            member_fold_take_f32(x.data, fold.index, fold.rows, fold.cols, Int(host_x.unsafe_ptr()))
            call[].x = MemberMatrix(Int(host_x.unsafe_ptr()), fold.rows, fold.cols)
        call[].row_index = MemberMatrix()
        if operation == MEMBER_OP_FIT:
            if weights.rows > 0:
                # (lane w1373) the fold's own weights, by the index its rows were taken by
                member_weight_rows(weights, x.rows, String(_NAME))
                host_w = List[Float32](unsafe_uninit_length=max(fold.rows, 1))
                member_fold_take_f32(weights.data, fold.index, fold.rows, 1, Int(host_w.unsafe_ptr()))
                call[].weights = MemberMatrix(Int(host_w.unsafe_ptr()), fold.rows, 1)
            _fit(slot, call)
            if device and not slot[].imported:
                # the state's training word from now on (lane
                # vdf-scope-trees4): the fold slot is the state's, freed at
                # its next fit, import or FREE, not at the close below
                slot[].fold_store = fold.store
                slot[].fold_slot = fold.slot
                fold.slot = -1
            elif not slot[].imported:  # (a warm fit owns its forest and reads no training view)
                # the state's training view from now on (a swap moves the
                # buffer, its address unchanged)
                swap(slot[].fold_train, host_x)
        else:
            _query(slot, call, operation)
    except error:
        failure = String(error)
    call[].x = x
    call[].row_index = index
    call[].weights = weights
    member_fold_x_finish(fold, _NAME, failure^)
    _ = host_x^
    _ = host_w^


def _x(view: MemberMatrix, what: String) raises:
    if not view.dense_host(MEMBER_F32):
        raise Error("TypeError: an " + _NAME + " member reads " + what + " as a dense host float32 view")
    if view.rows <= 0 or view.cols <= 0:
        raise Error("ValueError: an " + _NAME + " member needs at least one row and one feature in " + what)


def _want(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin], operation: Int, dst: MemberMatrix,
          rows: Int) raises -> Int:
    """The run's `want` for `operation` into `dst` (one value per row)."""
    if dst.rows != rows or dst.cols != 1:
        raise Error("ValueError: the output buffer holds one value per row of X")
    if operation == MEMBER_OP_PREDICT:
        if not dst.dense_host(MEMBER_I32):
            raise Error("TypeError: an " + _NAME + " member writes predict as host int32 labels")
        return _WANT_PREDICT
    var want = _WANT_DECISION if operation == MEMBER_OP_DECISION else _WANT_SCORE_SAMPLES
    if dst.dense_host(MEMBER_F32):
        return want
    if dst.dense_host(MEMBER_F64):
        # parity-main G13: origin/main's public scores are float64 on every route
        # (bindings/trees_public_iforest_door.mojo:327-339: the image writes them, or the public door widened
        # its float32 scores). A wide image writes them; any other image's float32 scores are widened by the
        # caller of `_want` (`_scores_widen`), the old door's one cast pass.
        return want + _WANT_WIDE_BASE if slot[].wide else want
    raise Error("TypeError: an " + _NAME + " member writes scores as host float32 or float64")


def _host_widen(want: Int, dst: MemberMatrix) -> Bool:
    """True when `want` is a float32 score run whose caller asked for float64 (an image without
    IF_CAP_SCORES_F64): the run writes a float32 buffer that `_scores_widen` casts into dst."""
    return want != _WANT_PREDICT and want < _WANT_WIDE_BASE and dst.dense_host(MEMBER_F64)


def _scores_widen(held: List[Float32], dst: Int, rows: Int):
    """The float32 scores widened exactly into the caller's float64 dst: origin/main's public cast pass, once per
    score call (a host buffer the run wrote; a wide image writes float64 itself and never comes here)."""
    var d = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst)
    var s = held.unsafe_ptr()
    for i in range(rows):  # small-loop(the old door's one cast pass over the host scores, memory bound)
        d[unsafe_offset=i] = Float64(s[unsafe_offset=i])


def _plan_words(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin], mut r: IFRunRequest):
    """The slot's device plan into a run's words: several ids run over those
    devices; none or one is the route's one device (`single`)."""
    r.single = True
    var count = len(slot[].devices)
    r.devices = Int(slot[].devices.unsafe_ptr()) if count > 1 else 0
    r.device_count = count if count > 1 else 0


# THE TOKEN OF A RESIDENT STATE UNDER CONCURRENT SCORES (wave 5 lane L3c; open since before lane 3, A3b's open
# doubt). Scores run with the GIL released, several on one state at once. The image decides INSIDE the run whether
# the forest the slot's token names is still there (isolation_forest/estimator.mojo `if_resident_take`, called by
# the entry's run): when it was evicted (IF_RESIDENT_CAP) or another score of this state has it taken out, the run
# refits (a fitted state, from its training view) or re-uploads (an imported one) and answers under a NEW token.
# Until now every score wrote the slot's `info` words and its token with no synchronization, so concurrent
# rebuilders overwrote each other's token (one forest kept in the image's store under a token nobody names: the
# door's side record released a replaced token) and could read each other's info words. Now a score reads the
# token with ONE acquire load and writes its info words on its own frame; a run that comes back under the token it
# passed (the forest was there) writes nothing more. A run that comes back under another token is the rebuild path:
# `_token_adopt` takes the slot's own lock word (`run_lock`) and installs that token only if the slot still holds
# the one the run passed, else releases its duplicate. NOT prevented (it would need the forest's presence known
# before the run, i.e. a lock or an image probe on every score): concurrent scores that each find the forest gone
# each rebuild it once, as before.
def _token_word(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin]) -> MutPointer[Int64, MutUntrackedOrigin]:
    """The slot's token word (an Int, 64 bits) for its acquire loads and release stores; the plain writes elsewhere
    happen while the state's owner calls nothing else on it (fit, import, own, free)."""
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].token)))


def _token_adopt(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin], passed: Int, made: Int,
                 offset: Float64, max_samples: Int, scalars: Bool):
    """The rebuild path of a resident score (above): the run passed `passed` and the image answered under `made`.
    Under the slot's `run_lock`: the slot still holds `passed`, so `made` (and, with `scalars`, the refit's
    `offset_` / `max_samples_`, as `_run` always kept them) becomes the state's; or another run already installed
    its own, so `made` is a second copy nobody will name and is released. Non-raising: the score itself succeeded."""
    var word = _token_word(slot)
    var lock = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].run_lock)))
    var duplicate = 0
    shared_slot_lock(lock)
    if Int(Atomic.load[ordering=Ordering.ACQUIRE](word)) == passed:
        if scalars:
            slot[].offset = offset
            slot[].max_samples = max_samples
        Atomic.store[ordering=Ordering.RELEASE](word, Int64(made))
    else:
        duplicate = made
    shared_slot_unlock(lock)
    if duplicate != 0:
        try:
            if_entry_release(slot[].entry, duplicate)
        except:
            pass


def _run(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin], entry: EntryRef, query: Int,
         n_query: Int, want: Int, out_f32: Int, out_i32: Int, fresh: Bool) raises:
    var r = slot[].words.copy()
    r.train = slot[].train
    r.n_train = slot[].n_train
    r.n_features = slot[].n_features
    r.query = query
    r.n_query = n_query
    r.want = want
    r.out_f32 = out_f32
    r.out_i32 = out_i32
    r.resident = slot[].resident
    if fresh:
        # A fit (`_fit`, the state's owner alone on it): the slot's info words and token, as before.
        r.info = Int(slot[].info.unsafe_ptr())
        r.token = 0
        # `fit_loop_` (as the estimator's fit door asks it): a fresh run is a
        # fit; the image writes its tree loop's two words here (IF_A_LOOP).
        slot[].loop[0] = -1
        slot[].loop[1] = -1
        r.loop = Int(slot[].loop.unsafe_ptr())
        _plan_words(slot, r)  # the admit's plan (call.devices at FIT); no thread plan, no environment
        _ = if_entry_run(entry, r)
        slot[].offset = slot[].info[0]
        slot[].max_samples = Int(slot[].info[1])
        if slot[].resident:
            slot[].token = Int(slot[].info[3])
        return
    # A score (`_query`; concurrent scores of one state run at once: THE TOKEN ... above). The info words on this
    # frame; the token by one acquire load (0 on a refit-per-call image, as before).
    var info: Array[Float64, IF_EXPORT_INFO] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    var word = _token_word(slot)
    var token = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
    r.info = Int(info.unsafe_ptr())
    r.token = token
    _plan_words(slot, r)  # the admit's plan (call.devices at FIT); no thread plan, no environment
    _ = if_entry_run(entry, r)
    if not slot[].resident:
        # A refit-per-call image: the run's own fit words, kept as before (no token).
        slot[].offset = info[0]
        slot[].max_samples = Int(info[1])
    elif Int(info[3]) != token:
        _token_adopt(slot, token, Int(info[3]), info[0], Int(info[1]), True)
    _ = info


def _forest_run(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin], query: Int, n_query: Int,
                want: Int, out_f32: Int, out_i32: Int) raises:
    """One score of an IMPORTED state (IF_OP_FOREST_RUN): the forest the
    slot owns, uploaded on the first call and resident under its token.
    On a resident image the first score runs under the slot's own lock word
    (`token_ready` / `run_lock`), so concurrent first scores upload once;
    after it, one acquire load per score (the flag), plus the token's acquire
    load; a later run that comes back under a new token (the forest evicted
    or taken by a concurrent score) installs it through `_token_adopt`
    (THE TOKEN ... above `_run`)."""
    if slot[].resident:
        var flag = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].token_ready)))
        if Atomic.load[ordering=Ordering.ACQUIRE](flag) == 0:
            var lock = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].run_lock)))
            var ran = False
            # LOCK ORDER (lane concurrency): the device-work lock BEFORE `run_lock`, as the C path holds them
            # (member_call takes the device lock, then this branch `run_lock`); a door caller (work address 0) used
            # to take `run_lock` first and the device lock inside the image entry: the reverse order, a deadlock
            # against a C-path first score. Re-entrant, so the C path pays one nested level; first score only.
            var hold = DeviceWorkHold(device_work_at(entry_ref_vendor(slot[].entry)))
            # held across the upload and the run: a second first score yields while it waits
            shared_slot_wait_lock(lock)
            try:
                if Atomic.load[ordering=Ordering.ACQUIRE](flag) == 0:
                    _forest_run_once(slot, query, n_query, want, out_f32, out_i32, True)
                    Atomic.store[ordering=Ordering.RELEASE](flag, Int64(1))
                    ran = True
            finally:
                shared_slot_unlock(lock)
            hold.give()
            if ran:
                return
    _forest_run_once(slot, query, n_query, want, out_f32, out_i32, False)


def _forest_run_once(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin], query: Int, n_query: Int,
                     want: Int, out_f32: Int, out_i32: Int, first: Bool) raises:
    """`_forest_run`'s one IF_OP_FOREST_RUN (the request and the run unchanged). The info words on this frame;
    `first`: the run under `run_lock` that mints the state's first token (stored directly: the lock is held);
    else a run that comes back under another token than it passed goes through `_token_adopt` (no scalars: this
    path never kept the run's `offset_` / `max_samples_`)."""
    var info: Array[Float64, IF_EXPORT_INFO] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    var word = _token_word(slot)
    var token = 0
    if slot[].resident:
        token = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
    var r = IFForestRunRequest(slot[].forest.spans(), query, out_f32, out_i32, Int(info.unsafe_ptr()),
                               slot[].n_features, n_query, slot[].max_samples, slot[].offset, want, token, 0.0)
    _ = if_entry_forest_run(slot[].entry, r)
    if slot[].resident:
        var made = Int(info[3])
        if first:
            Atomic.store[ordering=Ordering.RELEASE](word, Int64(made))
        elif made != token:
            _token_adopt(slot, token, made, 0.0, 0, False)
    _ = info


def _fit(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin],
         call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    _whole(call)
    _x(call[].x, "X")
    if call[].y.rows > 0:
        raise Error("TypeError: an " + _NAME + " member fits no y (an unsupervised estimator)")
    if call[].weights.rows > 0:
        _weighted_fit(slot, call)
        return
    _fit_rows(slot, call)
    slot[].weights = List[Float32]()  # (behind the fit: a refused one keeps the last forest, and the weights that drew it)


# ---- SAMPLE WEIGHTS (lane w1373): scikit-learn 1.9.1 draws each tree's max_samples_ rows with them, a row's chance its
# share of their sum (sklearn/ensemble/_bagging.py; the trees themselves are then fitted unweighted), which is Bagging's own
# draw (ensemble/bag_draws.mojo: with replacement under bootstrap, else successive draws without; tree k's from
# (random_state, k) alone, so a warm start's trees are the cold fit's). max_samples_ is what an unweighted fit has: a fraction
# is of the rows. The rows are drawn once, by one law, over the host's cores of a CPU library and on the device of a GPU one
# (`bag_draw_rows_there`), and handed to the image (IF_P_DRAWN), whose trees then draw none. The forest cannot be grown
# again without them, so the state keeps its compact form from here, as a warm fit's does (`_own`), and the weights, from
# which estimators_samples_ are drawn at their read.


def _weighted_fit(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin],
                  call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    """FIT with sample_weight (the section note). Refused before anything of the state changes: numpy's words for weights
    that are no chances, and fewer positive weights than rows to draw without replacement."""
    var n = call[].x.rows
    var given = call[].weights
    member_weight_rows(given, n, String(_NAME))
    var weights = bag_weights(given.data, n)
    var kept = List[Float32](length=n, fill=Float32(0))
    unsafe_memcpy(dest=kept.unsafe_ptr(), src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=given.data),
                  count=n)
    var k = _resolved_samples(slot[].words, n)
    var first = 0
    if slot[].warm and slot[].fitted:
        _own(slot)
        first = slot[].forest.count(0) - 1  # a warm start draws for its new trees
    var count = max(slot[].words.n_estimators - first, 0)
    # (lane w1433) on one device the rows stay where they are drawn: a slot of this fit's own, which the build copies there.
    # A forest grown over several devices hands each its trees' part of host rows (isolation_forest/multi_gpu.mojo)
    var stays = count > 0 and not (call[].device_count > 1 and call[].devices != 0) and member_handoff_route(call[].route)
    var room = MemberHandoff()
    if stays:
        room = member_handoff_new(call[].route, count, k, MEMBER_I32)
    var left = MemberLeft(room^)
    var drawn = List[Int32](length=1 if stays else max(count * k, 1), fill=Int32(0))
    var rows_at = List[Int](capacity=count)
    for t in range(0 if stays else count):  # driver-loop: over the trees, one address each
        rows_at.append(Int(drawn.unsafe_ptr()) + 4 * t * k)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        bag_draw_units(rows_at, List[Int](length=count, fill=0), first, weights, True, n, k, slot[].words.bootstrap, 0, 0,
                       False, slot[].words.random_state)
    else:
        if not call[].route.has_second:
            raise Error("mojolearn: internal error (please report it): an " + _NAME + " member's route names no trees glue entry")
        if stays:
            forest_draw_rows_there(call[].route.second, member_x_word(left.slot.view()), count, first, weights, n, k,
                                   slot[].words.bootstrap, slot[].words.random_state)
        else:
            bag_draw_rows_there(call[].route.second, rows_at, first, weights, True, n, k, slot[].words.bootstrap,
                                slot[].words.random_state)
    slot[].words.drawn = member_x_word(left.slot.view()) if stays else Int(drawn.unsafe_ptr())
    try:
        _fit_rows(slot, call)
        _own(slot)
    finally:
        slot[].words.drawn = 0
    swap(slot[].weights, kept)
    _ = drawn^  # every tree above was grown on these rows
    _ = left.slot.given()  # (or on these)


def _fit_rows(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin],
              call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    """FIT past its checks: the trees draw their own rows, or take the ones `words.drawn` names."""
    if slot[].warm and slot[].fitted:
        _warm_fit(slot, call)  # (lane w707a) one Bool test for a fit that does not ask it
        return
    slot[].notices = List[Float64]()
    var entry = call[].route.entry
    var caps = if_entry_caps(entry)
    # A refit of this state drops the forest the previous fit kept.
    if slot[].fitted and slot[].resident and slot[].token != 0:
        if_entry_release(slot[].entry, slot[].token)
    # ... and the training rows it kept (lane vdf-scope-trees4); a fold FIT
    # installs its own after this returns (`_fold_op`)
    _drop_fold(slot)
    slot[].fitted = False
    slot[].imported = False
    slot[].forest = IsolationForestMemberForest()  # a previous EXPORT's read-out or IMPORT's forest
    slot[].readout_ready = 0
    slot[].entry = entry
    slot[].resident = (caps & IF_CAP_RESIDENT) != 0
    slot[].wide = slot[].resident and (caps & IF_CAP_SCORES_F64) != 0
    slot[].token = 0
    slot[].token_ready = 0
    slot[].train = call[].x.data
    slot[].n_train = call[].x.rows
    slot[].fit_rows = call[].x.rows  # (lane w520-s4a) estimators_samples_ regenerates the draws over these rows
    slot[].n_features = call[].x.cols
    # The plan the admit read on the public thread (item 28), kept for this
    # state's refits and export; the slot's list keeps its capacity.
    slot[].devices.clear()
    if call[].device_count > 1 and call[].devices != 0:
        var ids = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].devices)
        for k in range(call[].device_count):  # driver-loop: over the plan's ranks (at most 64)
            slot[].devices.append(ids[unsafe_offset=k])
    var output = call[].fit_output
    if output == 0:
        # The estimator's `fit`: one fresh forest scored on one row, kept.
        _run(slot, entry, call[].x.data, 1, _WANT_SCORE_SAMPLES, Int(slot[].scratch.unsafe_ptr()), 0, True)
    elif output == MEMBER_OP_PREDICT or output == MEMBER_OP_DECISION or output == MEMBER_OP_SCORE_SAMPLES:
        # Its `fit_predict`: one fresh forest that scores X.
        var want = _want(slot, output, call[].dst, call[].x.rows)
        var widen = _host_widen(want, call[].dst)
        var held = List[Float32](length=call[].x.rows if widen else 0, fill=Float32(0))
        var out_f32 = Int(held.unsafe_ptr()) if widen else (call[].dst.data if want != _WANT_PREDICT else 0)
        _run(slot, entry, call[].x.data, call[].x.rows, want,
             out_f32, call[].dst.data if want == _WANT_PREDICT else 0, True)
        if widen:
            _scores_widen(held, call[].dst.data, call[].x.rows)
        _ = held^
    else:
        member_unsupported(_NAME, output)
    slot[].fitted = True


# ---- THE WARM START (lane w707a): scikit-learn's `IsolationForest(warm_start=True)` (sklearn/ensemble/_iforest.py fit
# over _bagging.py BaseBagging._fit, 1.9.1). A fitted state keeps its trees and grows n_estimators - len(estimators_)
# more on the new X; fewer is its ValueError, an unchanged count its UserWarning and no tree; `max_samples_` and
# `offset_` are then this X's over every tree (under a contamination fraction the percentile of X's score_samples by
# the whole forest). Tree k's rows, features and thresholds come from (random_state, k) alone, so a forest grown to N
# trees by warm fits on one X is the cold fit's, word for word; scikit-learn advances its random state past the kept
# trees' seeds to the same end.
#
# WHERE THE FOREST LIVES: a cold fit's forest is keyed on, and refits from, one training view; a warm forest has one a
# fit, so it owns its compact arrays instead, the form an IMPORT makes, scored through IF_OP_FOREST_RUN by the same
# kernels (`_own`). The caller's X is not read after the fit. One read-out of the new trees and one join a warm fit.


def _resolved_samples(words: IFRunRequest, rows: Int) raises -> Int:
    """`max_samples_` of a fit on `rows` rows, the images' own rule (isolation_forest/estimator.mojo
    `IsolationForestEstimator.fit`), for a warm fit that grows no tree."""
    if words.max_samples_mode == 0:
        return min(256, rows)
    if words.max_samples_mode == 1:
        return min(words.max_samples_int, rows)
    var k = Int(identical_mul64(words.max_samples_frac, Float64(rows)))
    if k < 1:
        raise Error("max_samples resolves to 0 samples; increase max_samples or the number of rows.")
    return k


def _grown(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin], entry: EntryRef, x: Int, rows: Int,
           first: Int, count: Int, mut max_samples: Int) raises -> IsolationForestMemberForest:
    """`count` new trees from tree index `first` on, grown on X (`rows` rows at `x`) by the image's own fit and read
    out; nothing stays in the image. The contamination is the joined forest's, so the image forms no quantile."""
    var info: Array[Float64, IF_EXPORT_INFO] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    var r = slot[].words.copy()
    r.train = x
    r.n_train = rows
    r.n_features = slot[].n_features
    r.query = x
    r.n_query = 1
    r.want = _WANT_SCORE_SAMPLES
    r.out_f32 = Int(slot[].scratch.unsafe_ptr())
    r.info = Int(info.unsafe_ptr())
    r.resident = slot[].resident
    r.token = 0
    r.n_estimators = count
    r.tree_start = first
    r.contamination_auto = True
    slot[].loop[0] = -1
    slot[].loop[1] = -1
    r.loop = Int(slot[].loop.unsafe_ptr())
    _plan_words(slot, r)
    _ = if_entry_run(entry, r)
    r.token = Int(info[3]) if slot[].resident else 0
    var forest = IsolationForestMemberForest()
    try:
        _ = if_entry_export(entry, r, IFForestSpans(0, 0, 0, 0, 0, 0, 0))
        r.token = Int(info[3])
        var trees = Int(info[4])
        var total = Int(info[5])
        forest.offsets = List[Int32](length=trees + 1, fill=Int32(0))
        forest.feature = List[Int32](length=total, fill=Int32(0))
        forest.threshold = List[Float32](length=total, fill=Float32(0))
        forest.left = List[Int32](length=total, fill=Int32(0))
        forest.right = List[Int32](length=total, fill=Int32(0))
        _ = if_entry_export(entry, r, forest.spans())
        max_samples = Int(info[1])
    finally:
        if r.token != 0:
            if_entry_release(entry, r.token)
    _ = info
    return forest^


def _joined_words[T: DType](a: Int, count_a: Int, b: Int, count_b: Int) -> List[Scalar[T]]:
    """The words at `a` then those at `b` (two byte copies)."""
    var words = List[Scalar[T]](length=count_a + count_b, fill=Scalar[T](0))
    unsafe_memcpy(dest=words.unsafe_ptr(), src=MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=a),
                  count=count_a)
    unsafe_memcpy(dest=words.unsafe_ptr().unsafe_offset(count_a),
                  src=MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=b), count=count_b)
    return words^


def _joined(kept: IsolationForestMemberForest, grown: IsolationForestMemberForest) -> IsolationForestMemberForest:
    """The kept trees in front of the grown ones: the node ids are each tree's own, so only the grown trees' offsets
    move, past the kept nodes."""
    var forest = IsolationForestMemberForest()
    var trees = kept.count(0) - 1
    var nodes = kept.count(1)
    var more = grown.count(0)
    forest.offsets = _joined_words[DType.int32](kept.address(0), trees, grown.address(0), more)
    for t in range(more):  # driver-loop: over the grown trees, one offset word each
        forest.offsets[trees + t] += Int32(nodes)
    forest.feature = _joined_words[DType.int32](kept.address(1), nodes, grown.address(1), grown.count(1))
    forest.threshold = _joined_words[DType.float32](kept.address(2), nodes, grown.address(2), grown.count(1))
    forest.left = _joined_words[DType.int32](kept.address(3), nodes, grown.address(3), grown.count(1))
    forest.right = _joined_words[DType.int32](kept.address(4), nodes, grown.address(4), grown.count(1))
    return forest^


def _warm_fit(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin],
              call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    """THE WARM START of a fitted state (the section note). Refused before anything changes: fewer trees than the
    forest holds (scikit-learn's words) and another feature count (scikit-learn does not check it and then answers
    from a mixed forest). The state stays the old forest's until the new one is whole."""
    var output = call[].fit_output
    if output != 0 and output != MEMBER_OP_PREDICT and output != MEMBER_OP_DECISION and output != MEMBER_OP_SCORE_SAMPLES:
        member_unsupported(_NAME, output)
    var x = call[].x.data
    var rows = call[].x.rows
    var wanted = slot[].words.n_estimators
    if call[].x.cols != slot[].n_features:
        raise Error("ValueError: " + _NAME + " warm_start=True: the fitted forest has " + String(slot[].n_features)
            + " features but this fit has " + String(call[].x.cols) + "; fit with warm_start=False to grow a new forest")
    _own(slot)  # the compact forest in the slot (an imported state's is there already)
    var held = slot[].forest.count(0) - 1
    if wanted < held:
        raise Error("ValueError: n_estimators=" + String(wanted) + " must be larger or equal to len(estimators_)="
            + String(held) + " when warm_start==True")
    if x < 0 and wanted == held and member_handoff_infinite(call[].route, member_word_view(x, rows, call[].x.cols)):
        # (lane w1144) no tree is grown on these rows, so no upload of the fit's tests them
        raise Error("ValueError: Input X contains infinity; Isolation Forest does not accept an infinity")
    var entry = call[].route.entry
    var caps = if_entry_caps(entry)
    # an imported state's resident copy of the old forest goes; the joined one is uploaded at its first score
    if slot[].resident and slot[].token != 0:
        if_entry_release(slot[].entry, slot[].token)
    slot[].token = 0
    slot[].token_ready = 0
    _drop_fold(slot)
    slot[].entry = entry
    slot[].resident = (caps & IF_CAP_RESIDENT) != 0
    slot[].wide = slot[].resident and (caps & IF_CAP_SCORES_F64) != 0
    slot[].notices = List[Float64]()
    slot[].devices.clear()
    if call[].device_count > 1 and call[].devices != 0:
        var ids = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].devices)
        for k in range(call[].device_count):  # driver-loop: over the plan's ranks (at most 64)
            slot[].devices.append(ids[unsafe_offset=k])
    var max_samples = 0
    if wanted == held:
        member_notice_add(slot[].notices, MEMBER_NOTICE_WARM_NO_TREES)
        max_samples = _resolved_samples(slot[].words, rows)
    else:
        var grown = _grown(slot, entry, x, rows, held, wanted - held, max_samples)
        var joined = _joined(slot[].forest, grown)
        swap(slot[].forest, joined)
        _ = grown.count(0)  # read through its addresses by the join above
    var offset = -0.5
    if not slot[].words.contamination_auto:
        var info: Array[Float64, IF_EXPORT_INFO] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        var r = IFForestRunRequest(slot[].forest.spans(), x, 0, 0, Int(info.unsafe_ptr()), slot[].n_features, rows,
                                   max_samples, offset, IF_WANT_QUANTILE, 0, 100.0 * slot[].words.contamination)
        _ = if_entry_forest_run(entry, r)
        offset = info[0]
        _ = info
    slot[].offset = offset
    slot[].max_samples = max_samples
    slot[].fit_rows = rows  # estimators_samples_ regenerates every tree's draws over the last fit's rows
    slot[].forest.scalars = [offset, Float64(max_samples), Float64(slot[].n_features)]
    if output != 0:
        # `fit_predict` and its siblings: the joined forest scores X
        var want = _want(slot, output, call[].dst, rows)
        var widen = _host_widen(want, call[].dst)
        var scores = List[Float32](length=rows if widen else 0, fill=Float32(0))
        var out_f32 = Int(scores.unsafe_ptr()) if widen else (call[].dst.data if want != _WANT_PREDICT else 0)
        _forest_run(slot, x, rows, want, out_f32, call[].dst.data if want == _WANT_PREDICT else 0)
        if widen:
            _scores_widen(scores, call[].dst.data, rows)
        _ = scores^


def _drop_fold(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin]) raises:
    """Free the state's fold slot and fold rows (a new fit or import
    replaces the training view)."""
    slot[].fold_train = List[Float32]()
    if slot[].fold_slot >= 0:
        var held = slot[].fold_slot
        slot[].fold_slot = -1
        arena_cache_free(slot[].fold_store, held)


def _query(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin],
           call: MutPointer[MemberCall, MutUntrackedOrigin], operation: Int) raises:
    if not slot[].fitted:
        member_not_fitted(_NAME)
    _whole(call)
    _x(call[].x, "X")
    if call[].x.cols != slot[].n_features:
        raise Error("ValueError: X has " + String(call[].x.cols) + " features, but this " + _NAME
                    + " member was fitted with " + String(slot[].n_features))
    var want = _want(slot, operation, call[].dst, call[].x.rows)
    var widen = _host_widen(want, call[].dst)
    var held = List[Float32](length=call[].x.rows if widen else 0, fill=Float32(0))
    var out_f32 = Int(held.unsafe_ptr()) if widen else (call[].dst.data if want != _WANT_PREDICT else 0)
    var out_i32 = call[].dst.data if want == _WANT_PREDICT else 0
    if slot[].imported:
        _forest_run(slot, call[].x.data, call[].x.rows, want, out_f32, out_i32)
    else:
        _run(slot, slot[].entry, call[].x.data, call[].x.rows, want, out_f32, out_i32, False)
    if widen:
        _scores_widen(held, call[].dst.data, call[].x.rows)
    _ = held^


def _read_out(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin]) raises:
    """A FITTED state's compact forest into the slot's lists, once
    (IF_OP_EXPORT: the sizes, then the copy into lists of exactly that size;
    the resident forest the scores use, refit from the borrowed training
    view only if the store evicted it). THE READ-OUT ONCE (`readout_ready`): the info words and the forest are
    this call's own (its frame) until the install under `run_lock`; a concurrent export that installed first
    wins and this call's copy is dropped (the door's export, pickle / save, runs with the GIL released: two of
    them on one state used to write the slot's `info` words and replace `forest` while the other copied out of
    it). After the install: one acquire load."""
    var ready = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].readout_ready)))
    if Atomic.load[ordering=Ordering.ACQUIRE](ready) != 0:
        return
    var info: Array[Float64, IF_EXPORT_INFO] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    var r = slot[].words.copy()
    r.train = slot[].train
    r.n_train = slot[].n_train
    r.n_features = slot[].n_features
    r.info = Int(info.unsafe_ptr())
    # The token by one acquire load: scores of this state may run beside an export (THE TOKEN ... above `_run`).
    var word = _token_word(slot)
    var passed = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
    r.token = passed
    _plan_words(slot, r)
    _ = if_entry_export(slot[].entry, r, IFForestSpans(0, 0, 0, 0, 0, 0, 0))
    var trees = Int(info[4])
    var total = Int(info[5])
    r.token = Int(info[3])
    var forest = IsolationForestMemberForest()
    forest.offsets = List[Int32](length=trees + 1, fill=Int32(0))
    forest.feature = List[Int32](length=total, fill=Int32(0))
    forest.threshold = List[Float32](length=total, fill=Float32(0))
    forest.left = List[Int32](length=total, fill=Int32(0))
    forest.right = List[Int32](length=total, fill=Int32(0))
    _ = if_entry_export(slot[].entry, r, forest.spans())
    if slot[].resident and Int(info[3]) != passed:
        # The export refit (the forest evicted or taken by a score): installed only if no score replaced it.
        _token_adopt(slot, passed, Int(info[3]), 0.0, 0, False)
    var offset = info[0]
    var max_samples = Int(info[1])
    forest.scalars = [offset, Float64(max_samples), Float64(slot[].n_features)]
    _ = info
    var lock = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].run_lock)))
    shared_slot_lock(lock)
    if Atomic.load[ordering=Ordering.ACQUIRE](ready) == 0:
        slot[].offset = offset
        slot[].max_samples = max_samples
        swap(slot[].forest, forest)
        Atomic.store[ordering=Ordering.RELEASE](ready, Int64(1))
    shared_slot_unlock(lock)


def _view(forest: IsolationForestMemberForest, block: Int) raises -> MemberMatrix:
    if block == MEMBER_BLOCK_SCALARS:
        return MemberMatrix(Int(forest.scalars.unsafe_ptr()), 1, len(forest.scalars), MEMBER_F64)
    if block >= _B_OFFSETS and block <= _B_RIGHT:
        var index = block - _B_OFFSETS
        return MemberMatrix(forest.address(index), 1, forest.count(index),
                            MEMBER_F32 if block == _B_THRESHOLD else MEMBER_I32)
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an " + _NAME + " member has no fitted block " + String(block))


def _own(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin]) raises:
    """THE LIFETIME RULE (MEMBER_EXPORT_OWN): the state stops reading its
    training view WITHOUT copying X. The compact forest is read out into
    the slot once (the read-out an export makes anyway, while the training
    view is still valid), the forest keyed on the training view's address
    is released, and the state becomes what an IMPORT of its own blocks
    makes: scored through IF_OP_FOREST_RUN from the forest it owns (one
    upload at its first score). SERIAL BY NATURE: one read-out of one forest."""
    if slot[].imported:
        return
    _read_out(slot)
    if slot[].resident and slot[].token != 0:
        if_entry_release(slot[].entry, slot[].token)
    slot[].token = 0
    slot[].token_ready = 0
    slot[].imported = True
    slot[].train = 0
    slot[].n_train = 0
    _drop_fold(slot)  # (lane w1132) the training rows it kept in a slot: nothing reads them from here


def _export(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin],
            call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    """A view of one fitted block; the slot owns the words until its next
    fit, import or free."""
    if not slot[].fitted:
        member_not_fitted(_NAME)
    if (call[].flags & MEMBER_EXPORT_OWN) != 0:
        _own(slot)
        return
    if (call[].block == _B_FIT_WORDS or call[].block == _B_FIT_LOOP_MS) and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # THE FIT WORDS, by name: the slot's scalars, no forest read-out. Words 5 and 6 (lane M-TREES, pass 3) are
        # `fit_loop_` as the Python door's tuple, (iterations, milliseconds) (bindings/forest_fit_loop_pack.mojo, the
        # same `FitLoop.milliseconds`), the `_B_FIT_LOOP_MS` view; the FIT WORDS view is the first five, as before.
        var milliseconds = FitLoop(slot[].loop[0], slot[].loop[1], True).milliseconds()
        slot[].fit_words = [slot[].offset, Float64(slot[].max_samples), Float64(slot[].n_features),
                            Float64(slot[].loop[0]), Float64(slot[].loop[1]), Float64(slot[].loop[0]), milliseconds]
        if call[].block == _B_FIT_LOOP_MS:
            if slot[].loop[0] < 0:
                # the Python door removes `fit_loop_` when the fit recorded no loop (an imported state has none)
                raise Error("AttributeError: 'IsolationForest' object has no attribute 'fit_loop_'")
            call[].dst = MemberMatrix(Int(slot[].fit_words.unsafe_ptr()) + 5 * 8, 1, 2, MEMBER_F64)
        else:
            call[].dst = MemberMatrix(Int(slot[].fit_words.unsafe_ptr()), 1, 5, MEMBER_F64)
        call[].out_cols = _BLOCKS
        return
    var by_name = (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0
    if by_name and call[].block >= _B_ESTIMATORS:
        _estimator_export(slot, call)  # estimators_ (lane w520-s4a)
        return
    if by_name and ((call[].block >= _B_SAMPLES and call[].block < _B_ESTIMATORS) or (
            call[].block >= _B_FEATURES and call[].block < _B_SAMPLES)):
        _draws_export(slot, call)  # estimators_samples_ / estimators_features_ (lane w520-s4a)
        return
    var walked = (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0
    if (not walked and call[].block == MEMBER_BLOCK_SCALARS) or (walked and call[].block == 0):
        # (lane w520-s4a) a read by name carries word 3, the tree count the two draw lists count. Lane w695b: ONE
        # scalars list for the read by name (the model file's save) and the SAVE walk's block 0 (a pickle, a copy, a
        # clone, a set_params carry): [offset_, max_samples_, n_features_in_, n_estimators, the fit's rows], so every
        # restored state regenerates estimators_samples_ / estimators_features_ as the model file's does (`_import`
        # reads words 0 .. 2 and 4)
        if not slot[].imported:
            _read_out(slot)
        slot[].draw_words = slot[].forest.scalars.copy()
        slot[].draw_words.append(Float64(slot[].words.n_estimators))
        # (lane w695b) word 4, the fit's row count (0: a state that holds none): what a model file saves as fit_rows
        # (xtrees/archive_member_trees.mojo `archive_save_iforest`), so a loaded model regenerates the two draw lists
        # (lane w1373: a weighted fit's rows are not drawn again without its weights, which no saved form holds: 0)
        slot[].draw_words.append(Float64(slot[].fit_rows) if len(slot[].weights) == 0 else 0.0)
        call[].dst = MemberMatrix(Int(slot[].draw_words.unsafe_ptr()), 1, len(slot[].draw_words), MEMBER_F64)
        call[].block = MEMBER_BLOCK_SCALARS
        call[].out_cols = _BLOCKS
        return
    if not slot[].imported:
        _read_out(slot)
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= _BLOCKS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an " + _NAME + " member has " + String(_BLOCKS) + " fitted blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    call[].dst = _view(slot[].forest, block)
    call[].block = block
    call[].out_cols = _BLOCKS


#: (lane w520-s4a) scikit-learn's estimators_features_ (tree u's at _B_FEATURES + u, int32) and estimators_samples_
#: (_B_SAMPLES + u, int32 row indices: a bootstrap's draws in draw order, else the drawn rows in increasing order), by
#: name only, REGENERATED at the read from the stored seed with the fit's own draw bodies
#: (isolation_forest/checks/if_oracle.mojo `if_tree_sample` / `if_tree_features`, the counter keys the device's
#: selection reads): nothing is kept per fit but the fit's row count (`fit_rows`); an imported state, whose rows are
#: unknown, answers AttributeError.
comptime _B_FEATURES = MEMBER_BLOCK_FAMILY + 4096
comptime _B_SAMPLES = MEMBER_BLOCK_FAMILY + 1048576


def _draws_export(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin],
                  call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    var samples = call[].block >= _B_SAMPLES
    var u = call[].block - (_B_SAMPLES if samples else _B_FEATURES)
    var trees = slot[].words.n_estimators
    if u < 0 or u >= trees:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an " + _NAME + " member has no fitted block " + String(call[].block))
    if slot[].fit_rows < 1:
        raise Error("AttributeError: 'IsolationForest' object has no attribute '"
            + (String("estimators_samples_") if samples else String("estimators_features_"))
            + "' (an imported model keeps no training rows)")
    var seed = UInt64(slot[].words.random_state)
    var words = List[Int32]()
    if samples:
        var k = min(slot[].max_samples, slot[].fit_rows)
        if len(slot[].weights) > 0:
            # (lane w1373) the rows the weights drew for tree u, the fit's own draw again
            var weights = bag_weights(Int(slot[].weights.unsafe_ptr()), slot[].fit_rows)
            words = List[Int32](length=k, fill=Int32(0))
            bag_draw_weighted(weights, slot[].fit_rows, Int(words.unsafe_ptr()), k, slot[].words.bootstrap,
                              slot[].words.random_state, 2 * u)
        else:
            for r in if_tree_sample(seed, u, slot[].fit_rows, k, slot[].words.bootstrap):
                words.append(Int32(r))
    else:
        var cols = slot[].n_features
        var k = cols
        if slot[].words.max_features_mode == 1:
            k = min(slot[].words.max_features_int, cols)
        else:
            k = max(1, Int(identical_mul64(slot[].words.max_features_frac, Float64(cols))))
        for c in if_tree_features(seed, u, cols, k):
            words.append(c)
    slot[].draw_list = words^
    call[].dst = MemberMatrix(Int(slot[].draw_list.unsafe_ptr()), 1, len(slot[].draw_list), MEMBER_I32)
    call[].out_cols = _BLOCKS


#: (lane w520-s4a) estimators_: tree u as a fitted DecisionTreeRegressor state of the TREE family, its blocks at
#: _B_ESTIMATORS + u * 10 + j (j 0 the spec words, 1 the scalars, 2 the offsets, 3 .. 6 colid, quesval, left and the
#: node values), by name only, built per read from the forest's own arrays: the isolation tree's children are already
#: adjacent (left, left + 1; -1 a leaf), its `value < threshold` goes left, so the threshold becomes the float32 just
#: below it (`x <= quesval` is then the same test); j 7 (lane w1101b) the tree's missing sides, one byte a node (the
#: TREE family's FM_BLOCK_MISSING_LEFT): a NaN goes where the forest's own walk sends it, the side the node's word
#: stores when the fit saw a NaN, else the child with more training rows (`oracle_tree_words`, the body the host
#: column's walk and the device's kernel share); features are the original columns (the
#: tree predicts on the whole X, where scikit-learn's ExtraTreeRegressor reads X[:, estimators_features_[u]]); the node
#: values are 0 (scikit-learn's are the means of the random targets its trees are fitted on: no meaning either).
comptime _B_ESTIMATORS = MEMBER_BLOCK_FAMILY + 4194304  # past the two draw lists' blocks
comptime _ESTIMATOR_STEP = 10


def _estimator_export(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin],
                      call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    if not slot[].imported:
        _read_out(slot)
    var u = (call[].block - _B_ESTIMATORS) // _ESTIMATOR_STEP
    var part = (call[].block - _B_ESTIMATORS) % _ESTIMATOR_STEP
    var trees = slot[].forest.count(0) - 1
    if u < 0 or u >= trees or part > 7:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an " + _NAME + " member has no fitted block " + String(call[].block))
    var offsets = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=slot[].forest.address(0))
    var feature = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=slot[].forest.address(1))
    var threshold = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=slot[].forest.address(2))
    var left = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=slot[].forest.address(3))
    var lo = Int(offsets[unsafe_offset=u])
    var nodes = Int(offsets[unsafe_offset=u + 1]) - lo
    if part == 0:
        var saved = fm_saved_words(1.0, False, False)
        var words = List[Float64](capacity=1 + len(saved))
        words.append(1.0)  # DecisionTreeRegressor's member kind (core/schema/tree.json)
        for k in range(len(saved)):  # small-loop(the saved form's NEW words, once per read)
            words.append(saved[k])
        slot[].draw_words = words^
        call[].dst = MemberMatrix(Int(slot[].draw_words.unsafe_ptr()), 1, len(slot[].draw_words), MEMBER_F64)
    elif part == 1:
        slot[].draw_words = [Float64(slot[].n_features), 1.0, Float64(nodes), 1.0, 0.0, 0.0]
        call[].dst = MemberMatrix(Int(slot[].draw_words.unsafe_ptr()), 1, 6, MEMBER_F64)
    elif part == 2:
        slot[].draw_list = [Int32(0), Int32(nodes)]
        call[].dst = MemberMatrix(Int(slot[].draw_list.unsafe_ptr()), 1, 2, MEMBER_I32)
    elif part == 3 or part == 5:
        var out = List[Int32](length=nodes, fill=Int32(0))
        for i in range(nodes):  # small-loop(the tree's nodes, once per read)
            var leaf = left[unsafe_offset=lo + i] < 0
            if part == 3:
                # (lane w1101b) the column of the node's word: a forest fitted with missing values keeps a side in
                # the two bits above it (isolation_forest/impl/missing_word.mojo), which part 7 hands the tree
                out[i] = Int32(0) if leaf else if_word_column(feature[unsafe_offset=lo + i])
            else:
                out[i] = Int32(-1) if leaf else left[unsafe_offset=lo + i]
        slot[].draw_list = out^
        call[].dst = MemberMatrix(Int(slot[].draw_list.unsafe_ptr()), 1, nodes, MEMBER_I32)
    elif part == 7:
        # (lane w1101b) the tree's missing sides: its coded words (the forest's own when its fit saw a NaN, else the
        # larger child of each node, made here for this one tree), then one byte a node. Once per read of one tree.
        var right = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=slot[].forest.address(4))
        var coded = List[Int32](length=nodes, fill=Int32(-1))
        oracle_tree_words(
            feature.unsafe_offset(lo), threshold.unsafe_offset(lo), left.unsafe_offset(lo), right.unsafe_offset(lo),
            nodes, rebind[MutPointer[Int32, MutUntrackedOrigin]](coded.unsafe_ptr()),
        )
        var sides = List[UInt8](length=nodes, fill=UInt8(0))
        for i in range(nodes):  # small-loop(the tree's nodes, once per read)
            if coded[i] >= 0 and if_word_side(coded[i]) == IF_SIDE_LEFT:
                sides[i] = UInt8(1)
        slot[].draw_bytes = sides^
        call[].dst = MemberMatrix(Int(slot[].draw_bytes.unsafe_ptr()), 1, nodes, MEMBER_U8)
    else:
        var vals = List[Float32](length=nodes, fill=Float32(0))
        if part == 4:
            for i in range(nodes):  # small-loop(the tree's nodes, once per read)
                if left[unsafe_offset=lo + i] >= 0:
                    vals[i] = _below(threshold[unsafe_offset=lo + i])
        slot[].draw_f32 = vals^
        if part == 4:
            call[].dst = MemberMatrix(Int(slot[].draw_f32.unsafe_ptr()), 1, nodes, MEMBER_F32)
        else:
            call[].dst = MemberMatrix(Int(slot[].draw_f32.unsafe_ptr()), nodes, 1, MEMBER_F32)
    call[].out_cols = _BLOCKS


@always_inline
def _below(t: Float32) -> Float32:
    """The largest float32 below `t` (t is not a NaN; infinity gives the largest finite value): `x <= _below(t)` is
    `x < t` for the flushed x the trees compare. The subnormals are stepped over, read from the bits: a Metal compare
    reads one as zero, and `0 <= t` would then hold where `0 < t` does not."""
    var bits = bitcast[DType.uint32](t)
    var magnitude = bits & UInt32(0x7FFFFFFF)
    if magnitude < UInt32(0x00800000):
        return bitcast[DType.float32](UInt32(0x80800000))  # below a zero: the greatest negative normal number
    if bits == UInt32(0x00800000):
        return Float32(0)  # below the least normal number: zero
    if bits == magnitude:
        return bitcast[DType.float32](bits - UInt32(1))
    return bitcast[DType.float32](bits + UInt32(1))


def _words_in(view: MemberMatrix, dtype: Int, what: String) raises -> Int:
    """The element count of a dense host block of `dtype`."""
    if not view.dense_host(dtype) or view.rows != 1 or view.cols < 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + _NAME + " " + what + " block is one dense host row")
    return view.cols


def _copy_i32(view: MemberMatrix, what: String) raises -> List[Int32]:
    var count = _words_in(view, MEMBER_I32, what)
    var words = List[Int32](length=count, fill=Int32(0))
    unsafe_memcpy(dest=words.unsafe_ptr(), src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=view.data),
                  count=count)
    return words^


def _import(slot: MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin],
            call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE checks the forest is
    whole and marks the state fitted (an imported state: no training view)."""
    var block = call[].block
    if slot[].fitted or not slot[].imported:
        # The first block of an import into a fitted (or imported) state:
        # drop what it left resident, so a new forest whose lists reuse the
        # old addresses can never match the old resident key.
        if slot[].fitted and slot[].resident and slot[].token != 0:
            if_entry_release(slot[].entry, slot[].token)
        _drop_fold(slot)  # an imported state has no training view (lane vdf-scope-trees4)
        slot[].fitted = False
        slot[].imported = True
        slot[].fit_rows = 0  # (lane w520-s4a) an imported model keeps no training rows
        slot[].weights = List[Float32]()
        slot[].token = 0
        slot[].token_ready = 0
        slot[].readout_ready = 0
        slot[].train = 0
        slot[].n_train = 0
        slot[].forest = IsolationForestMemberForest()
        slot[].loop[0] = -1  # an imported state reports no fit loop
        slot[].loop[1] = -1
    if block == MEMBER_BLOCK_SCALARS:
        var count = _words_in(call[].x, MEMBER_F64, "scalars")
        if count != 3 and count != 5:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + _NAME + " scalars block is three float64 words, or the five of its "
                + "export (the tree count and the fit's rows after them)")
        var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        slot[].forest.scalars = [w[unsafe_offset=0], w[unsafe_offset=1], w[unsafe_offset=2]]
        if count == 5 and w[unsafe_offset=4] >= 1.0:
            # (lane w695b) the fit's row count a model file holds (its fit_rows member): estimators_samples_ and
            # estimators_features_ are regenerated from the seed over these rows at their read (`_draws_export`), as
            # the fitted state regenerates them; the reset above left 0 (a state imported without it has neither)
            slot[].fit_rows = Int(w[unsafe_offset=4])
    elif block == _B_OFFSETS:
        slot[].forest.offsets = _copy_i32(call[].x, "offsets")
    elif block == _B_FEATURE:
        slot[].forest.feature = _copy_i32(call[].x, "feature")
    elif block == _B_THRESHOLD:
        var count = _words_in(call[].x, MEMBER_F32, "threshold")
        var words = List[Float32](length=count, fill=Float32(0))
        unsafe_memcpy(dest=words.unsafe_ptr(),
                      src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=call[].x.data), count=count)
        slot[].forest.threshold = words^
    elif block == _B_LEFT:
        slot[].forest.left = _copy_i32(call[].x, "left")
    elif block == _B_RIGHT:
        slot[].forest.right = _copy_i32(call[].x, "right")
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an " + _NAME + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var total = slot[].forest.count(1)
    if (len(slot[].forest.scalars) != 3 or slot[].forest.count(0) < 2 or total < 1
            or slot[].forest.count(2) != total or slot[].forest.count(3) != total
            or slot[].forest.count(4) != total):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + _NAME + " state needs its scalars and five forest blocks of matching lengths")
    var n_features = Int(slot[].forest.scalars[2])
    if n_features < 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + _NAME + " scalars block names no features")
    var entry = call[].route.entry
    var caps = if_entry_caps(entry)
    slot[].entry = entry
    slot[].resident = (caps & IF_CAP_RESIDENT) != 0
    slot[].wide = slot[].resident and (caps & IF_CAP_SCORES_F64) != 0
    slot[].offset = slot[].forest.scalars[0]
    slot[].max_samples = Int(slot[].forest.scalars[1])
    slot[].n_features = n_features
    slot[].fitted = True


def _new(call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    if (call[].param_count != 13 and call[].param_count != 14) or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an IsolationForest member takes thirteen parameters, or fourteen with warm_start")
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
    if w[unsafe_offset=0] != 0.0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown IsolationForest member kind")
    var r = IFRunRequest()
    r.n_estimators = Int(w[unsafe_offset=1])
    r.max_samples_mode = Int(w[unsafe_offset=2])
    r.max_samples_int = Int(w[unsafe_offset=3])
    r.max_samples_frac = w[unsafe_offset=4]
    r.max_depth = Int(w[unsafe_offset=5])
    r.max_features_mode = Int(w[unsafe_offset=6])
    r.max_features_int = Int(w[unsafe_offset=7])
    r.max_features_frac = w[unsafe_offset=8]
    r.bootstrap = w[unsafe_offset=9] != 0.0
    r.random_state = Int(w[unsafe_offset=10])
    r.contamination_auto = w[unsafe_offset=11] != 0.0
    r.contamination = w[unsafe_offset=12]
    if r.n_estimators < 1:
        raise Error("mojolearn IsolationForest: n_estimators must be at least 1, got " + String(r.n_estimators))
    call[].state = _mint(r, call[].param_count == 14 and w[unsafe_offset=13] != 0.0)


def _isolation_forest_member(operation: Int, address: Int) raises -> Int:
    var call = MutPointer[MemberCall, MutUntrackedOrigin](unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_FIT_LABELS | MEMBER_READS_SCORES_EXACT
        # MEMBER_BORROWS_FIT: a fitted (not imported) state refits from the
        # caller's training view after an eviction, or per call on an image
        # without the resident route, until MEMBER_EXPORT_OWN (`_own`).
        # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): every
        # process-wide state its operations reach has its own lock: the store (lock word), the image's resident
        # stores (isolation_forest/estimator.mojo IF_RESIDENT_STORE, iforest_host_impl.mojo IF_HOST_RESIDENT_STORE:
        # lock word, take / put, an entry worked on OUT of the store), the slot's token (`run_lock`, the acquire
        # load: concurrent scores of ONE state were already designed for), the arena cache (lock), the entry
        # tables (published once); the image's contexts are used under the device-work lock. IF_OP_CAPS answers
        # constant bits. So its C calls take no process lock.
        return _CAPS | MEMBER_BORROWS_FIT | _fold_caps(call) | MEMBER_GIL_FREE
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # One value per row on every published operation, with or without
        # a state (item 10): no width is chosen by the fit.
        call[].out_cols = 1
        call[].classes = 0
        # predict: int32 labels (1 / -1); decision and score_samples: float64, origin/main's public
        # dtype (parity-main G13; a float32 dst is still served: the image's own words).
        if call[].flags == MEMBER_OP_PREDICT:
            call[].out_dtype = MEMBER_I32
        elif call[].flags == MEMBER_OP_DECISION or call[].flags == MEMBER_OP_SCORE_SAMPLES:
            call[].out_dtype = MEMBER_F64
        return 0
    if operation == MEMBER_OP_FREE:
        _release_slot(call[].state)  # zeroes the word, then the resident forest, fold slot, compact forest go
        return 0
    # one lookup per member call (was: also four out-parameter words and an empty forest built per call for it)
    var slot = MutPointer[IsolationForestMemberSlot, MutUntrackedOrigin](unsafe_from_address=_STORE.lookup(call[].state))
    if call[].row_index.rows > 0 and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT
            or operation == MEMBER_OP_DECISION or operation == MEMBER_OP_SCORE_SAMPLES):
        _fold_op(slot, call, operation)
    elif operation == MEMBER_OP_FIT and call[].x.data < 0:
        _fit_handed(slot, call)
    elif operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_DECISION or operation == MEMBER_OP_SCORE_SAMPLES:
        _query(slot, call, operation)
    elif operation == MEMBER_OP_EXPORT and call[].block == MEMBER_BLOCK_NOTICES and (
            call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # FIT NOTICES by name (the warm start's UserWarning), as the forests' (never in the index walk)
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                  MEMBER_NOTICE_WORDS, MEMBER_F64)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_NAME, operation)
    return 0


def isolation_forest_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of IsolationForest (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = member_call_at(address)
        var handed = MemberHanded(call, operation, _NAME, True, True)
        var left = MemberHandedDst(call, operation)
        var word = 0
        try:
            if not left.open_codes(call):  # (lane w1132b: predict's -1 and 1 in an int32 slot)
                left.refuse(_NAME, operation == MEMBER_OP_PREDICT)
                left.open_slot(call)
            word = _isolation_forest_member(operation, address)
        finally:
            left.close(call)
            handed.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
