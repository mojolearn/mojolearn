# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DARTClassifier and DARTRegressor as MEMBERS (core/member_abi.mojo), family
17 (`MEMBER_FAMILY_DART`).

One entry, `dart_member_v2`, published by the x_trees images (the GPU
`_mojolearn_x_trees` and the host `_mojolearn_x_trees_host`, beside their DART
entry: `dart_member_publish_image`). It runs the estimator's EXISTING typed
DART RUN (bindings/trees_dart_rounds_run.mojo): `dart_starts` (the class
starts), `dart_round_plan`, `dart_rounds_run` (the whole round loop: the
x_trees DART session, the rf image's one-tree member fits), and the native
DART predict the estimator's own predict launches (XD_PREDICT, or the kept
device forest XD_FOREST_PREPARE / XD_FOREST_PREDICT where the image has
XD_CAP_RESIDENT), then the same glue steps (positive codes, transpose,
argmax, stack, softmax). No kernel is touched. Kind 0 is the classifier,
kind 1 the regressor.

Route slots: `route.entry` the x_trees DART entry (xd_ref), `route.second`
its glue entry (xt_ref), `route.third` the rf image's forest entry the
members fit in; `route.mode` / `route.vendor` the x_trees image's key.
The member reads no table: every entry comes from the route (a door resolves
them from the tables; the C route names them directly), and the fit hands
`route.second` to the round loop (lane cfix-c).

MEMBER_OP_NEW parameters (Float64 words; "int" words travel as the Float64
bit pattern of their Int64, std.memory.bitcast, so seeds stay exact):
  [0] kind: 0 classifier, 1 regressor
  [1] n_estimators, [2] the leaf-value node cap (2 * num_leaves - 1)
  [3] int: skip_drop's 53-bit threshold (`_dart_thr`), [4] uniform_drop 0/1,
  [5] xgboost_dart_mode 0/1, [6] max_drop, [7] drop_rate
  [8] learning_rate, [9] reg_lambda, [10] reg_alpha, [11] max_delta_step
  [12] 1: row bagging (subsample_freq > 0 and subsample < 1),
  [13] subsample_freq, [14] subsample, [15] int: bagging_seed
  [16] colsample_bytree, [17] int: feature_fraction_seed, [18] 1: that seed
      is invalid (a fit that samples columns refuses it, as the estimator)
  [19] int: random_state (the members' seed base), [20] int: drop_seed
  [21] the member criterion word, [22] its max_features form, [23] count,
  [24] fraction, [25] 1: the member reads the image's bin count
  [26] S, the member's parameter slot count (0 when n_estimators is 0);
      then S triples [27 + 3k] int reading, [28 + 3k] float reading,
      [29 + 3k] 1 when the slot has no reading (core/forest_member_run.mojo)
Views: X dense row-major host float32 (finite: the x_trees open tests it);
y host int32 class codes 0..classes-1 (classifier, `call.classes` >= 2) or
a float32 target column (regressor). Refused in words: sample weights (the
estimator's fit takes none), a row or column index, a device-home view, a
nonzero `fit_output`, a multi-column y, a weighted score.
Outputs: predict writes int32 class codes (classifier) or the raw values
(regressor: float64, the estimator's dtype, or float32); predict_proba
float64 rows x classes; decision float64 rows x 1 (regressor, binary) or
rows x classes (multiclass); score (classifier only) the accuracy.

Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), in index order:
  0..5 `MEMBER_BLOCK_FAMILY + 0..5` the members' arenas: offsets int32,
      colid int32, quesval float32, left_child int32, leaves float32, leaf
      values float32 (each 1 x words)
  6 `MEMBER_BLOCK_FAMILY + 6` float64 members x 11: each member's words
      (bindings/trees_dart_rounds_run.mojo DART_M_*)
  7 `MEMBER_BLOCK_FAMILY + 7` float64 1 x trees: the tree coefficients
  8 `MEMBER_BLOCK_FAMILY + 8` float64 1 x rounds: the tree weights
  9 `MEMBER_BLOCK_SCALARS` float64 [features, K, kind, classes, starts (K)]
  10 `DART_BLOCK_NODE_COUNTS` (`MEMBER_BLOCK_FAMILY + 9`) int32 1 x the colid
      arena's words, each node's training row count; only when held
An import needs the first ten (the counts optional); the last one carries
MEMBER_IMPORT_DONE.

The state is OWNED by its slot in a process-wide store of fixed chunks
(lock for mint, free and lookup only). The predict words (per-tree
addresses into the slot's arenas) and, on a resident image, the kept device
forest are built once: the words at the end of a fit or import, the device
forest at the first predict / predict_proba / decision / score of the state
(as the door), so a state only fitted and packed uploads nothing; both are
released at the next fit, import or free. SERIAL BY NATURE: the rounds (round t reads round
t-1's trees); the per-row work runs inside the images. Parallel: the class
code cast and the accuracy count split rows over the host workers.
"""
from std.sys.info import size_of
from std.memory import unsafe_memcpy, bitcast
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.entry_table import EntryRef, entry_ref_unresolved, entry_ref_gil_free
from ensemble.forest_fit_request import ForestFitArgs
from ensemble.forest_config_run import ForestConfig, forest_request
from gbdt.trees_dart_rounds_run import (
    DartWords, DartRounds, dart_starts, dart_round_plan, dart_round_admit, dart_rounds_run,
    DART_M_OFF_START, DART_M_NODE_START, DART_M_VAL_START, DART_M_VAL_N, DART_M_WORDS, DART_M_OFF_N,
)
from xtrees.trees_forest_run import ForestFit
from xtrees.dart_abi import (
    XD_CAP_RESIDENT, XD_CAP_SLOT_X, XD_CAP_FIT_SLOT_X, XD_ANSWER_RAW, XD_ANSWER_VALUES, XD_ANSWER_PROBA,
)
from core.member_fold_x import (
    MemberFoldX, member_fold_x_open, member_fold_x_close, member_fold_index, member_fold_take_f32,
    member_fold_take_view, member_fold_store_ready,
)
from xtrees.dart_calls import xd_caps, xd_predict, xd_forest_prepare, xd_forest_predict, xd_forest_release
from xtrees.glue_calls import xt_positive_codes, xt_transpose_f64, xt_argmax_rows, xt_softmax_rows, xt_stack_w64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.seam_metrics import seam_score_accuracy  # the library's one accuracy body
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION, MEMBER_OP_SCORE, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT,
    MEMBER_GIL_FREE, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_DECISION,
    MEMBER_CAN_SCORE, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_CLASSIFIER,
    MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MEMBER_HOME_DEVICE,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    member_publish, member_call_from_spans, member_unsupported,
)
from core.member_abi import MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_DST_PREDICT
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import member_call_at
from core.member_device_io import MemberHanded
# lane w1090d: a fit's X and y in slots, and its refusals of what is not finite
from core.member_predict_dst import MemberLeft
from core.member_abi import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_Y_FIT
from core.member_device_io import (
    MemberHandoff, member_handoff_finite, member_word_view, member_x_word, member_y_floats,
)
from core.admitted_refusals import admitted_entry_nonfinite
from core.host_finite_scan import host_all_finite_f32
from core.member_admit_words import member_value_error_finite
from core.member_families import MEMBER_FAMILY_DART
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.member_store import MemberStore
from std.atomic import Atomic, Ordering
from xtrees.trees_resident_counts import trees_resident_built, trees_resident_released
from xtrees.trees_resident_lru import (
    TreesLruVictim, trees_lru_image, trees_lru_register, trees_lru_use, trees_lru_unpin, trees_lru_drop,
    TREES_LRU_DART,
)

# V3 (wave 5 lane L3c): DartMemberSlot gained `snapshot_bytes`. V4 (wave 7b TREE-D D2): it gained `lent` (THE LENT
# TREES). V5 (wave 7b TREE-D D5): `lru_kept` / `lru_pins` / `lru_transient` (THE TREE RESIDENT BOUND).
# V6 (lane dedup-core, 2026-12-10): the store became core/member_store.mojo MemberStoreTable[DartMemberSlot]
# (generation / live moved from the slot to the store's cell); name and version (6, `_STORE`) moved together.
# V7 (2026-12-15): the slot gained `counts` (THE NODE COUNTS); name and version (7, `_STORE`) moved together. RUN
# OWED: re-record the slot layout (tools/ops/check_hand_numbers.py --record-slots).
comptime _STORE_NAME: StaticString = "MojolearnDartMemberStoreV7"
comptime _ESTIMATOR = "DART"
comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _HEAD = 27
comptime _BLOCKS = 10
#: THE NODE COUNTS (2026-12-15): each node's training row count, int32 1 x (the colid arena's words), aligned with
#: the colid arena (each member's nodes at its DART_M_NODE_START); by name, and in the index walk AFTER the scalars
#: when held (index 10: a walk written before they were kept ends at the scalars and loads as before). Read by
#: TreeExplainer made without background data (xtrees/explain_member.mojo `_dart_forest`).
comptime DART_BLOCK_NODE_COUNTS = MEMBER_BLOCK_FAMILY + 9
#: THE LENT TREES (wave 7b TREE-D D2; IMPORT). Before, a state held by the public estimator kept the fitted members'
#: six arenas while the estimator's per-tree arrays (`trees_[j]`'s `_offsets`, `_colid`, `_quesval`, `_left_child`
#: and `tree_values_[j]`) held the same words: the forest twice on the host for the model's life (the old door kept
#: the per-tree arrays only and read them by address through its flat per-tree words, `_dart_forest`).
#: DART_FLAG_LEND, on a FITTED state, block MEMBER_BLOCK_FAMILY, `call.x` MEMBER_I64 members x DART_LEND_WORDS:
#: per member the address and word count of its `_offsets`, `_colid`, `_quesval`, `_left_child` and leaf values
#: (int32, int32, float32, int32, float32: the arena dtypes), the words this state holds (each count checked
#: against the member words, and the node range against the arrays, as an import checks the arenas). The predict
#: words (`p_cols` .. `p_vals`) are re-pointed at those arrays, `p_sizes` checked equal, and the six arenas freed;
#: an EXPORT of an arena block is refused from then on (no caller exports a held public state: the fit PACK reads
#: the arenas before the lend). The caller lends only arrays its owner pins (each array itself, not only the
#: lists) for the state's whole life, before the state is published (no predict runs while the words move):
#: bindings/member_dart_boundary_door.mojo `_dart_keep`. A fit, an import or a free ends the lend
#: (`_clear`). Family-local flag; off (every older caller), nothing changes.
comptime DART_FLAG_LEND = 140737488355328   # 2^47
comptime DART_LEND_WORDS = 10
comptime _SEED_REFUSAL = ("random_state must be None or a nonnegative int (a RandomState object is refused:"
    + " draws come from the library's own counter-based generator)")

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _int_word(words: _F64P, index: Int) -> Int:
    return Int(bitcast[DType.int64](words[unsafe_offset=index]))


struct DartMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane dedup-core 2026-12-10)
    var classifier: Bool
    var words: DartWords
    var criterion: Int
    var form: Int
    var count: Int
    var fraction: Float64
    var bins_image: Bool
    var ints: List[Int]
    var floats: List[Float64]
    var bad: List[UInt8]
    var fitted: Bool
    var features: Int
    var k: Int
    var kind: Int
    var classes: Int
    # The fitted members (DartRounds' arenas, owned here) and the starts.
    var offsets: List[Int32]
    var colid: List[Int32]
    var quesval: List[Float32]
    var left: List[Int32]
    var leaves: List[Float32]
    var values: List[Float32]
    #: THE NODE COUNTS (DART_BLOCK_NODE_COUNTS): each node's training row count, aligned with `colid`; empty: none
    #: (a state imported from a walk written before they were kept). Not lent: the lend frees the six arenas only
    var counts: List[Int32]
    var members: List[Int]
    var coefs: List[Float64]
    var weights: List[Float64]
    var starts: List[Float64]
    # The predict words (`_dart_forest`'s flat arrays) and the kept forest.
    var p_cols: List[Int64]
    var p_ques: List[Int64]
    var p_lefts: List[Int64]
    var p_vals: List[Int64]
    var p_sizes: List[Int64]
    var p_coefs: List[Float64]
    # The export forms of the member words and the scalars (float64).
    var x_members: List[Float64]
    var x_scalars: List[Float64]
    var trees: Int
    var dart: EntryRef
    var glue: EntryRef
    var snapshot: Int
    # The kept forest's bytes as its image reported them (XD_FOREST_PREPARE's second made word), recorded in the
    # tree resident counts (xtrees/trees_resident_counts.mojo; wave 5 lane L3c); 0 with no kept forest.
    var snapshot_bytes: Int
    # The kept device forest is uploaded at the first predict of the fitted
    # state (lane fx-audit 27), as the door's `_dart_resident_predict`:
    # `prepared` (acquire / release) says it was decided, `prepare_lock`
    # serializes concurrent first predicts.
    var prepared: Int64
    var prepare_lock: Int64
    # THE LENT TREES (DART_FLAG_LEND): True once the predict words read the public per-tree arrays and the arenas
    # are freed.
    var lent: Bool
    # THE TREE RESIDENT BOUND (wave 7b TREE-D D5, xtrees/trees_resident_lru.mojo): the kept device forest is listed
    # in the process registry (`lru_kept`), pinned by the predicts running on it (`lru_pins`); `lru_transient` 1 when
    # it was not kept within the bound (released at its last unpin). The registry writes `snapshot`,
    # `snapshot_bytes`, `prepared` and `lru_transient` when it evicts it (under its lock, never while pinned).
    var lru_kept: Bool
    var lru_pins: Int64
    var lru_transient: Int64

    def __init__(out self):
        self.classifier = False
        self.words = DartWords(0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, False, 0, 1.0, 0, 1.0, 0, String(""),
            0, 0)
        self.criterion = -1
        self.form = 0
        self.count = 0
        self.fraction = 0.0
        self.bins_image = False
        self.ints = List[Int]()
        self.floats = List[Float64]()
        self.bad = List[UInt8]()
        self.fitted = False
        self.features = 0
        self.k = 0
        self.kind = 0
        self.classes = 0
        self.offsets = List[Int32]()
        self.colid = List[Int32]()
        self.quesval = List[Float32]()
        self.left = List[Int32]()
        self.leaves = List[Float32]()
        self.values = List[Float32]()
        self.counts = List[Int32]()
        self.members = List[Int]()
        self.coefs = List[Float64]()
        self.weights = List[Float64]()
        self.starts = List[Float64]()
        self.p_cols = List[Int64]()
        self.p_ques = List[Int64]()
        self.p_lefts = List[Int64]()
        self.p_vals = List[Int64]()
        self.p_sizes = List[Int64]()
        self.p_coefs = List[Float64]()
        self.x_members = List[Float64]()
        self.x_scalars = List[Float64]()
        self.trees = 0
        self.dart = entry_ref_unresolved()
        self.glue = entry_ref_unresolved()
        self.snapshot = 0
        self.snapshot_bytes = 0
        self.prepared = 0
        self.prepare_lock = 0
        self.lent = False
        self.lru_kept = False
        self.lru_pins = 0
        self.lru_transient = 0


# THE STORE (lane dedup-core, 2026-12-10, the tree pilot of the one member state store): core/member_store.mojo, the
# process this file carried as DartMemberStore / _slot_address and the store half of _mint / _lookup (same lock,
# same handle words, same refusals; FREE's cleared lists now freed after the unlock).
comptime _STORE = MemberStore[DartMemberSlot, _STORE_NAME, 7, "DART", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[DartMemberSlot, MutUntrackedOrigin]


def _clear(slot: _SlotPtr):
    slot[].fitted = False
    slot[].lent = False
    slot[].offsets = List[Int32]()
    slot[].colid = List[Int32]()
    slot[].quesval = List[Float32]()
    slot[].left = List[Int32]()
    slot[].leaves = List[Float32]()
    slot[].values = List[Float32]()
    slot[].counts = List[Int32]()
    slot[].members = List[Int]()
    slot[].coefs = List[Float64]()
    slot[].weights = List[Float64]()
    slot[].starts = List[Float64]()
    slot[].p_cols = List[Int64]()
    slot[].p_ques = List[Int64]()
    slot[].p_lefts = List[Int64]()
    slot[].p_vals = List[Int64]()
    slot[].p_sizes = List[Int64]()
    slot[].p_coefs = List[Float64]()
    slot[].x_members = List[Float64]()
    slot[].x_scalars = List[Float64]()
    slot[].trees = 0


def _mint(words: _F64P, count: Int) raises -> Int:
    if count < _HEAD:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a DART member takes at least " + String(_HEAD) + " words")
    var slots = Int(words[unsafe_offset=26])
    if count != _HEAD + 3 * slots or (slots != 0 and slots < 3):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a DART member takes " + String(_HEAD) + " words and three per member slot")
    if words[unsafe_offset=0] != 0.0 and words[unsafe_offset=0] != 1.0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown DART member kind")
    # the state is built here, outside the store's lock (a default state is cleared: no fitted arrays, no kept
    # forest, not listed in the resident bound), then minted (core/member_store.mojo)
    var state = DartMemberSlot()
    state.classifier = words[unsafe_offset=0] == 0.0
    state.words = DartWords(
        n_iters=Int(words[unsafe_offset=1]), node_cap=Int(words[unsafe_offset=2]), skip_thr=_int_word(words, 3), uniform=Int(words[unsafe_offset=4]),
        xgb=Int(words[unsafe_offset=5]), max_drop=Int(words[unsafe_offset=6]), drop_rate=words[unsafe_offset=7], lr=words[unsafe_offset=8], lam=words[unsafe_offset=9],
        l1=words[unsafe_offset=10], mds=words[unsafe_offset=11], bag=words[unsafe_offset=12] != 0.0, bag_freq=Int(words[unsafe_offset=13]), bag_frac=words[unsafe_offset=14],
        bag_seed=_int_word(words, 15), col_frac=words[unsafe_offset=16], col_seed=_int_word(words, 17),
        col_seed_refusal=String(_SEED_REFUSAL) if words[unsafe_offset=18] != 0.0 else String(""),
        seed=_int_word(words, 19), drop_seed=_int_word(words, 20))
    state.criterion = Int(words[unsafe_offset=21])
    state.form = Int(words[unsafe_offset=22])
    state.count = Int(words[unsafe_offset=23])
    state.fraction = words[unsafe_offset=24]
    state.bins_image = words[unsafe_offset=25] != 0.0
    state.ints = List[Int](length=slots, fill=0)
    state.floats = List[Float64](length=slots, fill=0.0)
    state.bad = List[UInt8](length=slots, fill=0)
    for k in range(slots):  # small-loop(slots): about twenty parameter slots, once per state
        state.ints[k] = _int_word(words, _HEAD + 3 * k)
        state.floats[k] = words[unsafe_offset=_HEAD + 3 * k + 1]
        state.bad[k] = UInt8(1) if words[unsafe_offset=_HEAD + 3 * k + 2] != 0.0 else UInt8(0)
    return _STORE.mint(state^)


def _release_snapshot(slot: _SlotPtr):
    """The kept device forest back to its image (non-raising); the next
    predict decides it again."""
    slot[].prepared = 0
    # THE TREE RESIDENT BOUND: a listed forest's handle comes back from the registry unless it evicted (and
    # released) it already; an unlisted one (its registration failed) is the slot's own, as before.
    var handle = slot[].snapshot
    if slot[].lru_kept:
        slot[].lru_kept = False
        try:
            handle = trees_lru_drop(Int(Pointer(to=slot[].snapshot)))
        except:
            handle = 0
    var bytes = slot[].snapshot_bytes
    slot[].snapshot = 0
    slot[].snapshot_bytes = 0
    slot[].lru_transient = 0
    if handle == 0:
        return
    trees_resident_released(bytes)
    try:
        _ = xd_forest_release(slot[].dart, handle)
    except:
        pass


def _release_victims(victims: List[TreesLruVictim]):
    """Kept forests the registry evicted (every one a DART forest of this image): released and counted, after the
    registry's lock (non-raising)."""
    for i in range(len(victims)):  # small-loop(victims: the evictions of one build, usually none)
        trees_resident_released(victims[i].bytes)
        try:
            _ = xd_forest_release(victims[i].key, victims[i].handle)
        except:
            pass


def _let_go(slot: _SlotPtr):
    """The end of one predict's pin on the kept forest (`_hold`)."""
    try:
        var victims = trees_lru_unpin(Int(Pointer(to=slot[].snapshot)), Int(Pointer(to=slot[].lru_pins)),
                                      Int(Pointer(to=slot[].lru_transient)))
        _release_victims(victims)
    except:
        pass


def _whole(call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a DART member reads whole host views (no row or column index)")


def _dense(view: MemberMatrix, dtype: Int, what: String) raises:
    if not view.dense_host(dtype):
        var words = String("float32") if dtype == MEMBER_F32 else (
            String("float64") if dtype == MEMBER_F64 else String("int32"))
        raise Error("TypeError: a DART member reads " + what + " as a dense host " + words + " view")


# ---- THE FOLD ROUTE (lane vdf-scope-trees2b, 2026-11-24): MEMBER_CAN_ROW_INDEX
# and MEMBER_CAN_SCOPE (core/member_fold_x.mojo, the pattern of
# glm/linear_member.mojo `_fold_op`). The caller hands the WHOLE host X, the
# fold's row numbers and, inside a `resident()` scope, the scope and X's pin.
# PREDICT / PREDICT_PROBA / DECISION / SCORE of a fitted state on an image
# whose device predict reads THE FOLD X WORD (XD_CAP_SLOT_X): X kept resident
# in the scope's x_prep cache (or a slot this call owns), the fold's rows taken
# ON THE DEVICE and copied by the predict into its own X buffer
# (xtrees/dart_device.mojo `dart_forest_predict`): the rows never visit the
# host. FIT (lane vdf-scope-trees4): the rounds fit each member tree in the rf
# image from the x_trees session's device X (ensemble/dart_member.mojo), and on
# an image with XD_CAP_FIT_SLOT_X the session open copies the fold slot into
# that X device to device (xtrees/dart_device.mojo `dart_open`): the fold's
# rows of X never visit the host. y is a column of the base taken through the
# index on the host (`member_fold_take_view`; the open uploads it). On an
# image without the bit the fold's rows of X are taken on the host
# (`member_fold_take_f32`, row chunks across the host's cores), as the
# caller's gather did. Same bytes either way (a byte copy of the same rows in
# the same order: no bit moves).


def _route_slot_x(call: MutPointer[MemberCall, MutUntrackedOrigin]) -> Bool:
    """Whether the route's DART image reads the fold word in its device
    predict and ships the x_prep family store (asked with the
    capabilities, once per member class at the caller's UNPACK)."""
    try:
        if (xd_caps(entry_ref_gil_free(call[].route.entry)) & XD_CAP_SLOT_X) == 0:
            return False
    except:
        return False
    return member_fold_store_ready(call)


def _fold_caps(call: MutPointer[MemberCall, MutUntrackedOrigin]) -> Int:
    var caps = 0
    try:
        caps = xd_caps(entry_ref_gil_free(call[].route.entry))
    except:
        return 0
    if (caps & XD_CAP_SLOT_X) == 0 or not member_fold_store_ready(call):
        return 0
    # a hand-off X too (lane w833): the same predict upload, `MemberHanded` in the ABI entry
    # and a hand-off dst (lane w1041): the predict's answer left in the slot, `MemberHandedDst` there
    # and a fit's X and y (lane w1090d): the session open and the class starts read their words, and a fitted state keeps
    # neither (`_fit`)
    var fits = MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT if (caps & XD_CAP_FIT_SLOT_X) != 0 else 0
    return MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT | fits


def _fold_take(view: MemberMatrix, fold: MemberFoldX, base_rows: Int, mut keep: List[UInt64],
               what: String) raises -> MemberMatrix:
    """The fold's rows of a dense host 4- or 8-byte view (y), into `keep`
    (held by the caller until the operation returned)."""
    if view.home == MEMBER_HOME_DEVICE or not view.dense_host(view.dtype):
        raise Error("TypeError: a DART member reads " + what + " as a dense host view")
    if view.rows != base_rows:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples")
    keep = List[UInt64](unsafe_uninit_length=max(fold.rows * view.cols, 1))
    member_fold_take_view(view, fold.index, fold.rows, Int(keep.unsafe_ptr()))
    return MemberMatrix(Int(keep.unsafe_ptr()), fold.rows, view.cols, view.dtype)


def _fold_op(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], operation: Int) raises:
    """FIT / PREDICT / PREDICT_PROBA / DECISION / SCORE over the rows
    `call.row_index` of the WHOLE host X (the fold route above). The call's
    views are restored before this returns or raises."""
    if call[].column_index.rows > 0:
        raise Error("TypeError: a DART member reads no column index")
    if call[].weights.rows > 0:
        raise Error("TypeError: a DART member reads no sample weights")
    var x = call[].x
    var y = call[].y
    var index = call[].row_index
    var fold = MemberFoldX()
    var device: Bool
    if operation == MEMBER_OP_FIT:
        var caps = 0
        try:
            caps = xd_caps(entry_ref_gil_free(call[].route.entry))
        except:
            caps = 0
        device = (caps & XD_CAP_FIT_SLOT_X) != 0 and member_fold_store_ready(call)
    else:
        device = slot[].fitted and _route_slot_x(call)
    var host_x = List[Float32]()
    var keep_y = List[UInt64]()
    var failure = String("")
    try:
        _dense(x, MEMBER_F32, "X")
        if device:
            member_fold_x_open(call, fold, _ESTIMATOR)
            call[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
        else:
            member_fold_index(call, fold, _ESTIMATOR)
            host_x = List[Float32](unsafe_uninit_length=max(fold.rows * fold.cols, 1))
            member_fold_take_f32(x.data, fold.index, fold.rows, fold.cols, Int(host_x.unsafe_ptr()))
            call[].x = MemberMatrix(Int(host_x.unsafe_ptr()), fold.rows, fold.cols)
        if (operation == MEMBER_OP_FIT or operation == MEMBER_OP_SCORE) and y.rows > 0:
            call[].y = _fold_take(y, fold, x.rows, keep_y, "y")
        call[].row_index = MemberMatrix()
        if operation == MEMBER_OP_FIT:
            _fit(slot, call)
        elif operation == MEMBER_OP_PREDICT:
            _predict(slot, call)
        elif operation == MEMBER_OP_PREDICT_PROBA:
            _decision(slot, call, True)
        elif operation == MEMBER_OP_DECISION:
            _decision(slot, call, False)
        else:
            _score(slot, call)
    except error:
        failure = String(error)
    call[].x = x
    call[].y = y
    call[].row_index = index
    try:
        member_fold_x_close(fold)
    except close_error:
        if failure.byte_length() == 0:
            failure = "RuntimeError: a DART member's fold slot was not freed: " + String(close_error)
    _ = host_x^
    _ = keep_y^
    if failure.byte_length() > 0:
        raise Error(failure)


def _cast_codes(src: Int, dst: Int, rows: Int):
    """int32 class codes to the float32 codes the DART fit reads
    (`codes.astype('<f4')`), split over the host workers."""
    var tasks = host_predict_task_count_work(rows, rows)
    var chunk = host_predict_chunk(rows, tasks)
    var source = _I32P(unsafe_from_address=src)
    var target = _F32P(unsafe_from_address=dst)

    def task(unit: Int) {imm source, imm target, imm chunk, imm rows}:
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            target[unsafe_offset=i] = Float32(source[unsafe_offset=i])

    host_parallelize(task, tasks)


def _narrow(src: Int, dst: Int, rows: Int):
    """float64 values to float32, split over the host workers."""
    var tasks = host_predict_task_count_work(rows, rows)
    var chunk = host_predict_chunk(rows, tasks)
    var source = _F64P(unsafe_from_address=src)
    var target = _F32P(unsafe_from_address=dst)

    def task(unit: Int) {imm source, imm target, imm chunk, imm rows}:
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            target[unsafe_offset=i] = Float32(source[unsafe_offset=i])

    host_parallelize(task, tasks)


def _prepare(slot: _SlotPtr, dart: EntryRef, glue: EntryRef) raises:
    """The predict words of the fitted members (`_dart_forest`: per tree the
    address of its colid / quesval / left_child from its first node, of its
    leaf values, its node count and its coefficient). Once per fit or
    import; the kept device forest waits for the first predict
    (`_ensure_snapshot`)."""
    slot[].dart = dart
    slot[].glue = glue
    slot[].x_members = List[Float64](length=len(slot[].members), fill=0.0)
    for w in range(len(slot[].members)):  # driver-loop: over the members' words (11 per tree), once per state
        slot[].x_members[w] = Float64(slot[].members[w])
    slot[].x_scalars = List[Float64](length=4 + len(slot[].starts), fill=0.0)
    slot[].x_scalars[0] = Float64(slot[].features)
    slot[].x_scalars[1] = Float64(slot[].k)
    slot[].x_scalars[2] = Float64(slot[].kind)
    slot[].x_scalars[3] = Float64(slot[].classes)
    for c in range(len(slot[].starts)):  # small-loop(K): the class starts
        slot[].x_scalars[4 + c] = slot[].starts[c]
    var members = len(slot[].members) // DART_M_WORDS
    var trees = min(members, len(slot[].coefs))
    slot[].trees = trees
    slot[].p_cols = List[Int64](length=max(trees, 1), fill=0)
    slot[].p_ques = List[Int64](length=max(trees, 1), fill=0)
    slot[].p_lefts = List[Int64](length=max(trees, 1), fill=0)
    slot[].p_vals = List[Int64](length=max(trees, 1), fill=0)
    slot[].p_sizes = List[Int64](length=max(trees, 1), fill=0)
    slot[].p_coefs = List[Float64](length=max(trees, 1), fill=0.0)
    var colid = Int(slot[].colid.unsafe_ptr())
    var quesval = Int(slot[].quesval.unsafe_ptr())
    var left = Int(slot[].left.unsafe_ptr())
    var values = Int(slot[].values.unsafe_ptr())
    for i in range(trees):  # driver-loop: over the fitted trees, once per fitted state
        var base = i * DART_M_WORDS
        var off = slot[].members[base + DART_M_OFF_START]
        var lo = Int(slot[].offsets[off])
        var node = slot[].members[base + DART_M_NODE_START] + lo
        slot[].p_cols[i] = Int64(colid + 4 * node)
        slot[].p_ques[i] = Int64(quesval + 4 * node)
        slot[].p_lefts[i] = Int64(left + 4 * node)
        slot[].p_vals[i] = Int64(values + 4 * slot[].members[base + DART_M_VAL_START])
        slot[].p_sizes[i] = Int64(Int(slot[].offsets[off + 1]) - lo)
        slot[].p_coefs[i] = slot[].coefs[i]
    # Called after `_release_snapshot`, the state owned by its fitting or
    # importing caller (no predict runs concurrently).
    slot[].prepared = 0


def _hold(slot: _SlotPtr) raises -> Bool:
    """On a resident image, the kept device forest of the fitted state, uploaded at its first predict (the door's
    `_dart_resident_predict`) and PINNED for this caller (True: it calls `_let_go` after its kernel); False: the
    image keeps none (the per-call walk; no lock, as its old route took none). THE TREE RESIDENT BOUND (wave 7b
    D5): one registry lock per predict on the kept route (the old table's find-and-pin); a forest evicted since is
    uploaded again here (the old table's re-upload at the next predict)."""
    var flag = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].prepared)))
    while True:  # driver-loop: a build retried only after an eviction raced this call (rare)
        if Atomic.load[ordering=Ordering.ACQUIRE](flag) != 0:
            if not slot[].lru_kept:
                return False
            if trees_lru_use(Int(Pointer(to=slot[].snapshot))):
                return True
            continue  # evicted since the flag was read (the registry set it to 0): build again
        var built = False
        var kept = False
        _ensure_snapshot(slot, built, kept)
        if built:
            return kept


def _ensure_snapshot(slot: _SlotPtr, mut built: Bool, mut kept: Bool) raises:
    """The build of `_hold`, once, under the slot's own lock word: `built` True when this call built it (then a
    kept forest is registered PINNED for this caller: `kept`)."""
    var flag = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].prepared)))
    var lock = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].prepare_lock)))
    shared_slot_lock(lock)
    try:
        if Atomic.load[ordering=Ordering.ACQUIRE](flag) == 0:
            built = True
            # THE KEPT WORD ON A REBUILD (w7 round 3 R3-TREE): `lru_kept` is written once with its final value,
            # never cleared first: a rebuild after an eviction runs while another predict may have read `prepared`
            # 1 before the eviction and is about to read `lru_kept` in `_hold` (a transient False sent it to the
            # per-call walk on a kept route).
            var keep = False
            if (xd_caps(slot[].dart) & XD_CAP_RESIDENT) != 0:
                var made: List[Int] = [0, 0]
                slot[].snapshot = xd_forest_prepare(slot[].dart, Int(slot[].p_cols.unsafe_ptr()),
                    Int(slot[].p_ques.unsafe_ptr()), Int(slot[].p_lefts.unsafe_ptr()), Int(slot[].p_vals.unsafe_ptr()),
                    Int(slot[].p_sizes.unsafe_ptr()), Int(slot[].p_coefs.unsafe_ptr()),
                    Int(slot[].starts.unsafe_ptr()), Int(made.unsafe_ptr()), slot[].features, slot[].k, slot[].trees)
                # `made` is named here, after the call that wrote it (its last use keeps it alive).
                if slot[].snapshot != 0:
                    # The tree resident counts (wave 5 lane L3c): the bytes the door kept it under (`made[1]`).
                    slot[].snapshot_bytes = made[1]
                    trees_resident_built(made[1])
                    # THE TREE RESIDENT BOUND: listed, pinned for this caller, within the old table's bound per
                    # image (the evicted DART forests of this image released here, after the registry's lock).
                    var victims = List[TreesLruVictim]()
                    try:
                        victims = trees_lru_register(trees_lru_image(TREES_LRU_DART, slot[].dart), slot[].dart, 0,
                            slot[].snapshot, slot[].snapshot_bytes, Int(Pointer(to=slot[].snapshot)),
                            Int(Pointer(to=slot[].snapshot_bytes)), Int(Pointer(to=slot[].prepared)),
                            Int(Pointer(to=slot[].lru_pins)), Int(Pointer(to=slot[].lru_transient)), True)
                    except error:
                        slot[].lru_kept = False  # unlisted: the slot's own forest (`_release_snapshot` releases it)
                        raise error^
                    keep = True
                    _release_victims(victims)
                _ = len(made)
            slot[].lru_kept = keep
            kept = keep
            Atomic.store[ordering=Ordering.RELEASE](flag, Int64(1))
    finally:
        shared_slot_unlock(lock)


def _class_name(slot: _SlotPtr) -> String:
    return String("DARTClassifier") if slot[].classifier else String("DARTRegressor")


def _nonfinite_y(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], error: Error) raises:
    """The starts' refusal of a host y that is not finite, as a y in a slot is refused before the fit
    (core/member_handed_y.mojo `handed_targets`; lane w1090d): the same words, and X's first where X is not finite either
    (X is read here on this refusal path alone). Any other error: returns."""
    if String(error) != "Input y contains NaN or infinity.":
        return
    var x = call[].x
    var finite: Bool
    if x.data < 0:
        finite = member_handoff_finite(call[].route, member_word_view(x.data, x.rows, x.cols))
    else:
        finite = host_all_finite_f32(_F32P(unsafe_from_address=x.data), x.rows * x.cols)
    raise Error(member_value_error_finite(_class_name(slot), "y" if finite else "X"))


def _fit(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    var rows = call[].x.rows
    var cols = call[].x.cols
    _whole(call)
    if call[].fit_output != 0:
        member_unsupported(_ESTIMATOR, call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: a DART fit takes no sample_weight")
    _dense(call[].x, MEMBER_F32, "X")
    if call[].y.cols != 1:
        raise Error("ValueError: a DART member fits one target column")
    if call[].y.rows != rows:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples")
    var classes = 0
    var K = 1
    var kind = 0
    if slot[].classifier:
        _dense(call[].y, MEMBER_I32, "y (class codes)")
        classes = call[].classes
        if classes < 2:
            raise Error("y must hold at least two classes")
        kind = 1 if classes == 2 else 2
        K = 1 if classes == 2 else classes
    else:
        _dense(call[].y, MEMBER_F32, "y")
    _release_snapshot(slot)
    _clear(slot)
    var dart = call[].route.entry
    var glue = call[].route.second
    # THE GIL RULE: the rf image's forest entry releases the GIL around a
    # member fit for its door; marked, it runs the fit bare
    # (ensemble/forest_entry.mojo). The x_trees DART and glue entries never
    # touch the GIL and are not marked.
    var forest = entry_ref_gil_free(call[].route.third)
    # The DART fit reads float32 targets / class codes; the cast lives until the run returns.
    var codes = List[Float32]()
    var codes_there = MemberLeft(MemberHandoff())
    var y_addr = call[].y.data
    if slot[].classifier and y_addr < 0:
        # (lane w1090d) codes in a slot: their float32 values in a second one, on the device
        codes_there = MemberLeft(member_y_floats(call[].route, call[].y))
        y_addr = member_x_word(codes_there.slot.view())
    elif slot[].classifier:
        codes = List[Float32](length=rows, fill=0.0)
        _cast_codes(call[].y.data, Int(codes.unsafe_ptr()), rows)
        y_addr = Int(codes.unsafe_ptr())
    var starts: List[Float64]
    try:
        starts = dart_starts(glue, y_addr, rows, K, kind)
    except error:
        _nonfinite_y(slot, call, error)
        raise error^
    dart_round_admit(dart, slot[].words.node_cap, rows)
    var request = ForestFitArgs(0, 0, List[Int](), List[Float64](), List[UInt8](), -1)
    var member_entry = dart
    if slot[].words.n_iters * K > 0:
        if len(slot[].ints) < 3:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a DART member with trees needs its member slots")
        var config = ForestConfig(False, slot[].ints.copy(), slot[].floats.copy(), slot[].bad.copy())
        config.criterion = slot[].criterion
        config.features.form = slot[].form
        config.features.count = slot[].count
        config.features.fraction = slot[].fraction
        config.bins_image = slot[].bins_image
        request = forest_request(config, forest, rows, cols, 0, 0, 0, ForestFit(False), False)
        member_entry = forest
    var plan = dart_round_plan(slot[].words, dart, glue, member_entry, call[].x.data, y_addr, starts.copy(),
        rows, cols, K, kind)
    var rounds: DartRounds
    try:
        rounds = dart_rounds_run(plan, request^)
    except error:
        if admitted_entry_nonfinite(String(error), "X"):  # the open's device test of X
            raise Error(member_value_error_finite(_class_name(slot), "X"))
        raise error^
    _ = len(codes)
    _ = codes_there^
    swap(slot[].offsets, rounds.offsets)
    swap(slot[].colid, rounds.colid)
    swap(slot[].quesval, rounds.quesval)
    swap(slot[].left, rounds.left)
    swap(slot[].leaves, rounds.leaves)
    swap(slot[].values, rounds.values)
    swap(slot[].counts, rounds.counts)
    swap(slot[].members, rounds.members)
    swap(slot[].coefs, rounds.coefs)
    swap(slot[].weights, rounds.weights)
    slot[].starts = starts^
    slot[].features = cols
    slot[].k = K
    slot[].kind = kind
    slot[].classes = classes
    _prepare(slot, dart, glue)
    slot[].fitted = True


def _require_fitted(slot: _SlotPtr) raises:
    if not slot[].fitted:
        raise Error("NotFittedError: This DART instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")


def _width(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    _whole(call)
    _dense(call[].x, MEMBER_F32, "X")
    if call[].x.cols != slot[].features:
        raise Error("ValueError: X has " + String(call[].x.cols) + " features, but DART is expecting "
            + String(slot[].features) + " features as input.")


def _raw(slot: _SlotPtr, x: MemberMatrix, dst: Int, answer: Int = XD_ANSWER_RAW) raises:
    """The class-major raw scores (K * rows float64 at `dst`): the kept
    forest or the per-call walk, as the estimator's `_dart_raw`. With another
    `answer` (XD_ANSWER_*, lane w1041) what is made of them, in the hand-off
    slot the negative `dst` names."""
    var n = x.rows
    if n == 0:
        return
    if _hold(slot):
        try:
            _ = xd_forest_predict(slot[].dart, slot[].snapshot, x.data, dst, n, x.cols, slot[].k, answer)
        finally:
            _let_go(slot)
        return
    _ = xd_predict(slot[].dart, x.data, dst, Int(slot[].p_cols.unsafe_ptr()), Int(slot[].p_ques.unsafe_ptr()),
        Int(slot[].p_lefts.unsafe_ptr()), Int(slot[].p_vals.unsafe_ptr()), Int(slot[].p_sizes.unsafe_ptr()),
        Int(slot[].p_coefs.unsafe_ptr()), Int(slot[].starts.unsafe_ptr()), n, x.cols, slot[].k, slot[].trees,
        answer)


def _codes(slot: _SlotPtr, x: MemberMatrix, dst: Int) raises:
    """A classifier's int32 class codes (the estimator's `dart_codes`)."""
    var n = x.rows
    var K = slot[].k
    var raw = List[Float64](length=max(K * n, 1), fill=0.0)
    _raw(slot, x, Int(raw.unsafe_ptr()))
    if n == 0:
        return
    if K == 1:
        _ = xt_positive_codes(slot[].glue, Int(raw.unsafe_ptr()), dst, n)
        _ = len(raw)
        return
    var acc = List[Float64](length=K * n, fill=0.0)
    _ = xt_transpose_f64(slot[].glue, Int(raw.unsafe_ptr()), Int(acc.unsafe_ptr()), K, n)
    _ = xt_argmax_rows(slot[].glue, Int(acc.unsafe_ptr()), dst, n, K)
    _ = len(raw)
    _ = len(acc)


def _predict(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    _require_fitted(slot)
    _width(slot, call)
    var rows = call[].x.rows
    if call[].dst.rows != rows or call[].dst.cols != 1:
        raise Error("ValueError: the prediction buffer holds one value per row of X")
    if call[].dst.data < 0:
        # a regressor's hand-off slot (lane w1041, `dart_member_v2`): the scores left on the device
        _raw(slot, call[].x, call[].dst.data, XD_ANSWER_VALUES)
        return
    if slot[].classifier:
        _dense(call[].dst, MEMBER_I32, "the prediction buffer (class codes)")
        _codes(slot, call[].x, call[].dst.data)
        return
    if call[].dst.dtype == MEMBER_F64:
        _dense(call[].dst, MEMBER_F64, "the prediction buffer")
        _raw(slot, call[].x, call[].dst.data)
        return
    _dense(call[].dst, MEMBER_F32, "the prediction buffer")
    var raw = List[Float64](length=max(rows, 1), fill=0.0)
    _raw(slot, call[].x, Int(raw.unsafe_ptr()))
    _narrow(Int(raw.unsafe_ptr()), call[].dst.data, rows)
    _ = len(raw)


def _decision(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], proba: Bool) raises:
    """decision_function (raw scores, rows x K row-major) or predict_proba
    (the estimator's stack + softmax), float64."""
    _require_fitted(slot)
    _width(slot, call)
    if proba and not slot[].classifier:
        member_unsupported(_ESTIMATOR, MEMBER_OP_PREDICT_PROBA)
    var rows = call[].x.rows
    var K = slot[].k
    var width = (2 if K == 1 else K) if proba else K
    var in_slot = call[].dst.data < 0  # a hand-off slot of float32 words (lane w1041)
    if not in_slot:
        _dense(call[].dst, MEMBER_F64, "the probability buffer" if proba else "the decision buffer")
    if call[].dst.rows != rows or call[].dst.cols != width:
        raise Error("ValueError: the output buffer holds " + String(width) + " values per row of X")
    if rows == 0:
        return
    if in_slot:
        _raw(slot, call[].x, call[].dst.data, XD_ANSWER_PROBA if proba else XD_ANSWER_VALUES)
        return
    if K == 1 and not proba:
        _raw(slot, call[].x, call[].dst.data)
        return
    var raw = List[Float64](length=K * rows, fill=0.0)
    _raw(slot, call[].x, Int(raw.unsafe_ptr()))
    if K == 1:
        var zero = List[Float64](length=rows, fill=0.0)
        var columns: List[Int] = [call[].dst.data, Int(zero.unsafe_ptr()), Int(raw.unsafe_ptr())]
        _ = xt_stack_w64(slot[].glue, columns, rows)
        _ = xt_softmax_rows(slot[].glue, call[].dst.data, rows, 2)
        _ = len(zero)
        _ = len(raw)
        return
    _ = xt_transpose_f64(slot[].glue, Int(raw.unsafe_ptr()), call[].dst.data, K, rows)
    _ = len(raw)
    if proba:
        _ = xt_softmax_rows(slot[].glue, call[].dst.data, rows, K)


def _score(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    """A classifier's accuracy; a regressor's score is the caller's metric."""
    _require_fitted(slot)
    if not slot[].classifier:
        member_unsupported(_ESTIMATOR, MEMBER_OP_SCORE)
    if call[].weights.rows > 0:
        raise Error("NotImplementedError: mojolearn: a weighted score of a DART member is not published; "
            + "the caller predicts and runs its own weighted metric")
    _width(slot, call)
    _dense(call[].y, MEMBER_I32, "y (class codes)")
    var rows = call[].x.rows
    if call[].y.rows != rows or call[].y.cols != 1:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples")
    var codes = List[Int32](length=max(rows, 1), fill=0)
    _codes(slot, call[].x, Int(codes.unsafe_ptr()))
    call[].value = seam_score_accuracy(call[].y.data, Int(codes.unsafe_ptr()), rows)
    _ = len(codes)  # read through its address above


def _block_count(slot: _SlotPtr) -> Int:
    """The index walk's length: the ten blocks, then the node counts when held (one length test)."""
    return _BLOCKS + 1 if len(slot[].counts) > 0 else _BLOCKS


def _block_of(slot: _SlotPtr, index: Int) raises -> Int:
    if index < 0 or index >= _block_count(slot):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this DART member has " + String(_block_count(slot)) + " fitted blocks")
    if index == _BLOCKS:
        return DART_BLOCK_NODE_COUNTS
    return MEMBER_BLOCK_SCALARS if index == 9 else MEMBER_BLOCK_FAMILY + index


def _export(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    """A view of one fitted block (the slot owns the words; valid until the
    state's next fit, import or free). Member words and the scalars are
    exported from their float64 forms (`_prepare`)."""
    _require_fitted(slot)
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        block = _block_of(slot, block)
    if slot[].lent and block >= MEMBER_BLOCK_FAMILY and block <= MEMBER_BLOCK_FAMILY + 5:
        # THE LENT TREES (module flag note): the arenas were freed; the words are the estimator's per-tree arrays.
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this DART state reads its trees from the estimator's per-tree arrays (lent); "
            + "its arena blocks are not held")
    if block == MEMBER_BLOCK_FAMILY:
        call[].dst = MemberMatrix(Int(slot[].offsets.unsafe_ptr()), 1, len(slot[].offsets), MEMBER_I32)
    elif block == MEMBER_BLOCK_FAMILY + 1:
        call[].dst = MemberMatrix(Int(slot[].colid.unsafe_ptr()), 1, len(slot[].colid), MEMBER_I32)
    elif block == MEMBER_BLOCK_FAMILY + 2:
        call[].dst = MemberMatrix(Int(slot[].quesval.unsafe_ptr()), 1, len(slot[].quesval), MEMBER_F32)
    elif block == MEMBER_BLOCK_FAMILY + 3:
        call[].dst = MemberMatrix(Int(slot[].left.unsafe_ptr()), 1, len(slot[].left), MEMBER_I32)
    elif block == MEMBER_BLOCK_FAMILY + 4:
        call[].dst = MemberMatrix(Int(slot[].leaves.unsafe_ptr()), 1, len(slot[].leaves), MEMBER_F32)
    elif block == MEMBER_BLOCK_FAMILY + 5:
        call[].dst = MemberMatrix(Int(slot[].values.unsafe_ptr()), 1, len(slot[].values), MEMBER_F32)
    elif block == MEMBER_BLOCK_FAMILY + 6:
        call[].dst = MemberMatrix(Int(slot[].x_members.unsafe_ptr()), len(slot[].x_members) // DART_M_WORDS,
            DART_M_WORDS, MEMBER_F64)
    elif block == MEMBER_BLOCK_FAMILY + 7:
        call[].dst = MemberMatrix(Int(slot[].coefs.unsafe_ptr()), 1, len(slot[].coefs), MEMBER_F64)
    elif block == MEMBER_BLOCK_FAMILY + 8:
        call[].dst = MemberMatrix(Int(slot[].weights.unsafe_ptr()), 1, len(slot[].weights), MEMBER_F64)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].x_scalars.unsafe_ptr()), 1, len(slot[].x_scalars), MEMBER_F64)
    elif block == DART_BLOCK_NODE_COUNTS:
        if len(slot[].counts) == 0:
            raise Error("AttributeError: this DART state holds no training node counts (imported from a state saved "
                + "before they were kept): fit the model again")
        call[].dst = MemberMatrix(Int(slot[].counts.unsafe_ptr()), 1, len(slot[].counts), MEMBER_I32)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a DART member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = _block_count(slot)


# An EMPTY block (no words: a state fitted with n_estimators=0 has no member words, coefficients or weights) is
# imported as empty without the dense test, which needs rows and an address (wave 5 audit A3b: such a model's
# public predict after a load or unpickle imports it, and the door predicted it from its starts).
def _copy_i32(view: MemberMatrix) raises -> List[Int32]:
    var count = view.rows * view.cols
    if count == 0:
        return List[Int32]()
    _dense(view, MEMBER_I32, "a fitted block")
    var words = List[Int32](length=count, fill=0)
    unsafe_memcpy(dest=words.unsafe_ptr(), src=_I32P(unsafe_from_address=view.data), count=count)
    return words^


def _copy_f32(view: MemberMatrix) raises -> List[Float32]:
    var count = view.rows * view.cols
    if count == 0:
        return List[Float32]()
    _dense(view, MEMBER_F32, "a fitted block")
    var words = List[Float32](length=count, fill=0.0)
    unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=view.data), count=count)
    return words^


def _copy_f64(view: MemberMatrix) raises -> List[Float64]:
    var count = view.rows * view.cols
    if count == 0:
        return List[Float64]()
    _dense(view, MEMBER_F64, "a fitted block")
    var words = List[Float64](length=count, fill=0.0)
    unsafe_memcpy(dest=words.unsafe_ptr(), src=_F64P(unsafe_from_address=view.data), count=count)
    return words^


def _lend(slot: _SlotPtr, view: MemberMatrix) raises:
    """DART_FLAG_LEND (module flag note): the fitted state's predict words read the public per-tree arrays at the
    addresses `view` lists, and the arenas are freed. Every row is checked before anything moves (a refused lend
    leaves the state as it was). Once per fit or hold miss: two walks of the members (a few words each)."""
    _require_fitted(slot)
    var members = len(slot[].members) // DART_M_WORDS
    if not view.dense_host(MEMBER_I64) or view.cols != DART_LEND_WORDS or view.rows != members:
        raise Error("mojolearn: internal error (please report it): a DART lend is " + String(DART_LEND_WORDS) + " int64 words for each of the "
            + String(members) + " members")
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=view.data)
    for i in range(members):  # driver-loop: over the fitted members (a few words each), once per lend
        var base = i * DART_M_WORDS
        var row = i * DART_LEND_WORDS
        var off = Int(w[unsafe_offset=row])
        var n_off = Int(w[unsafe_offset=row + 1])
        if (n_off != slot[].members[base + DART_M_OFF_N] or n_off < 2 or off == 0
                or Int(w[unsafe_offset=row + 9]) != slot[].members[base + DART_M_VAL_N]):
            raise Error("mojolearn: internal error (please report it): the lent arrays of DART member " + String(i) + " are not the state's")
        var lo = Int(_I32P(unsafe_from_address=off)[unsafe_offset=0])
        var hi = Int(_I32P(unsafe_from_address=off)[unsafe_offset=1])
        # The node range inside each of the tree's own three node arrays (the walk reads nodes lo .. hi of each).
        if (lo < 0 or hi < lo or hi > Int(w[unsafe_offset=row + 3]) or hi > Int(w[unsafe_offset=row + 5]) or hi > Int(w[unsafe_offset=row + 7])
                or (i < slot[].trees and Int64(hi - lo) != slot[].p_sizes[i])):
            raise Error("mojolearn: internal error (please report it): the lent arrays of DART member " + String(i) + " are not the state's")
    for i in range(slot[].trees):  # driver-loop: over the predicted trees (one address per array), once per lend
        var row = i * DART_LEND_WORDS
        var lo = Int(_I32P(unsafe_from_address=Int(w[unsafe_offset=row]))[unsafe_offset=0])
        slot[].p_cols[i] = w[unsafe_offset=row + 2] + Int64(4 * lo)
        slot[].p_ques[i] = w[unsafe_offset=row + 4] + Int64(4 * lo)
        slot[].p_lefts[i] = w[unsafe_offset=row + 6] + Int64(4 * lo)
        slot[].p_vals[i] = w[unsafe_offset=row + 8]
    slot[].offsets = List[Int32]()
    slot[].colid = List[Int32]()
    slot[].quesval = List[Float32]()
    slot[].left = List[Int32]()
    slot[].leaves = List[Float32]()
    slot[].values = List[Float32]()
    slot[].lent = True


def _import(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE checks the members'
    words against the arenas, prepares the predict words and marks the
    state fitted. DART_FLAG_LEND: THE LENT TREES (module flag note), on the
    fitted state."""
    var block = call[].block
    if (call[].flags & DART_FLAG_LEND) != 0:
        if block != MEMBER_BLOCK_FAMILY:
            raise Error("mojolearn: internal error (please report it): a DART member lends only its trees, as one block")
        _lend(slot, call[].x)
        return
    if slot[].fitted:
        _release_snapshot(slot)
        _clear(slot)
    if block == MEMBER_BLOCK_FAMILY:
        slot[].offsets = _copy_i32(call[].x)
    elif block == MEMBER_BLOCK_FAMILY + 1:
        slot[].colid = _copy_i32(call[].x)
    elif block == MEMBER_BLOCK_FAMILY + 2:
        slot[].quesval = _copy_f32(call[].x)
    elif block == MEMBER_BLOCK_FAMILY + 3:
        slot[].left = _copy_i32(call[].x)
    elif block == MEMBER_BLOCK_FAMILY + 4:
        slot[].leaves = _copy_f32(call[].x)
    elif block == MEMBER_BLOCK_FAMILY + 5:
        slot[].values = _copy_f32(call[].x)
    elif block == MEMBER_BLOCK_FAMILY + 6:
        if call[].x.cols != DART_M_WORDS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the DART member words block has " + String(DART_M_WORDS) + " words per member")
        var words = _copy_f64(call[].x)
        slot[].members = List[Int](length=len(words), fill=0)
        for w in range(len(words)):  # driver-loop: over the members' words (11 per tree), once per import
            slot[].members[w] = Int(words[w])
    elif block == MEMBER_BLOCK_FAMILY + 7:
        slot[].coefs = _copy_f64(call[].x)
    elif block == MEMBER_BLOCK_FAMILY + 8:
        slot[].weights = _copy_f64(call[].x)
    elif block == MEMBER_BLOCK_SCALARS:
        var scalars = _copy_f64(call[].x)
        if len(scalars) < 5 or len(scalars) != 4 + Int(scalars[1]):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the DART scalars block is [features, K, kind, classes, starts (K)]")
        slot[].features = Int(scalars[0])
        slot[].k = Int(scalars[1])
        slot[].kind = Int(scalars[2])
        slot[].classes = Int(scalars[3])
        slot[].starts = List[Float64](length=slot[].k, fill=0.0)
        for c in range(slot[].k):  # small-loop(K): the class starts
            slot[].starts[c] = scalars[4 + c]
    elif block == DART_BLOCK_NODE_COUNTS:
        # THE NODE COUNTS (the walk's last block when held; optional: a walk without it loads with none)
        slot[].counts = _copy_i32(call[].x)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a DART member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].counts) > 0 and len(slot[].counts) != len(slot[].colid):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the DART node counts block holds " + String(len(slot[].counts))
            + " values for a node arena of " + String(len(slot[].colid)))
    var members = len(slot[].members) // DART_M_WORDS
    if slot[].features < 1 or slot[].k < 1 or len(slot[].starts) != slot[].k:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted DART state needs its ten blocks")
    if slot[].classifier != (slot[].kind != 0):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the DART state's kind differs from the member's")
    for i in range(members):  # driver-loop: over the imported trees (bounds of each, once per import)
        var base = i * DART_M_WORDS
        var off = slot[].members[base + DART_M_OFF_START]
        if off < 0 or off + 1 >= len(slot[].offsets):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a DART member's offsets lie outside the offsets block")
        var lo = Int(slot[].offsets[off])
        var hi = Int(slot[].offsets[off + 1])
        var node = slot[].members[base + DART_M_NODE_START]
        var value = slot[].members[base + DART_M_VAL_START]
        if (lo < 0 or hi < lo or node < 0 or node + hi > len(slot[].colid) or node + hi > len(slot[].quesval)
                or node + hi > len(slot[].left) or value < 0
                or value + slot[].members[base + DART_M_VAL_N] > len(slot[].values)):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a DART member's nodes lie outside the arenas")
    _prepare(slot, call[].route.entry, call[].route.second)
    slot[].fitted = True


def _capabilities(classifier: Bool) -> Int:
    """No `MEMBER_CAN_TEST_ROWS`: the fit tests X at the x_trees open
    (xtrees/dart_host.mojo:125, xtrees/dart_device.mojo:429) and y at
    `dart_starts`, but the predict ops (XD_PREDICT, XD_FOREST_PREDICT) do
    not test X, and a fit of zero trees opens no session. No sample weight:
    the estimator's fit takes none."""
    # MEMBER_GIL_FREE (THE GIL RULE): both kinds traced (fx-gil-RESULT.md,
    # "DART: HAS the bit"): the x_trees entries never touch the GIL, the
    # member trees' forest entry is marked, and the session, kept-forest and
    # member-store registries each have their own lock word.
    # MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE (lane vdf-scope-trees2b): on a
    # route whose device predict reads THE FOLD X WORD (`_fold_caps`, added
    # by `_member`: the route is the call's); `_fold_op`.
    var mask = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_DECISION | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
                | MEMBER_GIL_FREE)
    if classifier:
        mask |= MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_SCORE | MEMBER_CAN_CLASSIFIER
    return mask


def _member(operation: Int, address: Int) raises -> Int:
    var call = MutPointer[MemberCall, MutUntrackedOrigin](unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        if call[].state == 0:
            return _capabilities(True) | _fold_caps(call)
        return _capabilities(_SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))[].classifier) | _fold_caps(call)
    if operation == MEMBER_OP_NEW:
        if not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a DART member needs its parameter words")
        call[].state = _mint(_F64P(unsafe_from_address=call[].params), call[].param_count)
        return 0
    if operation == MEMBER_OP_FREE:
        var held = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        _release_snapshot(held)
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # With a state the state answers; with none, the kind word of the NEW
        # parameters (word 0) and the caller's `call.classes` (item 10).
        var classes = call[].classes
        var classifier: Bool
        if call[].state != 0:
            var known = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
            classifier = known[].classifier
            if known[].fitted or known[].classes > 0:
                classes = known[].classes
        else:
            if not call[].params or call[].param_count < 1:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a DART member answers OUTPUTS without a state from its parameter words")
            classifier = _F64P(unsafe_from_address=call[].params)[unsafe_offset=0] == 0.0
        call[].classes = classes
        var multi = classifier and classes > 2
        if call[].flags == MEMBER_OP_PREDICT_PROBA:
            call[].out_cols = classes
            if classifier:
                call[].out_dtype = MEMBER_F64
        elif call[].flags == MEMBER_OP_DECISION:
            call[].out_cols = classes if multi else 1
            call[].out_dtype = MEMBER_F64
        else:
            call[].out_cols = 1
            # predict: int32 codes; a regressor writes float64 or float32 (`_predict`): float64 is said, the dtype it
            # computes in and LightGBM's predict answers (schema dart.json "F64[n]"; written straight from `_raw`, no
            # narrowing copy). A caller's float32 buffer is still narrowed into
            if call[].flags == MEMBER_OP_PREDICT:
                call[].out_dtype = MEMBER_I32 if classifier else MEMBER_F64
        return 0
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    if call[].row_index.rows > 0 and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT
            or operation == MEMBER_OP_PREDICT_PROBA or operation == MEMBER_OP_DECISION
            or operation == MEMBER_OP_SCORE):
        _fold_op(slot, call, operation)
    elif operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _predict(slot, call)
    elif operation == MEMBER_OP_PREDICT_PROBA:
        _decision(slot, call, True)
    elif operation == MEMBER_OP_DECISION:
        _decision(slot, call, False)
    elif operation == MEMBER_OP_SCORE:
        _score(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_ESTIMATOR, operation)
    return 0


def dart_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of DARTClassifier and DARTRegressor (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = member_call_at(address)
        var handed = MemberHanded(call, operation, "DART", False, True)
        var left = MemberHandedDst(call, operation)
        var word = 0
        try:
            if left.given:
                left.refuse("DARTClassifier", operation == MEMBER_OP_PREDICT and _STORE.state(call[].state)[].classifier)
                left.open_slot(call)
            word = _member(operation, address)
        finally:
            left.close(call)
            handed.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def dart_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """Publish this image's Dart member entry."""
    member_publish[MEMBER_FAMILY_DART](mode, vendor, publisher, dart_member_v2)


def dart_member_publish_image(vendor_word: Int) raises:
    """The one publication line of an x_trees image's module initialization,
    after its DART entry: the image's tier and the vendor word of its glue
    table key (`x_trees_glue_vendor`; -1 publishes nothing, as the DART
    entry)."""
    if vendor_word < 0:
        return
    dart_member_publish(Int(GLOBAL_NUMERIC_MODE), vendor_word, _STORE.store_address())
