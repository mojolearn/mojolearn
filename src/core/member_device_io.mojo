# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DEVICE HAND-OFF's one helper (lane w29-device-io, 2026-12-12; the form and its lifetime rule are the module note
of core/member_abi.mojo, "THE DEVICE HAND-OFF").

Every carrier that chains members (the Pipeline and union kinds, RFE's refits, Stacking's meta-features, a search's
per-fold transforms) and every member family that reads or writes a hand-off view uses these, never a copy of its own:

  member_device_x(mask, op) / member_device_dst(mask, op)
                       may this kind (its kind-exact, route-exact capability mask) be handed X / dst of `op` as a
                       hand-off view? One mask test.
  member_handoff_new(route, rows, cols)
                       a fresh slot of the x_prep store of `route`'s image, rows x cols float32 words, no upload: the
                       caller owns it (`MemberHandoff`) until `member_handoff_free`.
  member_handoff_put(route, address, rows, cols)
                       a fresh slot holding the host rows at `address` (THE FALLBACK: a host block handed to a device
                       step; counted, RUC_HANDOFF).
  member_handoff_read(block, address)
                       the slot's words into host memory (THE FALLBACK: a device block handed to a host step; counted).
  member_x_word(view)  the X (or dst) address word an entry reads: `fold_x_word(slot)` for a hand-off view, the host
                       address otherwise (core/fold_x_word.mojo; the entry's upload `fold_x_fill` and its download
                       `fold_x_emit` read it, core/fold_x_device.mojo).
  member_handoff_route(route)
                       whether `route` is a device route whose image ships the x_prep store (a carrier asks it once per
                       public call; on the host column no hand-off is ever made).

A carrier's rule per hand-off between a producer step P (its output) and a consumer step C (its input): the block is
a slot when P may write that operation's dst on the device and C may read that operation's X on the device; else it
is a host block, and a step whose input or output is a host block on a device route is a HOST STEP, which the carrier
names (a Pipeline: one MEMBER_NOTICE_HOST_STEP fit notice per step and operation, core/member_notices.mojo).

No numerics: words are copied, never converted (a slot holds the bytes a host block would hold), so no bit moves.
Cost: per hand-off one slot create and one free (two store calls), per public call one route question; nothing per row
in the carrier. Serial by nature: each call is one store operation on one context.
"""
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_HOME_HANDOFF, MEMBER_X_UNTESTED,
    MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION, MEMBER_OP_SCORE,
    MEMBER_OP_SCORE_SAMPLES, MEMBER_OP_TRANSFORM,
    MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_X_TRANSFORM, MEMBER_DEVICE_DST_TRANSFORM,
    MEMBER_DEVICE_DST_PREDICT, MEMBER_SLOT_UNMADE, MEMBER_SPLITS_GIVEN, MEMBER_DEVICE_X_STEP, MEMBER_OP_PARTIAL_FIT,
)
from core.member_dtypes import member_dtype_bytes  # lane w1132b: an answer of any element type
from core.member_dtypes import MEMBER_C64  # lane w1178: `MemberLent`, a complex field
from core.device_route import DeviceRoute, DEVICE_CPU
from core.entry_table import EntryRef, entry_ref_unresolved
from core.store_entry_table import xp_store_ref
from core.prep_entry_table import xp_transport_call
from std.memory import bitcast
from core.transport_abi import (
    XP_DEV_CREATE, XP_DEV_PUT, XP_DEV_READ, XP_DEV_FREE, XP_DEV_WRITE, XP_DEV_FINITE, XP_DEV_COLUMNS, XP_DEV_TAKE_ROWS,
)
# (lane w1371) the operations whose numbers are leaves, each imported by the wrappers of its topic alone once this file's
# wrappers stand in their topic files (core/io/; tools/ops/abi_split_apply.py carries these lines there)
from core.xp_dev_inspection import (
    XP_DEV_SHUFFLES, XP_DEV_REPLACED, XP_DEV_AVERAGES, XP_DEV_TREE_WALK, XP_DEV_SORTED, XP_DEV_READ_PART,
)
from core.xp_dev_codes import (
    XP_DEV_CATEGORY_CODES, XP_DEV_CLASS_ROWS, XP_DEV_LABEL_CODES, XP_DEV_INTS_F32, XP_DEV_CODES_MAPPED, XP_DEV_LABELS,
)
from core.xp_dev_tests import XP_DEV_MARKS, XP_DEV_INFINITE
from core.xp_dev_tests import XP_DEV_FINITE_WIDE, XP_DEV_BELOW  # lane w1132c: a slot of float64 words, a column compared
from core.xp_dev_lent import XP_DEV_LENT
from core.xp_dev_sparse import XP_DEV_ENTRIES
from core.xp_dev_fit_words import XP_DEV_WEIGHT_MARKS, XP_DEV_CLASS_COUNTS, XP_DEV_CLASS_WEIGHT_ROWS
from core.xp_dev_block import XP_DEV_BLOCK, BLOCK_PART_SLOT, BLOCK_PART_HOST, BLOCK_PART_INTS, BLOCK_PART_ZEROS
from core.xp_dev_answer import XP_DEV_ANSWER, XP_DEV_ANSWERED
from core.xp_dev_placed import XP_DEV_WIDENED
from core.xp_dev_steps import XP_DEV_STEPS_FILLED  # lane w1150: a label a step, its padded steps a valid one
from core.xp_dev_votes import XP_DEV_VOTED, SLOT_VOTE_WIDE, SLOT_VOTE_ROUNDED, SLOT_VOTE_LARGEST
from core.fold_x_word import fold_x_is_wide, fold_x_slot, fold_x_wide_word, fold_x_word
# THE HAND-OFF COUNTS (RUC_HANDOFF crossings, RUC_HANDOFF_SLOTS slots made): counted in every build, the shipped units
# included (one slot lookup and one atomic add per note; a note is once per hand-off, never per row), so
# checks/native_tests/w25_pipeline.mojo asserts "no host crossing between device steps" in the unit front too.
from core.resident_upload_count import handoff_crossing_note, handoff_slot_note
from core.result_array import ResultArray, result_device_field  # lane w1132: `MemberAnswer`


@always_inline
def member_device_x_bit(operation: Int) -> Int:
    """The capability bit that lets a kind be handed `operation`'s X as a hand-off view (0: no such form)."""
    if operation == MEMBER_OP_TRANSFORM:
        return MEMBER_DEVICE_X_TRANSFORM
    if operation == MEMBER_OP_FIT:
        return MEMBER_DEVICE_X_FIT
    if operation == MEMBER_OP_PARTIAL_FIT:
        return MEMBER_DEVICE_X_STEP
    if (operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA or operation == MEMBER_OP_DECISION
            or operation == MEMBER_OP_SCORE or operation == MEMBER_OP_SCORE_SAMPLES):
        return MEMBER_DEVICE_X_PREDICT
    return 0


@always_inline
def member_device_dst_bit(operation: Int) -> Int:
    """The capability bit that lets a kind be handed `operation`'s dst as a hand-off view (0: no such form)."""
    if operation == MEMBER_OP_TRANSFORM:
        return MEMBER_DEVICE_DST_TRANSFORM
    if (operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA or operation == MEMBER_OP_DECISION
            or operation == MEMBER_OP_SCORE_SAMPLES):  # (score_samples' float32 values too: lane w1132c)
        return MEMBER_DEVICE_DST_PREDICT
    return 0


@always_inline
def member_device_x(mask: Int, operation: Int) -> Bool:
    """May a kind with this kind-exact mask be handed `operation`'s X as a hand-off view? (audit w1042a: a FIT too, by its
    own bit alone. A kind that keeps its fit's rows answers MEMBER_DEVICE_X_FIT only where a fit given a slot copies what
    it keeps into a slot of its own, so nothing of it reads the carrier's slot after the fit: THE LIFETIME RULE,
    core/member_abi.mojo. Before: such a kind, a KernelPCA say, was handed a host block, which it borrows.)"""
    var bit = member_device_x_bit(operation)
    return bit != 0 and (mask & bit) != 0


@always_inline
def member_device_dst(mask: Int, operation: Int) -> Bool:
    """May a kind with this kind-exact mask be handed `operation`'s dst as a hand-off view?"""
    var bit = member_device_dst_bit(operation)
    return bit != 0 and (mask & bit) != 0


@always_inline
def member_x_word(view: MemberMatrix) -> Int:
    """The address word an entry reads for `view` (module note): THE FOLD X WORD of a hand-off slot, else the host
    address. (Lane w1132c) A slot of float64 words, its view of MEMBER_F64, by a word of its own (`fold_x_wide_word`)."""
    if view.home != MEMBER_HOME_HANDOFF:
        return view.data
    return fold_x_wide_word(view.data) if (view.dtype & 255) == MEMBER_F64 else fold_x_word(view.data)


@always_inline
def member_word_view(word: Int, rows: Int, cols: Int) -> MemberMatrix:
    """`member_x_word` turned back: the float32 rows at the address word `word`, a hand-off view when it names a slot. A
    meta-estimator that was handed a slot hands it to its members so (lane w833; ensemble/ensemble_member.mojo)."""
    var view = MemberMatrix(word, rows, cols)
    if word < 0:
        view.data = fold_x_slot(word)
        view.home = MEMBER_HOME_HANDOFF
        if fold_x_is_wide(word):
            view.dtype = MEMBER_F64
    return view


@always_inline
def member_is_handoff(view: MemberMatrix) -> Bool:
    return view.home == MEMBER_HOME_HANDOFF


struct MemberHandoffSaved(ImplicitlyCopyable, Movable):
    """What `member_handoff_enter` changed on a call: the caller's X view and flags, and (lane w1090) a fit's y view where
    that was a slot too, and (lane w1090c) its sample weights' view, put back by `restore`."""
    var x: MemberMatrix
    var flags: Int
    var y: MemberMatrix
    var y_there: Bool
    var weights: MemberMatrix
    var w_there: Bool

    def __init__(out self, x: MemberMatrix, flags: Int):
        self.x = x
        self.flags = flags
        self.y = MemberMatrix()
        self.y_there = False
        self.weights = MemberMatrix()
        self.w_there = False

    def restore(self, call: MutPointer[MemberCall, MutUntrackedOrigin]):
        call[].x = self.x
        call[].flags = self.flags
        if self.y_there:
            call[].y = self.y
        if self.w_there:
            call[].weights = self.weights


def member_handoff_enter(call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String,
                         entry_tests: Bool = False) raises -> MemberHandoffSaved:
    """THE DEVICE HAND-OFF's X for a member whose entries read THE FOLD X WORD (the families whose `_fold_op` hands
    their plain operation `MemberMatrix(fold.word(), rows, cols)`): `call.x`, a whole float32 hand-off view, becomes
    that word's view. A deferred finite test (MEMBER_X_UNTESTED) is made here ON THE DEVICE (XP_DEV_FINITE: one
    status word home) and refused in the entry wording the caller maps ("X contains NaN or infinity"), so no member
    scans a hand-off X on the host; the flag is then cleared for the member's operation. The member restores the
    returned words after its operation (returned or raised: `MemberHandoffSaved.restore`). The rows never visit the
    host: the entry's upload copies the slot device to device (`fold_x_fill`). `entry_tests`: the kind's entries
    test the words they upload themselves (MEMBER_CAN_TEST_ROWS, on the device): no second test here and the flags
    are left as the caller gave them (the kind reads them as for a fold word). THE ONE PLACE a fit's y in a slot is read
    (lane w1090; MEMBER_DEVICE_Y_FIT): its view becomes the slot's word too, of its own dtype, restored with X's. One
    compare for a host y. A fit's sample weights in a slot the same way (lane w1090c; MEMBER_DEVICE_W_FIT): one compare
    for host weights."""
    var x = call[].x
    var saved = MemberHandoffSaved(x, call[].flags)
    if x.home != MEMBER_HOME_HANDOFF:  # (lane w1132c) a fit of a y alone: a series, durations (`MemberHanded`)
        saved.y = call[].y
        saved.y_there = True
        call[].y = MemberMatrix(member_x_word(saved.y), saved.y.rows, saved.y.cols, saved.y.dtype)
        return saved
    # (a fit's splits travel in the column index: MEMBER_SPLITS_GIVEN, index lists on the host, and no index of X)
    var indexed = call[].column_index.rows > 0 and (call[].flags & MEMBER_SPLITS_GIVEN) == 0
    if call[].row_index.rows > 0 or indexed:
        raise Error("TypeError: a " + estimator + " member reads a hand-off X whole (no row or column index)")
    if (x.dtype != MEMBER_F32 and x.dtype != MEMBER_F64) or x.stride != x.cols or x.offset != 0 or x.rows <= 0:
        raise Error("TypeError: a " + estimator + " member reads a hand-off X as float32 rows")
    if not entry_tests and (call[].flags & MEMBER_X_UNTESTED) != 0:
        if not member_handoff_finite(call[].route, x):
            raise Error("ValueError: mojolearn: X contains NaN or infinity (" + estimator + " member)")
        call[].flags = call[].flags & ~MEMBER_X_UNTESTED
    call[].x = MemberMatrix(member_x_word(x), x.rows, x.cols, x.dtype)  # (float64 to a kind that reads X as given alone)
    call[].x.steps = x.steps  # (audit w1108a: a recurrent network's rows x steps x features)
    if call[].y.home == MEMBER_HOME_HANDOFF:
        saved.y = call[].y
        saved.y_there = True
        call[].y = MemberMatrix(member_x_word(saved.y), saved.y.rows, saved.y.cols, saved.y.dtype)
    if call[].weights.home == MEMBER_HOME_HANDOFF:
        saved.weights = call[].weights
        saved.w_there = True
        call[].weights = MemberMatrix(member_x_word(saved.weights), saved.weights.rows, saved.weights.cols, MEMBER_F32)
    return saved


def member_w_home(call: MutPointer[MemberCall, MutUntrackedOrigin], mut held: List[Float32]) raises:
    """`member_y_home` of a fit's sample weights (lane w1090c): the weights `member_handoff_enter` left as a slot's word,
    brought home into `held` for a setting whose fit reads them on the host; counted. One compare for host weights."""
    var w = call[].weights
    if w.data >= 0:
        return
    held = member_handoff_home(call[].route, member_word_view(w.data, w.rows, w.cols))
    call[].weights = MemberMatrix(member_words_view(held, w.rows, w.cols).data, w.rows, w.cols, MEMBER_F32)


@always_inline
def member_slot_of(view: MemberMatrix) -> Int:
    """The slot a y or a weights view names: its hand-off view's, or its word's (`member_handoff_enter` made it one)."""
    return view.data if view.home == MEMBER_HOME_HANDOFF else fold_x_slot(view.data)


def member_handoff_weight_marks(route: DeviceRoute, weights: MemberMatrix) raises -> Int:
    """What a fit's sample weights in a slot hold, tested on the device in one pass (XP_DEV_WEIGHT_MARKS): HANDED_W_NONFINITE,
    HANDED_W_NEGATIVE, HANDED_W_POSITIVE, HANDED_W_ZERO, or-ed. Four flag words come home."""
    return xp_transport_call(xp_store_ref(route.mode, route.vendor), XP_DEV_WEIGHT_MARKS, List[Int](),
                             [member_slot_of(weights), weights.rows * weights.cols])


#: `member_handoff_weight_marks`' bits (x_prep/fit_words_device.mojo `weight_marks_device`)
comptime HANDED_W_NONFINITE = 1
comptime HANDED_W_NEGATIVE = 2
comptime HANDED_W_POSITIVE = 4
comptime HANDED_W_ZERO = 8  # (lane w1144: a weight that is 0)


def member_handoff_class_counts(route: DeviceRoute, codes: MemberMatrix, k: Int, mut counts: List[Int64],
                                unlabelled: Bool = False) raises -> Bool:
    """The rows of each of `k` classes among a fit's int32 class codes in a slot (its hand-off view or its word), counted
    on the device (XP_DEV_CLASS_COUNTS) into `counts`: k integers come home, no row does. `unlabelled`: the code -1, a row of
    no class, is counted too, its rows first and the classes' behind them (k + 1 integers). False, and `counts` empty, when a
    code lies outside those counted."""
    counts = List[Int64]()
    var words = k + (1 if unlabelled else 0)
    var home = List[Int32](length=max(words, 1), fill=Int32(0))
    var at: List[Int] = [Int(home.unsafe_ptr())]
    var said = xp_transport_call(xp_store_ref(route.mode, route.vendor), XP_DEV_CLASS_COUNTS, at,
                                 [member_slot_of(codes), codes.rows * codes.cols, words, -1 if unlabelled else 0])
    if said != 0:
        return False
    counts = List[Int64](capacity=words)
    for c in range(words):  # small-loop(the classes: one count each, once a fit)
        counts.append(Int64(home[c]))  # (written through its address above)
    return True


def member_handoff_steps_filled(route: DeviceRoute, y: MemberMatrix, steps: Int, lengths: Int) raises -> MemberHandoff:
    """The labels of the hand-off view `y`, a label a step of sequences of `steps` steps, in a fresh slot where each padded
    step holds its sequence's first label (XP_DEV_STEPS_FILLED; lane w1150). `lengths`: checked float32 lengths, one a
    sequence, which the caller names after the call. The caller frees the slot."""
    var h = MemberHandoff()
    h.store = xp_store_ref(route.mode, route.vendor)
    h.rows = y.rows * y.cols
    h.cols = 1
    h.dtype = y.dtype & 255
    var at: List[Int] = [lengths]
    h.slot = xp_transport_call(h.store, XP_DEV_STEPS_FILLED, at, [y.data, h.rows, steps])
    handoff_slot_note()
    return h^


def member_handoff_mapped(route: DeviceRoute, codes: MemberMatrix, table: List[Int32]) raises -> MemberHandoff:
    """The int32 class codes of a slot (its hand-off view or its word) read through a small table, in a fresh int32 slot of
    as many rows, made on the device (XP_DEV_CODES_MAPPED; lane w1090i): `table[0]` for the code -1 (a row of no class),
    `table[1 + c]` for class c. No row comes home. A code outside -1 .. len(table) - 2: a value with no slot, for the caller
    to refuse. One launch and one wait. The caller frees it."""
    return _codes_mapped(xp_store_ref(route.mode, route.vendor), member_slot_of(codes), codes.rows * codes.cols, table)


def _codes_mapped(store: EntryRef, slot: Int, rows: Int, table: List[Int32]) raises -> MemberHandoff:
    """The one store call of the two maps (`member_handoff_mapped`, `member_handoff_recoded`)."""
    var h = MemberHandoff()
    h.store = store
    h.rows = rows
    h.cols = 1
    var at: List[Int] = [Int(table.unsafe_ptr())]
    h.slot = xp_transport_call(store, XP_DEV_CODES_MAPPED, at, [slot, rows, len(table) - 1])
    _ = len(table)  # read through its address above
    if h.slot >= 0:
        handoff_slot_note()
    return h^


def member_handoff_recoded(mut h: MemberHandoff, place: List[Int32]) raises:
    """The int32 class codes of the slot `h` owns written over other classes (lane w1090i): `place[c]` for class c, -1 for a
    row of no class, as the host's own passes write a list of codes. `h` owns a fresh slot of the new codes after it, and
    the old one is freed. Once per admission that numbers a fit's classes again."""
    var table = List[Int32](capacity=len(place) + 1)
    table.append(Int32(-1))
    for c in range(len(place)):  # small-loop(the classes)
        table.append(place[c])
    var made = _codes_mapped(h.store, h.slot, h.rows * h.cols, table)
    if not made.given():
        raise Error("mojolearn: internal error (please report it): class codes in a slot lie outside the " + String(len(place))
                    + " classes they were made of")
    swap(h, made)
    member_handoff_free(made)


def member_handoff_class_weight_rows(route: DeviceRoute, codes: MemberMatrix, table: List[Float32],
                                     weights: Int) raises -> MemberHandoff:
    """A fit's ROW WEIGHTS in a fresh slot, made on the device (XP_DEV_CLASS_WEIGHT_ROWS): each row's class word
    (`table`, one float32 a class) times its sample weight in the slot `weights` (negative: none, every row 1). The codes
    are a slot's (a hand-off view or its word). The caller frees it."""
    var h = MemberHandoff()
    h.store = xp_store_ref(route.mode, route.vendor)
    h.rows = codes.rows * codes.cols
    h.cols = 1
    var at: List[Int] = [Int(table.unsafe_ptr())]
    h.slot = xp_transport_call(h.store, XP_DEV_CLASS_WEIGHT_ROWS, at, [member_slot_of(codes), h.rows, len(table), weights])
    _ = len(table)  # read through its address above
    handoff_slot_note()
    return h^


struct MemberBlockParts(Movable):
    """The parts of one block an entry reads as a single array ([targets | weights | ...]), in their order
    (`member_handoff_block`): each the words of a slot, host words, a slot's int32 words as numbers, or zeros."""
    var words: List[Int]
    var total: Int

    def __init__(out self):
        self.words = List[Int]()
        self.total = 0

    def _add(mut self, kind: Int, source: Int, count: Int):
        self.words.append(kind)
        self.words.append(source)
        self.words.append(count)
        self.total += count

    def slot(mut self, id: Int, count: Int):
        self._add(BLOCK_PART_SLOT, id, count)

    def host(mut self, address: Int, count: Int):
        self._add(BLOCK_PART_HOST, address, count)

    def ints(mut self, id: Int, count: Int):
        self._add(BLOCK_PART_INTS, id, count)

    def zeros(mut self, count: Int):
        self._add(BLOCK_PART_ZEROS, 0, count)

    def words_at(mut self, word: Int, count: Int):
        """A part given as an entry reads it: a host address, or THE FOLD X WORD of a slot (negative)."""
        if word < 0:
            self.slot(fold_x_slot(word), count)
        else:
            self.host(word, count)


def member_handoff_block(route: DeviceRoute, parts: MemberBlockParts) raises -> MemberHandoff:
    """One fresh slot holding `parts` one behind another, laid out on the device (XP_DEV_BLOCK): the block a fit's entry
    reads at one address when some of its parts lie in slots. The host parts are the uploads the entry would have made of
    them (not counted as crossings); a slot's words never come home. The caller frees it, after the fit."""
    var h = MemberHandoff()
    h.store = xp_store_ref(route.mode, route.vendor)
    h.rows = parts.total
    h.cols = 1
    var ints = List[Int](capacity=2 + len(parts.words))
    ints.append(parts.total)
    ints.append(len(parts.words) // 3)
    for j in range(len(parts.words)):  # small-loop(three integers a part: a handful, once a fit)
        ints.append(parts.words[j])
    h.slot = xp_transport_call(h.store, XP_DEV_BLOCK, List[Int](), ints)
    handoff_slot_note()
    return h^


def member_y_home(call: MutPointer[MemberCall, MutUntrackedOrigin], mut held: List[Float32]) raises:
    """A fit's y that `member_handoff_enter` left as a slot's word, brought home into `held` for a setting whose fit reads y
    on the host (a class weight, a row weight, several targets): counted (`member_handoff_home`), and `call.y` is the host
    view until the member restores its call. The caller names `held` after its fit. One compare for a host y."""
    var y = call[].y
    if y.data >= 0:
        return
    held = member_handoff_home(call[].route, member_word_view(y.data, y.rows, y.cols))
    call[].y = MemberMatrix(member_words_view(held, y.rows, y.cols).data, y.rows, y.cols, y.dtype)


def member_y_floats(route: DeviceRoute, y: MemberMatrix, wide: Bool = False) raises -> MemberHandoff:
    """The n int32 words of a y in a slot (its hand-off view, or its word: `member_handoff_enter`), as float32 in a fresh
    slot, on the device (XP_DEV_INTS_F32): class codes for a solver that reads them as numbers, or whole-number targets.
    `wide` (lane w1150): float64 words, every int32 exactly: durations a survival model reads as given.
    The caller frees it."""
    var h = MemberHandoff()
    h.store = xp_store_ref(route.mode, route.vendor)
    h.rows = y.rows
    h.cols = y.cols
    var src = y.data if y.home == MEMBER_HOME_HANDOFF else fold_x_slot(y.data)
    var words: List[Int] = [src, y.rows * y.cols]
    if wide:
        words.append(1)
        h.dtype = MEMBER_F64
    h.slot = xp_transport_call(h.store, XP_DEV_INTS_F32, List[Int](), words)
    handoff_slot_note()
    return h^


def member_handoff_label_codes(route: DeviceRoute, y: MemberMatrix, mut classes: List[UInt64],
                               any_finite: Bool = False) raises -> MemberHandoff:
    """The class codes of the labels of the hand-off view `y` (float32 or int32 words), coded on the device
    (XP_DEV_LABEL_CODES), as an int32 slot the caller frees; `classes` the distinct labels' 64-bit words, ascending (float64
    bits, or int64 values). A label that is no class (a NaN, an infinity, and, without `any_finite`, a fraction): a value
    with no slot."""
    var h = MemberHandoff()
    h.store = xp_store_ref(route.mode, route.vendor)
    h.rows = y.rows * y.cols
    h.cols = 1
    var said = List[Int64](length=2, fill=Int64(0))
    var at: List[Int] = [Int(said.unsafe_ptr())]
    h.slot = xp_transport_call(h.store, XP_DEV_LABEL_CODES, at,
                               [y.data, h.rows, 1 if y.dtype == MEMBER_I32 else (3 if any_finite else 0)])
    if h.slot < 0:
        return h^
    handoff_slot_note()
    var count = Int(said[0])  # (written through its address above)
    classes = List[UInt64](length=count, fill=UInt64(0))
    var words = MemberHandoff()
    words.store = h.store
    words.slot = Int(said[1])
    try:
        # (the classes are the fit's own answer, classes_, not a step's input: not counted as a crossing)
        var into: List[Int] = [Int(classes.unsafe_ptr())]
        _ = xp_transport_call(words.store, XP_DEV_READ, into, [words.slot, 2 * count])
        member_handoff_free(words)
    except error:
        try:
            member_handoff_free(words)
        except:
            pass  # (the refusal below stands)
        member_handoff_free(h)
        raise error^
    _ = len(classes)  # written through its address above
    return h^


def member_handoff_fit(call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String,
                       refusal: String) raises -> MemberHandoffSaved:
    """`member_handoff_enter` for an operation whose class refuses a non-finite X in words of its own (`refusal`): the
    deferred test on the device first, before anything of the call has changed (lane w928). The member restores the answer
    after its operation, returned or raised: X, the flags, and (lane w1132c: they were left as the slots' words) a y and
    sample weights in slots."""
    var flags = call[].flags
    if (flags & MEMBER_X_UNTESTED) != 0:
        if not member_handoff_finite(call[].route, call[].x):
            raise Error(refusal)
        call[].flags = flags & ~MEMBER_X_UNTESTED
    var saved = member_handoff_enter(call, estimator)
    saved.flags = flags
    return saved


struct MemberHanded(Movable):
    """THE ONE DOOR of a prediction's hand-off X (lane w833), for the families whose entries read THE FOLD X WORD in
    PREDICT / PREDICT_PROBA / DECISION / SCORE / SCORE_SAMPLES (MEMBER_DEVICE_X_PREDICT): the family's ABI entry opens it
    before its operation and closes it after, returned or raised, and the operation finds the word where it finds a host
    address (`member_handoff_enter`, whose parameters the two after the operation are). `fits`: the family's fits read the
    word too and keep nothing of the slot (MEMBER_DEVICE_X_FIT), and so do its partial fits where it has any
    (MEMBER_DEVICE_X_STEP). Any other call pays one compare."""
    var given: Bool
    var saved: MemberHandoffSaved

    def __init__(out self, call: MutPointer[MemberCall, MutUntrackedOrigin], operation: Int, estimator: StaticString,
                 entry_tests: Bool = False, fits: Bool = False, transforms: Bool = False) raises:
        # (`transforms`, lane w1132c: and so does the family's transform, MEMBER_DEVICE_X_TRANSFORM)
        self.given = (call[].x.home == MEMBER_HOME_HANDOFF
                      and (member_device_x_bit(operation) == MEMBER_DEVICE_X_PREDICT
                           or (transforms and operation == MEMBER_OP_TRANSFORM)
                           or (fits and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PARTIAL_FIT))))
        if not self.given and fits and call[].y.home == MEMBER_HOME_HANDOFF and operation == MEMBER_OP_FIT:
            self.given = True  # (lane w1132c) a fit of a y alone, in a slot
        self.saved = MemberHandoffSaved(call[].x, call[].flags)
        if self.given:
            self.saved = member_handoff_enter(call, String(estimator), entry_tests)

    def close(self, call: MutPointer[MemberCall, MutUntrackedOrigin]):
        if self.given:
            self.saved.restore(call)


def member_handoff_finite(route: DeviceRoute, view: MemberMatrix) raises -> Bool:
    """Whether every float32 word of the hand-off VIEW is finite, tested on the device (XP_DEV_FINITE); every float64 word
    of a view of MEMBER_F64 (XP_DEV_FINITE_WIDE, lane w1132c)."""
    var store = xp_store_ref(route.mode, route.vendor)
    if (view.dtype & 255) == MEMBER_F64:
        return xp_transport_call(store, XP_DEV_FINITE_WIDE, List[Int](), [view.data, view.rows * view.cols]) != 0
    return xp_transport_call(store, XP_DEV_FINITE, List[Int](), [view.data, view.rows * view.cols]) != 0


def member_handoff_below(route: DeviceRoute, view: MemberMatrix, values: Int, strict: Bool) raises -> Bool:
    """Whether an element of the hand-off VIEW, a column of finite float32 or float64 words, is below its float64 word at the
    host address `values` (0: below 0), or, not `strict`, equal to it: tested on the device (XP_DEV_BELOW; lane w1132c).
    A survival fit's durations against 0 and against the entry times; one flag comes home."""
    var at: List[Int] = [values]
    return xp_transport_call(xp_store_ref(route.mode, route.vendor), XP_DEV_BELOW, at,
                             [view.data, view.rows * view.cols, 1 if (view.dtype & 255) == MEMBER_F64 else 0,
                              1 if strict else 0]) != 0


def member_handoff_infinite(route: DeviceRoute, view: MemberMatrix) raises -> Bool:
    """Whether a float32 word of the hand-off VIEW is an infinity, tested on the device (XP_DEV_INFINITE; audit w1107a):
    asked by a kind that takes a NaN as a missing value, of an X that `member_handoff_finite` found not finite."""
    var store = xp_store_ref(route.mode, route.vendor)
    return xp_transport_call(store, XP_DEV_INFINITE, List[Int](), [view.data, view.rows * view.cols]) != 0


#: `member_handoff_marks`' bits (core/input_device.mojo DEVICE_MARK_*, restated: this module imports no device code)
comptime HANDED_NEGATIVE = 1
comptime HANDED_NONFINITE = 2


def member_handoff_marks(route: DeviceRoute, view: MemberMatrix) raises -> Int:
    """What the float32 words of the hand-off VIEW hold, tested on the device in one pass (XP_DEV_MARKS), for the kernels
    that read nonnegative words only: HANDED_NEGATIVE for a finite word below zero, HANDED_NONFINITE for a NaN or an
    infinity, both, or 0."""
    var store = xp_store_ref(route.mode, route.vendor)
    return xp_transport_call(store, XP_DEV_MARKS, List[Int](), [view.data, view.rows * view.cols])


def member_handoff_home(route: DeviceRoute, view: MemberMatrix) raises -> List[Float32]:
    """THE FALLBACK out of the device as a list the caller owns: the hand-off VIEW's words, brought home once
    (`member_handoff_read_view`, counted), for a step the member runs over host words. (Lane w1132c) The float64 words of a
    view of MEMBER_F64 as they are, two places each: the caller's view of them keeps that dtype."""
    var home = List[Float32](length=max(view.rows * view.cols * (2 if (view.dtype & 255) == MEMBER_F64 else 1), 1),
                             fill=Float32(0.0))
    member_handoff_read_view(route, view, Int(home.unsafe_ptr()))
    _ = len(home)  # written through its address above
    return home^


def member_handoff_codes(route: DeviceRoute, view: MemberMatrix, map_at: Int, map_words: Int) raises -> MemberHandoff:
    """The rows of the hand-off VIEW with a fitted category map's columns as their codes, in a slot the caller frees
    (`member_handoff_free`): core/category_map.mojo's stored map, `map_words` uint64 words at the host address `map_at`."""
    var h = MemberHandoff()
    h.store = xp_store_ref(route.mode, route.vendor)
    h.rows = view.rows
    h.cols = view.cols
    var words: List[Int] = [map_at]
    h.slot = xp_transport_call(h.store, XP_DEV_CATEGORY_CODES, words, [view.data, view.rows, view.cols, map_words])
    handoff_slot_note()
    return h^


def member_handoff_route(route: DeviceRoute) -> Bool:
    """`route` runs on a GPU and its image ships the x_prep store (the hand-off store). Once per public call of a
    carrier; never raises (a route whose store is not published makes no hand-off)."""
    if route.device == DEVICE_CPU or route.vendor <= 0:
        return False
    try:
        _ = xp_store_ref(route.mode, route.vendor)
        return True
    except:
        return False


struct MemberHandoff(Movable):
    """One hand-off slot the CALLER owns (module note): the store of the image it lives in, its id (-1: none), its
    shape (rows x cols, row-major) and what its four-byte words are: float32 rows, or (lane w1132b) int32 class codes, which
    only integer forms read or write (core/member_abi.mojo MEMBER_DEVICE_DST_CODES)."""
    var store: EntryRef
    var slot: Int
    var rows: Int
    var cols: Int
    var dtype: Int

    def __init__(out self):
        self.store = entry_ref_unresolved()
        self.slot = -1
        self.rows = 0
        self.cols = 0
        self.dtype = MEMBER_F32

    def given(self) -> Bool:
        return self.slot >= 0

    def view(self) -> MemberMatrix:
        """The slot as a MEMBER_HOME_HANDOFF view (X of the next step, or the dst of the step that writes it)."""
        var m = MemberMatrix(self.slot, self.rows, self.cols, self.dtype)
        m.home = MEMBER_HOME_HANDOFF
        return m


@always_inline
def member_slot_unmade(rows: Int) -> MemberMatrix:
    """The dst of a FIT asked for its own training output in a slot the fit makes (core/member_abi.mojo
    MEMBER_FIT_OUTPUT_SLOT, lane w1027): a hand-off view of `rows` rows, no slot and no width yet."""
    var m = MemberMatrix(MEMBER_SLOT_UNMADE, rows, 0, MEMBER_F32)
    m.home = MEMBER_HOME_HANDOFF
    return m


@always_inline
def member_slot_asked(view: MemberMatrix) -> Bool:
    """Whether `view` is `member_slot_unmade`'s: the fit is to make the slot. Two compares."""
    return view.home == MEMBER_HOME_HANDOFF and view.data == MEMBER_SLOT_UNMADE


def member_handoff_adopt(route: DeviceRoute, view: MemberMatrix) raises -> MemberHandoff:
    """The caller's ownership of the slot a fit made and answered in its dst `view` (MEMBER_FIT_OUTPUT_SLOT): the same
    value `member_handoff_new` answers, freed with `member_handoff_free`. No store call (the slot was counted when the
    member made it)."""
    var h = MemberHandoff()
    h.store = xp_store_ref(route.mode, route.vendor)
    h.rows = view.rows
    h.cols = view.cols
    h.slot = view.data
    return h^


def member_handoff_new(route: DeviceRoute, rows: Int, cols: Int, dtype: Int = MEMBER_F32) raises -> MemberHandoff:
    """A fresh hand-off slot of rows x cols float32 words (or int32 codes: `dtype` MEMBER_I32) on the image of `route`
    (XP_DEV_CREATE: no upload; the member that writes it writes every word before any read). The caller frees it with
    `member_handoff_free`."""
    var h = MemberHandoff()
    h.dtype = dtype
    h.store = xp_store_ref(route.mode, route.vendor)
    h.rows = rows
    h.cols = cols
    # (lane w1132c: MEMBER_F64, a slot of float64 words, two of the store's each)
    h.slot = xp_transport_call(h.store, XP_DEV_CREATE, List[Int](),
                               [max(rows * cols * (2 if dtype == MEMBER_F64 else 1), 1)])
    handoff_slot_note()
    return h^


def member_handoff_put(route: DeviceRoute, address: Int, rows: Int, cols: Int) raises -> MemberHandoff:
    """THE FALLBACK into the device: a fresh slot holding the rows x cols host float32 words at `address` (one upload,
    counted as a crossing, RUC_HANDOFF). For a host step's output read by a device step. `member_handoff_input`'s
    upload (the one body), counted."""
    var h = member_handoff_input(route, address, rows, cols)
    handoff_crossing_note()
    return h^


def member_handoff_read(h: MemberHandoff, address: Int) raises:
    """THE FALLBACK out of the device: the slot's rows x cols words into the host words at `address` (one download,
    counted as a crossing, RUC_HANDOFF). For a device step's output read by a host step, or a carrier's own host
    output."""
    if h.rows * h.cols <= 0:
        return
    var dst: List[Int] = [address]
    # (lane w1132c: a slot of float64 words holds two of the store's each)
    _ = xp_transport_call(h.store, XP_DEV_READ, dst, [h.slot, h.rows * h.cols * (2 if h.dtype == MEMBER_F64 else 1)])
    handoff_crossing_note()


def member_handoff_input(route: DeviceRoute, address: Int, rows: Int, cols: Int) raises -> MemberHandoff:
    """A carrier's own INPUT put on the device once (the caller's host X of a union whose parts all read it there: the
    upload each part would make anyway, made once); not a crossing between two steps, so not counted."""
    var h = MemberHandoff()
    h.store = xp_store_ref(route.mode, route.vendor)
    h.rows = rows
    h.cols = cols
    var source: List[Int] = [address]
    h.slot = xp_transport_call(h.store, XP_DEV_PUT, source, [max(rows * cols, 1)])
    return h^


struct MemberLent(Movable):
    """A slot holding the rows a Session lent an estimator node (lane w887), freed when this value ends: returned or
    raised, after the member call that read it."""
    var slot: MemberHandoff

    def __init__(out self, route: DeviceRoute, address: Int, rows: Int, cols: Int, dtype: Int = MEMBER_F32) raises:
        """The rows x cols float32 words at the DEVICE address `address`, copied device to device (XP_DEV_LENT); or, `dtype`
        MEMBER_F64 (lane w1132c), its float64 words as they are; or MEMBER_C64 (lane w1178), its (re, im) pairs."""
        var h = MemberHandoff()
        h.store = xp_store_ref(route.mode, route.vendor)
        h.rows = rows
        h.cols = cols
        h.dtype = dtype
        h.slot = xp_transport_call(h.store, XP_DEV_LENT, List[Int](),
                                   [address, rows * cols * (2 if dtype == MEMBER_F64 or dtype == MEMBER_C64 else 1)])
        handoff_slot_note()
        self.slot = h^

    def __deinit__(deinit self):
        try:
            member_handoff_free(self.slot)
        except:
            pass  # (the call's own answer or refusal stands; the store keeps the slot)


def member_handoff_copy(route: DeviceRoute, view: MemberMatrix) raises -> MemberHandoff:
    """A fresh slot holding the rows of the slot `view` names (its hand-off view, or its word: `member_handoff_enter`),
    copied device to device (XP_DEV_BLOCK of one part): the rows a FIT keeps, for the carrier's slot goes when the fit
    returns (THE LIFETIME RULE, core/member_abi.mojo). One copy and one wait, once per such fit. The caller frees it."""
    var parts = MemberBlockParts()
    parts.slot(member_slot_of(view), view.rows * view.cols)
    var h = member_handoff_block(route, parts)
    h.rows = view.rows
    h.cols = view.cols
    return h^


struct MemberAnswer(Movable):
    """AN ANSWER THAT STAYS ON THE DEVICE (lane w1132): the words of a member's answer to a caller that keeps answers
    where its input lies (a Session's estimator node), as the hand-off dst the member writes (`view`: float32 rows, or int32
    codes) and then as the RESULT's device field (`field`), whose words the RESULT owns. The slot stands over those words
    themselves (XP_DEV_ANSWER), so nothing is copied between the two. `dtype`: the field's elements; a slot of eight-byte
    ones is written by `labels_of` alone. An operation that raises before `field` leaves both to this
    value's end, which frees them (XP_DEV_ANSWERED with the owner). Two store calls and one wait an answer, in the place of
    a host buffer, a download and the next node's upload."""
    var slot: MemberHandoff
    var made: List[Int64]        # the words' device address, their owner, its free word, DLPack's device type

    def __init__(out self, route: DeviceRoute, rows: Int, cols: Int, dtype: Int = MEMBER_F32) raises:
        self.made = List[Int64](length=4, fill=Int64(0))
        # The slot is filled as a local and moved in once: assigning `self.slot.store` in place destroys a field
        # out of the middle of `self` (the compiler refuses it; box run cpc1-0001, 2026-12-30).
        var slot = MemberHandoff()
        slot.store = xp_store_ref(route.mode, route.vendor)
        slot.rows = rows
        slot.cols = cols
        slot.dtype = dtype
        var at: List[Int] = [Int(self.made.unsafe_ptr())]
        slot.slot = xp_transport_call(slot.store, XP_DEV_ANSWER, at, [rows * cols * member_dtype_bytes(dtype) // 4])
        self.slot = slot^
        handoff_slot_note()

    def view(self) -> MemberMatrix:
        return self.slot.view()

    def labels_of(self, src: MemberHandoff, scores: Bool, table: List[Int32], classes: Int) raises -> Bool:
        """The answer's labels, made on the device (XP_DEV_LABELS; lane w1132b) of the slot `src`: the int32 class codes a
        member left there, or (`scores`) the float32 rows whose class each row names. `table`: the `classes` labels of each
        column, the answer's elements as int32 words. No row comes home. False: a code of no class. One launch, one wait."""
        var at: List[Int] = [Int(table.unsafe_ptr())]
        var said = xp_transport_call(self.slot.store, XP_DEV_LABELS, at,
                                     [src.slot, self.slot.rows, self.slot.cols, src.cols if scores else 0, classes,
                                      member_dtype_bytes(self.slot.dtype) // 4, self.slot.slot])
        _ = len(table)  # read through its address above
        return said == 0

    def copied_of(self, src: MemberMatrix) raises:
        """The answer's words, those of the hand-off view `src` of its dtype, copied on the device as integers (XP_DEV_LABELS
        with no table; lane w1132c). One launch, one wait."""
        var at: List[Int] = [0]
        _ = xp_transport_call(self.slot.store, XP_DEV_LABELS, at,
                              [src.data, self.slot.rows * self.slot.cols * (member_dtype_bytes(self.slot.dtype) // 4), 1, 0, 0,
                               1, self.slot.slot])

    def widened_of(self, src: MemberHandoff) raises:
        """The answer's float64 elements, the float32 words of the slot `src` widened exactly on the device (XP_DEV_WIDENED;
        lane w1132b). One launch, one wait."""
        _ = xp_transport_call(self.slot.store, XP_DEV_WIDENED, List[Int](),
                              [src.slot, self.slot.rows * self.slot.cols, self.slot.slot])

    def field(mut self, var name: String, shape: List[Int]) raises -> ResultArray:
        """The answer as the RESULT field `name` of `shape`: its NaN words published where they lie, the queue drained, the
        slot given back, and the words the RESULT's from here."""
        var slot = self.slot.slot
        _ = xp_transport_call(self.slot.store, XP_DEV_ANSWERED, List[Int](),
                              [slot, Int(self.made[0]), self.slot.rows * self.slot.cols, 0, self.slot.dtype])
        self.slot.slot = -1
        return result_device_field(name^, self.slot.dtype, shape, Int(self.made[0]), Int(self.made[3]), 0, Int(self.made[1]),
                                   Int(self.made[2]))

    def __deinit__(deinit self):
        if self.slot.slot >= 0:
            try:
                _ = xp_transport_call(self.slot.store, XP_DEV_ANSWERED, List[Int](),
                                      [self.slot.slot, Int(self.made[0]), self.slot.rows * self.slot.cols, Int(self.made[1]),
                                       self.slot.dtype])
            except:
                pass  # (the call's own refusal stands)


struct MemberSlotVotes(Movable):
    """THE WEIGHTED SUM OF SEVERAL MEMBERS' ANSWERS over slots (lane w1132c; XP_DEV_VOTED, x_prep/slot_votes_device.mojo): a
    vote's or a bag's members, added in their order, then `into` the answer. It owns the members' slots until its end."""
    var k: Int
    var weights: List[Float64]
    var places: List[Int32]      # members x k: the member's column, or its own code, of each class; -1: none
    var words: List[Int]         # three integers a member: its slot, its columns (0: codes), how many classes it knows
    var held: List[MemberHandoff]

    def __init__(out self, k: Int):
        self.k = k
        self.weights = List[Float64]()
        self.places = List[Int32]()
        self.words = List[Int]()
        self.held = List[MemberHandoff]()

    def add(mut self, var answer: MemberHandoff, codes: Bool, classes: Int, known: List[Int32], weight: Float64):
        """The member whose answer lies in the slot `answer`: float32 rows of `classes` columns, or (`codes`) an int32 code of
        `classes` a row. `known`: the class of each of its columns or codes (empty: the class of the same number)."""
        self.weights.append(weight)
        self.words.append(answer.slot)
        self.words.append(0 if codes else classes)
        self.words.append(classes)
        for c in range(self.k):  # small-loop(the classes, once a member)
            self.places.append(Int32(c) if len(known) == 0 and c < classes else Int32(-1))
        var at = len(self.places) - self.k
        for j in range(min(len(known), classes)):  # small-loop(the member's classes)
            if known[j] >= 0 and Int(known[j]) < self.k:
                self.places[at + Int(known[j])] = Int32(j)
        self.held.append(answer^)

    def into(mut self, dst: MemberMatrix, divides: Bool, divisor: Float64) raises:
        """The answer in the hand-off view `dst`, by its dtype: float64 cells (rows x k), the same rounded once to float32, or
        an int32 code a row, its first largest cell. One launch a member and one wait."""
        var form = SLOT_VOTE_WIDE if dst.dtype == MEMBER_F64 else (
            SLOT_VOTE_ROUNDED if dst.dtype == MEMBER_F32 else SLOT_VOTE_LARGEST)
        self.weights.append(divisor)
        var ints: List[Int] = [dst.rows, self.k, dst.data, form, 1 if divides else 0, len(self.held)]
        for j in range(len(self.words)):  # small-loop(three integers a member)
            ints.append(self.words[j])
        var at: List[Int] = [Int(self.weights.unsafe_ptr()), Int(self.places.unsafe_ptr())]
        var said = xp_transport_call(self.held[0].store, XP_DEV_VOTED, at, ints)
        _ = len(self.weights)  # read through their addresses above
        _ = len(self.places)
        if said != 0:
            raise Error("mojolearn: internal error (please report it): a member of a vote answered a code of no class")

    def __deinit__(deinit self):
        _ = member_handoffs_free(self.held)  # (the call's own refusal stands)


def member_handoff_largest(src: MemberHandoff, classes: Int) raises -> MemberHandoff:
    """A fresh int32 slot of the class each float32 row of the slot `src` names, as a classifier's predict reads its scores
    (core/largest_code.mojo, XP_DEV_LABELS over the class numbers; lane w1132c). The caller frees it."""
    var numbers = List[Int32](capacity=classes)
    for c in range(classes):  # small-loop(the classes)
        numbers.append(Int32(c))
    return member_handoff_labelled(src, True, numbers, MEMBER_I32)


def member_handoff_labelled(src: MemberHandoff, scores: Bool, table: List[Int32], dtype: Int) raises -> MemberHandoff:
    """A fresh slot of one element of `dtype` a row: `table`'s, the element of the class the slot `src` names, by its int32
    code or (`scores`) by its float32 rows (XP_DEV_LABELS; lane w1132c). `table`: a class's element as one int32 word, or
    two of a float64, low word first. The caller frees it."""
    var words = member_dtype_bytes(dtype) // 4
    var h = MemberHandoff()
    h.store = src.store
    h.rows = src.rows
    h.cols = 1
    h.dtype = dtype
    h.slot = xp_transport_call(h.store, XP_DEV_CREATE, List[Int](), [src.rows * words])
    handoff_slot_note()
    var at: List[Int] = [Int(table.unsafe_ptr())]
    var said = -1
    try:
        said = xp_transport_call(h.store, XP_DEV_LABELS, at,
                                 [src.slot, src.rows, 1, src.cols if scores else 0, len(table) // words, words, h.slot])
    except error:
        member_handoff_free(h)
        raise error^
    _ = len(table)  # read through its address above
    if said != 0:
        member_handoff_free(h)
        raise Error("mojolearn: internal error (please report it): a classifier named a class its fit did not see")
    return h^


def member_handoff_widened(route: DeviceRoute, src: MemberHandoff) raises -> MemberHandoff:
    """A fresh slot of float64 words, the float32 words of the slot `src` widened exactly on the device (XP_DEV_WIDENED; lane
    w1132c). The caller frees it."""
    var h = member_handoff_new(route, src.rows, src.cols, MEMBER_F64)
    try:
        member_handoff_widened_into(src, h.view())
    except error:
        member_handoff_free(h)
        raise error^
    return h^


def member_handoff_widened_into(src: MemberHandoff, dst: MemberMatrix) raises:
    """`member_handoff_widened` into the hand-off view `dst` of as many float64 words, a caller's own answer (lane w1196)."""
    _ = xp_transport_call(src.store, XP_DEV_WIDENED, List[Int](), [src.slot, src.rows * src.cols, dst.data])


def member_handoff_wide_column(route: DeviceRoute, src: MemberHandoff, dst: MemberMatrix, column: Int) raises:
    """The one float64 column of the slot `src` into column `column` of `dst`, a hand-off view of float64 rows: its words
    moved on the device, two columns of the store's words each (lane w1132c)."""
    var from_words = MemberMatrix(src.slot, src.rows, 2)
    from_words.home = MEMBER_HOME_HANDOFF
    var to_words = MemberMatrix(dst.data, dst.rows, 2 * dst.cols)
    to_words.home = MEMBER_HOME_HANDOFF
    member_handoff_columns(route, from_words, [Int32(0), Int32(1)], to_words, 2 * column, 1.0)


def member_handoff_columns(route: DeviceRoute, src: MemberMatrix, cols: List[Int32], dst: MemberMatrix, offset: Int,
                           weight: Float64) raises:
    """Columns `cols` of the hand-off view `src` into columns [offset, offset + len(cols)) of the hand-off view `dst`
    (same rows), times `weight` in float32 when it is not 1.0 (scikit-learn's `res * weight` in the block's float32,
    the bits of ensemble/meta_union_run.mojo `_weighted`): ON THE DEVICE (XP_DEV_COLUMNS), only the column words
    cross the bus. A union's column gather (offset 0) and its side-by-side placement (identity columns)."""
    if len(cols) == 0 or src.rows <= 0:
        return
    var store = xp_store_ref(route.mode, route.vendor)
    var scale = weight != 1.0
    var bits = Int(bitcast[DType.uint32](Float32(weight))) if scale else 0
    var source: List[Int] = [Int(cols.unsafe_ptr())]
    _ = xp_transport_call(store, XP_DEV_COLUMNS, source,
                          [src.data, src.rows, src.cols, len(cols), dst.data, dst.cols, offset, 1 if scale else 0,
                           bits])
    _ = len(cols)  # read through its address above


# ---- permutation_importance's and partial_dependence's array work on the device (lane w830; x_prep/
# inspection_device.mojo): each one store call per batch of blocks


def member_handoff_shuffles(route: DeviceRoute, m: Int, repeats: Int, seed: UInt64, stream: Int) raises -> MemberHandoff:
    """A fresh slot of repeats x m int32 row numbers, each repeat shuffling the one before (stream `stream` + repeat of
    `seed`). The caller frees it."""
    var h = member_handoff_new(route, repeats, m)
    try:
        _ = xp_transport_call(h.store, XP_DEV_SHUFFLES, List[Int](),
                              [h.slot, m, repeats, Int(bitcast[DType.int64](seed)), stream])
    except error:
        member_handoff_free(h)
        raise error^
    return h^


def member_handoff_replaced(src: MemberHandoff, dst: MemberHandoff, cols: List[Int32], words: List[UInt32], k: Int,
                            count: Int, table: Int) raises:
    """`count` copies of `src`'s rows into `dst`, `k` columns of each replaced (core/replaced_blocks.mojo): by the
    float32 bits in `words`, or, with `table` the slot of `member_handoff_shuffles` (-1: none), by the rows of the
    repeat `words` names."""
    var lists: List[Int] = [Int(cols.unsafe_ptr()), Int(words.unsafe_ptr())]
    _ = xp_transport_call(src.store, XP_DEV_REPLACED, lists,
                          [src.slot, src.rows, src.cols, dst.slot, k, count, table])
    _ = len(cols)  # read through their addresses above
    _ = len(words)


def member_handoff_sorted(src: MemberHandoff, col: Int, mut distinct: Int, mut numbers: Int) raises -> MemberHandoff:
    """A fresh slot of 2 x rows words: `src`'s column `col` ascending (missing values last), then its distinct values;
    how many are distinct and how many are numbers. The caller frees it."""
    var said = List[Int32](length=2, fill=Int32(0))
    var info: List[Int] = [Int(said.unsafe_ptr())]
    var h = MemberHandoff()
    h.store = src.store
    h.rows = 2 * src.rows
    h.cols = 1
    h.slot = xp_transport_call(src.store, XP_DEV_SORTED, info, [src.slot, src.rows, src.cols, col])
    distinct = Int(said[0])
    numbers = Int(said[1])
    return h^


def member_handoff_part(h: MemberHandoff, first: Int, count: Int, other: Int = -1) raises -> List[Float32]:
    """Words [first, first + count) of the slot on the host (a carrier's own answer, not a step's input); with `other`
    >= 0 the words [other, other + count) behind them, at the same wait."""
    var out = List[Float32](length=count if other < 0 else 2 * count, fill=Float32(0))
    var at: List[Int] = [Int(out.unsafe_ptr())]
    _ = xp_transport_call(h.store, XP_DEV_READ_PART, at, [h.slot, first, count, other])
    return out^


def member_handoff_rows(src: MemberHandoff, rows: List[Int64]) raises -> MemberHandoff:
    """A fresh slot of `src`'s rows `rows`, gathered on the device (XP_DEV_TAKE_ROWS). The caller frees it."""
    var h = member_handoff_rows_at(src, Int(rows.unsafe_ptr()), len(rows))
    _ = len(rows)  # read through its address above
    return h^


def member_handoff_rows_at(src: MemberHandoff, numbers: Int, count: Int) raises -> MemberHandoff:
    """`member_handoff_rows` of the `count` int64 row numbers at the host address `numbers` (a call's row index)."""
    var h = MemberHandoff()
    h.store = src.store
    h.rows = count
    h.cols = src.cols
    var at: List[Int] = [numbers]
    h.slot = xp_transport_call(src.store, XP_DEV_TAKE_ROWS, at, [src.slot, src.cols, count])
    return h^


def member_handoff_class_rows(src: MemberHandoff, codes: MemberHandoff, code: Int) raises -> MemberHandoff:
    """A fresh slot of `src`'s rows whose int32 word in the slot `codes` (a word a row) is `code`, in their order, taken on
    the device (XP_DEV_CLASS_ROWS): one count comes home. No such row: a value with no slot. The caller frees it."""
    var h = MemberHandoff()
    var count = List[Int32](length=1, fill=Int32(0))
    var at: List[Int] = [Int(count.unsafe_ptr())]
    h.store = src.store
    h.cols = src.cols
    h.slot = xp_transport_call(src.store, XP_DEV_CLASS_ROWS, at, [src.slot, src.rows, src.cols, codes.slot, code])
    h.rows = Int(count[0])  # (written through its address above)
    return h^


def member_device_averages(route: DeviceRoute, values: Int, weights: Int, n: Int, cols: Int, take: Int, outs: Int,
                           count: Int, dst: Int) raises:
    """core/row_averages.mojo `row_averages_host` on `route`'s device."""
    var at: List[Int] = [values, weights, dst]
    _ = xp_transport_call(xp_store_ref(route.mode, route.vendor), XP_DEV_AVERAGES, at, [n, cols, take, outs, count])


def member_device_tree_walk(route: DeviceRoute, a: List[Int], trees: Int, nodes: Int, width: Int, nf: Int, points: Int,
                            cap: Int, divisor: UInt64) raises:
    """core/tree_walk_average.mojo `tree_walk_host` on `route`'s device; a[9] the answer's address."""
    _ = xp_transport_call(xp_store_ref(route.mode, route.vendor), XP_DEV_TREE_WALK, a,
                          [trees, nodes, width, nf, points, cap, Int(bitcast[DType.int64](divisor))])


def member_handoff_entries(h: MemberHandoff, mut starts: List[Int32], mut columns: List[Int32],
                           mut values: List[Float32]) raises:
    """The CSR matrix of the slot's rows, a carrier's own answer (lane w999): the entries that are not zero, found on the
    device (XP_DEV_ENTRIES). `starts` becomes rows + 1 words; only the entries cross. Two calls: the size, then them."""
    starts = List[Int32](length=h.rows + 1, fill=Int32(0))
    columns = List[Int32]()
    values = List[Float32]()
    if h.rows * h.cols <= 0:
        return
    var sized: List[Int] = [Int(starts.unsafe_ptr()), 0, 0]
    var count = xp_transport_call(h.store, XP_DEV_ENTRIES, sized, [h.slot, h.rows, h.cols])
    if count > 0:
        columns = List[Int32](length=count, fill=0)
        values = List[Float32](length=count, fill=0.0)
        var filled: List[Int] = [Int(starts.unsafe_ptr()), Int(columns.unsafe_ptr()), Int(values.unsafe_ptr())]
        _ = xp_transport_call(h.store, XP_DEV_ENTRIES, filled, [h.slot, h.rows, h.cols])
    _ = len(starts) + len(columns) + len(values)  # written through their addresses above


def member_identity_columns(k: Int) -> List[Int32]:
    """0 .. k-1 as int32 words (a placement's column list). Once per placed part."""
    var out = List[Int32](capacity=max(k, 1))
    for j in range(k):  # small-loop(one part's columns, once per call)
        out.append(Int32(j))
    return out^


def member_handoff_write_view(route: DeviceRoute, view: MemberMatrix, address: Int) raises:
    """THE FALLBACK into a caller's slot: the rows x cols host float32 words at `address` overwrite the hand-off VIEW's
    slot (one upload, counted, RUC_HANDOFF). For a member whose device route finished one call on the host (the
    scalers' per-column NaN restore)."""
    if view.rows * view.cols <= 0:
        return
    var store = xp_store_ref(route.mode, route.vendor)
    var source: List[Int] = [address]
    _ = xp_transport_call(store, XP_DEV_WRITE, source, [view.data, view.rows * view.cols])
    handoff_crossing_note()


@always_inline
def member_words_view(words: List[Float32], rows: Int, cols: Int) -> MemberMatrix:
    """The rows x cols float32 rows a list holds, as a host view: the one place these callers take its address. The view
    does not keep the list: name it (`_ = len(words)`) after the last read through the view."""
    return MemberMatrix(Int(words.unsafe_ptr()), rows, cols)


def member_handoff_write_list(route: DeviceRoute, view: MemberMatrix, words: List[Float32]) raises:
    """`member_handoff_write_view` of a list's words, the list held until the upload is done. Counted, as there."""
    member_handoff_write_view(route, view, member_words_view(words, view.rows, view.cols).data)
    _ = len(words)  # read through its address above


def member_handoff_read_view(route: DeviceRoute, view: MemberMatrix, address: Int) raises:
    """`member_handoff_read` of a hand-off VIEW on `route`'s image (a slot another owner keeps; nothing is freed)."""
    var h = MemberHandoff()
    h.store = xp_store_ref(route.mode, route.vendor)
    h.slot = view.data
    h.rows = view.rows
    h.cols = view.cols * (2 if (view.dtype & 255) == MEMBER_F64 else 1)  # (lane w1132c: two words each)
    member_handoff_read(h, address)
    h.slot = -1  # not this value's to free


def member_handoff_routes_match(a: DeviceRoute, b: DeviceRoute) -> Bool:
    """Two members' routes reach one hand-off store (both on a GPU, one image: the same mode and vendor words), so
    a slot one writes the other reads. Two compares; the store itself is asked once (`member_handoff_route`)."""
    return a.device != DEVICE_CPU and b.device != DEVICE_CPU and a.mode == b.mode and a.vendor == b.vendor


def member_handoff_free(mut h: MemberHandoff) raises:
    """Release the slot (after every call that reads it returned: the store's free synchronizes its context). A
    second free is nothing."""
    if h.slot < 0:
        return
    var slot = h.slot
    h.slot = -1
    _ = xp_transport_call(h.store, XP_DEV_FREE, List[Int](), [slot])


def member_handoffs_free(mut blocks: List[MemberHandoff]) -> String:
    """Free every slot of `blocks`, newest first, attempting each even when one fails; the first failure's words
    (empty: none). Never raises: a carrier calls it on its error path too."""
    var failure = String("")
    var i = len(blocks) - 1
    while i >= 0:  # driver-loop: over the carrier's hand-off blocks (one per step)
        try:
            member_handoff_free(blocks[i])
        except error:
            if failure.byte_length() == 0:
                failure = String(error)
        i -= 1
    return failure^
