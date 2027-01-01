# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A supervised fit's y and sample weights in slots: tested, counted, coded, mapped and weighed where they lie."""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.fold_x_word import fold_x_slot
from core.io.door_numbers import DOOR_LABEL_CODES, DOOR_RECODED
from core.io.io_core import MemberHandoff, member_slot_of
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.abi.abi_core import MEMBER_HOME_HANDOFF, MemberMatrix
from core.prep_entry_table import xp_transport_call
from core.resident_upload_count import handoff_slot_note
from core.store_entry_table import xp_store_ref
from core.xp_dev_codes import XP_DEV_CODES_MAPPED, XP_DEV_INTS_F32
from core.xp_dev_door import XP_DEV_DOOR
from core.xp_dev_fit_words import XP_DEV_CLASS_COUNTS, XP_DEV_CLASS_WEIGHT_ROWS, XP_DEV_WEIGHT_MARKS
from core.xp_dev_steps import XP_DEV_STEPS_FILLED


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
    the old one is freed (x_prep/device_door.mojo DOOR_RECODED: one store call). Once per admission that numbers a fit's
    classes again."""
    var table = List[Int32](capacity=len(place) + 1)
    table.append(Int32(-1))
    for c in range(len(place)):  # small-loop(the classes)
        table.append(place[c])
    var rows = h.rows * h.cols
    var at: List[Int] = [Int(table.unsafe_ptr())]
    var slot = xp_transport_call(h.store, XP_DEV_DOOR, at, [DOOR_RECODED, h.slot, rows, len(place)])
    _ = len(table)  # read through its address above
    if slot < 0:
        raise Error("mojolearn: internal error (please report it): class codes in a slot lie outside the " + String(len(place))
                    + " classes they were made of")
    h.slot = slot
    h.rows = rows
    h.cols = 1
    h.dtype = MEMBER_F32
    handoff_slot_note()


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
    (x_prep/device_door.mojo DOOR_LABEL_CODES: one store call), as an int32 slot the caller frees; `classes` the distinct
    labels' 64-bit words, ascending (float64 bits, or int64 values). A label that is no class (a NaN, an infinity, and,
    without `any_finite`, a fraction): a value with no slot."""
    var h = MemberHandoff()
    h.store = xp_store_ref(route.mode, route.vendor)
    h.rows = y.rows * y.cols
    h.cols = 1
    var at: List[Int] = [Int(MutPointer(to=classes))]
    h.slot = xp_transport_call(h.store, XP_DEV_DOOR, at,
                               [DOOR_LABEL_CODES, y.data, h.rows, 1 if y.dtype == MEMBER_I32 else (3 if any_finite else 0)])
    _ = len(classes)  # filled through its address above
    if h.slot >= 0:
        handoff_slot_note()
    return h^
