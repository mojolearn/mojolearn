# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FOLDS OF A FIT WHOSE y LIES IN A HAND-OFF SLOT (lane w1143): what a cross-validating meta-estimator (a stack, a
calibration, a chain with a cv, a selector's cross-validation) does with its folds' rows of the targets, the class codes and
the sample weights, and with its folds' answers, where they lie on the device. The one body of each step for every such kind
(ensemble/ensemble_member.mojo, xtrees/calibrated_there.mojo): a fold's rows of one column in a slot of the fold's own,
which every member of that fold reads; the classes those rows hold, counted there, and the fold's own codes where it lacks
one; a fold's answer put in the columns of every class; and the folds' answers in the order of the fit's rows.

Only row numbers go up and only counts come home. No state. COST: once a fold, for a fit given a y in a slot; nothing for any
other fit."""
from core.device_route import DeviceRoute
from core.host_parallel import host_parallelize
from core.fold_x_word import fold_x_word
from core.member_dtypes import MEMBER_F64, MEMBER_I32
from core.io.io_block import MemberBlockParts, member_handoff_block
from core.io.io_core import MemberHandoff, member_handoff_new
from core.io.io_words import member_handoff_class_counts, member_handoff_mapped
from core.io.io_columns import member_handoff_rows
from core.member_predict_dst import MemberLeft, member_handoff_placed
from core.member_set_run import member_slot_drawn
from core.prep_entry_table import xp_transport_call
from core.resident_upload_count import handoff_slot_note
from core.transport_abi import XP_DEV_CREATE, XP_DEV_READ
from core.xp_dev_codes import XP_DEV_LABELS
from std.memory import bitcast


def slot_folds(route: DeviceRoute, word: Int, n: Int, rows_at: List[Int], rows_n: List[Int]) raises -> List[MemberLeft]:
    """Each fold's rows (`rows_n[f]` int32 row numbers at `rows_at[f]`) of the one column of n four-byte words in the hand-off
    slot `word` names, a fit's targets, codes or weights, in a slot a fold (core/member_set_run.mojo `member_slot_drawn`, the
    one row gather of a slot). One launch a fold."""
    var folds = List[MemberLeft](capacity=len(rows_at))
    for f in range(len(rows_at)):  # driver-loop: over the cv folds (one gather each)
        folds.append(MemberLeft(member_slot_drawn(route, word, n, 1, rows_at[f], rows_n[f], 0, 0, False)))
    return folds^


def slot_classes_held(route: DeviceRoute, codes: MemberLeft, k: Int, mut table: List[Int32],
                      unlabelled: Bool = False) raises -> List[Int32]:
    """The classes that the int32 class codes of the slot `codes` holds name, ascending, when they lack one of the `k`, and
    `table` then the k + 1 words that make those the rows' own codes 0, 1, .. (the first word the code -1's, which stays -1);
    else both empty. `unlabelled`: a row may have the code -1, a row of no class. The counts of the classes come home."""
    var blank = 0
    return slot_classes_held(route, codes, k, table, unlabelled, blank)


def slot_classes_held(route: DeviceRoute, codes: MemberLeft, k: Int, mut table: List[Int32], unlabelled: Bool,
                      mut blank: Int) raises -> List[Int32]:
    """`slot_classes_held`, and in `blank` how many of the rows have the code -1 (0 when not `unlabelled`)."""
    var view = codes.slot.view()
    view.dtype = MEMBER_I32
    var counts = List[Int64]()
    if not member_handoff_class_counts(route, view, k, counts, unlabelled):
        raise Error("ValueError: y codes outside [0, n_classes)")
    var first = 1 if unlabelled else 0  # (the rows of no class are counted first)
    blank = Int(counts[0]) if unlabelled else 0
    var held = List[Int32]()
    table = List[Int32](length=k + 1, fill=Int32(-1))
    for c in range(k):  # small-loop(the classes)
        if counts[first + c] > 0:
            table[1 + c] = Int32(len(held))
            held.append(Int32(c))
    if len(held) == k:
        table = List[Int32]()
        return List[Int32]()
    return held^


def slot_folds_held(route: DeviceRoute, k: Int, mut folds: List[MemberLeft],
                    unlabelled: Bool = False) raises -> List[List[Int32]]:
    """Per fold of class codes (`slot_folds`) the classes its rows hold when they lack one of the k (else empty), whose slot
    then holds the fold's own codes (`slot_classes_held`). One counting launch a fold, and one more for a fold that lacks a
    class."""
    var held = List[List[Int32]](capacity=len(folds))
    for f in range(len(folds)):  # driver-loop: over the cv folds (one count each)
        var table = List[Int32]()
        held.append(slot_classes_held(route, folds[f], k, table, unlabelled))
        if len(table) > 0:
            var own = MemberLeft(member_handoff_mapped(route, folds[f].slot.view(), table))
            swap(folds[f].slot, own.slot)  # (the codes of every class go with `own`)
    return held^


def slot_columns_placed(route: DeviceRoute, answer: MemberHandoff, places: List[Int32], k: Int,
                        lowest: Bool) raises -> MemberHandoff:
    """The float32 or (lane w1177) float64 rows of the slot `answer` as k columns, its column q at `places[q]`, in a slot of its
    type the caller frees: a column that nothing is placed at holds 0, or that type's lowest number (`lowest`), as
    scikit-learn fills the classes a fold's answer lacks. One launch; with `lowest` one block more, the answer with that
    number behind it, which every filled column reads."""
    var words = 2 if answer.dtype == MEMBER_F64 else 1  # (the store's words an element)
    var starts = List[Int](length=k * words, fill=-1)
    var steps = List[Int](length=k * words, fill=answer.cols * words)
    for q in range(len(places)):  # small-loop(the placed columns)
        for w in range(words):  # small-loop(an element's words)
            starts[Int(places[q]) * words + w] = q * words + w
    var cells = MemberHandoff()  # (a name for the words the launch reads: a MemberHandoff that ends frees nothing)
    cells.store = answer.store
    cells.slot = answer.slot
    cells.rows = answer.rows
    cells.cols = answer.cols * words
    var joined = MemberLeft(MemberHandoff())
    if lowest and len(places) < k:
        var least = List[Int32]()
        if words == 2:
            var word = bitcast[DType.uint64](Float64.MIN_FINITE)
            least.append(bitcast[DType.int32](UInt32(word & 0xFFFFFFFF)))
            least.append(bitcast[DType.int32](UInt32(word >> 32)))
        else:
            least.append(bitcast[DType.int32](Float32.MIN_FINITE))
        var parts = MemberBlockParts()
        parts.slot(answer.slot, cells.rows * cells.cols)
        parts.host(Int(least.unsafe_ptr()), words)
        joined.slot = member_handoff_block(route, parts)
        _ = len(least)  # read through its address above
        for c in range(k * words):  # small-loop(the columns' words)
            if starts[c] < 0:
                starts[c] = cells.rows * cells.cols + c % words
                steps[c] = 0
        cells.slot = joined.slot.slot
        cells.rows = joined.slot.rows
        cells.cols = 1
    var whole = MemberLeft(member_handoff_new(route, answer.rows, k, answer.dtype))
    member_handoff_placed(route, cells, fold_x_word(whole.slot.slot), answer.rows, starts, steps)
    _ = joined.slot.given()  # read by the launch above
    var made = MemberHandoff()
    swap(made, whole.slot)
    return made^


def slot_codes_by_output(src: MemberHandoff, table: List[Int32]) raises -> MemberHandoff:
    """The rows x columns int32 class codes of the slot `src` as other codes, each column's read through a table of its own
    (`table`: the columns' tables one after another, each as long as the longest), in a slot the caller frees (lane w1177):
    a fold's codes as the classes' of every output. One launch."""
    var h = MemberHandoff()
    h.store = src.store
    h.rows = src.rows
    h.cols = src.cols
    h.dtype = MEMBER_I32
    h.slot = xp_transport_call(h.store, XP_DEV_CREATE, List[Int](), [src.rows * src.cols])
    handoff_slot_note()
    var made = MemberLeft(h^)
    var at: List[Int] = [Int(table.unsafe_ptr())]
    var said = xp_transport_call(src.store, XP_DEV_LABELS, at,
                                 [src.slot, src.rows, src.cols, 0, len(table) // src.cols, 1, made.slot.slot])
    _ = len(table)  # read through its address above
    if said != 0:
        raise Error("mojolearn: internal error (please report it): a classifier named a class its fit did not see")
    var given = MemberHandoff()
    swap(given, made.slot)
    return given^


def slot_words_answered(h: MemberHandoff, dst: Int) raises:
    """The four-byte words of the slot `h` into the host words at `dst`: a fit's own answer, a fitted attribute of a word a
    row (a self-training's transduction_, the row weights a bag's draws are replayed by), which its state keeps on the host;
    no step's input, so not counted as an array brought home (as a classifier's classes_ are not)."""
    if h.rows * h.cols <= 0:
        return
    var into: List[Int] = [dst]
    _ = xp_transport_call(h.store, XP_DEV_READ, into, [h.slot, h.rows * h.cols])


def slot_rows_in_order(route: DeviceRoute, parts: List[MemberLeft], te_at: List[Int], te_n: List[Int], n: Int,
                       total: Int) raises -> MemberHandoff:
    """The cv folds' answers (`parts`: a slot a fold, `te_n[f]` rows x `total`, its test rows in the fold's order) as the fit's
    n rows, each at the row it was held out as (int32 row numbers at `te_at[f]`): the folds joined one behind another, then
    their rows taken on the device by the inverse of the folds' order (the test sides are a partition of the rows). A slot the
    caller frees. Only the row numbers go up. Once per fit."""
    var blocks = MemberBlockParts()
    var firsts = List[Int](capacity=len(te_n))
    var at = 0
    for f in range(len(te_n)):  # driver-loop: over the cv folds
        firsts.append(at)
        if te_n[f] > 0:
            blocks.slot(parts[f].slot.slot, te_n[f] * total)
        at += te_n[f]
    if at != n:
        raise Error("mojolearn: internal error (please report it): a fit's folds hold out " + String(at) + " of "
                    + String(n) + " rows")
    var joined = MemberLeft(member_handoff_block(route, blocks))
    joined.slot.rows = n
    joined.slot.cols = total
    var back = List[Int64](length=n, fill=Int64(0))
    var into = Int(back.unsafe_ptr())
    var held_out = Int(te_at.unsafe_ptr())
    var counts = Int(te_n.unsafe_ptr())
    var starts = Int(firsts.unsafe_ptr())

    def _place(f: Int) {imm into, imm held_out, imm counts, imm starts}:
        var rows = MutPointer[Int32, MutUntrackedOrigin](
            unsafe_from_address=MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=held_out)[unsafe_offset=f])
        var first = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=starts)[unsafe_offset=f]
        var to = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=into)
        for i in range(MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=counts)[unsafe_offset=f]):  # native input marshaling: this fold's row numbers
            var row = Int(rows[unsafe_offset=i])
            to[unsafe_offset=row] = Int64(first + i)

    host_parallelize(_place, len(te_n), n)
    _ = len(te_at)  # the four lists are read and written through their addresses above
    _ = len(te_n)
    _ = len(firsts)
    var ordered = member_handoff_rows(joined.slot, back)
    _ = joined.slot.given()  # read by the gather above
    return ordered^
