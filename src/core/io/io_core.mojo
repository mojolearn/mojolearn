# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DEVICE HAND-OFF's interface: a slot, its view and its word, the questions whether a kind reads or writes one, and
the store calls every carrier makes (make, put, read, write, test, free).

THE BODIES ARE BEHIND THE STORE'S TABLE. What runs on the device is compiled by the one library that owns the store
(x_prep/store_transport_device.mojo; x_prep/device_door.mojo for work of several steps), and reached by one indirect call
through the entry core/store_entry_table.mojo `xp_store_ref` resolves: an edit of such a body rebuilds that library alone.
A function of this directory packs its request and unpacks its answer. NEW WORK is a body there and a wrapper in the topic
file beside this one whose users need it (io_enter, io_words, io_block, io_tests, io_lent, io_fit_output, io_answer,
io_votes, io_columns, io_inspection), or in a new file; this one, which most families import, stays as it is.

THE DEVICE HAND-OFF's one helper (lane w29-device-io, 2026-12-12; the form and its lifetime rule are the module note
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
from core.device_route import DEVICE_CPU, DeviceRoute
from core.entry_table import EntryRef, entry_ref_unresolved
from core.fold_x_word import fold_x_is_wide, fold_x_slot, fold_x_wide_word, fold_x_word
from core.abi.abi_residency import (
    MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_DST_TRANSFORM, MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT,
    MEMBER_DEVICE_X_STEP, MEMBER_DEVICE_X_TRANSFORM,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.abi.abi_core import (
    MEMBER_HOME_HANDOFF, MEMBER_OP_DECISION, MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_SCORE, MEMBER_OP_SCORE_SAMPLES, MEMBER_OP_TRANSFORM, MemberMatrix,
)
from core.prep_entry_table import xp_transport_call
from core.resident_upload_count import handoff_crossing_note, handoff_slot_note
from core.store_entry_table import xp_store_ref
from core.transport_abi import XP_DEV_CREATE, XP_DEV_FINITE, XP_DEV_FREE, XP_DEV_PUT, XP_DEV_READ, XP_DEV_WRITE
from core.xp_dev_tests import XP_DEV_FINITE_WIDE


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


@always_inline
def member_slot_of(view: MemberMatrix) -> Int:
    """The slot a y or a weights view names: its hand-off view's, or its word's (`member_handoff_enter` made it one)."""
    return view.data if view.home == MEMBER_HOME_HANDOFF else fold_x_slot(view.data)


def member_handoff_finite(route: DeviceRoute, view: MemberMatrix) raises -> Bool:
    """Whether every float32 word of the hand-off VIEW is finite, tested on the device (XP_DEV_FINITE); every float64 word
    of a view of MEMBER_F64 (XP_DEV_FINITE_WIDE, lane w1132c)."""
    var store = xp_store_ref(route.mode, route.vendor)
    if (view.dtype & 255) == MEMBER_F64:
        return xp_transport_call(store, XP_DEV_FINITE_WIDE, List[Int](), [view.data, view.rows * view.cols]) != 0
    return xp_transport_call(store, XP_DEV_FINITE, List[Int](), [view.data, view.rows * view.cols]) != 0


def member_handoff_home(route: DeviceRoute, view: MemberMatrix) raises -> List[Float32]:
    """THE FALLBACK out of the device as a list the caller owns: the hand-off VIEW's words, brought home once
    (`member_handoff_read_view`, counted), for a step the member runs over host words. (Lane w1132c) The float64 words of a
    view of MEMBER_F64 as they are, two places each: the caller's view of them keeps that dtype."""
    var home = List[Float32](length=max(view.rows * view.cols * (2 if (view.dtype & 255) == MEMBER_F64 else 1), 1),
                             fill=Float32(0.0))
    member_handoff_read_view(route, view, Int(home.unsafe_ptr()))
    _ = len(home)  # written through its address above
    return home^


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
