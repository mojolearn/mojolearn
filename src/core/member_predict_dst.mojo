# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DEVICE HAND-OFF's dst of a prediction (core/member_abi.mojo MEMBER_DEVICE_DST_PREDICT; lane w1041): the one door
of the member families whose PREDICT / PREDICT_PROBA / DECISION leave their answer in a slot of the hand-off store, as
core/member_device_io.mojo `MemberHanded` is the one door of a prediction's X. (A transform's dst has a door of its own,
core/member_handed_dst.mojo, lane w1042: it writes float32 rows alone and knows a slot its fit makes.)

A slot holds float32 rows (core/member_abi.mojo, audit w1027a): values, probabilities, scores; a kind that publishes them
as float64 rounds each once to float32, to nearest even.

  refuse(estimator, codes, query)  REFUSED IN WORDS: class codes and other integers (`codes`), which every reader of a
                          slot would take for numbers, and a query's answer (`query`: predict_log_proba and the like).
  open_slot(call)         the member's own body writes its answer through THE FOLD X WORD: `call.dst` becomes a dense
                          float32 view whose address is that word, and the entry's one download (core/fold_x_device.mojo
                          `fold_x_emit`, `fold_x_store_into`; core/fold_x_wide.mojo for float64 words) stores into the
                          slot. No word of the answer visits the host.
  open_host(call, dtype)  THE FALLBACK, for an answer that is made in host words: `call.dst` becomes a dense host view
                          of `dtype` (MEMBER_F32 or MEMBER_F64) this value owns; `keep` rounds it to float32 and uploads
                          it once, counted (core/member_device_io.mojo `member_handoff_write_view`: RUC_HANDOFF).
  keep(call)              after the operation returned; nothing for `open_slot`.
  close(call)             the caller's own view back, returned or raised.

A call into host words pays the one compare of `given`. No numerics but the rounding named above."""
from core.member_abi import MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_DEVICE_DST_PREDICT
from core.device_route import DeviceRoute
from core.fold_x_word import fold_x_slot
from core.member_convert import member_convert
from core.prep_entry_table import xp_transport_call
from core.store_entry_table import xp_store_ref
from core.transport_abi import XP_DEV_NARROWED, XP_DEV_PLACED
from core.member_device_io import (
    MemberHandoff, member_device_dst_bit, member_handoff_free, member_handoff_write_view, member_is_handoff, member_x_word,
)


struct MemberPredictDst(Movable):
    """The hand-off dst of one predicting call (module note)."""
    var given: Bool
    var view: MemberMatrix       # the caller's own
    var home: List[Int64]        # `open_host`: the answer's host words, eight bytes an element (any dtype fits)
    var dtype: Int               # ... and their dtype

    def __init__(out self, call: MutPointer[MemberCall, MutUntrackedOrigin], operation: Int):
        self.given = member_is_handoff(call[].dst) and member_device_dst_bit(operation) == MEMBER_DEVICE_DST_PREDICT
        self.view = call[].dst
        self.home = List[Int64]()
        self.dtype = MEMBER_F32

    def _test(self) raises:
        if (self.view.dtype != MEMBER_F32 or self.view.stride != self.view.cols or self.view.offset != 0
                or self.view.rows < 1 or self.view.cols < 1):
            raise Error("TypeError: a member leaves a prediction in a slot of rows x columns float32 words")

    def refuse(self, estimator: String, codes: Bool, query: Bool = False) raises:
        if not self.given:
            return
        if codes:
            raise Error("TypeError: a " + estimator + " member's predict answers class codes or integers, which a "
                        + "hand-off slot of float32 rows does not hold: ask its probabilities or decisions into the "
                        + "slot, or predict into host words")
        if query:
            raise Error("TypeError: a " + estimator + " member leaves no query's answer in a hand-off slot: ask it "
                        + "into host words")

    def open_slot(self, call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
        if not self.given:
            return
        self._test()
        call[].dst = MemberMatrix(member_x_word(self.view), self.view.rows, self.view.cols, MEMBER_F32)

    def open_host(mut self, call: MutPointer[MemberCall, MutUntrackedOrigin], dtype: Int = MEMBER_F32) raises:
        if not self.given:
            return
        self._test()
        self.dtype = dtype
        self.home = List[Int64](length=self.view.rows * self.view.cols, fill=Int64(0))
        call[].dst = MemberMatrix(Int(self.home.unsafe_ptr()), self.view.rows, self.view.cols, dtype)

    def keep(mut self, call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
        if not self.given or len(self.home) == 0:
            return
        var rows = self.view.rows
        var cols = self.view.cols
        if self.dtype == MEMBER_F64:
            var narrow = List[Float32](length=rows * cols, fill=Float32(0))
            member_convert(Int(self.home.unsafe_ptr()), MEMBER_F64, cols, Int(narrow.unsafe_ptr()), MEMBER_F32, rows,
                           cols, False)
            member_handoff_write_view(call[].route, self.view, Int(narrow.unsafe_ptr()))
            _ = len(narrow)  # written and read through its address above
        else:
            member_handoff_write_view(call[].route, self.view, Int(self.home.unsafe_ptr()))
        _ = len(self.home)  # written by the member and read above

    def close(self, call: MutPointer[MemberCall, MutUntrackedOrigin]):
        if self.given:
            call[].dst = self.view


struct MemberLeft(Movable):
    """A slot of one call's own (a step of a prediction left on the device for the next), freed when this value ends,
    returned or raised; `MemberHandoff()`: none."""
    var slot: MemberHandoff

    def __init__(out self, var slot: MemberHandoff):
        self.slot = slot^

    def __deinit__(deinit self):
        try:
            member_handoff_free(self.slot)  # (nothing without one)
        except:
            pass  # (the call's own answer or refusal stands; the store keeps the slot)


def member_handoff_narrowed(route: DeviceRoute, src: MemberHandoff, dst: Int, words: Int) raises:
    """The slot the negative word `dst` names holds the `words` float64 words of `src` (two of its words each) as float32,
    rounded once, on the device (XP_DEV_NARROWED). One store call."""
    _ = xp_transport_call(xp_store_ref(route.mode, route.vendor), XP_DEV_NARROWED, List[Int](),
                          [src.slot, words, fold_x_slot(dst)])


def member_handoff_placed(route: DeviceRoute, src: MemberHandoff, dst: Int, rows: Int, starts: List[Int64],
                          steps: List[Int64]) raises:
    """The slot the negative word `dst` names holds rows x len(starts) four-byte words: column c read from `src` at
    starts[c] + row * steps[c], or 0 for a negative start (XP_DEV_PLACED, x_prep/placed_device.mojo): a kernel's class
    blocks in a member's own column layout, on the device. One store call."""
    var at: List[Int] = [Int(starts.unsafe_ptr()), Int(steps.unsafe_ptr())]
    _ = xp_transport_call(xp_store_ref(route.mode, route.vendor), XP_DEV_PLACED, at,
                          [src.slot, src.rows * src.cols, rows, len(starts), fold_x_slot(dst)])
    _ = len(starts)  # read through their addresses above
    _ = len(steps)
