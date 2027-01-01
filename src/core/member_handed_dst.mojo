# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DEVICE HAND-OFF's dst, one door for every member family (lanes w1042 and w1041, folded by audit w1041a;
core/member_abi.mojo MEMBER_DEVICE_DST_TRANSFORM and MEMBER_DEVICE_DST_PREDICT, core/member_device_io.mojo).

`MemberHandedDst` is to `call.dst` what `MemberHanded` is to `call.x`: the family's ABI entry opens it before its
operation and closes it after, returned or raised. While it is open a hand-off dst is a view whose address is THE FOLD X
WORD of its slot (negative), so the family's shape tests, its request words and its kernel's one download
(core/fold_x_device.mojo `fold_x_emit`, `fold_x_store_into`; core/fold_x_wide.mojo for float64 words; or the family's own
slot-aware download) take the slot where they took a host address, and no code between them changes. A call with a host
dst pays one compare; a dst whose slot the fit makes (MEMBER_SLOT_UNMADE) is left to the family, whose fit answers it.

A TRANSFORM's dst (and a FIT's own transform output) is opened by the constructor that takes the estimator's name. A
PREDICTION's is opened by the family, which alone knows what its answer is (`predicts`):

  refuse(estimator, codes, query)  REFUSED IN WORDS: class codes and other integers (`codes`), which every reader of a
                          slot would take for numbers, and a query's answer (`query`: predict_log_proba and the like).
  open_codes(call)        asked first by a family that writes its codes into a slot of INT32 words (lane w1132b): whether the
                          dst is one, and then opened for the member's own body.
  open_slot(call)         the member's own body writes its answer through the word. No word of it visits the host.
  open_host(call, dtype)  THE FALLBACK, for an answer that is made in host words: `call.dst` becomes a dense host view
                          of `dtype` (MEMBER_F32 or MEMBER_F64) this value owns; `keep` rounds it to float32 and uploads
                          it once, counted (core/member_device_io.mojo `member_handoff_write_view`: RUC_HANDOFF, and in
                          the call's own `crossed`).
  keep(call)              after the operation returned; nothing for `open_slot`.

A slot holds float32 rows (core/member_abi.mojo, audit w1027a): values, probabilities, scores; a kind that publishes them
as float64 rounds each once to float32, to nearest even, or, given a slot of float64 words (its dtype MEMBER_F64; only where
its OUTPUTS says so), writes them there unrounded. No other numerics.

`MemberMadeSlot`: the slot a fit makes for its own training output, fills and answers (MEMBER_FIT_OUTPUT_SLOT)."""
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_HOME_HANDOFF, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_TRANSFORM,
    MEMBER_OP_INVERSE_TRANSFORM, MEMBER_FAMILY_QUERY,
)
from core.abi.abi_residency import MEMBER_DEVICE_DST_PREDICT
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.abi.abi_sparse import MEMBER_X_CSR
from core.member_convert import member_convert
from core.io.io_core import (
    MemberHandoff, member_device_dst_bit, member_handoff_free, member_handoff_new, member_handoff_write_view,
    member_x_word,
)
from core.io.io_fit_output import member_handoff_adopt, member_slot_asked


@always_inline
def _answers(call: MutPointer[MemberCall, MutUntrackedOrigin], operation: Int) -> Int:
    """The operation whose answer the call's dst takes: a FIT asked for its PREDICT output (fit_predict: the training rows'
    int32 labels; lane w1144) writes a prediction, opened by the family as PREDICT's own (`open_codes`)."""
    return MEMBER_OP_PREDICT if operation == MEMBER_OP_FIT and call[].fit_output == MEMBER_OP_PREDICT else operation


struct MemberHandedDst(Movable):
    """The caller's dst while a hand-off one stands in `call.dst` as its address word (module note)."""
    var given: Bool
    var predicts: Bool           # ... of a prediction: the family refuses or opens it
    var saved: MemberMatrix
    var home: List[Int64]        # `open_host`: the answer's host words, eight bytes an element (any dtype fits)
    var dtype: Int               # ... and their dtype

    def __init__(out self, call: MutPointer[MemberCall, MutUntrackedOrigin], operation: Int, estimator: StaticString,
                 predicts: Bool = False) raises:
        """The door of a family that writes a transform's hand-off dst, opened here; with `predicts` a prediction's too,
        which the family opens."""
        self.saved = call[].dst
        self.given = call[].dst.home == MEMBER_HOME_HANDOFF and call[].dst.data >= 0
        self.predicts = predicts and self.given and member_device_dst_bit(_answers(call, operation)) == MEMBER_DEVICE_DST_PREDICT
        self.home = List[Int64]()
        self.dtype = MEMBER_F32
        if self.given and not self.predicts:
            _dst_enter(call, operation, estimator)

    def __init__(out self, call: MutPointer[MemberCall, MutUntrackedOrigin], operation: Int):
        """The door of a family that writes a prediction's hand-off dst alone."""
        self.saved = call[].dst
        self.given = (call[].dst.home == MEMBER_HOME_HANDOFF
                      and member_device_dst_bit(_answers(call, operation)) == MEMBER_DEVICE_DST_PREDICT)
        self.predicts = self.given
        self.home = List[Int64]()
        self.dtype = MEMBER_F32

    def _test(self, wide: Bool = False) raises:
        if ((self.saved.dtype != MEMBER_F32 and not (wide and self.saved.dtype == MEMBER_F64))
                or self.saved.stride != self.saved.cols or self.saved.offset != 0
                or self.saved.rows < 1 or self.saved.cols < 1):
            raise Error("TypeError: a member leaves a prediction in a slot of rows x columns float32 words")

    def refuse(self, estimator: String, codes: Bool, query: Bool = False) raises:
        if not self.predicts:
            return
        if codes:
            raise Error("TypeError: a " + estimator + " member's predict answers class codes or integers, which a "
                        + "hand-off slot of float32 rows does not hold: ask its probabilities or decisions into the "
                        + "slot, or predict into host words")
        if query:
            raise Error("TypeError: a " + estimator + " member leaves no query's answer in a hand-off slot: ask it "
                        + "into host words")

    def open_codes(self, call: MutPointer[MemberCall, MutUntrackedOrigin]) raises -> Bool:
        """A PREDICT's int32 slot (core/member_abi.mojo MEMBER_DEVICE_DST_CODES; lane w1132b), opened: the family's body
        writes its class codes or labels through the word as int32 words (core/fold_x_device.mojo `fold_x_emit`). False,
        and nothing opened, for any other dst: `refuse` and `open_slot` then stand as they did. A family without the bit
        never asks, and its `open_slot` refuses such a dst. Two compares."""
        if not self.predicts or self.saved.dtype != MEMBER_I32:
            return False
        # (a fit's flags are the family's own there: a fit_predict is no query)
        if (self.saved.stride != self.saved.cols or self.saved.offset != 0 or self.saved.rows < 1 or self.saved.cols < 1
                or ((call[].flags & MEMBER_FAMILY_QUERY) != 0 and call[].fit_output != MEMBER_OP_PREDICT)):
            raise Error("TypeError: a member leaves a predict's codes in a slot of rows x columns int32 words")
        call[].dst = MemberMatrix(member_x_word(self.saved), self.saved.rows, self.saved.cols, MEMBER_I32)
        return True

    def open_slot(self, call: MutPointer[MemberCall, MutUntrackedOrigin], wide: Bool = False) raises:
        """`wide` (lane w1184): the family computes this answer in float64 and leaves its words as they are in a slot of
        FLOAT64 words too, as its OUTPUTS says (`member_second_there`); by any other family such a slot is refused."""
        if not self.predicts:
            return
        self._test(wide)
        call[].dst = MemberMatrix(member_x_word(self.saved), self.saved.rows, self.saved.cols, self.saved.dtype)

    def open_host(mut self, call: MutPointer[MemberCall, MutUntrackedOrigin], dtype: Int = MEMBER_F32) raises:
        if not self.predicts:
            return
        self._test()
        self.dtype = dtype
        self.home = List[Int64](length=self.saved.rows * self.saved.cols, fill=Int64(0))
        call[].dst = MemberMatrix(Int(self.home.unsafe_ptr()), self.saved.rows, self.saved.cols, dtype)

    def keep(mut self, call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
        if not self.predicts or len(self.home) == 0:
            return
        var rows = self.saved.rows
        var cols = self.saved.cols
        var address = Int(self.home.unsafe_ptr())
        if self.dtype == MEMBER_F64:
            var narrow = List[Float32](length=rows * cols, fill=Float32(0))
            var into = Int(narrow.unsafe_ptr())
            member_convert(address, MEMBER_F64, cols, into, MEMBER_F32, rows, cols, False)
            member_handoff_write_view(call[].route, self.saved, into)
            _ = len(narrow)  # written and read through its address above
        else:
            member_handoff_write_view(call[].route, self.saved, address)
        call[].crossed += 1
        _ = len(self.home)  # written by the member and read above

    def close(self, call: MutPointer[MemberCall, MutUntrackedOrigin], done: Bool = True):
        """The caller's view back in `call.dst`. `done` False: the operation raised; a slot its fit had already answered
        (`MemberMadeSlot.answer`) is freed, for the caller of a fit that raises is given none."""
        if self.given:
            call[].dst = self.saved
        elif not done and member_slot_asked(self.saved) and call[].dst.home == MEMBER_HOME_HANDOFF and call[].dst.data >= 0:
            try:
                var left = member_handoff_adopt(call[].route, call[].dst)
                member_handoff_free(left)
            except:
                pass  # (the fit's own refusal stands)
            call[].dst = self.saved


struct MemberHandedSecond(Movable):
    """THE SECOND OUTPUT OF A CALL IN A SLOT (lane w1132c): the slot's word in `call.y` while the operation runs, as the
    first one's stands in `call.dst`. Asked only of a state whose OUTPUTS says so (`member_second_there`), float32 rows, or
    int32 ones for an output of whole numbers, which its caller widens. One compare for a host second output."""
    var given: Bool
    var saved: MemberMatrix

    def __init__(out self, call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
        self.saved = call[].y
        self.given = call[].y.home == MEMBER_HOME_HANDOFF
        if self.given:
            var y = self.saved
            if (y.dtype != MEMBER_F32 and y.dtype != MEMBER_I32) or y.stride != y.cols or y.offset != 0 or y.rows < 1:
                raise Error("TypeError: a member leaves its second output in a slot of rows x columns float32 or int32 words")
            call[].y = MemberMatrix(member_x_word(y), y.rows, y.cols, y.dtype)

    def close(self, call: MutPointer[MemberCall, MutUntrackedOrigin]):
        if self.given:
            call[].y = self.saved


@always_inline
def member_second_there(call: MutPointer[MemberCall, MutUntrackedOrigin]):
    """An OUTPUTS answer: this operation writes both of its outputs in hand-off slots (the first float32 rows or int32
    labels, the second as `MemberHandedSecond` says), in the sizing call's own `y`, which no OUTPUTS reads the home of.
    core/member_host_door.mojo `member_host_call_result` then gives it two. Every bit of the capability word is taken. Of an
    operation of ONE output whose dtype is float64: it writes that output in a slot of float64 words (rows x columns, dtype
    float64), computed in float64 (a vote's sums). Of a query of ONE float32 output (lane w1132d: ARIMA's forecast(steps)):
    it writes that in a slot of float32 rows, as the plain operation's bit says of the operation itself."""
    call[].y.home = MEMBER_HOME_HANDOFF


def _dst_enter(call: MutPointer[MemberCall, MutUntrackedOrigin], operation: Int, estimator: StaticString) raises:
    var dst = call[].dst
    # (an inverse_transform too, lane w1132c: the families whose one download serves both are asked it,
    # core/member_host_door.mojo `member_answers_there`)
    if (operation != MEMBER_OP_TRANSFORM and operation != MEMBER_OP_INVERSE_TRANSFORM
            and (operation != MEMBER_OP_FIT or call[].fit_output != MEMBER_OP_TRANSFORM)):
        raise Error("TypeError: a " + String(estimator) + " member writes a hand-off dst in transform, inverse_transform and "
                    + "fit_transform alone")
    if call[].row_index.rows > 0 or call[].column_index.rows > 0 or (call[].flags & MEMBER_X_CSR) != 0:
        raise Error("TypeError: a " + String(estimator) + " member writes a hand-off dst for a dense X read whole")
    if dst.dtype != MEMBER_F32 or dst.stride != dst.cols or dst.offset != 0 or dst.rows <= 0:
        raise Error("TypeError: a " + String(estimator) + " member writes a hand-off dst as float32 rows")
    call[].dst = MemberMatrix(member_x_word(dst), dst.rows, dst.cols)


struct MemberMadeSlot(Movable):
    """The slot a fit makes for its own training output (core/member_abi.mojo MEMBER_FIT_OUTPUT_SLOT), the fit's until
    `answer` gives it to the caller: a fit that raises before that frees it when this value ends. A fit that was not
    asked for one (`asked` False) holds none: three compares, once per fit."""
    var asked: Bool
    var slot: MemberHandoff
    var cols: Int

    def __init__(out self, call: MutPointer[MemberCall, MutUntrackedOrigin], rows: Int, cols: Int) raises:
        """The slot of rows x cols float32 words, made now that the fit knows the width; none for an output of no word."""
        self.asked = call[].fit_output == MEMBER_OP_TRANSFORM and member_slot_asked(call[].dst)
        self.cols = cols
        if self.asked and rows * cols > 0:
            self.slot = member_handoff_new(call[].route, rows, cols)
        else:
            self.slot = MemberHandoff()

    def word(self) -> Int:
        """The slot's address word, where the fit's entry takes its output's host address; 0 with no slot."""
        return member_x_word(self.slot.view()) if self.slot.given() else 0

    def answer(mut self, call: MutPointer[MemberCall, MutUntrackedOrigin]):
        """The slot (or, with none, the unmade one) and the width in `call.dst`: the caller owns it from here."""
        if self.slot.given():
            call[].dst = self.slot.view()
            self.slot.slot = -1
        else:
            call[].dst.cols = self.cols
            call[].dst.stride = self.cols
        call[].out_cols = self.cols

    def __deinit__(deinit self):
        if self.slot.given():
            try:
                member_handoff_free(self.slot)
            except:
                pass  # (the fit's own refusal stands)
