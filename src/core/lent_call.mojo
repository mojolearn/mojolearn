# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE CALL'S ARRAYS ON THE DEVICE, FOR AN ENTRY WHOSE BODY TAKES ADDRESSES (lane w923, 2026-12-25). An entry that hands
its arrays to a table of its column by address gives a lent array as a hand-off word (core/device_lent.mojo `LentSlots`),
which the body reads where it lies (core/device_lent.mojo `handed_words`; on an executor, sequence/exec_device.mojo
`exec_in`), and, where an array was lent, gives the address of each 4-byte answer the same way: the answer is a device field
of the RESULT. It holds that module's `LentSlots` and `LentAnswers` and makes no view, buffer or copy of its own.

An ordinary call pays one bit test an array and one test an answer; nothing is allocated for it. State: none."""
from max.gpu.host import DeviceBuffer
from core.device_lent import LentAnswers, LentSlots, publish_words
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_entry_kit import FnResult
from core.fn_f5_shared import f5_addr, f5_field
from core.lent_operand import LENT_RECAST, words_up
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_store import ResultArray
from core.session_context import sequence_ctx


struct LentCall(Movable):
    """Made empty, once a call; `end` after the body's wait. The holder names it after the last run that reads a slot."""
    var slots: LentSlots
    var answers: LentAnswers
    #: the float64 words made of lent float32 arrays (`lend_f64`), kept until the call's last run has waited
    var wide: List[DeviceBuffer[DType.uint64]]
    #: the device address, the element count and the MEMBER dtype of each answer made on the device
    var at: List[Int]
    var counts: List[Int]
    var dtypes: List[Int]

    def __init__(out self):
        self.slots = LentSlots()
        self.answers = LentAnswers(False)
        self.wide = List[DeviceBuffer[DType.uint64]]()
        self.at = List[Int]()
        self.counts = List[Int]()
        self.dtypes = List[Int]()

    def word(mut self, address: Int, count: Int) raises -> Int:
        """The hand-off word of `count` 4-byte elements lent at device `address`; the call answers on the device."""
        self.answers.there = True
        return self.slots.word(address, count, True)

    def lend(mut self, address: Int, count: Int, dtype_word: Int) raises -> Int:
        """The address word the body takes for an array: `word` where its dtype word has the device bit, else its host
        address."""
        return self.word(address, count) if on_device(dtype_word) else address

    def lend_f64(mut self, address: Int, count: Int, dtype_word: Int) raises -> Int:
        """`lend` of `count` numbers the body reads as float64 words: lent float64 ones where they lie, lent float32 ones
        widened on the device by one launch (core/lent_operand.mojo `words_up`: exactly, as a host array's cast is)."""
        if not on_device(dtype_word):
            return address
        if (dtype_word & ~DEVICE_ARRAY_BIT) != MEMBER_F32 or count <= 0:
            return self.word(address, 2 * count)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
        else:
            var words = words_up[DType.uint64](sequence_ctx(), address, count, 1 | (1 << LENT_RECAST), 0)
            var at = Int(words.unsafe_ptr())
            self.wide.append(words^)
            return self.word(at, 2 * count)

    def _made(mut self, address: Int, count: Int, dtype: Int) raises -> Int:
        self.at.append(address)
        self.counts.append(count)
        self.dtypes.append(dtype)
        return self.slots.word(address, count, True)

    def out(mut self, mut r: FnResult, which: Int, shape: List[Int]) raises -> Int:
        """Where the body writes 4-byte output `which` of `r`: its host bytes, or a hand-off word."""
        var address = self.answers.alloc(r, which, shape)
        if not self.answers.there:
            return address
        var count = _count(shape)
        return self._made(address, count, r.dtypes[which]) if count > 0 else address

    def field(mut self, mut fields: List[ResultArray], var name: String, dtype: Int, shape: List[Int],
              zeroed: Bool) raises -> Int:
        """`out` for an entry that builds its field list by hand: the next field of `fields`, of 4-byte dtype `dtype`
        (`zeroed`: a host field's bytes cleared, core/fn_f5_shared.mojo `f5_field`)."""
        if self.answers.there:
            var count = _count(shape)
            if count > 0:
                return self._made(self.answers.make(name^, dtype, shape, 4 * count, len(fields)), count, dtype)
        fields.append(f5_field(name^, dtype, shape, zeroed))
        return f5_addr(fields[len(fields) - 1])

    def keep(self):
        """Named after the last run that reads an array of the call."""
        pass

    def end(mut self, mut fields: List[ResultArray]) raises:
        """The device answers published (one launch each, one wait) and put in their places among `fields`. One length
        test for a call that made none."""
        if len(self.at) == 0:
            return
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var ctx = sequence_ctx()
            for k in range(len(self.at)):  # small-loop(the call's device answers)
                publish_words(ctx, self.at[k], self.counts[k], self.dtypes[k])
            ctx.synchronize()
        self.answers.give_into(fields)


def _count(shape: List[Int]) -> Int:
    var n = 1
    for k in range(len(shape)):  # small-loop(the array's axes: at most 8)
        n *= shape[k]
    return n
