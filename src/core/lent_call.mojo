# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE CALL GIVEN ARRAYS ON THE DEVICE, FOR AN ENTRY THAT RUNS A TABLE OR A KIT OF ITS COLUMN (lanes w890, w923, w928,
2026-12-25). `LentCall` is the one record of it: which inputs lie there, the slots and the answers of core/device_lent.mojo
(`LentSlots`, `LentAnswers`), and the words the call made. It makes no view, buffer or copy of its own beside theirs.

An array goes to the body in one of two forms, by what the body takes:

  its ADDRESS   the linear algebra's kits and tables (gemm/linalg_fn_entry.mojo, x_decomp/fn_entry.mojo, decomposition/), whose
                context is the session's queue: `lies` names the inputs there, `finite` tests one where it lies, `make` a
                float32 field, `fill` one no launch writes, `give` the end of the call (the kit has published the fields)
  a HAND-OFF WORD   a body that reads a slot (core/device_lent.mojo `handed_words`; on an executor, sequence/exec_device.mojo
                `exec_in`): `word`, `lend`, `lend_f64` of an input, `out` and `field` of a 4-byte answer, `end` (publishes)

An ordinary call pays one bit test an array and one test an answer; nothing is allocated for it. State: none."""
from max.gpu.host import DeviceBuffer
from core.admitted_finite_status import enqueue_finite_word
from core.device_lent import LentAnswers, LentSlots, device_view, publish_words
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.device_zero import enqueue_fill_addr
from core.fn_entry_kit import FnResult
from core.fn_f5_shared import f5_addr, f5_field
from core.host_finite_scan import host_all_finite_f32_strided
from core.lent_operand import LENT_RECAST, words_up
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_store import ResultArray, result_shaped
from core.session_context import sequence_ctx


@always_inline
def lent_inputs(first: Int, second: Int, first_address: Int, second_address: Int) -> Int:
    """Bit 0: the array whose dtype word is `first` lies on the device; bit 1: `second`'s. An array of no element has no
    address and is never read."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return 0
    return (1 if on_device(first) and first_address != 0 else 0) | (2 if on_device(second) and second_address != 0 else 0)


def lent_finite(address: Int, count: Int) raises -> Bool:
    """Whether the `count` float32 words at device `address` are finite: tested there, one word to the host. Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        if count < 1:
            return True
        var ctx = sequence_ctx()
        var words = device_view[DType.float32](ctx, address, count)
        var status = ctx.enqueue_create_buffer[DType.int32](1)
        enqueue_finite_word(ctx, words.unsafe_ptr(), count, status, 0)
        var home = List[Int32](length=1, fill=Int32(0))
        ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=status)
        ctx.synchronize()
        _ = status^  # written by the launch and read by the copy: named after the wait
        _ = words^
        return home[0] == 0


def lent_fill(address: Int, count: Int, value: Float32) raises:
    """`value` in the `count` float32 words of an answer at device `address`. Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: an answer on a device in the CPU library")
    else:
        if count > 0:
            var ctx = sequence_ctx()
            enqueue_fill_addr[DType.float32](ctx, address, count, value)
            ctx.synchronize()


struct LentCall(Movable):
    """Made once a call. The holder names it after the last run that reads an array of it; a call that raises gives the words
    back on its way out."""
    #: `lent_inputs`, input k at bit k; 0: a call given host arrays (the hand-off form counts none here)
    var there: Int
    var slots: LentSlots
    #: the device answers, and the words the run makes for itself (`LentAnswers.room`)
    var made: LentAnswers
    #: the float64 words made of lent float32 arrays (`lend_f64`), kept until the call's last run has waited
    var wide: List[DeviceBuffer[DType.uint64]]
    #: the device address, the element count and the MEMBER dtype of each answer given as a hand-off word (`end` publishes them)
    var at: List[Int]
    var counts: List[Int]
    var dtypes: List[Int]

    def __init__(out self, there: Int = 0):
        self.there = there
        self.slots = LentSlots()
        self.made = LentAnswers(there != 0)
        self.wide = List[DeviceBuffer[DType.uint64]]()
        self.at = List[Int]()
        self.counts = List[Int]()
        self.dtypes = List[Int]()

    # ---- by address

    @always_inline
    def lies(self, which: Int) -> Bool:
        """Input `which` lies on the device."""
        return (self.there >> which) & 1 != 0

    def finite(self, which: Int, address: Int, count: Int) raises -> Bool:
        """Whether the count float32 words of input `which` are finite, tested where they lie (true for none)."""
        if count == 0:
            return True
        if self.lies(which):
            return lent_finite(address, count)
        return host_all_finite_f32_strided(address, count * 4, 4, 1, count)

    def make(mut self, mut fields: List[ResultArray], var name: String, shape: List[Int]) raises -> Int:
        """The float32 field `name` in device memory: its address. An empty one is a host field (address 0)."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var count = _count(shape)
            if count > 0:
                return self.made.make(name^, MEMBER_F32, shape, 4 * count, len(fields))
        fields.append(result_shaped(name^, MEMBER_F32, shape, List[UInt8](length=8, fill=UInt8(0))))
        return 0

    def give(mut self, mut fields: List[ResultArray]) raises:
        """The end of the call: the made fields moved into `fields`, each at its place."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            self.made.give_into(fields)

    # ---- by hand-off word

    def word(mut self, address: Int, count: Int) raises -> Int:
        """The hand-off word of `count` 4-byte elements lent at device `address`; the call answers on the device."""
        self.made.there = True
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

    def _handed(mut self, address: Int, count: Int, dtype: Int) raises -> Int:
        self.at.append(address)
        self.counts.append(count)
        self.dtypes.append(dtype)
        return self.slots.word(address, count, True)

    def out(mut self, mut r: FnResult, which: Int, shape: List[Int]) raises -> Int:
        """Where the body writes 4-byte output `which` of `r`: its host bytes, or a hand-off word."""
        var address = self.made.alloc(r, which, shape)
        if not self.made.there:
            return address
        var count = _count(shape)
        return self._handed(address, count, r.dtypes[which]) if count > 0 else address

    def field(mut self, mut fields: List[ResultArray], var name: String, dtype: Int, shape: List[Int],
              zeroed: Bool) raises -> Int:
        """`out` for an entry that builds its field list by hand: the next field of `fields`, of 4-byte dtype `dtype`
        (`zeroed`: a host field's bytes cleared, core/fn_f5_shared.mojo `f5_field`)."""
        if self.made.there:
            var count = _count(shape)
            if count > 0:
                return self._handed(self.made.make(name^, dtype, shape, 4 * count, len(fields)), count, dtype)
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
        self.made.give_into(fields)


def _count(shape: List[Int]) -> Int:
    var n = 1
    for k in range(len(shape)):  # small-loop(the array's axes: at most 8)
        n *= shape[k]
    return n
