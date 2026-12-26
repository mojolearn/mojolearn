# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CAUSAL FUNCTIONS' ARRAYS LENT ON THE DEVICE (lane w923, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d)
T2): what causal/fn_entry.mojo does with an array the generic call lent where it lies (core/device_write.mojo `on_device`),
before the one request of the call. THE ADDRESS WORD of such an array in the request is NEGATIVE:

  a vector (treatment, propensity, y_true, uplift; float32 lent, float64 words read)
                 minus the device address of its n float64 words, made by one launch from the float32 ones
                 (core/lent_operand.mojo `words_up`, the exact widening the host's cast is): causal/device.mojo `up64`
                 reads them there
  a matrix (X, X_pred; float32)
                 the hand-off word of a slot that is the lent words (core/device_lent.mojo `LentSlots`): causal/device.mojo
                 `up32` and the LogisticRegression member's fit read it as every hand-off X

`vector_marks` asks of such a vector what the host's scans ask (causal/common.mojo `any_not_binary`, `count_treated`,
`any_outside_open_unit`): one launch, one word home. Reached by a lent array only. No state."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer
from core.device_lent import LentSlots, device_view
from core.lent_operand import LENT_RECAST, words_up
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx

#: what `vector_marks` answers, OR-ed
comptime MARK_NOT_BINARY = 1
comptime MARK_ZERO = 2
comptime MARK_ONE = 4
#: a word not strictly inside (0, 1)
comptime MARK_OUTSIDE = 8

comptime _TPB = 256
#: words a thread reads (core/device_lent.mojo `lent_marks_kernel`'s run)
comptime _RUN = 64
#: the word of 1.0
comptime _ONE = UInt64(0x3FF0000000000000)


def k_vector_marks(words: MutPointer[UInt64, MutAnyOrigin], flags: MutPointer[Int32, MutAnyOrigin], count: Int64):
    """One thread a run of `_RUN` finite float64 words, by integer tests: 1 stored in the flag of each mark a word has.
    Only 1 is ever stored, so the threads' order does not matter."""
    var n = Int(count)
    var lo = (Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)) * _RUN
    var found = 0
    for i in range(lo, min(lo + _RUN, n)):
        var w = words.unsafe_load(i)
        if (w & UInt64(0x7FFFFFFFFFFFFFFF)) == UInt64(0):
            found |= MARK_ZERO | MARK_OUTSIDE
        elif w == _ONE:
            found |= MARK_ONE | MARK_OUTSIDE
        else:
            # (a word below zero has the sign bit, so it is above 1.0's word)
            found |= MARK_NOT_BINARY | (MARK_OUTSIDE if w > _ONE else 0)
    if (found & MARK_NOT_BINARY) != 0:
        flags.unsafe_store(0, Int32(1))
    if (found & MARK_ZERO) != 0:
        flags.unsafe_store(1, Int32(1))
    if (found & MARK_ONE) != 0:
        flags.unsafe_store(2, Int32(1))
    if (found & MARK_OUTSIDE) != 0:
        flags.unsafe_store(3, Int32(1))


def vector_marks(word: Int, n: Int) raises -> Int:
    """The marks of the n > 0 float64 words a vector's negative address word names (module note). Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = sequence_ctx()
        var there = device_view[DType.uint64](ctx, -word, n)
        var flags = ctx.enqueue_create_buffer[DType.int32](4)
        ctx.enqueue_memset(flags, Int32(0))
        ctx.enqueue_function[k_vector_marks](there.unsafe_ptr(), flags.unsafe_ptr(), Int64(n),
                                             grid_dim=(n + _RUN * _TPB - 1) // (_RUN * _TPB), block_dim=_TPB)
        var home = List[Int32](length=4, fill=Int32(0))
        ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=flags)
        ctx.synchronize()
        _ = flags^  # written by the launch and read by the copy: named after the wait
        _ = there^
        var found = 0
        for k in range(4):  # small-loop(the four flags)
            if home[k] != 0:
                found |= 1 << k
        return found


struct CausalLent(Movable):
    """What one call holds for its lent arrays until its last run has waited: the widened vectors and the matrices' slots.
    A call of host arrays holds two empty lists."""
    var wide: List[DeviceBuffer[DType.uint64]]
    var slots: LentSlots

    def __init__(out self):
        self.wide = List[DeviceBuffer[DType.uint64]]()
        self.slots = LentSlots()

    def vector(mut self, address: Int, n: Int) raises -> Int:
        """The address word of a vector of n float32 words lent at device `address`."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
        else:
            var words = words_up[DType.uint64](sequence_ctx(), address, n, 1 | (1 << LENT_RECAST), 0)
            var at = Int(words.unsafe_ptr())
            self.wide.append(words^)
            return -at

    def matrix(mut self, address: Int, words: Int) raises -> Int:
        """The address word of a matrix of `words` float32 words lent at device `address`."""
        return self.slots.word(address, words, True)

    def keep(self):
        """Named after the last run that reads a lent array."""
        pass
