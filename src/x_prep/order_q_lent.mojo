# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE q OF THE QUANTILE FAMILY LENT ON THE DEVICE (x_prep/order_stats_entry.mojo): the words SP_ORDER_QUANTILE picks from
(each q's float64 bits, high then low: x_prep/order_quantile.mojo QW without ORDER_PICKED) made there, one thread a q, by the
host's own arithmetic (core/soft_f64.mojo: the float32 widened exactly, a percentage divided by 100). One word comes home:
whether every q is in its range. No state."""
from max.gpu import block_dim, block_idx, thread_idx
from core.device_lent import words_home
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.soft_f64 import SF64_ONE, SF64_ZERO, sf64_div, sf64_from_f32, sf64_gt, sf64_is_nan, sf64_lt

comptime _TPB = 64
#: 100.0 as a float64 word
comptime _HUNDRED = UInt64(0x4059000000000000)


def order_q_kernel(q: MutPointer[Float32, MutAnyOrigin], words: MutPointer[UInt32, MutAnyOrigin],
                   refused: MutPointer[UInt32, MutAnyOrigin], count: Int32, percent: Int32):
    var k = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if k >= Int(count):
        return
    var b = sf64_from_f32(q[unsafe_offset=k])
    if percent != 0:
        b = sf64_div(b, _HUNDRED)
    if sf64_is_nan(b) or sf64_lt(b, SF64_ZERO) or sf64_gt(b, SF64_ONE):
        refused[unsafe_offset=0] = UInt32(1)
    words[unsafe_offset=2 * k] = (b >> UInt64(32)).cast[DType.uint32]()
    words[unsafe_offset=2 * k + 1] = (b & UInt64(0xFFFFFFFF)).cast[DType.uint32]()


def order_q_there(q: Int, count: Int, percent: Bool, words: Int, refused: Int) raises -> Bool:
    """The 2 `count` words of the `count` >= 1 float32 at device `q` into device `words`; whether every q is in its range.
    `refused`: one cleared word on the device. Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        sequence_ctx().enqueue_function[order_q_kernel](
            MutPointer[Float32, MutAnyOrigin](unsafe_from_address=q),
            MutPointer[UInt32, MutAnyOrigin](unsafe_from_address=words),
            MutPointer[UInt32, MutAnyOrigin](unsafe_from_address=refused), Int32(count), Int32(1 if percent else 0),
            grid_dim=(count + _TPB - 1) // _TPB, block_dim=_TPB)
        return words_home[DType.uint32](refused, 1)[0] == 0
