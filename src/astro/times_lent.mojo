# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A PROPAGATION'S OUTPUT TIMES LENT ON THE DEVICE (astro/astro_fn_entry.mojo `_propagate`): astro/orbit.mojo
`astro_times_check`'s two rules by one launch on the session's queue, one thread a time; two flags and the last time come
home, once per call. No state."""
from max.gpu import block_dim, block_idx, thread_idx
from astro.math import FPtr, as_finite
from core.device_lent import device_view
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.transfer import transfer_download_list

comptime _TPB = 256
comptime _NOT_FINITE = 0
comptime _FALLS = 1


def times_check_kernel(te: FPtr, flags: MutPointer[Int32, MutAnyOrigin], count: Int64, t0: Float32):
    """One time a thread: 1 in flag 0 where it is not finite, in flag 1 where it is below the one before it (t0 for the
    first)."""
    var k = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if k >= Int(count):
        return
    var v = te[unsafe_offset=k]
    if not as_finite(v) or v != v:
        flags[unsafe_offset=_NOT_FINITE] = Int32(1)
        return
    var before = t0
    if k > 0:
        before = te[unsafe_offset=k - 1]
    if v < before:
        flags[unsafe_offset=_FALLS] = Int32(1)


def times_check_there(times: Int, count: Int, t0: Float64) raises -> Float32:
    """The `count` >= 1 times at device `times` refused as `astro_times_check` refuses host ones; the last one. Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = sequence_ctx()
        var te = device_view[DType.float32](ctx, times, count)
        var flags = ctx.enqueue_create_buffer[DType.int32](2)
        ctx.enqueue_memset(flags, Int32(0))
        ctx.enqueue_function[times_check_kernel](
            te.unsafe_ptr(), flags.unsafe_ptr(), Int64(count), Float32(t0),
            grid_dim=(count + _TPB - 1) // _TPB, block_dim=_TPB)
        var last = List[Float32](length=1, fill=Float32(0))
        var end = device_view[DType.float32](ctx, times + 4 * (count - 1), 1)
        ctx.enqueue_copy(dst_ptr=last.unsafe_ptr(), src_buf=end)
        var found = transfer_download_list[DType.int32](ctx, flags, 2)  # (the call's one wait for both)
        _ = flags^
        _ = te^  # views, read by the launch and the copy above
        _ = end^
        if found[_NOT_FINITE] != 0:
            raise Error("ValueError: t_eval must be finite")
        if found[_FALLS] != 0:
            raise Error("ValueError: t_eval must be non-decreasing and not before t0")
        return last[0]
