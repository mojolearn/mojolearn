# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TESTS OF A SLOT OF FLOAT64 WORDS (lane w1132c; core/fold_x_word.mojo `fold_x_wide_word`), and the comparison of a
column in a slot, float32 or float64, with a host column or with 0: what a survival fit asks of its durations before it
runs (positive, after their entry times). One launch, a thread a word, and one status word home. No state."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx

from core.device_zero import enqueue_fill
from core.soft_f64 import sf64_from_f32, sf64_lt
from x_prep.pass_grid import PASS_TPB as _TPB, pass_grid as _grid
from x_prep.store_slot import x_prep_ctx, X_PREP_STORE

comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _U32P = MutPointer[UInt32, MutAnyOrigin]
comptime _U64P = MutPointer[UInt64, MutAnyOrigin]


@always_inline
def _wide_word(src: _U32P, i: Int) -> UInt64:
    """Element i of a slot of float64 words: two of its words, the low one first."""
    return UInt64(src[unsafe_offset=2 * i]) | (UInt64(src[unsafe_offset=2 * i + 1]) << 32)


def wide_nonfinite_kernel(src: _U32P, n: Int64, status: _I32P):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        if ((_wide_word(src, i) >> 52) & 0x7FF) == 0x7FF:
            status[unsafe_offset=0] = Int32(1)  # (every writer stores 1)
        i += Int(grid_dim.x) * Int(block_dim.x)


def below_kernel(src: _U32P, wide: Int32, values: _U64P, given: Int32, strict: Int32, n: Int64, status: _I32P):
    """Sets the status word where element i, as float64, is below values[i] (0 when none is `given`), or equal to it too
    when not `strict`. Both are finite (the caller tested them)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        var a = _wide_word(src, i) if wide != 0 else sf64_from_f32(src.unsafe_bitcast[Float32]()[unsafe_offset=i])
        var b = values[unsafe_offset=i] if given != 0 else UInt64(0)
        if sf64_lt(a, b) or (strict == 0 and not sf64_lt(b, a)):
            status[unsafe_offset=0] = Int32(1)
        i += Int(grid_dim.x) * Int(block_dim.x)


def wide_finite_device(id: Int, n: Int) raises -> Int:
    """XP_DEV_FINITE_WIDE: 1 when each of the first `n` float64 words of slot `id` is finite, else 0."""
    if n < 1:
        return 1
    var ctx = x_prep_ctx()
    var held = X_PREP_STORE.get_or_create_ptr()[]._held(id, 2 * n)
    var status = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_fill(ctx, status, Int32(0))
    var bad = List[Int32](length=1, fill=Int32(0))
    ctx.enqueue_function[wide_nonfinite_kernel](
        held.unsafe_ptr().unsafe_bitcast[UInt32](), Int64(n), status.unsafe_ptr(), grid_dim=_grid(n), block_dim=_TPB)
    ctx.enqueue_copy(dst_ptr=bad.unsafe_ptr(), src_buf=status)
    ctx.synchronize()
    _ = held^  # both buffers stay referenced past the launch
    _ = status^
    return 0 if bad[0] != 0 else 1


def below_device(id: Int, n: Int, wide: Bool, strict: Bool, values_at: Int) raises -> Int:
    """XP_DEV_BELOW: 1 when one of the `n` elements of slot `id` is below (not `strict`: or at) its float64 word at the host
    address `values_at` (0: the number 0), else 0."""
    if n < 1:
        return 0
    var ctx = x_prep_ctx()
    var held = X_PREP_STORE.get_or_create_ptr()[]._held(id, 2 * n if wide else n)
    var given = values_at != 0
    var values = ctx.enqueue_create_buffer[DType.uint64](n if given else 1)
    if given:
        ctx.enqueue_copy(dst_buf=values, src_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=values_at))
    var status = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_fill(ctx, status, Int32(0))
    var said = List[Int32](length=1, fill=Int32(0))
    ctx.enqueue_function[below_kernel](
        held.unsafe_ptr().unsafe_bitcast[UInt32](), Int32(1 if wide else 0), values.unsafe_ptr(), Int32(1 if given else 0),
        Int32(1 if strict else 0), Int64(n), status.unsafe_ptr(), grid_dim=_grid(n), block_dim=_TPB)
    ctx.enqueue_copy(dst_ptr=said.unsafe_ptr(), src_buf=status)
    ctx.synchronize()  # the host column is read by now
    _ = held^
    _ = values^
    _ = status^
    return 1 if said[0] != 0 else 0
