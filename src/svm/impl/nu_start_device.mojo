# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A NU PROBLEM'S START MADE WHERE ITS LABELS AND BOUNDS LIE (lane w1090f): `NuStart` of svm/impl/nu_rule.mojo (THE START BY
CHUNKS there: one definition, one allotment `nu_allot`), for a fit whose y and weights are in device slots. The chunk
totals are summed here in the halving tree `nu_tree_sum` writes, in float64 as integer arithmetic (core/soft_f64.mojo, the
IEEE sums), so the start is the host's, word for word.

WHAT COMES HOME: one float64 a chunk of 256 rows and a group, and the bounds and labels of the chunk where the constant ends
(nearly always one): small tables, no array of a row's length. Three or four waits a solve, before its loop. No state."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation

from core.soft_f64 import SF64_ZERO, sf64_add
from svm.checks.device_select import SEL_TPB, SelectScratch, range_i32_kernel
from svm.impl.nu_rule import (
    NU_CHUNK, NU_GROUP_ALL, NU_GROUP_DOWN, NU_GROUP_UP, NuChunkRows, nu_allot, nu_chunks, nu_in_group, nu_svc_half,
    nu_svr_half,
)
from svm.impl.svc_rows import sp_of_f32_bits

comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _U32P = MutPointer[UInt32, MutAnyOrigin]
comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _U64P = MutPointer[UInt64, MutAnyOrigin]


def _grid(n: Int) -> Int:
    return max(1, (n + SEL_TPB - 1) // SEL_TPB)


def nu_totals_kernel(y: _F32P, bounds: _U32P, group: Int32, n: Int32, dst: _U64P):
    """Block `blk`'s total of the bounds of its chunk's rows of `group` (`nu_tree_sum`'s pairs in its order)."""
    var tid = Int(thread_idx.x)
    var blk = Int(block_idx.x)
    var i = blk * NU_CHUNK + tid
    var v = SF64_ZERO
    if i < Int(n):
        if nu_in_group(y[unsafe_offset=i] > Float32(0.0), Int(group)):
            v = sp_of_f32_bits(bounds[unsafe_offset=i])
    var s = stack_allocation[NU_CHUNK, Scalar[DType.uint64], address_space = AddressSpace.SHARED]()
    s[unsafe_offset=tid] = v
    barrier()
    var step = NU_CHUNK // 2
    while step > 0:
        if tid < step:
            s[unsafe_offset=tid] = sf64_add(s[unsafe_offset=tid], s[unsafe_offset=tid + step])
        barrier()
        step //= 2
    if tid == 0:
        dst[unsafe_offset=blk] = s[unsafe_offset=0]


def nu_whole_kernel(y: _F32P, bounds: _U32P, n: Int32, full_up: Int32, full_down: Int32, dst: _U32P):
    """svm/impl/nu_rule.mojo `_start_alpha`'s first step: a row's whole bound in its group's first full chunks, else 0."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        var full = full_up if y[unsafe_offset=i] > Float32(0.0) else full_down
        dst[unsafe_offset=i] = bounds[unsafe_offset=i] if i // NU_CHUNK < Int(full) else UInt32(0)


def nu_put_kernel(rows: _I32P, words: _F32P, n: Int32, dst: _F32P):
    """And its second: the listed rows' own words."""
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j < Int(n):
        dst[unsafe_offset=Int(rows[unsafe_offset=j])] = words[unsafe_offset=j]


def nu_signed_kernel(y: _F32P, alpha: _U32P, n: Int32, dst: _U32P, flags: MutPointer[UInt8, MutAnyOrigin]):
    """y_i alpha_i, a sign flip, and whether alpha_i is not 0: both on the words' bits, so a subnormal word is one on every
    column, as on the host."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        var word = alpha[unsafe_offset=i]
        flags[unsafe_offset=i] = UInt8(1) if (word & UInt32(0x7FFFFFFF)) != UInt32(0) else UInt8(0)
        dst[unsafe_offset=i] = word if y[unsafe_offset=i] > Float32(0.0) else word ^ UInt32(0x80000000)


struct NuStartThere(Movable):
    """`NuStart` in device buffers of the solver's context: `alpha`, one word per row, and of NU_SVC the `total` nonzero
    signed words `delta` with their `rows`, ascending (NU_SVR: none)."""
    var alpha: DeviceBuffer[DType.float32]
    var rows: DeviceBuffer[DType.int32]
    var delta: DeviceBuffer[DType.float32]
    var total: Int

    def __init__(out self, var alpha: DeviceBuffer[DType.float32], var rows: DeviceBuffer[DType.int32],
                 var delta: DeviceBuffer[DType.float32], total: Int):
        self.alpha = alpha^
        self.rows = rows^
        self.delta = delta^
        self.total = total


struct _ThereRows(NuChunkRows, Movable):
    """One chunk's bounds brought home for `nu_allot`, with the signs of its rows."""
    var ctx: DeviceContext
    var y: DeviceBuffer[DType.float32]
    var bounds: DeviceBuffer[DType.float32]
    var n: Int

    def __init__(out self, ctx: DeviceContext, y: DeviceBuffer[DType.float32], bounds: DeviceBuffer[DType.float32], n: Int):
        self.ctx = ctx.copy()
        self.y = y.copy()
        self.bounds = bounds.copy()
        self.n = n

    def bounds_of(mut self, chunk: Int, group: Int, mut bounds: List[Float32]) raises:
        var first = chunk * NU_CHUNK
        var count = min(NU_CHUNK, self.n - first)
        var part = self.bounds.create_sub_buffer[DType.float32](first, count)
        bounds = List[Float32](length=count, fill=Float32(0.0))
        self.ctx.enqueue_copy(dst_ptr=bounds.unsafe_ptr(), src_buf=part)
        if group == NU_GROUP_ALL:
            self.ctx.synchronize()
            return
        var signs_part = self.y.create_sub_buffer[DType.float32](first, count)
        var signs = List[Float32](length=count, fill=Float32(0.0))
        self.ctx.enqueue_copy(dst_ptr=signs.unsafe_ptr(), src_buf=signs_part)
        self.ctx.synchronize()  # (both home in one wait)
        for t in range(count):  # one chunk's rows
            if not nu_in_group(signs[t] > Float32(0.0), group):
                bounds[t] = Float32(0.0)


def _totals_there(ctx: DeviceContext, mut y: DeviceBuffer[DType.float32], mut bounds: DeviceBuffer[DType.float32],
                  group: Int, n: Int, mut made: List[Float64]) raises -> DeviceBuffer[DType.uint64]:
    """The group's chunk totals, one float64 each, home in `made` (`nu_chunks(n)` words) after the caller's wait, up to
    which it keeps the answer, the words' device buffer."""
    var chunks = nu_chunks(n)
    var d = ctx.enqueue_create_buffer[DType.uint64](chunks)
    ctx.enqueue_function[nu_totals_kernel](
        y.unsafe_ptr(), bounds.unsafe_ptr().unsafe_bitcast[UInt32](), Int32(group), Int32(n), d.unsafe_ptr(),
        grid_dim=chunks, block_dim=NU_CHUNK,
    )
    ctx.enqueue_copy(dst_ptr=made.unsafe_ptr().unsafe_bitcast[UInt64](), src_buf=d)
    return d^


def _alpha_there(ctx: DeviceContext, mut y: DeviceBuffer[DType.float32], mut bounds: DeviceBuffer[DType.float32], n: Int,
                 full_up: Int, full_down: Int, rows: List[Int32],
                 words: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    """svm/impl/nu_rule.mojo `_start_alpha` on the device."""
    var alpha = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_function[nu_whole_kernel](
        y.unsafe_ptr(), bounds.unsafe_ptr().unsafe_bitcast[UInt32](), Int32(n), Int32(full_up), Int32(full_down),
        alpha.unsafe_ptr().unsafe_bitcast[UInt32](), grid_dim=_grid(n), block_dim=SEL_TPB,
    )
    if len(rows) > 0:
        var d_rows = ctx.enqueue_create_buffer[DType.int32](len(rows))
        var d_words = ctx.enqueue_create_buffer[DType.float32](len(words))
        ctx.enqueue_copy(dst_buf=d_rows, src_ptr=rows.unsafe_ptr())  # (the lists are the caller's past the wait below)
        ctx.enqueue_copy(dst_buf=d_words, src_ptr=words.unsafe_ptr())
        ctx.enqueue_function[nu_put_kernel](
            d_rows.unsafe_ptr(), d_words.unsafe_ptr(), Int32(len(rows)), alpha.unsafe_ptr(),
            grid_dim=_grid(len(rows)), block_dim=SEL_TPB,
        )
        ctx.synchronize()
        _ = d_rows^  # read by the launch until the wait
        _ = d_words^
    return alpha^


def nu_svc_start_there(ctx: DeviceContext, mut y: DeviceBuffer[DType.float32], mut bounds: DeviceBuffer[DType.float32],
                       n: Int, nu: Float64) raises -> NuStartThere:
    """`nu_svc_start` of the +1 / -1 labels `y` and the bounds `bounds` (n words each, of `ctx`)."""
    var up = List[Float64](length=nu_chunks(n), fill=0.0)
    var down = List[Float64](length=nu_chunks(n), fill=0.0)
    var d_up = _totals_there(ctx, y, bounds, NU_GROUP_UP, n, up)
    var d_down = _totals_there(ctx, y, bounds, NU_GROUP_DOWN, n, down)
    ctx.synchronize()  # (both groups' totals home in one wait)
    _ = d_up^
    _ = d_down^
    var half = nu_svc_half(up, down, nu)
    var source = _ThereRows(ctx, y, bounds, n)
    var rows = List[Int32]()
    var words = List[Float32]()
    var full_up = nu_allot(up, half, source, NU_GROUP_UP, rows, words)
    var full_down = nu_allot(down, half, source, NU_GROUP_DOWN, rows, words)
    var alpha = _alpha_there(ctx, y, bounds, n, full_up, full_down, rows, words)
    # the nonzero signed words and their rows, in row order: the solver's own flagged compaction
    var signed = ctx.enqueue_create_buffer[DType.float32](n)
    var number = ctx.enqueue_create_buffer[DType.int32](n)
    var flags = ctx.enqueue_create_buffer[DType.uint8](n)
    var kept_rows = ctx.enqueue_create_buffer[DType.int32](n)
    var kept = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_function[nu_signed_kernel](
        y.unsafe_ptr(), alpha.unsafe_ptr().unsafe_bitcast[UInt32](), Int32(n),
        signed.unsafe_ptr().unsafe_bitcast[UInt32](), flags.unsafe_ptr(), grid_dim=_grid(n), block_dim=SEL_TPB,
    )
    ctx.enqueue_function[range_i32_kernel](number.unsafe_ptr(), Int32(n), grid_dim=_grid(n), block_dim=SEL_TPB)
    var scratch = SelectScratch(ctx, n)
    var total = scratch.select_i32(ctx, number, flags, kept_rows, n)
    scratch.scatter_f32_rescan_free(ctx, signed, flags, kept, n)
    ctx.synchronize()
    _ = scratch^  # every buffer stays referenced past the launches that read it
    _ = signed^
    _ = number^
    _ = flags^
    _ = source^
    return NuStartThere(alpha^, kept_rows^, kept^, total)


def nu_svr_start_there(ctx: DeviceContext, mut y: DeviceBuffer[DType.float32], mut bounds: DeviceBuffer[DType.float32],
                       n: Int, nu: Float64) raises -> NuStartThere:
    """`nu_svr_start` of the bounds `bounds` (n words of `ctx`); `y`, the targets, says nothing here."""
    var totals = List[Float64](length=nu_chunks(n), fill=0.0)
    var d_totals = _totals_there(ctx, y, bounds, NU_GROUP_ALL, n, totals)
    ctx.synchronize()
    _ = d_totals^
    var half = nu_svr_half(totals, nu)
    var source = _ThereRows(ctx, y, bounds, n)
    var rows = List[Int32]()
    var words = List[Float32]()
    var full = nu_allot(totals, half, source, NU_GROUP_ALL, rows, words)
    var alpha = _alpha_there(ctx, y, bounds, n, full, full, rows, words)
    ctx.synchronize()
    _ = source^
    return NuStartThere(alpha^, ctx.enqueue_create_buffer[DType.int32](1), ctx.enqueue_create_buffer[DType.float32](1), 0)
