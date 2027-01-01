# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The optimize family on the device (lane nf-lpqp, 2026-12-01): the transfers, the grid and the passes over lent arrays that the
whole family's runs share. It compiles no method: the table's operations 1 and 4 are optimize/table_device.mojo's (lane w1434),
linprog's float64 methods, operations 3, 7, 8 and 9, optimize/lp_spread.mojo's, its 'pdlp', operation 2,
optimize/pdlp_device.mojo's. Every problem's arithmetic is a body the host column (optimize/host/) calls too.

ONE THREAD PER PROBLEM OF A BATCH. ADMM is a chain of iterations, each reading the last; the problems of a batch are
independent, and a batch of them fills the device in one launch.
Each thread's scratch is its own slice of one device workspace (never the thread's frame: CUDA reserves a frame for
every device thread, AGENTS.md part 6), sized per problem from (n, m). A batch whose workspace would pass
OPT_WS_WORDS runs as consecutive launches over contiguous ranges of problems: the range decides WHICH THREAD runs a
problem, never what it computes. One upload of the inputs, the launches, one download of each output: no host step
between them. The plan words (Int32) and the settings (Float32, converted once from the call's Float64 scalars on
the host, the same conversion the host column makes) are uploaded once per call.
"""
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from std.memory import bitcast
from std.sys.info import size_of
from core.cast_in import f64_to_f32_bits
from core.d64_words import dfrom_f32
from core.device_lent import device_view, publish_words
from core.member_dtypes import MEMBER_F32
from core.neural_context import process_ctx
from core.session_queue import OPTIMIZE_CTX_SLOT  # lane w922: the slot whose root context is the session's
from core.transfer import transfer_upload_ptr, transfer_download_f32_into, TRANSFER_TIER_IDENTICAL
from core.hostptr import f32_ptr
from optimize.linalg_body import PF, PI
from optimize.words import OW_BOUND  # lane w922: lent arrays

#: Threads per block: one problem per thread, each a long chain of small dense loops.
comptime OPT_TPB = 64

comptime _OPT_POOL = ("MojolearnOptimizeTransferStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL
                      else "MojolearnOptimizeTransferStagesFastV1")


from core.launch_words import launch_tid as _gid


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), OPT_TPB)


# ---------------------------------------------------------------------------------------------------- transfers


def _opt_ctx() raises -> DeviceContext:
    """The family's ONE process-lifetime context (core/neural_context.mojo: a context per call exhausts Metal command
    queues), which is the session's own (core/session_queue.mojo), so an array a session lends is read where it lies."""
    return process_ctx[OPTIMIZE_CTX_SLOT]()


@always_inline
def opt_input_count(stride: Int, per: Int, batch: Int) -> Int:
    """Words of one input: one block when shared (stride 0), else one per problem."""
    if per <= 0:
        return 0
    if stride == 0:
        return per
    return batch * per


def _up_words[W: DType](ctx: DeviceContext, addr: Int, count: Int, lent: Bool = False) raises -> DeviceBuffer[W]:
    """`count` words W at `addr` (the caller's, alive for the call; `lent`: device words, read where they lie), or a
    one-word stand-in for an input with no words (never read: its rows are zero)."""
    if count <= 0:
        return ctx.enqueue_create_buffer[W](1)
    if lent:
        return device_view[W](ctx, addr, count)
    return transfer_upload_ptr[W](ctx, MutPointer[Scalar[W], MutUntrackedOrigin](unsafe_from_address=addr), count, count)


def _up(ctx: DeviceContext, addr: Int, count: Int, lent: Bool = False) raises -> DeviceBuffer[DType.float32]:
    """`_up_words` of float32 words."""
    return _up_words[DType.float32](ctx, addr, count, lent)


def _up_i32(ctx: DeviceContext, words: List[Int32]) raises -> DeviceBuffer[DType.int32]:
    var n = len(words)
    return transfer_upload_ptr[DType.int32](
        ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())), n, n)


def _up_f32(ctx: DeviceContext, words: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    var n = len(words)
    return transfer_upload_ptr[DType.float32](
        ctx, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())), n, n)


def _plan_i32(ctx: DeviceContext, words: List[Int32], there: Int) raises -> DeviceBuffer[DType.int32]:
    """A request's ints where the kernel reads them: the device words at address `there`, which the caller sent up for
    every run of one request (words.mojo OW_PLAN_BIT; nothing crosses), else `_up_i32` of `words` (`there` 0)."""
    if there != 0:
        return device_view[DType.int32](ctx, there, len(words))
    return _up_i32(ctx, words)


def _plan_f32(ctx: DeviceContext, words: List[Float32], there: Int) raises -> DeviceBuffer[DType.float32]:
    """`_plan_i32` for a request's settings."""
    if there != 0:
        return device_view[DType.float32](ctx, there, len(words))
    return _up_f32(ctx, words)


def _download(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], n: Int, addr: Int) raises:
    transfer_download_f32_into[_OPT_POOL](ctx, buf, n, f32_ptr(addr))


def _land(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], n: Int, addr: Int, there: Bool) raises:
    """An answer's end: its download, or (`there`: `buf` is the answer's own device words) the publishing pass, which the
    info rows' download after it waits for."""
    if there:
        publish_words(ctx, addr, n, MEMBER_F32)
        return
    _download(ctx, buf, n, addr)


def _up_bound[W: DType = DType.float32](ctx: DeviceContext, addr: Int, count: Int, lent: Bool, p: List[Int], base: Int) raises -> DeviceBuffer[W]:
    """`_up_words` of a program's plan (or of a float block that holds one) whose args may lie on the device (words.mojo OW_BOUND):
    those words are copied into their places there, device to device (lane w922a). The host's list does not hold them
    (audit w996a: it held zeros in the place of one that was not the last), so its words behind a lent array go up to a
    place that much further on. Queued; the caller holds the host's words to the operation's wait. One length test for a
    call lent nothing."""
    if len(p) <= base or (p[base + OW_BOUND + 2] < 1 and p[base + OW_BOUND + 5] < 1):
        return _up_words[W](ctx, addr, count, lent)
    comptime each = size_of[Scalar[W]]()
    var plan = ctx.enqueue_create_buffer[W](count)
    var at = 0
    var apart = 0  # the lent words before `at`
    for k in range(2):  # small-loop(args_0 and args_1, in the order of their places)
        var first = p[base + OW_BOUND + 3 * k]
        var words = p[base + OW_BOUND + 3 * k + 2]
        if words < 1:
            continue
        _up_part[W](ctx, plan, addr - each * apart, at, first - at)
        var part = plan.create_sub_buffer[W](first, words)
        var source = device_view[W](ctx, p[base + OW_BOUND + 3 * k + 1], words)
        ctx.enqueue_copy(dst_buf=part, src_buf=source)
        _ = part^  # views: the plan's buffer and the lender's words outlive the wait
        _ = source^
        at = first + words
        apart += words
    _up_part[W](ctx, plan, addr - each * apart, at, count - at)
    return plan^


def _up_part[W: DType](ctx: DeviceContext, plan: DeviceBuffer[W], addr: Int, at: Int, count: Int) raises:
    """Words at .. at + count - 1 of the host's at `addr`, to the same places of `plan`; queued."""
    if count < 1:
        return
    var part = plan.create_sub_buffer[W](at, count)
    ctx.enqueue_copy(dst_buf=part, src_ptr=MutPointer[Scalar[W], MutUntrackedOrigin](unsafe_from_address=addr + size_of[Scalar[W]]() * at))
    _ = part^


def _up64(ctx: DeviceContext, addr: Int, count: Int, lent: Bool = False) raises -> DeviceBuffer[DType.uint64]:
    """`_up_words` of binary64 words: the caller's float64 array read as its words."""
    return _up_words[DType.uint64](ctx, addr, count, lent)


def _down_words[W: DType](ctx: DeviceContext, buf: DeviceBuffer[W], n: Int, addr: Int) raises:
    """The first `n` words of `buf` into the caller's array at `addr`, each width by its own transfer."""
    comptime if W == DType.uint64:
        _down64(ctx, rebind[DeviceBuffer[DType.uint64]](buf), n, addr)
    else:
        _download(ctx, rebind[DeviceBuffer[DType.float32]](buf), n, addr)


def _down64(ctx: DeviceContext, buf: DeviceBuffer[DType.uint64], n: Int, addr: Int) raises:
    """The first `n` words of `buf` into the caller's float64 array at `addr` (bit for bit)."""
    # lane audit-e-rest: one device-to-host copy straight into the caller's array (was a download into a List and a
    # host loop over its words)
    if n <= 0:
        return
    var dst = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr)
    if n == len(buf):
        ctx.enqueue_copy(dst_ptr=dst, src_buf=buf)
        ctx.synchronize()
    else:
        var view = buf.create_sub_buffer[DType.uint64](0, n)
        ctx.enqueue_copy(dst_ptr=dst, src_buf=view)
        ctx.synchronize()
        _ = view^


def opt_words32(p: List[Int]) -> List[Int32]:
    """The plan words as the Int32 words the bodies read (the door bounds every word below 2^31; the lent words behind them,
    words.mojo OW_LENT, hold addresses, cut here and never read by a body)."""
    var y_out = List[Int32](capacity=len(p))
    for i in range(len(p)):  # small-loop(the operation's plan words)
        y_out.append(Int32(p[i]))
    return y_out^


def opt_floats32(f: List[Float64]) -> List[Float32]:
    """The settings as Float32 words (one conversion per word, the same on both columns)."""
    var y_out = List[Float32](capacity=len(f))
    for i in range(len(f)):  # small-loop(the operation's settings)
        y_out.append(Float32(f[i]))
    return y_out^


# ---------------------------------------------------------------------------------------------------- lent arrays


def opt_order_kernel(lo: PF, hi: PF, sl: Int64, su: Int64, rows: Int64, words: Int64, flag: PI):
    """Thread t: 1 into `flag` where the lower side of row t % rows of problem t // rows is not at most its upper side (a NaN
    on either). Only 1 is ever stored, so the threads' order does not matter."""
    var t = _gid()
    if t >= Int(words):
        return
    var problem = t // Int(rows)
    var i = t - problem * Int(rows)
    if not (lo[unsafe_offset=problem * Int(sl) + i] <= hi[unsafe_offset=problem * Int(su) + i]):
        flag[unsafe_offset=0] = Int32(1)


def opt_bounds_disordered(lo: Int, lo_lent: Bool, hi: Int, hi_lent: Bool, sl: Int, su: Int, batch: Int, m: Int) raises -> Bool:
    """Whether some row of solve_qp's l is above its u, where one of the two lies on the device (the host's scan is
    optimize/optimize_fn_entry.mojo `_check_bounds`): one launch, one word read back. Rows both of whose sides every problem
    shares are one problem's. Once per such call."""
    var ctx = _opt_ctx()
    var words = m if sl == 0 and su == 0 else batch * m
    var dl = _up(ctx, lo, opt_input_count(sl, m, batch), lo_lent)
    var du = _up(ctx, hi, opt_input_count(su, m, batch), hi_lent)
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(flag, Int32(0))
    ctx.enqueue_function[opt_order_kernel](dl.unsafe_ptr(), du.unsafe_ptr(), Int64(sl), Int64(su), Int64(m), Int64(words),
                                           flag.unsafe_ptr(), grid_dim=(_grid(words), 1, 1), block_dim=(OPT_TPB, 1, 1))
    var home = List[Int32](length=1, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=flag)
    ctx.synchronize()
    _ = dl^
    _ = du^
    _ = flag^
    return home[0] != 0


def opt_recast_kernel[D: DType, W: DType](src: MutPointer[Scalar[D], MutAnyOrigin], dst: MutPointer[Scalar[W], MutAnyOrigin], count: Int64):
    """Thread t: number t of an array in the other width, a float64 as its 64 bits (D and W are float32 and uint64, either way):
    a float64 rounded to float32, to nearest even, as the host's cast does; a float32 widened exactly."""
    var t = _gid()
    if t < Int(count):
        comptime if W == DType.uint64:
            dst[unsafe_offset=t] = rebind[Scalar[W]](dfrom_f32(rebind[Float32](src[unsafe_offset=t])))
        else:
            dst[unsafe_offset=t] = rebind[Scalar[W]](bitcast[DType.float32](f64_to_f32_bits(rebind[UInt64](src[unsafe_offset=t]))))


def opt_recast[D: DType, W: DType](address: Int, count: Int) raises -> DeviceBuffer[W]:
    """The `count` numbers D lent at device `address` as words W on the device: one launch, enqueued; the lender's words
    outlive the call's wait."""
    var ctx = _opt_ctx()
    var made = ctx.enqueue_create_buffer[W](max(count, 1))
    if count > 0:
        var source = device_view[D](ctx, address, count)
        ctx.enqueue_function[opt_recast_kernel[D, W]](source.unsafe_ptr(), made.unsafe_ptr(), Int64(count),
                                                      grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
        _ = source^
    return made^


def opt_narrowed(address: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    """The `count` float64 numbers lent at device `address` as float32 words on the device (linprog's 'pdlp' reads those)."""
    return opt_recast[DType.uint64, DType.float32](address, count)


def opt_place(address: Int, src: Int, count: Int) raises:
    """`count` float32 words of the host's at `src` into the device words at `address` (a matrix that stays, which a solve
    starts from), queued before the operation; the caller holds `src` to that operation's wait."""
    var ctx = _opt_ctx()
    var there = device_view[DType.float32](ctx, address, count)
    ctx.enqueue_copy(dst_buf=there, src_ptr=f32_ptr(src))
    _ = there^
