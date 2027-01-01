# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The optimize family on the device (lane nf-lpqp, 2026-12-01): the launches of the table's operations
(optimize/words.mojo). Every problem's arithmetic is the body of optimize/qp_body.mojo (`opt_qp_problem`) or
optimize/min_body.mojo, the same body the host column (optimize/host/host.mojo) calls. linprog's float64 methods,
operations 3, 7, 8 and 9, are optimize/lp_spread.mojo's and its 'pdlp', operation 2, optimize/pdlp_device.mojo's; the
transfers and the grid here are the whole family's.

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
from core.cast_in import f64_to_f32_bits
from core.device_lent import answer_words, device_view, publish_words
from core.member_dtypes import MEMBER_F32
from core.neural_context import process_ctx
from core.session_queue import OPTIMIZE_CTX_SLOT  # lane w922: the slot whose root context is the session's
from core.transfer import transfer_upload_ptr, transfer_download_f32_into, TRANSFER_TIER_IDENTICAL
from core.hostptr import f32_ptr
from optimize.linalg_body import PF, PI
from optimize.qp_body import opt_qp_polish_scratch, opt_qp_problem, opt_qp_scratch
from optimize.usermodel_objective import user_data_words, user_rhs_words  # lane nf-usermodels
from optimize.usermodel_objective import OBJ_ASKED  # lane w1245: the asking instance of operation 4's kernel
from optimize.min_body import opt_min_problem, opt_min_scratch
from optimize.min_body import opt_min_sqp_rows  # lane nf-leftovers-2
from optimize.words import MW_METHOD, MW_MEQ, MW_MINEQ, MIN_SLSQP  # lane nf-leftovers-2
from optimize.words import MW_BOUNDED  # lane w641 (T1): the bounded problems' scratch and block
from optimize.words import opt_range
from optimize.words import MW_LEN, OW_BOUND, QW_LEN, opt_lent_at  # lane w922: lent arrays
from optimize.words import (  # audit w1252a: a request kept on the device
    OW_PLAN_BIT, OW_PLAN_FLOATS, OW_PLAN_INFO, OW_PLAN_INTS, OW_PLAN_WS,
)
from optimize.simplex_body import PW
from optimize.words import (
    QW_N, QW_M, QW_BATCH, QW_POLISH, QW_SP, QW_SQ, QW_SA, QW_SL, QW_SU, QI_LEN,
    MW_N, MW_M, MW_BATCH, MW_MAXCOR, MW_SX0, MW_SA, MW_SB, MW_OBJECTIVE, MI_LEN, OBJ_QUADRATIC, OBJ_ROSENBROCK,
)

#: Threads per block: one problem per thread, each a long chain of small dense loops.
comptime OPT_TPB = 64

comptime _OPT_POOL = ("MojolearnOptimizeTransferStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL
                      else "MojolearnOptimizeTransferStagesFastV1")


from core.launch_words import launch_tid as _gid


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), OPT_TPB)


# ---------------------------------------------------------------------------------------------------- kernels


def opt_qp_kernel[POLISH: Bool](P: PF, q: PF, A: PF, l: PF, u: PF, xo: PF, yo: PF, info: PF, pi: PI, pf: PF, ws: PF,
                                first_in: Int32, count_in: Int32):
    """Problem first + t of the batch on thread t, its scratch slice t of `ws`."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var n = Int(pi[unsafe_offset=QW_N])
    var m = Int(pi[unsafe_offset=QW_M])
    var words = opt_qp_polish_scratch(n, m) if POLISH else opt_qp_scratch(n, m)
    opt_qp_problem[POLISH](Int(first_in) + t, P, q, A, l, u, xo, yo, info, pi, pf, ws.unsafe_offset(t * words))


def opt_min_kernel[ASKS: Bool = False](x0: PF, A: PF, b: PF, xo: PF, jac: PF, info: PF, pi: PI, pf: PF, ws: PF, Cb: PF,
                                       first_in: Int32, count_in: Int32):
    """ASKS (lane w1245): the kernel of an objective whose program calls the library (`opt_min_problem[True]`)."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var words = opt_min_scratch(Int(pi[unsafe_offset=MW_N]), Int(pi[unsafe_offset=MW_M]), Int(pi[unsafe_offset=MW_MAXCOR]),
                                opt_min_sqp_rows(Int(pi[unsafe_offset=MW_METHOD]), Int(pi[unsafe_offset=MW_N]), Int(pi[unsafe_offset=MW_MEQ]), Int(pi[unsafe_offset=MW_MINEQ])),
                                Int(pi[unsafe_offset=MW_BOUNDED]) != 0)
    opt_min_problem[ASKS](Int(first_in) + t, x0, A, b, xo, jac, info, pi, pf, ws.unsafe_offset(t * words), Cb)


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


def _up(ctx: DeviceContext, addr: Int, count: Int, lent: Bool = False) raises -> DeviceBuffer[DType.float32]:
    """`count` float32 words at `addr` (the caller's, alive for the call; `lent`: device words, read where they lie), or a
    one-word stand-in for an input with no words (never read: its rows are zero)."""
    if count <= 0:
        return ctx.enqueue_create_buffer[DType.float32](1)
    if lent:
        return device_view[DType.float32](ctx, addr, count)
    return transfer_upload_ptr[DType.float32](ctx, f32_ptr(addr), count, count)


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


def _up_bound(ctx: DeviceContext, addr: Int, count: Int, lent: Bool, p: List[Int], base: Int) raises -> DeviceBuffer[DType.float32]:
    """`_up` of a program's plan (or of a float block that holds one) whose args may lie on the device (words.mojo OW_BOUND):
    those words are copied into their places there, device to device (lane w922a). The host's list does not hold them
    (audit w996a: it held zeros in the place of one that was not the last), so its words behind a lent array go up to a
    place that much further on. Queued; the caller holds the host's words to the operation's wait. One length test for a
    call lent nothing."""
    if len(p) <= base or (p[base + OW_BOUND + 2] < 1 and p[base + OW_BOUND + 5] < 1):
        return _up(ctx, addr, count, lent)
    var plan = ctx.enqueue_create_buffer[DType.float32](count)
    var at = 0
    var apart = 0  # the lent words before `at`
    for k in range(2):  # small-loop(args_0 and args_1, in the order of their places)
        var first = p[base + OW_BOUND + 3 * k]
        var words = p[base + OW_BOUND + 3 * k + 2]
        if words < 1:
            continue
        _up_part(ctx, plan, addr - 4 * apart, at, first - at)
        var part = plan.create_sub_buffer[DType.float32](first, words)
        var source = device_view[DType.float32](ctx, p[base + OW_BOUND + 3 * k + 1], words)
        ctx.enqueue_copy(dst_buf=part, src_buf=source)
        _ = part^  # views: the plan's buffer and the lender's words outlive the wait
        _ = source^
        at = first + words
        apart += words
    _up_part(ctx, plan, addr - 4 * apart, at, count - at)
    return plan^


def _up_part(ctx: DeviceContext, plan: DeviceBuffer[DType.float32], addr: Int, at: Int, count: Int) raises:
    """Words at .. at + count - 1 of the host's at `addr`, to the same places of `plan`; queued."""
    if count < 1:
        return
    var part = plan.create_sub_buffer[DType.float32](at, count)
    ctx.enqueue_copy(dst_buf=part, src_ptr=f32_ptr(addr + 4 * at))
    _ = part^


def _up64(ctx: DeviceContext, addr: Int, count: Int, lent: Bool = False) raises -> DeviceBuffer[DType.uint64]:
    """`count` binary64 words at `addr` (the caller's float64 array, alive for the call, read as its words; `lent`: device
    words, read where they lie), or a one-word stand-in for an input with no words (never read)."""
    if count <= 0:
        return ctx.enqueue_create_buffer[DType.uint64](1)
    if lent:
        return device_view[DType.uint64](ctx, addr, count)
    return transfer_upload_ptr[DType.uint64](ctx, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr),
                                            count, count)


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


def opt_narrow_kernel(src: PW, dst: PF, count: Int64):
    """Thread t: number t of a float64 array rounded to float32, to nearest even, as the host's cast does."""
    var t = _gid()
    if t < Int(count):
        dst[unsafe_offset=t] = bitcast[DType.float32](f64_to_f32_bits(src[unsafe_offset=t]))


def opt_narrowed(address: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    """The `count` float64 numbers lent at device `address` as float32 words on the device (linprog's 'pdlp' reads those):
    one launch, enqueued; the lender's words outlive the call's wait."""
    var ctx = _opt_ctx()
    var made = ctx.enqueue_create_buffer[DType.float32](max(count, 1))
    if count > 0:
        var source = device_view[DType.uint64](ctx, address, count)
        ctx.enqueue_function[opt_narrow_kernel](source.unsafe_ptr(), made.unsafe_ptr(), Int64(count),
                                                grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
        _ = source^
    return made^


def opt_place(address: Int, src: Int, count: Int) raises:
    """`count` float32 words of the host's at `src` into the device words at `address` (a matrix that stays, which a solve
    starts from), queued before the operation; the caller holds `src` to that operation's wait."""
    var ctx = _opt_ctx()
    var there = device_view[DType.float32](ctx, address, count)
    ctx.enqueue_copy(dst_buf=there, src_ptr=f32_ptr(src))
    _ = there^


# ---------------------------------------------------------------------------------------------------- operations


def optimize_qp_device(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 1: the batch of dense QPs, one thread per problem (optimize/qp_body.mojo)."""
    if p[QW_POLISH] != 0:  # each variant its own kernel
        _qp_device[True](a, p, f)
    else:
        _qp_device[False](a, p, f)


def _qp_device[POLISH: Bool](a: List[Int], p: List[Int], f: List[Float64]) raises:
    var n = p[QW_N]
    var m = p[QW_M]
    var batch = p[QW_BATCH]
    var ctx = _opt_ctx()
    var dP = _up(ctx, a[0], opt_input_count(p[QW_SP], n * n, batch), opt_lent_at(p, QW_LEN, 0))
    var dq = _up(ctx, a[1], opt_input_count(p[QW_SQ], n, batch), opt_lent_at(p, QW_LEN, 1))
    var dA = _up(ctx, a[2], opt_input_count(p[QW_SA], m * n, batch), opt_lent_at(p, QW_LEN, 2))
    var dl = _up(ctx, a[3], opt_input_count(p[QW_SL], m, batch), opt_lent_at(p, QW_LEN, 3))
    var du = _up(ctx, a[4], opt_input_count(p[QW_SU], m, batch), opt_lent_at(p, QW_LEN, 4))
    var x_stays = opt_lent_at(p, QW_LEN, 5)
    var y_stays = opt_lent_at(p, QW_LEN, 6)
    var dx = answer_words[DType.float32](ctx, a[5], batch * n, x_stays)
    var dy = answer_words[DType.float32](ctx, a[6], batch * m, y_stays)
    var dinfo = ctx.enqueue_create_buffer[DType.float32](batch * QI_LEN)
    var words = opt_words32(p)
    var floats = opt_floats32(f)
    var pib = _up_i32(ctx, words)
    var pfb = _up_f32(ctx, floats)
    var per = opt_qp_polish_scratch(n, m) if POLISH else opt_qp_scratch(n, m)
    var span = opt_range(per, batch)
    var ws = ctx.enqueue_create_buffer[DType.float32](span * per)
    var first = 0
    while first < batch:  # driver-loop: over the launch ranges of one batch (one launch unless the batch is huge)
        var count = min(span, batch - first)
        ctx.enqueue_function[opt_qp_kernel[POLISH]](
            dP.unsafe_ptr(), dq.unsafe_ptr(), dA.unsafe_ptr(), dl.unsafe_ptr(), du.unsafe_ptr(), dx.unsafe_ptr(),
            dy.unsafe_ptr(), dinfo.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(), ws.unsafe_ptr(), Int32(first),
            Int32(count), grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
        first += count
    ctx.synchronize()
    _land(ctx, dx, batch * n, a[5], x_stays)
    if m > 0:
        _land(ctx, dy, batch * m, a[6], y_stays)
    _download(ctx, dinfo, batch * QI_LEN, a[7])
    # the buffers the queued launches read stay alive past the last download (AGENTS.md part 6); dy is named here too,
    # since with m == 0 its last use is the launch
    _ = dy^
    _ = dP^
    _ = dq^
    _ = dA^
    _ = dl^
    _ = du^
    _ = ws^
    _ = pib^
    _ = pfb^
    _ = words^
    _ = floats^


def opt_min_per(p: List[Int]) -> Int:
    """Operation 4's scratch words a problem. Read by the operation and by the rounds that keep the workspace for it
    (optimize/asked_run.mojo), so both size it alike."""
    return opt_min_scratch(p[MW_N], p[MW_M], p[MW_MAXCOR], opt_min_sqp_rows(p[MW_METHOD], p[MW_N], p[MW_MEQ], p[MW_MINEQ]),
                           p[MW_BOUNDED] != 0)


def optimize_min_device(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 4: the batch of minimizations, one thread per problem (optimize/min_body.mojo)."""
    var n = p[MW_N]
    var batch = p[MW_BATCH]
    var ctx = _opt_ctx()
    var dx0 = _up(ctx, a[0], opt_input_count(p[MW_SX0], n, batch), opt_lent_at(p, MW_LEN, 0))
    # lane nf-usermodels: a user objective's A is its plan (words read from the host plan), its b is not read
    var dA = _up_bound(ctx, a[1], opt_input_count(p[MW_SA], user_data_words(p, a[1], opt_min_data_words(p)), batch),
                       opt_lent_at(p, MW_LEN, 1), p, MW_LEN)
    var db = _up(ctx, a[2], opt_input_count(p[MW_SB], user_rhs_words(p, opt_min_rhs_words(p)), batch),
                 opt_lent_at(p, MW_LEN, 2))
    var x_stays = opt_lent_at(p, MW_LEN, 3)
    var g_stays = opt_lent_at(p, MW_LEN, 4)
    var dx = answer_words[DType.float32](ctx, a[3], batch * n, x_stays)
    var dj = answer_words[DType.float32](ctx, a[4], batch * n, g_stays)
    var words = opt_words32(p)
    var floats = opt_floats32(f)
    # (audit w1252a: the request's own words read where they lie when the caller keeps them on the device, words.mojo
    # OW_PLAN_BIT: the rounds of an objective whose program calls the library sent them up every round, the one thing
    # that still went up; now once a solve. One length test a call for every other caller, which uploads as it did)
    var plan_there = opt_lent_at(p, MW_LEN, OW_PLAN_BIT)
    var pib = _plan_i32(ctx, words, p[MW_LEN + OW_PLAN_INTS] if plan_there else 0)
    var pfb = _plan_f32(ctx, floats, p[MW_LEN + OW_PLAN_FLOATS] if plan_there else 0)
    # (of such a caller the info rows and the workspace too: both were made anew every round)
    var dinfo = answer_words[DType.float32](ctx, p[MW_LEN + OW_PLAN_INFO] if plan_there else 0, batch * MI_LEN, plan_there)
    var per = opt_min_per(p)
    # lane nf-leftovers-2: SLSQP's constraint block, one block for the batch ((meq + mineq) (n + 1) + 2 n words);
    # lane w641 (T1): the 2 n bound words of a bounded L-BFGS-B or Nelder-Mead problem; one word (never read) else
    var c_words = (p[MW_MEQ] + p[MW_MINEQ]) * (n + 1) + 2 * n if (p[MW_METHOD] == MIN_SLSQP or p[MW_BOUNDED] != 0) else 1
    # (lane w1252: the block read where it lies when the caller keeps it on the device, bit 6 of the lent word: the rounds
    # of an objective whose program calls the library send it up once a solve, not once a round. One length test a call)
    var dC = _up(ctx, a[6], c_words, opt_lent_at(p, MW_LEN, 6))
    var span = opt_range(per, batch)
    var ws = answer_words[DType.float32](ctx, p[MW_LEN + OW_PLAN_WS] if plan_there else 0, span * per, plan_there)
    var first = 0
    # lane w1245: which instance of the kernel runs, read once a call (a host compare): the asking one for an objective
    # whose program calls the library, whose tapes are A and whose ask states are b (usermodel/asked.mojo)
    var asks = p[MW_OBJECTIVE] == OBJ_ASKED
    while first < batch:  # driver-loop: over the launch ranges of one batch (one launch unless the batch is huge)
        var count = min(span, batch - first)
        if asks:
            ctx.enqueue_function[opt_min_kernel[True]](
                dx0.unsafe_ptr(), dA.unsafe_ptr(), db.unsafe_ptr(), dx.unsafe_ptr(), dj.unsafe_ptr(),
                dinfo.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(), ws.unsafe_ptr(), dC.unsafe_ptr(), Int32(first),
                Int32(count), grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
        else:
            ctx.enqueue_function[opt_min_kernel[False]](
                dx0.unsafe_ptr(), dA.unsafe_ptr(), db.unsafe_ptr(), dx.unsafe_ptr(), dj.unsafe_ptr(),
                dinfo.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(), ws.unsafe_ptr(), dC.unsafe_ptr(), Int32(first),
                Int32(count), grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
        first += count
    ctx.synchronize()
    _land(ctx, dx, batch * n, a[3], x_stays)
    _land(ctx, dj, batch * n, a[4], g_stays)
    _download(ctx, dinfo, batch * MI_LEN, a[5])
    _ = dx0^
    _ = dA^
    _ = db^
    _ = dC^  # lane nf-leftovers-2
    _ = ws^
    _ = pib^
    _ = pfb^
    _ = words^
    _ = floats^


@always_inline
def opt_min_data_words(p: List[Int]) -> Int:
    """The words of the objective's A for one problem: n x n (quadratic), m x n (least squares, logistic), none
    (rosenbrock: the door passes a stand-in)."""
    if p[MW_OBJECTIVE] == OBJ_ROSENBROCK:
        return 0
    if p[MW_OBJECTIVE] == OBJ_QUADRATIC:
        return p[MW_N] * p[MW_N]
    return p[MW_M] * p[MW_N]


@always_inline
def opt_min_rhs_words(p: List[Int]) -> Int:
    """The words of the objective's b for one problem: n (quadratic), m (least squares, logistic), none."""
    if p[MW_OBJECTIVE] == OBJ_ROSENBROCK:
        return 0
    if p[MW_OBJECTIVE] == OBJ_QUADRATIC:
        return p[MW_N]
    return p[MW_M]
