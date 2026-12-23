# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The optimize family on the device (lane nf-lpqp, 2026-12-01): the launches of the table's operations
(optimize/words.mojo). Every problem's arithmetic is the body of optimize/qp_body.mojo (`opt_qp_problem`) or
optimize/lp_body.mojo (`opt_pdlp_problem`) or optimize/simplex_body.mojo (`opt_simplex_problem`, binary64 words in
soft arithmetic: core/d64_words.mojo), the same body the host column (optimize/host/host.mojo) calls.

ONE THREAD PER PROBLEM OF A BATCH. ADMM, PDHG and the simplex method's pivots are chains of iterations, each reading the last (serial by nature
within one problem); the independent units are the problems, and a batch of them fills the device in one launch.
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

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.neural_context import process_ctx
from core.transfer import transfer_upload_ptr, transfer_download_f32_into, TRANSFER_TIER_IDENTICAL
from core.hostptr import f32_ptr
from optimize.linalg_body import PF, PI
from optimize.qp_body import opt_qp_problem, opt_qp_scratch
from optimize.lp_body import opt_pdlp_problem, opt_pdlp_scratch
from optimize.usermodel_objective import user_data_words, user_rhs_words  # lane nf-usermodels
from optimize.min_body import opt_min_problem, opt_min_scratch
from optimize.min_body import opt_min_sqp_rows  # lane nf-leftovers-2
from optimize.words import MW_METHOD, MW_MEQ, MW_MINEQ, MIN_SLSQP  # lane nf-leftovers-2
from optimize.words import MW_BOUNDED  # lane w641 (T1): the bounded problems' scratch and block
from optimize.words import opt_range
from optimize.simplex_body import opt_simplex_problem, opt_simplex_scratch, opt_simplex_iscratch, PW
from core.d64_words import dw
# lane w747: linprog's dual simplex and interior-point bodies (operations 7 and 8)
from optimize.dual_simplex_body import opt_dual_simplex_problem, opt_dual_simplex_scratch, opt_dual_simplex_iscratch
from optimize.ipm_body import opt_ipm_problem, opt_ipm_scratch, opt_ipm_iscratch
from optimize.words import OPT_OP_DUAL_SIMPLEX, OPT_OP_IPM
from optimize.milp_body import opt_milp_problem, opt_milp_scratch, opt_milp_iscratch  # operation 9
from optimize.words import OPT_OP_MILP, WW_DEPTH
from optimize.words import (
    QW_N, QW_M, QW_BATCH, QW_SP, QW_SQ, QW_SA, QW_SL, QW_SU, QI_LEN,
    LW_N, LW_MUB, LW_MEQ, LW_BATCH, LW_SC, LW_SAUB, LW_SBUB, LW_SAEQ, LW_SBEQ, LW_SL, LW_SU, LI_LEN,
    SW_N, SW_MUB, SW_MEQ, SW_BATCH, SW_SC, SW_SAUB, SW_SBUB, SW_SAEQ, SW_SBEQ, SW_SL, SW_SU, SF_TOL,
    SF_PRIMAL,
    MW_N, MW_M, MW_BATCH, MW_MAXCOR, MW_SX0, MW_SA, MW_SB, MW_OBJECTIVE, MI_LEN, OBJ_QUADRATIC, OBJ_ROSENBROCK,
)

#: Threads per block: one problem per thread, each a long chain of small dense loops.
comptime OPT_TPB = 64

#: This binding's ONE process-lifetime DeviceContext (core/neural_context.mojo): a context per call exhausts Metal
#: command queues.
comptime OPT_CTX_SLOT = ("MojolearnOptimizeContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
                         else "MojolearnOptimizeContextFastV1")
comptime _OPT_POOL = ("MojolearnOptimizeTransferStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL
                      else "MojolearnOptimizeTransferStagesFastV1")


@always_inline
def _gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), OPT_TPB)


# ---------------------------------------------------------------------------------------------------- kernels


def opt_qp_kernel(P: PF, q: PF, A: PF, l: PF, u: PF, xo: PF, yo: PF, info: PF, pi: PI, pf: PF, ws: PF,
                  first_in: Int32, count_in: Int32):
    """Problem first + t of the batch on thread t, its scratch slice t of `ws`."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var words = opt_qp_scratch(Int(pi[QW_N]), Int(pi[QW_M]))
    opt_qp_problem(Int(first_in) + t, P, q, A, l, u, xo, yo, info, pi, pf, ws + t * words)


def opt_pdlp_kernel(c: PF, aub: PF, bub: PF, aeq: PF, beq: PF, lb: PF, ub: PF, xo: PF, dual: PF, info: PF, pi: PI,
                    pf: PF, ws: PF, first_in: Int32, count_in: Int32):
    var t = _gid()
    if t >= Int(count_in):
        return
    var words = opt_pdlp_scratch(Int(pi[LW_N]), Int(pi[LW_MUB]) + Int(pi[LW_MEQ]))
    opt_pdlp_problem(Int(first_in) + t, c, aub, bub, aeq, beq, lb, ub, xo, dual, info, pi, pf, ws + t * words)


def opt_min_kernel(x0: PF, A: PF, b: PF, xo: PF, jac: PF, info: PF, pi: PI, pf: PF, ws: PF, Cb: PF,
                   first_in: Int32, count_in: Int32):
    var t = _gid()
    if t >= Int(count_in):
        return
    var words = opt_min_scratch(Int(pi[MW_N]), Int(pi[MW_M]), Int(pi[MW_MAXCOR]),
                                opt_min_sqp_rows(Int(pi[MW_METHOD]), Int(pi[MW_N]), Int(pi[MW_MEQ]), Int(pi[MW_MINEQ])),
                                Int(pi[MW_BOUNDED]) != 0)
    opt_min_problem(Int(first_in) + t, x0, A, b, xo, jac, info, pi, pf, ws + t * words, Cb)


def opt_simplex_kernel(c: PW, aub: PW, bub: PW, aeq: PW, beq: PW, lb: PW, ub: PW, xo: PW, dual: PW, info: PW, pi: PI,
                       pf: PW, ws: PW, wi: PI, first_in: Int32, count_in: Int32):
    """Problem first + t of the batch on thread t (optimize/simplex_body.mojo), its slices t of `ws` and `wi`."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var n = Int(pi[SW_N])
    var mub = Int(pi[SW_MUB])
    var meq = Int(pi[SW_MEQ])
    var words = opt_simplex_scratch(n, mub, meq)
    var iwords = opt_simplex_iscratch(n, mub, meq)
    opt_simplex_problem(Int(first_in) + t, c, aub, bub, aeq, beq, lb, ub, xo, dual, info, pi, pf, ws + t * words,
                        wi + t * iwords)


def opt_dual_simplex_kernel(c: PW, aub: PW, bub: PW, aeq: PW, beq: PW, lb: PW, ub: PW, xo: PW, dual: PW, info: PW,
                            pi: PI, pf: PW, ws: PW, wi: PI, first_in: Int32, count_in: Int32):
    """Problem first + t of the batch on thread t (optimize/dual_simplex_body.mojo; lane w747), its slices t of `ws`
    and `wi`."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var n = Int(pi[SW_N])
    var mub = Int(pi[SW_MUB])
    var meq = Int(pi[SW_MEQ])
    var words = opt_dual_simplex_scratch(n, mub, meq)
    var iwords = opt_dual_simplex_iscratch(n, mub, meq)
    opt_dual_simplex_problem(Int(first_in) + t, c, aub, bub, aeq, beq, lb, ub, xo, dual, info, pi, pf,
                             ws + t * words, wi + t * iwords)


def opt_ipm_kernel(c: PW, aub: PW, bub: PW, aeq: PW, beq: PW, lb: PW, ub: PW, xo: PW, dual: PW, info: PW, pi: PI,
                   pf: PW, ws: PW, wi: PI, first_in: Int32, count_in: Int32):
    """Problem first + t of the batch on thread t (optimize/ipm_body.mojo; lane w747), its slices t of `ws` and
    `wi`."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var n = Int(pi[SW_N])
    var mub = Int(pi[SW_MUB])
    var meq = Int(pi[SW_MEQ])
    var words = opt_ipm_scratch(n, mub, meq)
    var iwords = opt_ipm_iscratch(n, mub, meq)
    opt_ipm_problem(Int(first_in) + t, c, aub, bub, aeq, beq, lb, ub, xo, dual, info, pi, pf, ws + t * words,
                    wi + t * iwords)


def opt_milp_kernel(c: PW, aub: PW, bub: PW, aeq: PW, beq: PW, lb: PW, ub: PW, ig: PW, xo: PW, dual: PW, info: PW,
                    pi: PI, pf: PW, ws: PW, wi: PI, first_in: Int32, count_in: Int32):
    """Problem first + t of the batch on thread t (optimize/milp_body.mojo; lane w747), its slices t of `ws` and
    `wi`; `ig` the integrality words every problem shares."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var n = Int(pi[SW_N])
    var mub = Int(pi[SW_MUB])
    var meq = Int(pi[SW_MEQ])
    var depth = Int(pi[WW_DEPTH])
    var words = opt_milp_scratch(n, mub, meq, depth)
    var iwords = opt_milp_iscratch(n, mub, meq, depth)
    opt_milp_problem(Int(first_in) + t, c, aub, bub, aeq, beq, lb, ub, ig, xo, dual, info, pi, pf, ws + t * words,
                     wi + t * iwords)


# ---------------------------------------------------------------------------------------------------- transfers


def _opt_ctx() raises -> DeviceContext:
    return process_ctx[OPT_CTX_SLOT]()


@always_inline
def opt_input_count(stride: Int, per: Int, batch: Int) -> Int:
    """Words of one input: one block when shared (stride 0), else one per problem."""
    if per <= 0:
        return 0
    if stride == 0:
        return per
    return batch * per


def _up(ctx: DeviceContext, addr: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    """`count` float32 words at `addr` (the caller's, alive for the call), or a one-word stand-in for an input with
    no words (never read: its rows are zero)."""
    if count <= 0:
        return ctx.enqueue_create_buffer[DType.float32](1)
    return transfer_upload_ptr[DType.float32](ctx, f32_ptr(addr), count, count)


def _up_i32(ctx: DeviceContext, words: List[Int32]) raises -> DeviceBuffer[DType.int32]:
    var n = len(words)
    return transfer_upload_ptr[DType.int32](
        ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())), n, n)


def _up_f32(ctx: DeviceContext, words: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    var n = len(words)
    return transfer_upload_ptr[DType.float32](
        ctx, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())), n, n)


def _download(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], n: Int, addr: Int) raises:
    transfer_download_f32_into[_OPT_POOL](ctx, buf, n, f32_ptr(addr))


def _up64(ctx: DeviceContext, addr: Int, count: Int) raises -> DeviceBuffer[DType.uint64]:
    """`count` binary64 words at `addr` (the caller's float64 array, alive for the call, read as its words), or a
    one-word stand-in for an input with no words (never read)."""
    if count <= 0:
        return ctx.enqueue_create_buffer[DType.uint64](1)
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
    """The plan words as the Int32 words the bodies read (the door bounds every word below 2^31)."""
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


# ---------------------------------------------------------------------------------------------------- operations


def optimize_qp_device(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 1: the batch of dense QPs, one thread per problem (optimize/qp_body.mojo)."""
    var n = p[QW_N]
    var m = p[QW_M]
    var batch = p[QW_BATCH]
    var ctx = _opt_ctx()
    var dP = _up(ctx, a[0], opt_input_count(p[QW_SP], n * n, batch))
    var dq = _up(ctx, a[1], opt_input_count(p[QW_SQ], n, batch))
    var dA = _up(ctx, a[2], opt_input_count(p[QW_SA], m * n, batch))
    var dl = _up(ctx, a[3], opt_input_count(p[QW_SL], m, batch))
    var du = _up(ctx, a[4], opt_input_count(p[QW_SU], m, batch))
    var dx = ctx.enqueue_create_buffer[DType.float32](max(batch * n, 1))
    var dy = ctx.enqueue_create_buffer[DType.float32](max(batch * m, 1))
    var dinfo = ctx.enqueue_create_buffer[DType.float32](batch * QI_LEN)
    var words = opt_words32(p)
    var floats = opt_floats32(f)
    var pib = _up_i32(ctx, words)
    var pfb = _up_f32(ctx, floats)
    var per = opt_qp_scratch(n, m)
    var span = opt_range(per, batch)
    var ws = ctx.enqueue_create_buffer[DType.float32](span * per)
    var first = 0
    while first < batch:  # driver-loop: over the launch ranges of one batch (one launch unless the batch is huge)
        var count = min(span, batch - first)
        ctx.enqueue_function[opt_qp_kernel](
            dP.unsafe_ptr(), dq.unsafe_ptr(), dA.unsafe_ptr(), dl.unsafe_ptr(), du.unsafe_ptr(), dx.unsafe_ptr(),
            dy.unsafe_ptr(), dinfo.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(), ws.unsafe_ptr(), Int32(first),
            Int32(count), grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
        first += count
    ctx.synchronize()
    _download(ctx, dx, batch * n, a[5])
    if m > 0:
        _download(ctx, dy, batch * m, a[6])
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


def optimize_pdlp_device(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 2: the batch of LPs by PDLP, one thread per problem (optimize/lp_body.mojo)."""
    var n = p[LW_N]
    var mub = p[LW_MUB]
    var meq = p[LW_MEQ]
    var m = mub + meq
    var batch = p[LW_BATCH]
    var ctx = _opt_ctx()
    var dc = _up(ctx, a[0], opt_input_count(p[LW_SC], n, batch))
    var daub = _up(ctx, a[1], opt_input_count(p[LW_SAUB], mub * n, batch))
    var dbub = _up(ctx, a[2], opt_input_count(p[LW_SBUB], mub, batch))
    var daeq = _up(ctx, a[3], opt_input_count(p[LW_SAEQ], meq * n, batch))
    var dbeq = _up(ctx, a[4], opt_input_count(p[LW_SBEQ], meq, batch))
    var dlb = _up(ctx, a[5], opt_input_count(p[LW_SL], n, batch))
    var dub = _up(ctx, a[6], opt_input_count(p[LW_SU], n, batch))
    var dx = ctx.enqueue_create_buffer[DType.float32](max(batch * n, 1))
    var dd = ctx.enqueue_create_buffer[DType.float32](max(2 * batch * m, 1))
    var dinfo = ctx.enqueue_create_buffer[DType.float32](batch * LI_LEN)
    var words = opt_words32(p)
    var floats = opt_floats32(f)
    var pib = _up_i32(ctx, words)
    var pfb = _up_f32(ctx, floats)
    var per = opt_pdlp_scratch(n, m)
    var span = opt_range(per, batch)
    var ws = ctx.enqueue_create_buffer[DType.float32](span * per)
    var first = 0
    while first < batch:  # driver-loop: over the launch ranges of one batch (one launch unless the batch is huge)
        var count = min(span, batch - first)
        ctx.enqueue_function[opt_pdlp_kernel](
            dc.unsafe_ptr(), daub.unsafe_ptr(), dbub.unsafe_ptr(), daeq.unsafe_ptr(), dbeq.unsafe_ptr(),
            dlb.unsafe_ptr(), dub.unsafe_ptr(), dx.unsafe_ptr(), dd.unsafe_ptr(), dinfo.unsafe_ptr(),
            pib.unsafe_ptr(), pfb.unsafe_ptr(), ws.unsafe_ptr(), Int32(first), Int32(count),
            grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
        first += count
    ctx.synchronize()
    _download(ctx, dx, batch * n, a[7])
    if m > 0:
        _download(ctx, dd, 2 * batch * m, a[8])
    _download(ctx, dinfo, batch * LI_LEN, a[9])
    _ = dd^  # with m == 0 its last use is the launch: named past the drain
    _ = dc^
    _ = daub^
    _ = dbub^
    _ = daeq^
    _ = dbeq^
    _ = dlb^
    _ = dub^
    _ = ws^
    _ = pib^
    _ = pfb^
    _ = words^
    _ = floats^


def optimize_lp64_device(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operations 3, 7 and 8 (lane w747: was the primal simplex's alone): the batch of LPs by the primal simplex
    method (optimize/simplex_body.mojo), the dual simplex method (optimize/dual_simplex_body.mojo) or the
    interior-point method (optimize/ipm_body.mojo), one thread per problem, over binary64 words: the host column's
    words, bit for bit. The whole solve runs in the kernel; the host uploads the inputs and downloads the outputs."""
    var n = p[SW_N]
    var mub = p[SW_MUB]
    var meq = p[SW_MEQ]
    var m = mub + meq
    var batch = p[SW_BATCH]
    var ctx = _opt_ctx()
    var dc = _up64(ctx, a[0], opt_input_count(p[SW_SC], n, batch))
    var daub = _up64(ctx, a[1], opt_input_count(p[SW_SAUB], mub * n, batch))
    var dbub = _up64(ctx, a[2], opt_input_count(p[SW_SBUB], mub, batch))
    var daeq = _up64(ctx, a[3], opt_input_count(p[SW_SAEQ], meq * n, batch))
    var dbeq = _up64(ctx, a[4], opt_input_count(p[SW_SBEQ], meq, batch))
    var dlb = _up64(ctx, a[5], opt_input_count(p[SW_SL], n, batch))
    var dub = _up64(ctx, a[6], opt_input_count(p[SW_SU], n, batch))
    var dx = ctx.enqueue_create_buffer[DType.uint64](max(batch * n, 1))
    # lane w641 (T1): the row blocks (2 m a problem), then the bounds' blocks (4 n a problem: lower / upper residual
    # and marginals, optimize/simplex_body.mojo)
    var dd = ctx.enqueue_create_buffer[DType.uint64](max(2 * batch * m + 4 * batch * n, 1))
    var dinfo = ctx.enqueue_create_buffer[DType.uint64](batch * LI_LEN)
    var words = opt_words32(p)
    var tolw = List[UInt64](capacity=len(f))
    for i in range(len(f)):  # small-loop(the operation's two or three tolerances, as their words)
        tolw.append(dw(f[i]))
    var pib = _up_i32(ctx, words)
    var pfb = transfer_upload_ptr[DType.uint64](
        ctx, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(tolw.unsafe_ptr())), len(tolw),
        len(tolw))
    var per = opt_simplex_scratch(n, mub, meq)
    var iper = opt_simplex_iscratch(n, mub, meq)
    if op == OPT_OP_DUAL_SIMPLEX:
        per = opt_dual_simplex_scratch(n, mub, meq)
        iper = opt_dual_simplex_iscratch(n, mub, meq)
    elif op == OPT_OP_IPM:
        per = opt_ipm_scratch(n, mub, meq)
        iper = opt_ipm_iscratch(n, mub, meq)
    elif op == OPT_OP_MILP:
        per = opt_milp_scratch(n, mub, meq, p[WW_DEPTH])
        iper = opt_milp_iscratch(n, mub, meq, p[WW_DEPTH])
    # operation 9's eleventh input, the integrality words (a one-word stand-in for the other operations: never read)
    var ig_at = 0
    var ig_count = 0
    if op == OPT_OP_MILP:
        ig_at = a[10]
        ig_count = n
    var dig = _up64(ctx, ig_at, ig_count)
    var span = opt_range(per + iper, batch)
    var ws = ctx.enqueue_create_buffer[DType.uint64](max(span * per, 1))
    var wsi = ctx.enqueue_create_buffer[DType.int32](max(span * iper, 1))
    var first = 0
    while first < batch:  # driver-loop: over the launch ranges of one batch (one launch unless the batch is huge)
        var count = min(span, batch - first)
        # the method is chosen here, once per launch: each kernel holds one method's body
        if op == OPT_OP_DUAL_SIMPLEX:
            ctx.enqueue_function[opt_dual_simplex_kernel](
                dc.unsafe_ptr(), daub.unsafe_ptr(), dbub.unsafe_ptr(), daeq.unsafe_ptr(), dbeq.unsafe_ptr(),
                dlb.unsafe_ptr(), dub.unsafe_ptr(), dx.unsafe_ptr(), dd.unsafe_ptr(), dinfo.unsafe_ptr(),
                pib.unsafe_ptr(), pfb.unsafe_ptr(), ws.unsafe_ptr(), wsi.unsafe_ptr(), Int32(first), Int32(count),
                grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
        elif op == OPT_OP_MILP:
            ctx.enqueue_function[opt_milp_kernel](
                dc.unsafe_ptr(), daub.unsafe_ptr(), dbub.unsafe_ptr(), daeq.unsafe_ptr(), dbeq.unsafe_ptr(),
                dlb.unsafe_ptr(), dub.unsafe_ptr(), dig.unsafe_ptr(), dx.unsafe_ptr(), dd.unsafe_ptr(),
                dinfo.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(), ws.unsafe_ptr(), wsi.unsafe_ptr(),
                Int32(first), Int32(count), grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
        elif op == OPT_OP_IPM:
            ctx.enqueue_function[opt_ipm_kernel](
                dc.unsafe_ptr(), daub.unsafe_ptr(), dbub.unsafe_ptr(), daeq.unsafe_ptr(), dbeq.unsafe_ptr(),
                dlb.unsafe_ptr(), dub.unsafe_ptr(), dx.unsafe_ptr(), dd.unsafe_ptr(), dinfo.unsafe_ptr(),
                pib.unsafe_ptr(), pfb.unsafe_ptr(), ws.unsafe_ptr(), wsi.unsafe_ptr(), Int32(first), Int32(count),
                grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
        else:
            ctx.enqueue_function[opt_simplex_kernel](
                dc.unsafe_ptr(), daub.unsafe_ptr(), dbub.unsafe_ptr(), daeq.unsafe_ptr(), dbeq.unsafe_ptr(),
                dlb.unsafe_ptr(), dub.unsafe_ptr(), dx.unsafe_ptr(), dd.unsafe_ptr(), dinfo.unsafe_ptr(),
                pib.unsafe_ptr(), pfb.unsafe_ptr(), ws.unsafe_ptr(), wsi.unsafe_ptr(), Int32(first), Int32(count),
                grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
        first += count
    ctx.synchronize()
    _down64(ctx, dx, batch * n, a[7])
    _down64(ctx, dd, 2 * batch * m + 4 * batch * n, a[8])  # lane w641: the bounds' blocks too (n >= 1)
    _down64(ctx, dinfo, batch * LI_LEN, a[9])
    _ = dd^  # with m == 0 its last use is the launch: named past the drain
    _ = dc^
    _ = daub^
    _ = dbub^
    _ = daeq^
    _ = dbeq^
    _ = dlb^
    _ = dub^
    _ = dig^
    _ = ws^
    _ = wsi^
    _ = pib^
    _ = pfb^
    _ = words^
    _ = tolw^


def optimize_min_device(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 4: the batch of minimizations, one thread per problem (optimize/min_body.mojo)."""
    var n = p[MW_N]
    var m = p[MW_M]
    var batch = p[MW_BATCH]
    var ctx = _opt_ctx()
    var dx0 = _up(ctx, a[0], opt_input_count(p[MW_SX0], n, batch))
    # lane nf-usermodels: a user objective's A is its plan (words read from the host plan), its b is not read
    var dA = _up(ctx, a[1], opt_input_count(p[MW_SA], user_data_words(p, a[1], opt_min_data_words(p)), batch))
    var db = _up(ctx, a[2], opt_input_count(p[MW_SB], user_rhs_words(p, opt_min_rhs_words(p)), batch))
    var dx = ctx.enqueue_create_buffer[DType.float32](batch * n)
    var dj = ctx.enqueue_create_buffer[DType.float32](batch * n)
    var dinfo = ctx.enqueue_create_buffer[DType.float32](batch * MI_LEN)
    var words = opt_words32(p)
    var floats = opt_floats32(f)
    var pib = _up_i32(ctx, words)
    var pfb = _up_f32(ctx, floats)
    var per = opt_min_scratch(n, m, p[MW_MAXCOR], opt_min_sqp_rows(p[MW_METHOD], n, p[MW_MEQ], p[MW_MINEQ]),
                              p[MW_BOUNDED] != 0)
    # lane nf-leftovers-2: SLSQP's constraint block, one block for the batch ((meq + mineq) (n + 1) + 2 n words);
    # lane w641 (T1): the 2 n bound words of a bounded L-BFGS-B or Nelder-Mead problem; one word (never read) else
    var c_words = (p[MW_MEQ] + p[MW_MINEQ]) * (n + 1) + 2 * n if (p[MW_METHOD] == MIN_SLSQP or p[MW_BOUNDED] != 0) else 1
    var dC = _up(ctx, a[6], c_words)
    var span = opt_range(per, batch)
    var ws = ctx.enqueue_create_buffer[DType.float32](span * per)
    var first = 0
    while first < batch:  # driver-loop: over the launch ranges of one batch (one launch unless the batch is huge)
        var count = min(span, batch - first)
        ctx.enqueue_function[opt_min_kernel](
            dx0.unsafe_ptr(), dA.unsafe_ptr(), db.unsafe_ptr(), dx.unsafe_ptr(), dj.unsafe_ptr(), dinfo.unsafe_ptr(),
            pib.unsafe_ptr(), pfb.unsafe_ptr(), ws.unsafe_ptr(), dC.unsafe_ptr(), Int32(first), Int32(count),
            grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
        first += count
    ctx.synchronize()
    _download(ctx, dx, batch * n, a[3])
    _download(ctx, dj, batch * n, a[4])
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
