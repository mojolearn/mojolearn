# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""solve_qp's AND minimize's OPERATIONS ON THE DEVICE (operations 1 and 4; out of optimize/device.mojo unchanged, lane w1434,
2027-01-01): the kernels over optimize/qp_body.mojo and optimize/min_body.mojo, and their launches, as
optimize/device.mojo ONE THREAD PER PROBLEM says. A file of its own: optimize/device.mojo holds the transfers and the grid every run
of the family imports, so the integrators and linprog's methods compiled both bodies for a transfer."""
from optimize.linalg_body import PF, PI
from core.device_lent import answer_words
from optimize.device import (
    OPT_TPB, _download, _gid, _grid, _land, _opt_ctx, _plan_f32, _plan_i32, _up, _up_bound, _up_f32, _up_i32, opt_floats32,
    opt_input_count, opt_words32,
)
from optimize.qp_body import opt_qp_polish_scratch, opt_qp_problem, opt_qp_scratch
from optimize.usermodel_objective import user_data_words, user_rhs_words  # lane nf-usermodels
from optimize.usermodel_objective import OBJ_ASKED  # lane w1245: the asking instance of operation 4's kernel
from optimize.min_body import opt_min_problem, opt_min_scratch
from optimize.min_body import opt_min_sqp_rows  # lane nf-leftovers-2
from optimize.words import MW_METHOD, MW_MEQ, MW_MINEQ, MIN_SLSQP  # lane nf-leftovers-2
from optimize.words import BOUNDED_EACH, MW_BOUNDED  # lane w641 (T1): the bounded problems' scratch and block
from optimize.words import opt_range
from optimize.words import MW_LEN, QW_LEN, opt_lent_at  # lane w922: lent arrays
from optimize.words import (  # audit w1252a: a request kept on the device
    OW_PLAN_BIT, OW_PLAN_FLOATS, OW_PLAN_INFO, OW_PLAN_INTS, OW_PLAN_WS,
)
from optimize.words import (
    QW_N, QW_M, QW_BATCH, QW_POLISH, QW_SP, QW_SQ, QW_SA, QW_SL, QW_SU, QI_LEN,
    MW_N, MW_M, MW_BATCH, MW_MAXCOR, MW_SX0, MW_SA, MW_SB, MW_OBJECTIVE, MI_LEN, OBJ_QUADRATIC, OBJ_ROSENBROCK,
)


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
    """Operation 4's scratch words a problem. Read by the operation and, through optimize/optimize_fn_entry.mojo, by the rounds
    that keep the workspace for it (optimize/asked_run.mojo), so both size it alike."""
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
    var boxes = batch if p[MW_BOUNDED] == BOUNDED_EACH else 1
    var c_words = (p[MW_MEQ] + p[MW_MINEQ]) * (n + 1) + 2 * n * boxes if (p[MW_METHOD] == MIN_SLSQP or p[MW_BOUNDED] != 0) else 1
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
