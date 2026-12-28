# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""linprog's float64 operations on the device, BY THE COST RULE (lane w996, 2026-12-28; docs/plans/OPEN_WORK_0.9.2.md
E3): `optimize_lp64_on_device` is what the family's table calls for operations 3, 7, 8 and 9. THE COST RULE
(optimize/words.mojo `opt_lp_spread`, from the call's sizes alone) chooses, once per call, between a problem whole in
one device thread, the batch's problems side by side (the four kernels here, each one method's body), and a problem's
stages on every device thread, the problems one after another (optimize/lp_drive.mojo `lp_drive_buffers`). The words
are the same either way (optimize/dual_simplex_body.mojo's note), so the rule decides where the answer is computed,
never what it is.

One upload of the inputs, the launches, one download of each output: no host step between them but the stop words
the driver reads.

A FILE OF ITS OWN (audit w996a: the kernels stood in optimize/device.mojo, whose transfers and grid every run of the
family imports): the libraries of scipy.optimize's searches and of scipy.integrate do not compile these methods, so an
edit of one rebuilds the optimize library and the linear one (QuantileRegressor's), no other.

UNSAFE MEMORY OPERATIONS: the kernels' arguments; the tolerance words' upload reads the call's own list by its address,
as optimize/device.mojo's does (the list is named past the wait)."""
from core.d64_words import dw
from core.device_lent import answer_words, publish_words
from core.member_dtypes import MEMBER_F64
from core.transfer import transfer_upload_ptr
from optimize.device import (
    OPT_TPB, _down64, _gid, _grid, _opt_ctx, _up64, _up_i32, opt_input_count, opt_words32,
)
from optimize.dual_simplex_body import opt_dual_simplex_iscratch, opt_dual_simplex_problem, opt_dual_simplex_scratch
from optimize.ipm_body import opt_ipm_iscratch, opt_ipm_problem, opt_ipm_scratch
from optimize.lp_drive import lp_drive_buffers
from optimize.milp_body import opt_milp_iscratch, opt_milp_problem, opt_milp_scratch
from optimize.primal_simplex_body import opt_simplex_iscratch, opt_simplex_problem, opt_simplex_scratch
from optimize.simplex_body import PI, PW
from optimize.words import (
    IF_CROSSOVER, LI_LEN, OPT_OP_DUAL_SIMPLEX, OPT_OP_IPM, OPT_OP_MILP, OPT_OP_SIMPLEX, SF_RULE, SW_BATCH, SW_LEN,
    SW_MAX_ITER, SW_MEQ, SW_MUB, SW_N, SW_SAEQ, SW_SAUB, SW_SBEQ, SW_SBUB, SW_SC, SW_SL, SW_SU, WW_DEPTH, WW_LEN, opt_lent_at, opt_lp_spread,
    opt_range,
)


# ------------------------------------------------------------------------------- a problem whole in one thread


def opt_simplex_kernel(c: PW, aub: PW, bub: PW, aeq: PW, beq: PW, lb: PW, ub: PW, xo: PW, dual: PW, info: PW, pi: PI,
                       pf: PW, ws: PW, wi: PI, first_in: Int32, count_in: Int32):
    """Problem first + t of the batch on thread t (optimize/primal_simplex_body.mojo), its slices t of `ws` and `wi`."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var n = Int(pi[unsafe_offset=SW_N])
    var mub = Int(pi[unsafe_offset=SW_MUB])
    var meq = Int(pi[unsafe_offset=SW_MEQ])
    var words = opt_simplex_scratch(n, mub, meq)
    var iwords = opt_simplex_iscratch(n, mub, meq)
    opt_simplex_problem(Int(first_in) + t, c, aub, bub, aeq, beq, lb, ub, xo, dual, info, pi, pf, ws.unsafe_offset(t * words),
                        wi.unsafe_offset(t * iwords))


def opt_dual_simplex_kernel(c: PW, aub: PW, bub: PW, aeq: PW, beq: PW, lb: PW, ub: PW, xo: PW, dual: PW, info: PW,
                            pi: PI, pf: PW, ws: PW, wi: PI, first_in: Int32, count_in: Int32):
    """Problem first + t of the batch on thread t (optimize/dual_simplex_body.mojo; lane w747), its slices t of `ws`
    and `wi`."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var n = Int(pi[unsafe_offset=SW_N])
    var mub = Int(pi[unsafe_offset=SW_MUB])
    var meq = Int(pi[unsafe_offset=SW_MEQ])
    var words = opt_dual_simplex_scratch(n, mub, meq)
    var iwords = opt_dual_simplex_iscratch(n, mub, meq)
    opt_dual_simplex_problem(Int(first_in) + t, c, aub, bub, aeq, beq, lb, ub, xo, dual, info, pi, pf,
                             ws.unsafe_offset(t * words), wi.unsafe_offset(t * iwords))


def opt_ipm_kernel(c: PW, aub: PW, bub: PW, aeq: PW, beq: PW, lb: PW, ub: PW, xo: PW, dual: PW, info: PW, pi: PI,
                   pf: PW, ws: PW, wi: PI, first_in: Int32, count_in: Int32):
    """Problem first + t of the batch on thread t (optimize/ipm_body.mojo; lane w747), its slices t of `ws` and
    `wi`."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var n = Int(pi[unsafe_offset=SW_N])
    var mub = Int(pi[unsafe_offset=SW_MUB])
    var meq = Int(pi[unsafe_offset=SW_MEQ])
    var words = opt_ipm_scratch(n, mub, meq)
    var iwords = opt_ipm_iscratch(n, mub, meq)
    opt_ipm_problem(Int(first_in) + t, c, aub, bub, aeq, beq, lb, ub, xo, dual, info, pi, pf, ws.unsafe_offset(t * words),
                    wi.unsafe_offset(t * iwords))


def opt_milp_kernel(c: PW, aub: PW, bub: PW, aeq: PW, beq: PW, lb: PW, ub: PW, ig: PW, xo: PW, dual: PW, info: PW,
                    pi: PI, pf: PW, ws: PW, wi: PI, first_in: Int32, count_in: Int32):
    """Problem first + t of the batch on thread t (optimize/milp_body.mojo; lane w747), its slices t of `ws` and
    `wi`; `ig` the integrality words every problem shares."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var n = Int(pi[unsafe_offset=SW_N])
    var mub = Int(pi[unsafe_offset=SW_MUB])
    var meq = Int(pi[unsafe_offset=SW_MEQ])
    var depth = Int(pi[unsafe_offset=WW_DEPTH])
    var words = opt_milp_scratch(n, mub, meq, depth)
    var iwords = opt_milp_iscratch(n, mub, meq, depth)
    opt_milp_problem(Int(first_in) + t, c, aub, bub, aeq, beq, lb, ub, ig, xo, dual, info, pi, pf, ws.unsafe_offset(t * words),
                     wi.unsafe_offset(t * iwords))


# ---------------------------------------------------------------------------------------------- the operation


def optimize_lp64_on_device(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operations 3, 7, 8 and 9: the batch of LPs by the primal simplex method, the dual simplex method, the
    interior-point method or the branch and bound, over binary64 words: the host column's words, bit for bit. The
    whole solve runs in the kernels; the host uploads the inputs and downloads the outputs. The cost rule is one
    compare a call (module note)."""
    var n = p[SW_N]
    var mub = p[SW_MUB]
    var meq = p[SW_MEQ]
    var m = mub + meq
    var batch = p[SW_BATCH]
    var spread = opt_lp_spread(op, n, mub, meq, batch)
    var ctx = _opt_ctx()
    var base = WW_LEN if op == OPT_OP_MILP else SW_LEN
    var dc = _up64(ctx, a[0], opt_input_count(p[SW_SC], n, batch), opt_lent_at(p, base, 0))
    var daub = _up64(ctx, a[1], opt_input_count(p[SW_SAUB], mub * n, batch), opt_lent_at(p, base, 1))
    var dbub = _up64(ctx, a[2], opt_input_count(p[SW_SBUB], mub, batch), opt_lent_at(p, base, 2))
    var daeq = _up64(ctx, a[3], opt_input_count(p[SW_SAEQ], meq * n, batch), opt_lent_at(p, base, 3))
    var dbeq = _up64(ctx, a[4], opt_input_count(p[SW_SBEQ], meq, batch), opt_lent_at(p, base, 4))
    var dlb = _up64(ctx, a[5], opt_input_count(p[SW_SL], n, batch))
    var dub = _up64(ctx, a[6], opt_input_count(p[SW_SU], n, batch))
    var x_stays = opt_lent_at(p, base, 7)
    var rows_stay = opt_lent_at(p, base, 8)
    var dx = answer_words[DType.uint64](ctx, a[7], batch * n, x_stays)
    # lane w641 (T1): the row blocks (2 m a problem), then the bounds' blocks (4 n a problem: lower / upper residual
    # and marginals, optimize/simplex_body.mojo)
    var dd = answer_words[DType.uint64](ctx, a[8], 2 * batch * m + 4 * batch * n, rows_stay)
    var dinfo = ctx.enqueue_create_buffer[DType.uint64](batch * LI_LEN)
    var words = opt_words32(p)
    var tolw = List[UInt64](capacity=len(f))
    for i in range(len(f)):  # small-loop(the operation's two to four tolerances, as their words)
        tolw.append(dw(f[i]))
    var pib = _up_i32(ctx, words)
    var pfb = transfer_upload_ptr[DType.uint64](
        ctx, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(tolw.unsafe_ptr())), len(tolw),
        len(tolw))
    # operation 9's eleventh input, the integrality words (a one-word stand-in for the other operations: never read)
    var ig_at = 0
    var ig_count = 0
    var depth = 0
    if op == OPT_OP_MILP:
        ig_at = a[10]
        ig_count = n
        depth = p[WW_DEPTH]
    var dig = _up64(ctx, ig_at, ig_count)
    # the one-thread kernels' workspace, a slice a problem of a launch (the driver makes its own)
    var per = 1
    var iper = 1
    if not spread:
        if op == OPT_OP_DUAL_SIMPLEX:
            per = opt_dual_simplex_scratch(n, mub, meq)
            iper = opt_dual_simplex_iscratch(n, mub, meq)
        elif op == OPT_OP_IPM:
            per = opt_ipm_scratch(n, mub, meq)
            iper = opt_ipm_iscratch(n, mub, meq)
        elif op == OPT_OP_MILP:
            per = opt_milp_scratch(n, mub, meq, depth)
            iper = opt_milp_iscratch(n, mub, meq, depth)
        else:
            per = opt_simplex_scratch(n, mub, meq)
            iper = opt_simplex_iscratch(n, mub, meq)
    var span = opt_range(per + iper, batch)
    var ws = ctx.enqueue_create_buffer[DType.uint64](1 if spread else max(span * per, 1))
    var wsi = ctx.enqueue_create_buffer[DType.int32](1 if spread else max(span * iper, 1))
    var first = batch if spread else 0
    if spread:
        lp_drive_buffers(op, ctx, dc, daub, dbub, daeq, dbeq, dlb, dub, dig, dx, dd, dinfo, pib, pfb, n, mub, meq, batch,
                         p[SW_MAX_ITER], depth, op == OPT_OP_IPM and f[IF_CROSSOVER] != 0.0,
                         Int(f[SF_RULE]) if op == OPT_OP_SIMPLEX else 0)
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
    if not spread:
        ctx.synchronize()  # (the driver has waited)
    if x_stays:
        publish_words(ctx, a[7], batch * n, MEMBER_F64)
    else:
        _down64(ctx, dx, batch * n, a[7])
    if not rows_stay:  # (rows that stay are words the entry packs into its fields and publishes there)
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
