# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""minimize's other methods on the device (lane w730): operation 5 of the table (optimize/words.mojo), one thread per
problem of the batch as optimize/table_device.mojo's operation 4 (optimize/device.mojo's module note: the units are the
problems, the scratch is one device workspace, a huge batch runs as consecutive ranges). The method is a compile-time parameter of the
kernel, chosen once per call, so each launch's kernel holds one method. A whole solve runs inside the kernel: the host
reads nothing between iterations. The arithmetic is optimize/method_problem.mojo's, the host column's."""
from optimize.device import (
    OPT_TPB, _opt_ctx, _gid, _grid, _land, _up, _up_bound, _up_i32, _up_f32, _download, opt_input_count, opt_words32,
    opt_floats32,
)
from optimize.table_device import opt_min_data_words, opt_min_rhs_words
from core.device_lent import answer_words
from optimize.linalg_body import PF, PI
from optimize.method_problem import opt_min_method_problem, opt_method_scratch, opt_method_matrix_words
from optimize.usermodel_objective import user_data_words, user_rhs_words
from optimize.words import (
    MW_N, MW_M, MW_BATCH, MW_METHOD, MW_SX0, MW_SA, MW_SB, MW_MEQ, MW_MINEQ, MW_ROOM, MW_START, XI_LEN, opt_method_block_words,
    MIN_BFGS, MIN_CG, MIN_NEWTON_CG, MIN_POWELL, MIN_TNC, MIN_DOGLEG, MIN_TRUST_NCG, MIN_TRUST_KRYLOV, MIN_TRUST_EXACT,
    MIN_DIFFERENCED, MIN_KEPT, MIN_TRUST_CONSTR, MW_LEN, opt_lent_at, opt_range,
)


def opt_min_method_kernel[METHOD: Int](x0: PF, A: PF, b: PF, xo: PF, jac: PF, info: PF, mat: PF, pi: PI, pf: PF,
                                       ws: PF, Cb: PF, first_in: Int32, count_in: Int32):
    """Problem first + t of the batch on thread t by METHOD, its scratch slice t of `ws`."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var words = opt_method_scratch(METHOD, Int(pi[unsafe_offset=MW_N]), Int(pi[unsafe_offset=MW_M]), Int(pi[unsafe_offset=MW_MEQ]), Int(pi[unsafe_offset=MW_MINEQ]),
                                   Int(pi[unsafe_offset=MW_ROOM]))
    opt_min_method_problem[METHOD](Int(first_in) + t, x0, A, b, xo, jac, info, mat, pi, pf, ws.unsafe_offset(t * words), Cb)


def _run[METHOD: Int](a: List[Int], p: List[Int], f: List[Float64]) raises:
    var n = p[MW_N]
    var batch = p[MW_BATCH]
    var ctx = _opt_ctx()
    var dx0 = _up(ctx, a[0], opt_input_count(p[MW_SX0], n, batch), opt_lent_at(p, MW_LEN, 0))
    var dA = _up_bound(ctx, a[1], opt_input_count(p[MW_SA], user_data_words(p, a[1], opt_min_data_words(p)), batch),
                       opt_lent_at(p, MW_LEN, 1), p, MW_LEN)
    var db = _up(ctx, a[2], opt_input_count(p[MW_SB], user_rhs_words(p, opt_min_rhs_words(p)), batch),
                 opt_lent_at(p, MW_LEN, 2))
    var x_stays = opt_lent_at(p, MW_LEN, 3)
    var g_stays = opt_lent_at(p, MW_LEN, 4)
    var mat_stays = opt_lent_at(p, MW_LEN, 7)
    var dx = answer_words[DType.float32](ctx, a[3], batch * n, x_stays)
    var dj = answer_words[DType.float32](ctx, a[4], batch * n, g_stays)
    var dinfo = ctx.enqueue_create_buffer[DType.float32](batch * XI_LEN)
    var mat_words = batch * opt_method_matrix_words(METHOD, n)
    var started = p[MW_START] != 0 and mat_words > 0  # the caller's hess_inv0 or direc, one copy a problem
    # (a matrix that stays has the caller's start, where one is given, in its device words already)
    var dmat = _up(ctx, a[7], mat_words) if started and not mat_stays else answer_words[DType.float32](
        ctx, a[7], mat_words, mat_stays)
    var words = opt_words32(p)
    var floats = opt_floats32(f)
    var pib = _up_i32(ctx, words)
    var pfb = _up_f32(ctx, floats)
    var dC = _up(ctx, a[6], opt_method_block_words(p))
    var per = opt_method_scratch(METHOD, n, p[MW_M], p[MW_MEQ], p[MW_MINEQ], p[MW_ROOM])
    var span = opt_range(per, batch)
    var ws = ctx.enqueue_create_buffer[DType.float32](span * per)
    var first = 0
    while first < batch:  # driver-loop: over the launch ranges of one batch (one launch unless the batch is huge)
        var count = min(span, batch - first)
        ctx.enqueue_function[opt_min_method_kernel[METHOD]](
            dx0.unsafe_ptr(), dA.unsafe_ptr(), db.unsafe_ptr(), dx.unsafe_ptr(), dj.unsafe_ptr(), dinfo.unsafe_ptr(),
            dmat.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(), ws.unsafe_ptr(), dC.unsafe_ptr(), Int32(first),
            Int32(count), grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
        first += count
    ctx.synchronize()
    _land(ctx, dx, batch * n, a[3], x_stays)
    _land(ctx, dj, batch * n, a[4], g_stays)
    if mat_words > 0:
        _land(ctx, dmat, mat_words, a[7], mat_stays)
    _download(ctx, dinfo, batch * XI_LEN, a[5])
    _ = dx0^
    _ = dA^
    _ = db^
    _ = dC^
    _ = ws^
    _ = pib^
    _ = pfb^
    _ = words^
    _ = floats^


def optimize_min_method_device(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 5: the batch of minimizations by p[MW_METHOD] (`optimize_native_words` refused every other code)."""
    var method = p[MW_METHOD]
    if method == MIN_BFGS:
        _run[MIN_BFGS](a, p, f)
    elif method == MIN_CG:
        _run[MIN_CG](a, p, f)
    elif method == MIN_NEWTON_CG:
        _run[MIN_NEWTON_CG](a, p, f)
    elif method == MIN_POWELL:
        _run[MIN_POWELL](a, p, f)
    elif method == MIN_TNC:
        _run[MIN_TNC](a, p, f)
    elif method == MIN_DOGLEG:
        _run[MIN_DOGLEG](a, p, f)
    elif method == MIN_TRUST_NCG:
        _run[MIN_TRUST_NCG](a, p, f)
    elif method == MIN_TRUST_KRYLOV:
        _run[MIN_TRUST_KRYLOV](a, p, f)
    elif method == MIN_TRUST_EXACT:
        _run[MIN_TRUST_EXACT](a, p, f)
    elif method == MIN_DIFFERENCED + MIN_NEWTON_CG:
        _run[MIN_DIFFERENCED + MIN_NEWTON_CG](a, p, f)
    elif method == MIN_DIFFERENCED + MIN_TRUST_NCG:
        _run[MIN_DIFFERENCED + MIN_TRUST_NCG](a, p, f)
    elif method == MIN_DIFFERENCED + MIN_TRUST_KRYLOV:
        _run[MIN_DIFFERENCED + MIN_TRUST_KRYLOV](a, p, f)
    elif method == MIN_DIFFERENCED + MIN_DOGLEG:  # (lane w1432: the Hessian by the caller's program)
        _run[MIN_DIFFERENCED + MIN_DOGLEG](a, p, f)
    elif method == MIN_DIFFERENCED + MIN_TRUST_EXACT:
        _run[MIN_DIFFERENCED + MIN_TRUST_EXACT](a, p, f)
    elif method == MIN_KEPT + MIN_NEWTON_CG:
        _run[MIN_KEPT + MIN_NEWTON_CG](a, p, f)
    elif method == MIN_KEPT + MIN_TRUST_NCG:
        _run[MIN_KEPT + MIN_TRUST_NCG](a, p, f)
    elif method == MIN_KEPT + MIN_TRUST_KRYLOV:
        _run[MIN_KEPT + MIN_TRUST_KRYLOV](a, p, f)
    else:
        _run[MIN_TRUST_CONSTR](a, p, f)
