# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""x_decomp/ica.mojo's FastICA loops on resident device matrices (lane
py-runtime-b): the same statements on `DKit` (x_decomp/kit_device.mojo),
the same cells on the same values (eigh: `DKit.eigh`, DevExec's solve), so
the same words as the host column. Each Python scalar read (the largest
eigenvalue, a norm, a convergence limit) is one word home where Python read
it. GPU binding only."""
from x_decomp.cells import F32Ptr
from core.fit_loop_clock import FitLoop, fit_loop_start, fit_loop_stop
from core.member_history import history_at
from x_decomp.ica import ICA_F32_EPS, ICA_FLT_MIN, _recip_or0
from x_decomp.kit import (
    Mat, OP_ABS, OP_ADDS, OP_CUBE, OP_CUBEP, OP_EXPG, OP_EXPGP, OP_MAXS, OP_MUL, OP_ONEMSQ, OP_RECIP,
    OP_SCALE, OP_SQ, OP_SQRT, OP_SUB, OP_TANH, mat_from,
)
from x_decomp.kit_device import DKit, DMat
from x_decomp.select_ops import SEL_MAXABS


def ica_norm_dev(mut k: DKit, v: DMat) raises -> Float64:
    return k.word(k.ew1(OP_SQRT, k.total(k.ew1(OP_SQ, v, 0.0)), 0.0))


def sym_decorrelation_dev(mut k: DKit, W: DMat) raises -> DMat:
    var e = k.eigh(k.mm(W, W, False, True))
    # lane n9-decomp-eigh-families: the floor max(w[-1] eps, FLT_MIN) and
    # OP_MAXS on the device (was w home and a sync per decorrelation)
    var w = k.eig_floor(e.wd, ICA_F32_EPS, ICA_FLT_MIN)
    var ui = k.ew2(OP_MUL, e.vd, k.ew1(OP_RECIP, k.ew1(OP_SQRT, w, 0.0), 0.0))
    return k.mm(k.mm(ui, e.vd, False, True), W, False, False)


def ica_g_dev(k: DKit, Y: DMat, fun: Int, alpha: Float64, mut gp: DMat) raises -> DMat:
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C27_COMPONENTS (its use here: the fused contrast kernel) deleted 2026-11-15 by lane/expdel2-17-decomposition (owner lane/expdel2-06-base); code recoverable at 19e04d45d5.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C27_COMPONENTS.expdel2-17-decomposition.patch.
    var gx: DMat
    var g1: DMat
    if fun == 0:
        gx = k.ew1(OP_TANH, k.ew1(OP_SCALE, Y, alpha), 0.0)
        g1 = k.ew1(OP_SCALE, k.ew1(OP_ONEMSQ, gx, 0.0), alpha)
    elif fun == 1:
        gx = k.ew1(OP_EXPG, Y, 0.0)
        g1 = k.ew1(OP_EXPGP, Y, 0.0)
    else:
        gx = k.ew1(OP_CUBE, Y, 0.0)
        g1 = k.ew1(OP_CUBEP, Y, 0.0)
    gp = k.ew1(OP_SCALE, k.rowsum(g1), 1.0 / Float64(Y.c))
    return gx^


def ica_par_dev[HIST: Bool = False](mut k: DKit, X1: DMat, mut W: DMat, fun: Int, alpha: Float64, max_iter: Int,
                tol: Float64, mut loop: FitLoop, history: Int = 0) raises -> Int:
    # `loop`: the fixed-point loop's clock. Every iteration ends in the host
    # read of its limit (`k.word`), which drains the stream, so the clock is
    # read right after the last one with no synchronization added.
    # HIST (store_history, lane w530-t11b): that limit, already on the host, is the iteration's row [lim], as the
    # host column's (x_decomp/ica.mojo `ica_par`); no read is added.
    W = sym_decorrelation_dev(k, W)
    var p = X1.c
    var it = 0
    # lane alm-left: the queued setup (uploads, fills) drained ONCE before the
    # clock, outside the loop, so the loop region holds loop work only
    k.sync()
    var loop_start = fit_loop_start()
    for i in range(1, max_iter + 1):
        it = i
        var gp = DMat(0, 0)
        var gx = ica_g_dev(k, k.mm(W, X1, False, False), fun, alpha, gp)
        var W1 = sym_decorrelation_dev(
            k, k.ew2(OP_SUB, k.ew1(OP_SCALE, k.mm(gx, X1, False, True), 1.0 / Float64(p)), k.ew2(OP_MUL, W, gp))
        )
        var dots = k.rowsum(k.ew2(OP_MUL, W1, W))
        var lim = k.word(k.reduce(k.ew1(OP_ADDS, k.ew1(OP_ABS, dots, 0.0), -1.0), SEL_MAXABS))
        W = W1^
        comptime if HIST:
            history_at(history)[].add(lim)
        if lim < tol:
            break
    loop = fit_loop_stop(loop_start, it)
    return it


def ica_def_dev[HIST: Bool = False](mut k: DKit, X1: DMat, mut W: DMat, fun: Int, alpha: Float64, max_iter: Int,
                tol: Float64, mut loop: FitLoop, history: Int = 0) raises -> Int:
    # `loop`: every component's loop together, with n_iter_ (the largest
    # count); one synchronization after the last row is placed.
    # HIST (store_history, lane w530-t11b): each iteration's limit (already read home) and each component's
    # `end_group`, as the host column's (x_decomp/ica.mojo `ica_def`).
    var nc = W.r
    var p = X1.c
    var Winit = k.copy(W)
    var best = 0
    var first = True
    # lane alm-left: the queued setup (uploads, fills) drained ONCE before the
    # clock, outside the loop, so the loop region holds loop work only
    k.sync()
    var loop_start = fit_loop_start()
    for j in range(nc):  # small-loop(nc: components): one deflation row per component, each a device-sized loop
        var w = k.rows(Winit, j, j + 1)
        var Wp = k.rows(W, 0, j)
        if j > 0:
            w = k.ew2(OP_SUB, w, k.mm(k.mm(w, Wp, False, True), Wp, False, False))
        w = k.ew1(OP_SCALE, w, _recip_or0(ica_norm_dev(k, w)))
        var it = 0
        for i in range(1, max_iter + 1):
            it = i
            var gp = DMat(0, 0)
            var gx = ica_g_dev(k, k.mm(w, X1, False, False), fun, alpha, gp)
            var w1 = k.ew2(OP_SUB, k.ew1(OP_SCALE, k.mm(gx, X1, False, True), 1.0 / Float64(p)), k.ew2(OP_MUL, w, gp))
            if j > 0:
                w1 = k.ew2(OP_SUB, w1, k.mm(k.mm(w1, Wp, False, True), Wp, False, False))
            var nw = ica_norm_dev(k, w1)
            w1 = k.ew1(OP_SCALE, w1, _recip_or0(nw))
            var lim = abs(abs(k.word(k.total(k.ew2(OP_MUL, w1, w)))) - 1)
            w = w1^
            comptime if HIST:
                history_at(history)[].add(lim)
            if lim < tol:
                break
        comptime if HIST:
            history_at(history)[].end_group()
        if first or it > best:
            best = it
            first = False
        k.place_row(W, w, j)
    k.sync()
    loop = fit_loop_stop(loop_start, best)
    return best


def ica_solve_dev_run(
    px: F32Ptr, pw: F32Ptr, nc: Int, xr: Int, xc: Int, algo: Int, fun: Int, max_iter: Int, alpha: Float64, tol: Float64,
    mut loop: FitLoop, history: Int = 0,
) raises -> Int:
    """`ica_solve_run` on the resident kit (`history`: as there, the variant chosen once per solve)."""
    if xr * xc > 2147483647 or nc * nc > 2147483647 or nc < 1:
        raise Error("x_decomp: fastica shape out of range")
    var it = 0
    var k = DKit()
    var X1 = k.upload(mat_from(px, xr, xc))
    var W = k.upload(mat_from(pw, nc, nc))
    if algo == 0:
        if history != 0:
            it = ica_par_dev[True](k, X1, W, fun, alpha, max_iter, tol, loop, history)
        else:
            it = ica_par_dev(k, X1, W, fun, alpha, max_iter, tol, loop)
    elif history != 0:
        it = ica_def_dev[True](k, X1, W, fun, alpha, max_iter, tol, loop, history)
    else:
        it = ica_def_dev(k, X1, W, fun, alpha, max_iter, tol, loop)
    var hw = k.get(W)
    k.sync()
    for i in range(nc * nc):
        pw.unsafe_store(i, hw.d[i])
    return it
