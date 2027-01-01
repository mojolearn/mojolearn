# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""x_decomp/als.mojo's sweep loop on resident device matrices (lane
py-runtime-b), as the GPU binding's kit ran it: the exact solve with C
resident and the item half-sweep through strides (`launch_als_rows`, su = 1,
si = items: no transpose), the CG route on C and C^T (`als_cg_kernel`), the
same cells for the loss with its three words home. GPU binding only."""
from x_decomp.als import AlsArgs
from x_decomp.cells import F32Ptr
from core.fit_loop_clock import FitLoop, fit_loop_start, fit_loop_stop
from x_decomp.device import TPB, _blocks, als_cg_kernel, als_scratch, launch_als_rows
from x_decomp.kit import (
    Mat, OP_ABS, OP_ADD, OP_GTS, OP_MUL, OP_SCALE, OP_SELECT, OP_SQ, OP_SUB, mat_from,
)
from x_decomp.kit_device import DKit, DMat


def als_half_dev(k: DKit, C: DMat, Y: DMat, reg: Float64, trans: Bool, sink: DMat) raises -> DMat:
    """`_Kit.als(C, Y, reg, trans)` with C resident. `sink` (>= n words)
    takes the kernel's per-row singular flags, which this fit never reads."""
    var n = C.c if trans else C.r
    var m = C.r if trans else C.c
    var f = Y.c
    var YtY = k.mm(Y, Y, True, False)
    var X = DMat(n, f)
    var su = 1 if trans else C.c
    var si = C.c if trans else 1
    if n > 0:
        var ns = als_scratch(n, f)
        var S = DMat(max(ns, 1), 1)
        launch_als_rows(k.ctx, C.p(), Y.p(), YtY.p(), X.p(), S.p(), sink.p(), n, m, f, su, si, Float32(reg))
        # no wait here: the next launch on the one in-order stream reads X,
        # and S goes back to the stream-ordered pool (lane
        # consol-n0-readmission; a bare synchronize() that read nothing)
    return X^


def als_cg_half_dev(k: DKit, C: DMat, Y: DMat, X0: DMat, reg: Float64, cg: Int, sink: DMat) raises -> DMat:
    """`_Kit.als_cg(C, Y, X0, reg, cg)` (the CG kernel DevExec launches).
    `sink` (>= n words) takes the kernel's per-row step counts, never read."""
    var n = C.r
    var m = C.c
    var f = Y.c
    var YtY = k.mm(Y, Y, True, False)
    var X = k.copy(X0)
    if n > 0:
        var S = DMat(max(n * 3 * f, 1), 1)
        k.ctx.enqueue_function[als_cg_kernel](
            C.p(), Y.p(), YtY.p(), X.p(), S.p(), sink.p(), Int32(n), Int32(m), Int32(f), Float32(reg), Int32(cg),
            grid_dim=_blocks(n), block_dim=TPB,
        )
        # no wait here (as `als_half_dev`)
    return X^


def als_loss_dev(mut k: DKit, C: DMat, X: DMat, Y: DMat, reg: Float64) raises -> Float64:
    """x_decomp/als.mojo `als_loss`, the same words."""
    var P = k.mm(X, Y, False, True)
    var weight = k.ew1(OP_ABS, C, 0.0)
    var seen = k.ew1(OP_GTS, weight, 0.0)
    var liked = k.ew1(OP_GTS, C, 0.0)
    var obs = k.ew2(OP_MUL, weight, k.ew1(OP_SQ, k.ew2(OP_SUB, liked, P), 0.0))
    var term = k.ew3(OP_SELECT, seen, obs, k.ew1(OP_SQ, P, 0.0), 0.5)
    var regm = k.ew2(OP_ADD, k.total(k.ew1(OP_SQ, X, 0.0)), k.total(k.ew1(OP_SQ, Y, 0.0)))
    var tot = k.word(k.ew2(OP_ADD, k.total(term), k.ew1(OP_SCALE, regm, reg)))
    var nnz = k.word(k.total(seen))
    var conf = k.word(k.total(weight))
    return tot / (conf + (Float64(C.r * C.c) - nnz))


def als_fit_dev_run(
    pc: F32Ptr, px: F32Ptr, py_: F32Ptr, pl: MutPointer[Float64, MutUntrackedOrigin], n: Int, m: Int, nf: Int, a: AlsArgs,
    mut loop: FitLoop, c_id: Int = -1,
) raises -> Int:
    """`als_fit_run` on the resident kit; `c_id` >= 0: the confidences are that pool id's words, the caller's and only read
    (lane w928: they were downloaded for this call to upload again; `pc` is then unread). `loop` receives the sweep loop's
    clock: read after the uploads (and the CG path's transpose) before the
    first sweep, and after ONE synchronization behind the last sweep's last
    launch, before the factors are read back."""
    if n * m > 2147483647 or n * nf > 2147483647 or m * nf > 2147483647:
        raise Error("x_decomp: als shape out of range")
    var cnt = 0
    var k = DKit()
    var C: DMat
    if c_id >= 0:
        C = DMat(borrowed_pool=c_id, r=n, c=m)
    else:
        C = k.upload(mat_from(pc, n, m))
    var X = k.upload(mat_from(px, n, nf))
    var Y = k.upload(mat_from(py_, m, nf))
    var losses = List[Float64]()
    # one write-only sink for every half-sweep's per-row flags / step counts
    # (was a fresh buffer per half-sweep)
    var sink = DMat(max(max(n, m), 1), 1)
    var loop_start = 0
    if a.use_cg:
        var Ct = k.t(C)
        # lane alm-left: the queued setup (uploads, fills) drained ONCE before the
        # clock, outside the loop, so the loop region holds loop work only
        k.sync()
        loop_start = fit_loop_start()
        for _ in range(a.iterations):
            X = als_cg_half_dev(k, C, Y, X, a.reg, a.cg_steps, sink)
            Y = als_cg_half_dev(k, Ct, X, Y, a.reg, a.cg_steps, sink)
            if a.calc_loss:
                losses.append(als_loss_dev(k, C, X, Y, a.reg))
    else:
        # lane alm-left: the queued setup (uploads, fills) drained ONCE before the
        # clock, outside the loop, so the loop region holds loop work only
        k.sync()
        loop_start = fit_loop_start()
        for _ in range(a.iterations):
            X = als_half_dev(k, C, Y, a.reg, False, sink)
            Y = als_half_dev(k, C, X, a.reg, True, sink)
            if a.calc_loss:
                losses.append(als_loss_dev(k, C, X, Y, a.reg))
    k.sync()
    loop = fit_loop_stop(loop_start, max(a.iterations, 0))
    var hx = k.get(X)
    var hy = k.get(Y)
    k.sync()
    for i in range(n * nf):
        px.unsafe_store(i, hx.d[i])
    for i in range(m * nf):
        py_.unsafe_store(i, hy.d[i])
    cnt = len(losses)
    for i in range(cnt):
        pl.unsafe_store(i, losses[i])
    return cnt
