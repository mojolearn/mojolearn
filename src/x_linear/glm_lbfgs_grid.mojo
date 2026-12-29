# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""PoissonRegressor / GammaRegressor / TweedieRegressor with solver='lbfgs', wholly on the device (lane w749a,
2026-12-23; AGENTS.md part 2 "A name runs what it names").

The objective is `GlmLbObjective` (an `LbObjective`, x_linear/lbfgs_device.mojo), four launches an evaluation:

    map      a thread a row: eta_i, the loss term and d loss / d eta (`glm_lb_row_terms`)
    parts    a thread a (block, task): a gradient cell's or the loss's sum over one FOLD_BLOCK of rows, from zero
    fold     a thread a task: its blocks folded ascending (`fold_parts`)
    finish   one block: the scale by 1 / den, the penalty, f (`glm_lb_finish_t`)

The minimizer is x_linear/lbfgs_device.mojo's (its state on the device, two flag words home a line-search trial).
The prologue (the targets' range, den, the intercept's start) is x_linear/glm_init_device.mojo's three kernels,
the ones the Newton-Cholesky grid launches. The result is assembled on the device and comes home once. No pass over
rows or elements runs on the host; the host's loops are the L-BFGS driver's (over iterations and trials).

The host column runs x_linear/glm_lbfgs_host.mojo `glm_lbfgs_fit`: the same statements (x_linear/glm_lbfgs.mojo) on
the same values in the same order, so the same bits.

UNSAFE OPERATIONS: the kernel argument form only (a device buffer's `unsafe_ptr()` handed to a launch, the L-BFGS
state's base pointer as x_linear/huber_grid.mojo takes it, the request's start words for the one warm upload).
"""
from core.fold_x_device import fold_x_fill
from max.gpu import block_idx, thread_idx, block_dim
from max.gpu.host import DeviceBuffer, DeviceContext
from x_decomp.ops import FP, IP, ld, st, fa, i2f, row_dot
from x_linear.team import team_at
from x_linear.tops import fold_blocks, fold_parts, FOLD_BLOCK
from x_linear.finite_device import XLIN_IDN_DEV_FINITE, xlin_finite_device
from x_linear.witness import Witness, witness_end, WITNESS_TRIES
from x_linear.vfold import vscratch
from x_linear.glm_ydom import XLIN_GLM_DEV_YDOM, GLM_YDOM_REFUSED, glm_ydom_bad
from x_linear.glm_init_device import (
    glm_ydom_kernel, glm_init_parts_kernel, glm_init_finish_kernel, glm_init_blocks, GLM_INIT_TPB,
)
from x_linear.glm_lbfgs import glm_lb_row_terms, glm_lb_part, glm_lb_finish_t
from x_linear.lbfgs_device import (
    LbObjective, lbfgs_device, lbd_words, lbd_th, lbd_witness_words, LBD_TPB, lbd_live,
)

comptime GLB_TPB = 256


def _blocks(count: Int) -> Int:
    return max((count + GLB_TPB - 1) // GLB_TPB, 1)


def glb_map_kernel(x: FP, y: FP, n: Int32, d: Int32, fi: Int32, power: Float32, link: Int32, sw: Int32, th: FP,
                   rows: FP, wf: IP, woff: Int32, nonce: Int32, halt: FP, gated: Int32):
    """A thread a row: rows[i] the loss term, rows[n + i] d loss / d eta, at the device theta `th`."""
    var i = Int(block_idx.x) * GLB_TPB + Int(thread_idx.x)
    var nn = Int(n)
    var dd = Int(d)
    if i < nn and lbd_live(halt, gated):
        var b = ld(th, dd) if fi != 0 else Float32(0)
        glm_lb_row_terms(i, y, nn, fa(row_dot(x, i, dd, th, 0), b), power, Int(link), sw != 0, rows, rows.unsafe_offset(nn))
    witness_end(wf, woff, nonce)


def glb_part_kernel(x: FP, n: Int32, d: Int32, cells: Int32, rows: FP, scr: FP, nbk: Int32, wf: IP, woff: Int32,
                    nonce: Int32, halt: FP, gated: Int32):
    """A thread a (block, task): scr[task * nbk + block] = the task's sum over the block's rows, from zero."""
    var q = Int(block_idx.x) * GLB_TPB + Int(thread_idx.x)
    var nn = Int(n)
    var nt = Int(cells) + 1
    var nb = Int(nbk)
    if q < nt * nb and lbd_live(halt, gated):
        var bk = q // nt
        var o = q - bk * nt
        var lo = bk * FOLD_BLOCK
        st(scr, o * nb + bk, glm_lb_part(o, Int(cells), Int(d), x, rows, rows.unsafe_offset(nn), lo, min(FOLD_BLOCK, nn - lo)))
    witness_end(wf, woff, nonce)


def glb_fold_kernel(scr: FP, nbk: Int32, cells: Int32, g: FP, sums: FP, wf: IP, woff: Int32, nonce: Int32,
                    halt: FP, gated: Int32):
    """A thread a task: its blocks folded ascending; a gradient cell into g, the loss sum into sums[0]."""
    var o = Int(block_idx.x) * GLB_TPB + Int(thread_idx.x)
    var c = Int(cells)
    var nb = Int(nbk)
    if o <= c and lbd_live(halt, gated):
        var v = fold_parts(scr, o * nb, nb)
        if o < c:
            st(g, o, v)
        else:
            st(sums, 0, v)
    witness_end(wf, woff, nonce)


def glb_finish_kernel(th: FP, g: FP, f: FP, sums: FP, den: FP, d: Int32, cells: Int32, alpha: Float32, parts: FP,
                      wf: IP, woff: Int32, nonce: Int32, halt: FP, gated: Int32):
    """One block: `glm_lb_finish_t` on the folded sums; f[0] by the lead. den[0] is the prologue's denominator.
    Nothing for a queued unit after the halt (every thread reads the same word at entry)."""
    var t = team_at(Int(thread_idx.x), Int(block_dim.x), parts, 0, 0, 0)
    if lbd_live(halt, gated):
        var fv = glm_lb_finish_t(t, g, 0, th, 0, Int(d), Int(cells), alpha, ld(den, 0), ld(sums, 0), parts)
        if t.lead():
            st(f, 0, fv)
    witness_end(wf, woff, nonce)


def glb_result_kernel(lw: FP, c: Int32, res: FP, d: Int32, fi: Int32, iters: Int32):
    """res: coef d | intercept (0 without one) | n_iter | converged (x_linear/glm_host.mojo glm_fit's words), a
    thread a word. `iters` is `lbfgs_device`'s count: negative when max_iter ended the fit."""
    var j = Int(block_idx.x) * GLB_TPB + Int(thread_idx.x)
    var dd = Int(d)
    var p = dd
    if fi != 0:
        p = dd + 1
    var th = lw.unsafe_offset(lbd_th(p, Int(c)))
    var it = Int(iters)
    if j < dd:
        st(res, j, ld(th, j))
    elif j == dd:
        st(res, dd, ld(th, dd) if fi != 0 else Float32(0))
    elif j == dd + 1:
        st(res, dd + 1, i2f(it if it >= 0 else -it))
    elif j == dd + 2:
        st(res, dd + 2, Float32(1) if it >= 0 else Float32(0))


struct GlmLbObjective(LbObjective):
    var x: DeviceBuffer[DType.float32]
    var y: DeviceBuffer[DType.float32]
    var rows: DeviceBuffer[DType.float32]
    var scr: DeviceBuffer[DType.float32]
    var sums: DeviceBuffer[DType.float32]
    var den: DeviceBuffer[DType.float32]
    var parts: DeviceBuffer[DType.float32]
    var n: Int
    var d: Int
    var fi: Bool
    var sw: Bool
    var power: Float32
    var link: Int
    var alpha: Float32

    def __init__(out self, mut ctx: DeviceContext, x: FP, n_x: Int, y: FP, n_y: Int, n: Int, d: Int, fi: Bool,
                 sw: Bool, power: Float32, link: Int, alpha: Float32) raises:
        var cells = d + 1 if fi else d
        self.x = ctx.enqueue_create_buffer[DType.float32](max(n_x, 1))
        self.y = ctx.enqueue_create_buffer[DType.float32](max(n_y, 1))
        self.rows = ctx.enqueue_create_buffer[DType.float32](max(2 * n, 1))
        # (cells + 1) tasks a block; at least the prologue's two partials a block (glm_init_parts_kernel)
        self.scr = ctx.enqueue_create_buffer[DType.float32](max(max(cells + 1, 2) * fold_blocks(n), 2))
        self.sums = ctx.enqueue_create_buffer[DType.float32](4)
        self.den = ctx.enqueue_create_buffer[DType.float32](8)
        self.parts = ctx.enqueue_create_buffer[DType.float32](vscratch(d) + 16)
        if n_x > 0:
            fold_x_fill(ctx, self.x, Int(x), n_x)  # THE FOLD X WORD (core/fold_x_device.mojo): host X as before, or a fold slot
        if n_y > 0:
            fold_x_fill(ctx, self.y, Int(y), n_y)  # (lane w1090f) host words as before, or a fit's targets in a slot
        self.n = n
        self.d = d
        self.fi = fi
        self.sw = sw
        self.power = power
        self.link = link
        self.alpha = alpha

    def _cells(self) -> Int:
        return self.d + 1 if self.fi else self.d

    def blocks(self) -> Int:
        var cells = self._cells()
        return _blocks(self.n) + _blocks((cells + 1) * fold_blocks(self.n)) + _blocks(cells + 1) + 1

    def enqueue(mut self, mut ctx: DeviceContext, th: FP, g: FP, f: FP, wf: IP, woff: Int, nonce: Int32,
                halt: FP, gated: Int32) raises:
        var n = self.n
        var d = self.d
        var cells = self._cells()
        var nbk = fold_blocks(n)
        var fi = Int32(1 if self.fi else 0)
        var sw = Int32(1 if self.sw else 0)
        var b1 = _blocks(n)
        var b2 = _blocks((cells + 1) * nbk)
        var b3 = _blocks(cells + 1)
        ctx.enqueue_function[glb_map_kernel](
            self.x.unsafe_ptr(), self.y.unsafe_ptr(), Int32(n), Int32(d), fi, self.power, Int32(self.link), sw, th,
            self.rows.unsafe_ptr(), wf, Int32(woff), nonce, halt, gated, grid_dim=b1, block_dim=GLB_TPB,
        )
        ctx.enqueue_function[glb_part_kernel](
            self.x.unsafe_ptr(), Int32(n), Int32(d), Int32(cells), self.rows.unsafe_ptr(), self.scr.unsafe_ptr(),
            Int32(nbk), wf, Int32(woff + b1), nonce, halt, gated, grid_dim=b2, block_dim=GLB_TPB,
        )
        ctx.enqueue_function[glb_fold_kernel](
            self.scr.unsafe_ptr(), Int32(nbk), Int32(cells), g, self.sums.unsafe_ptr(), wf, Int32(woff + b1 + b2),
            nonce, halt, gated, grid_dim=b3, block_dim=GLB_TPB,
        )
        ctx.enqueue_function[glb_finish_kernel](  # small-launch(d: weights): one block strides the d weights and one vfold sum
            th, g, f, self.sums.unsafe_ptr(), self.den.unsafe_ptr(), Int32(d), Int32(cells), self.alpha,
            self.parts.unsafe_ptr(), wf, Int32(woff + b1 + b2 + b3), nonce, halt, gated, grid_dim=1,
            block_dim=LBD_TPB,
        )


def glm_lbfgs_fit_grid(
    ctx: DeviceContext, x: FP, n_x: Int, y: FP, n_y: Int, n: Int, d: Int,
    ip: List[Int32], fp: List[Float32], n_out: Int, res: FP,
) raises:
    """x_linear/glm_lbfgs_host.mojo `glm_lbfgs_fit` on the device. ip: [max_iter, fit_intercept, link, sample_weight,
    warm, solver]; fp: [power, alpha, tol | the warm start's d + 1 words]. res: coef d | intercept | n_iter |
    converged, or the converged word GLM_YDOM_REFUSED when the targets are outside the loss's range (the Newton
    grid's refusal, x_linear/glm_ydom.mojo)."""
    var fi = Int(ip[1]) != 0
    var link = Int(ip[2])
    var sw = Int(ip[3]) != 0
    var power = fp[0]
    var p = d + 1 if fi else d
    var c = ctx.copy()
    var obj = GlmLbObjective(c, x, n_x, y, n_y, n, d, fi, sw, power, link, fp[1])
    comptime if XLIN_IDN_DEV_FINITE:
        xlin_finite_device(c, obj.x, n_x, y, n_y)
    var nbi = fold_blocks(n)
    var rows_init = glm_init_blocks(n)
    var wit = Witness(c, max(lbd_witness_words(obj.blocks(), p), glm_init_blocks(nbi) + 1 + rows_init))
    var lw = c.enqueue_create_buffer[DType.float32](lbd_words(p))
    lw.enqueue_fill(Float32(0))
    var dydom = c.enqueue_create_buffer[DType.int32](4)
    dydom.enqueue_fill(Int32(0))
    # the prologue: den into obj.den[0]; zeros and the intercept's start (link of the mean target) into theta[0],
    # the first words of the L-BFGS state (lbd_th(p, 0) == 0; `glm_init_finish_kernel` clears d + 3 words there,
    # all inside the state and zero before the minimizer starts); the targets' range facts
    var tries0 = 0
    while True:
        var nonce = wit.begin()
        c.enqueue_function[glm_init_parts_kernel](obj.y.unsafe_ptr(), Int32(n), Int32(nbi), Int32(1 if sw else 0),
                                                  obj.scr.unsafe_ptr(), wit.p(), Int32(0), nonce,
                                                  grid_dim=glm_init_blocks(nbi), block_dim=GLM_INIT_TPB)
        c.enqueue_function[glm_init_finish_kernel](obj.scr.unsafe_ptr(), i2f(n), Int32(nbi), Int32(d),  # small-launch(blocks: the row blocks' partials): one thread folds them ascending
                                                   Int32(1 if fi else 0), Int32(link), Int32(1 if sw else 0),
                                                   lw.unsafe_ptr(), obj.den.unsafe_ptr(), wit.p(),
                                                   Int32(glm_init_blocks(nbi)), nonce, grid_dim=1, block_dim=1)
        var count0 = glm_init_blocks(nbi) + 1
        comptime if XLIN_GLM_DEV_YDOM:
            c.enqueue_function[glm_ydom_kernel](obj.y.unsafe_ptr(), Int32(n), dydom.unsafe_ptr(), wit.p(),
                                                Int32(count0), nonce, grid_dim=rows_init, block_dim=GLM_INIT_TPB)
            count0 += rows_init
        if wit.ok(c, count0, "GLM L-BFGS init"):
            break
        tries0 += 1
        if tries0 >= WITNESS_TRIES:
            wit.fail()
    comptime if XLIN_GLM_DEV_YDOM:
        var hyd = List[Int32](length=4, fill=Int32(0))
        c.enqueue_copy(dst_ptr=hyd.unsafe_ptr(), src_buf=dydom)
        c.synchronize()
        _ = dydom^  # past the drain: the queued download reads it
        var yd_bad = glm_ydom_bad(power, hyd[0] != Int32(0), hyd[1] != Int32(0), hyd[2] != Int32(0))
        _ = hyd^
        if yd_bad:
            for i in range(d + 2):  # driver-loop: over the result's coefficient words (model structure), a refused fit
                res.unsafe_store(i, Float32(0))
            res.unsafe_store(d + 2, GLM_YDOM_REFUSED)
            return
    if len(ip) > 4 and Int(ip[4]) != 0 and len(fp) >= 4 + d:
        # warm_start=True (lane w659's words): theta[0] is the previous fit's [coef | intercept], the first p of the
        # d + 1 words after the three (the last is 0 without an intercept and is not a parameter then), one upload
        # a fit over the prologue's start; the host column copies the same words
        var dstart = lw.create_sub_buffer[DType.float32](lbd_th(p, 0), p)
        c.enqueue_copy(dst_buf=dstart, src_ptr=FP(unsafe_from_address=Int(fp.unsafe_ptr()) + 3 * 4))
        c.synchronize()
        _ = dstart^
    var r = lbfgs_device(c, obj, wit, lw, p, Int(ip[0]), fp[2], "GLM L-BFGS fit")
    var dres = c.enqueue_create_buffer[DType.float32](max(n_out, d + 3))
    dres.enqueue_fill(Float32(0))
    c.enqueue_function[glb_result_kernel](lw.unsafe_ptr(), Int32(r[1]), dres.unsafe_ptr(), Int32(d),
                                          Int32(1 if fi else 0), Int32(r[0]), grid_dim=_blocks(d + 3),
                                          block_dim=GLB_TPB)
    # the whole result buffer home, as the Newton grid's (n_out is d + 3: x_linear/door_run.mojo xl_fit_sizes)
    c.enqueue_copy(dst_ptr=res, src_buf=dres)
    c.synchronize()
    _ = obj^
    _ = wit^
    _ = lw^
    _ = dres^
