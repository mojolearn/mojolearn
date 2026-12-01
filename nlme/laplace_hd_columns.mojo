# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The two columns of the Laplace objective by directional passes (lanes laplace-scratch-1, laplace-scratch-2; the
product's Laplace unless the jet B arm is built, nlme/layout.mojo NLME_LAPLACE_BUILT): the five device kernels and their
launches, and the same five stages across the host's cores. One body per stage (nlme/laplace_hd.mojo); the
backends (nlme/device_backend.mojo, nlme/host_backend.mojo) call `lap_device_evaluate` / `lap_host_evaluate` from
their Laplace evaluation when the arm is built.

THE PARALLEL PLAN. Device: one thread per subject (search, mid, final) and one thread per (subject, pass) for the
pair and trace passes. Host: `host_parallelize` over the same units, each task's words on its own stack.

THE THREAD'S WORDS (`HdLayout.WORDS`: the dosing engine's words and 224 number words, whatever the width): on
Apple the kernel's own frame (AGENTS.md part 6: Metal returns zeros over a device workspace); on NVIDIA and AMD a
device workspace the backend allocates once per fit, sized by the largest launch (CUDA reserves a kernel's frame
for every resident thread).
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.host_parallel import host_parallelize
from nlme.jet import NlmeArena
from nlme.layout import MQ, OUT_STRIDE, NLME_PASSES
from nlme.passes import TASK_OBJ, pas_stage_subject
from nlme.passes_columns import pas_device_subject
from nlme.spec import NF, NI
from nlme.hd import HW
from nlme.pk_hd import HdLayout
from nlme.laplace_hd import (
    CW, lap_np2, lap_np3, lap_stage_search, lap_stage_pair, lap_stage_mid, lap_stage_trace, lap_stage_final,
)

comptime LAP_TPB = 64


@always_inline
def lap_ws_words(threads: Int) -> Int:
    """Words of the device workspace for `threads` threads: one on Apple (unused), the layout's elsewhere."""
    comptime if TARGET_HAS_APPLE_GPU:
        return 1
    else:
        return max(1, threads) * HdLayout.WORDS


def nlme_lap_search_kernel(sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, eta_in: NF,
                           eta_out: NF, ws: NF, n_sub: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    comptime if TARGET_HAS_APPLE_GPU:
        var lw = Array[Float32, HdLayout.WORDS](uninitialized=True)
        var lp: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        lap_stage_search(sp, fs, phi, rf, ri, off, cov, Int(ncov), eta_in, eta_out, t, NlmeArena(lp, lp + HdLayout.E))
        # the local words were used through lp: named here, after the body (AGENTS.md part 6)
        _ = lw^
    else:
        var wp = ws + t * HdLayout.WORDS
        lap_stage_search(sp, fs, phi, rf, ri, off, cov, Int(ncov), eta_in, eta_out, t, NlmeArena(wp, wp + HdLayout.E))


def nlme_lap_pair_kernel(sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, eta: NF, r2: NF,
                         ws: NF, units: Int32):
    var g = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if g >= Int(units):
        return
    comptime if TARGET_HAS_APPLE_GPU:
        var lw = Array[Float32, HdLayout.WORDS](uninitialized=True)
        var lp: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        lap_stage_pair(sp, fs, phi, rf, ri, off, cov, Int(ncov), eta, r2, g, NlmeArena(lp, lp + HdLayout.E))
        _ = lw^
    else:
        var wp = ws + g * HdLayout.WORDS
        lap_stage_pair(sp, fs, phi, rf, ri, off, cov, Int(ncov), eta, r2, g, NlmeArena(wp, wp + HdLayout.E))


def nlme_lap_mid_kernel(sp: NI, fs: NF, phi: NF, cov: NF, ncov: Int32, eta: NF, r2: NF, carry: NF, y_out: NF,
                        n_sub: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    lap_stage_mid(sp, fs, phi, cov, Int(ncov), eta, r2, carry, y_out, t)


def nlme_lap_trace_kernel(sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, eta: NF, carry: NF,
                          r3: NF, ws: NF, units: Int32):
    var g = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if g >= Int(units):
        return
    comptime if TARGET_HAS_APPLE_GPU:
        var lw = Array[Float32, HdLayout.WORDS](uninitialized=True)
        var lp: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        lap_stage_trace(sp, fs, phi, rf, ri, off, cov, Int(ncov), eta, carry, r3, g, NlmeArena(lp, lp + HdLayout.E))
        _ = lw^
    else:
        var wp = ws + g * HdLayout.WORDS
        lap_stage_trace(sp, fs, phi, rf, ri, off, cov, Int(ncov), eta, carry, r3, g, NlmeArena(wp, wp + HdLayout.E))


def nlme_lap_final_kernel(sp: NI, fs: NF, phi: NF, cov: NF, ncov: Int32, eta: NF, carry: NF, r3: NF, y_out: NF,
                          n_sub: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    lap_stage_final(sp, fs, phi, cov, Int(ncov), eta, carry, r3, y_out, t)


@always_inline
def _lap_blocks(n: Int) -> Int:
    return (max(1, n) + LAP_TPB - 1) // LAP_TPB


def lap_device_evaluate(
    ctx: DeviceContext, sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, eta_in: NF, eta_out: NF,
    r2: NF, r3: NF, carry: NF, ws: NF, y_out: NF, n_sub: Int, np2: Int, np3: Int, want_grad: Bool, rec: NF, dg: NF,
    st: NF,
) raises:
    """One Laplace evaluation on the device: the stages launched in order on the one stream (no host step and no
    read between them; the caller's fixed-tree sums read the output words). Without the gradient the last two
    stages are not launched."""
    comptime if NLME_PASSES:
        # the arm (lane nlme-passes-1): the search is the passes' subject stage, the one kernel that holds the
        # gradient algebra's dosing run for every method (the same search rule and operations: the same eta-hat);
        # for Laplace it writes eta-hat alone (`rec`, `dg`, `st` are that kernel's other tasks' words, not touched)
        pas_device_subject(ctx, TASK_OBJ, sp, fs, phi, rf, ri, off, cov, ncov, eta_in, eta_out, rec, carry, y_out, dg,
                           st, False, False, ws, n_sub)
    else:
        ctx.enqueue_function[nlme_lap_search_kernel](
            sp, fs, phi, rf, ri, off, cov, Int32(ncov), eta_in, eta_out, ws, Int32(n_sub),
            grid_dim=(_lap_blocks(n_sub), 1, 1), block_dim=(LAP_TPB, 1, 1))
    ctx.enqueue_function[nlme_lap_pair_kernel](
        sp, fs, phi, rf, ri, off, cov, Int32(ncov), eta_out, r2, ws, Int32(n_sub * np2),
        grid_dim=(_lap_blocks(n_sub * np2), 1, 1), block_dim=(LAP_TPB, 1, 1))
    ctx.enqueue_function[nlme_lap_mid_kernel](
        sp, fs, phi, cov, Int32(ncov), eta_out, r2, carry, y_out, Int32(n_sub),
        grid_dim=(_lap_blocks(n_sub), 1, 1), block_dim=(LAP_TPB, 1, 1))
    if not want_grad:
        return
    ctx.enqueue_function[nlme_lap_trace_kernel](
        sp, fs, phi, rf, ri, off, cov, Int32(ncov), eta_out, carry, r3, ws, Int32(n_sub * np3),
        grid_dim=(_lap_blocks(n_sub * np3), 1, 1), block_dim=(LAP_TPB, 1, 1))
    ctx.enqueue_function[nlme_lap_final_kernel](
        sp, fs, phi, cov, Int32(ncov), eta_out, carry, r3, y_out, Int32(n_sub),
        grid_dim=(_lap_blocks(n_sub), 1, 1), block_dim=(LAP_TPB, 1, 1))


def lap_host_evaluate(sp: NI, fsp: NF, php: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, n_sub: Int, np2: Int,
                      np3: Int, ein: NF, eout: NF, r2: NF, r3: NF, carry: NF, outp: NF, want_grad: Bool):
    """One Laplace evaluation on the host: the same stages in the same order, each split over its units across the
    cores (a subject, or a subject's pass); each task's words are its own, on its stack."""

    def search(t: Int) {imm sp, imm fsp, imm php, imm rf, imm ri, imm off, imm cov, imm ncov, imm ein, imm eout,
                        imm carry, imm outp}:
        var aw = Array[Float32, HdLayout.WORDS](uninitialized=True)
        var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        comptime if NLME_PASSES:
            # the arm: the passes' subject stage (see `lap_device_evaluate`); Laplace touches eta-hat alone
            pas_stage_subject(TASK_OBJ, sp, fsp, php, rf, ri, off, cov, ncov, ein, eout, carry, carry, outp, carry,
                              carry, False, False, t, NlmeArena(ap, ap + HdLayout.E))
        else:
            lap_stage_search(sp, fsp, php, rf, ri, off, cov, ncov, ein, eout, t, NlmeArena(ap, ap + HdLayout.E))
        _ = aw^

    def pair(g: Int) {imm sp, imm fsp, imm php, imm rf, imm ri, imm off, imm cov, imm ncov, imm eout, imm r2}:
        var aw = Array[Float32, HdLayout.WORDS](uninitialized=True)
        var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        lap_stage_pair(sp, fsp, php, rf, ri, off, cov, ncov, eout, r2, g, NlmeArena(ap, ap + HdLayout.E))
        _ = aw^

    def mid(t: Int) {imm sp, imm fsp, imm php, imm cov, imm ncov, imm eout, imm r2, imm carry, imm outp}:
        lap_stage_mid(sp, fsp, php, cov, ncov, eout, r2, carry, outp, t)

    def trace(g: Int) {imm sp, imm fsp, imm php, imm rf, imm ri, imm off, imm cov, imm ncov, imm eout, imm carry,
                       imm r3}:
        var aw = Array[Float32, HdLayout.WORDS](uninitialized=True)
        var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        lap_stage_trace(sp, fsp, php, rf, ri, off, cov, ncov, eout, carry, r3, g, NlmeArena(ap, ap + HdLayout.E))
        _ = aw^

    def final(t: Int) {imm sp, imm fsp, imm php, imm cov, imm ncov, imm eout, imm carry, imm r3, imm outp}:
        lap_stage_final(sp, fsp, php, cov, ncov, eout, carry, r3, outp, t)

    host_parallelize(search, n_sub)
    host_parallelize(pair, n_sub * np2)
    host_parallelize(mid, n_sub)
    if want_grad:
        host_parallelize(trace, n_sub * np3)
        host_parallelize(final, n_sub)
