# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The two columns of the Laplace objective by directional passes (lanes laplace-scratch-1, laplace-scratch-2; the
product's Laplace): the device kernels (the search is nlme/passes_columns.mojo's subject kernel) and their
launches, and the same five stages across the host's cores. One body per stage (nlme/laplace_hd.mojo); the
backends (nlme/device_backend.mojo, nlme/host_backend.mojo) call `lap_device_evaluate` / `lap_host_evaluate` from
their Laplace evaluation when the arm is built.

THE PARALLEL PLAN. Device: one thread per subject (search, mid, final) and one thread per (subject, pass) for the
pair and trace passes. Host: `host_parallelize` over the same units, each task's words on its own stack.

THE VARIANT `X` (lane w802; nlme/pk.mojo `HdWords`): a compile-time word of the four kernels, of the launches and of
the host stages, picked once per fit by the backend from the admitted records. X False is the code these were
before the lane; X True holds the lane's dose extensions.

THE THREAD'S WORDS (`HdWords[X].WORDS`: the dosing engine's words and 224 number words, whatever the width; the X
variant's side words and 104 number words more): on
Apple the kernel's own frame (AGENTS.md part 6: Metal returns zeros over a device workspace); on NVIDIA and AMD a
device workspace the backend allocates once per fit, sized by the largest launch (CUDA reserves a kernel's frame
for every resident thread).
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.host_parallel import host_parallelize
from nlme.layout import MQ, OUT_STRIDE, NLME_RECORD_WORK, NLME_SEARCH_EVALS, NLME_SUBJECT_WORK
from nlme.passes import TASK_OBJ, pas_stage_subject
from nlme.passes_columns import pas_device_subject
from nlme.spec import NF, NI
from nlme.hd import NlmeArena, HW
from nlme.pk import HdWords
from nlme.laplace_hd import (
    CW, lap_np2, lap_np3, lap_stage_pair, lap_stage_mid, lap_stage_trace, lap_stage_final,
)
from nlme.laplace_hd import lap_stage_data  # lane w1120c: the data stage (`nlme_lap_data_kernel`, `lap_host_data`)

comptime LAP_TPB = 64


def nlme_lap_pair_kernel[X: Bool](sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, eta: NF, r2: NF,
                         ws: NF, units: Int32):
    var g = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if g >= Int(units):
        return
    comptime if TARGET_HAS_APPLE_GPU:
        var lw = Array[Float32, HdWords[X].WORDS](uninitialized=True)
        var lp: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        lap_stage_pair[X](sp, fs, phi, rf, ri, off, cov, Int(ncov), eta, r2, g, NlmeArena(lp, lp.unsafe_offset(HdWords[X].E)))
        _ = lw^
    else:
        var wp = ws.unsafe_offset(g * HdWords[X].WORDS)
        lap_stage_pair[X](sp, fs, phi, rf, ri, off, cov, Int(ncov), eta, r2, g, NlmeArena(wp, wp.unsafe_offset(HdWords[X].E)))


def nlme_lap_mid_kernel[X: Bool](sp: NI, fs: NF, phi: NF, cov: NF, ncov: Int32, eta: NF, r2: NF, carry: NF, y_out: NF,
                        n_sub: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    lap_stage_mid[X](sp, fs, phi, cov, Int(ncov), eta, r2, carry, y_out, t)


def nlme_lap_trace_kernel[X: Bool](sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, eta: NF, carry: NF,
                          r3: NF, ws: NF, units: Int32):
    var g = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if g >= Int(units):
        return
    comptime if TARGET_HAS_APPLE_GPU:
        var lw = Array[Float32, HdWords[X].WORDS](uninitialized=True)
        var lp: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        lap_stage_trace[X](sp, fs, phi, rf, ri, off, cov, Int(ncov), eta, carry, r3, g, NlmeArena(lp, lp.unsafe_offset(HdWords[X].E)))
        _ = lw^
    else:
        var wp = ws.unsafe_offset(g * HdWords[X].WORDS)
        lap_stage_trace[X](sp, fs, phi, rf, ri, off, cov, Int(ncov), eta, carry, r3, g, NlmeArena(wp, wp.unsafe_offset(HdWords[X].E)))


def nlme_lap_final_kernel[X: Bool](sp: NI, fs: NF, phi: NF, cov: NF, ncov: Int32, eta: NF, carry: NF, r3: NF, y_out: NF,
                          n_sub: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    lap_stage_final[X](sp, fs, phi, cov, Int(ncov), eta, carry, r3, y_out, t)


@always_inline
def _lap_blocks(n: Int) -> Int:
    return (max(1, n) + LAP_TPB - 1) // LAP_TPB


def lap_device_evaluate[X: Bool](
    ctx: DeviceContext, sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, eta_in: NF, eta_out: NF,
    r2: NF, r3: NF, carry: NF, ws: NF, y_out: NF, n_sub: Int, np2: Int, np3: Int, want_grad: Bool, rec: NF, dg: NF,
    st: NF,
) raises:
    """One Laplace evaluation on the device: the stages launched in order on the one stream (no host step and no
    read between them; the caller's fixed-tree sums read the output words). Without the gradient the last two
    stages are not launched."""
    # the search is the passes' subject stage (lane nlme-passes-1), the one kernel that holds the gradient algebra's
    # dosing run for every method; for Laplace it writes eta-hat alone (`rec`, `dg`, `st` are that kernel's other
    # tasks' words, not touched)
    pas_device_subject[X](ctx, TASK_OBJ, sp, fs, phi, rf, ri, off, cov, ncov, eta_in, eta_out, rec, carry, y_out, dg,
                       st, False, False, ws, n_sub)
    ctx.enqueue_function[nlme_lap_pair_kernel[X]](
        sp, fs, phi, rf, ri, off, cov, Int32(ncov), eta_out, r2, ws, Int32(n_sub * np2),
        grid_dim=(_lap_blocks(n_sub * np2), 1, 1), block_dim=(LAP_TPB, 1, 1))
    ctx.enqueue_function[nlme_lap_mid_kernel[X]](
        sp, fs, phi, cov, Int32(ncov), eta_out, r2, carry, y_out, Int32(n_sub),
        grid_dim=(_lap_blocks(n_sub), 1, 1), block_dim=(LAP_TPB, 1, 1))
    if not want_grad:
        return
    ctx.enqueue_function[nlme_lap_trace_kernel[X]](
        sp, fs, phi, rf, ri, off, cov, Int32(ncov), eta_out, carry, r3, ws, Int32(n_sub * np3),
        grid_dim=(_lap_blocks(n_sub * np3), 1, 1), block_dim=(LAP_TPB, 1, 1))
    ctx.enqueue_function[nlme_lap_final_kernel[X]](
        sp, fs, phi, cov, Int32(ncov), eta_out, carry, r3, y_out, Int32(n_sub),
        grid_dim=(_lap_blocks(n_sub), 1, 1), block_dim=(LAP_TPB, 1, 1))


def lap_host_evaluate[X: Bool](sp: NI, fsp: NF, php: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, n_sub: Int, np2: Int,
                      np3: Int, ein: NF, eout: NF, r2: NF, r3: NF, carry: NF, outp: NF, want_grad: Bool):
    """One Laplace evaluation on the host: the same stages in the same order, each split over its units across the
    cores (a subject, or a subject's pass); each task's words are its own, on its stack."""

    def search(t: Int) {imm sp, imm fsp, imm php, imm rf, imm ri, imm off, imm cov, imm ncov, imm ein, imm eout,
                        imm carry, imm outp}:
        var aw = Array[Float32, HdWords[X].WORDS](uninitialized=True)
        var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        # the passes' subject stage (see `lap_device_evaluate`); Laplace touches eta-hat alone
        pas_stage_subject[X](TASK_OBJ, sp, fsp, php, rf, ri, off, cov, ncov, ein, eout, carry, carry, outp, carry,
                          carry, False, False, t, NlmeArena(ap, ap.unsafe_offset(HdWords[X].E)))
        _ = aw^

    def pair(g: Int) {imm sp, imm fsp, imm php, imm rf, imm ri, imm off, imm cov, imm ncov, imm eout, imm r2}:
        var aw = Array[Float32, HdWords[X].WORDS](uninitialized=True)
        var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        lap_stage_pair[X](sp, fsp, php, rf, ri, off, cov, ncov, eout, r2, g, NlmeArena(ap, ap.unsafe_offset(HdWords[X].E)))
        _ = aw^

    def mid(t: Int) {imm sp, imm fsp, imm php, imm cov, imm ncov, imm eout, imm r2, imm carry, imm outp}:
        lap_stage_mid[X](sp, fsp, php, cov, ncov, eout, r2, carry, outp, t)

    def trace(g: Int) {imm sp, imm fsp, imm php, imm rf, imm ri, imm off, imm cov, imm ncov, imm eout, imm carry,
                       imm r3}:
        var aw = Array[Float32, HdWords[X].WORDS](uninitialized=True)
        var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        lap_stage_trace[X](sp, fsp, php, rf, ri, off, cov, ncov, eout, carry, r3, g, NlmeArena(ap, ap.unsafe_offset(HdWords[X].E)))
        _ = aw^

    def final(t: Int) {imm sp, imm fsp, imm php, imm cov, imm ncov, imm eout, imm carry, imm r3, imm outp}:
        lap_stage_final[X](sp, fsp, php, cov, ncov, eout, carry, r3, outp, t)

    var once = Int(off[unsafe_offset=n_sub]) * NLME_RECORD_WORK  # one evaluation of every record
    host_parallelize(search, n_sub, once * NLME_SEARCH_EVALS)
    host_parallelize(pair, n_sub * np2, once * np2)
    host_parallelize(mid, n_sub, n_sub * NLME_SUBJECT_WORK)
    if want_grad:
        host_parallelize(trace, n_sub * np3, once * np3)
        host_parallelize(final, n_sub, n_sub * NLME_SUBJECT_WORK)


# ---------------------------------------------------------------- the data stage (lane w1120c; nlme/laplace_hd.mojo
# `lap_stage_data`): one more kernel, one thread per subject, launched by the data run alone (nlme/driver.mojo
# `nlme_data_derivative`) after an evaluation with the gradient; the same stage across the host's cores

def nlme_lap_data_kernel[X: Bool](sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, eta: NF, carry: NF,
                                  r3: NF, dg: NF, word: Int32, minus: Int32, scale: Float32, ws: NF, n_sub: Int32):
    """`minus`: 1 where the word takes the difference of an earlier point's value and this one's, times `scale`."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    comptime if TARGET_HAS_APPLE_GPU:
        var lw = Array[Float32, HdWords[X].WORDS](uninitialized=True)
        var lp: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        lap_stage_data[X](sp, fs, phi, rf, ri, off, cov, Int(ncov), eta, carry, r3, dg, Int(word), minus != Int32(0),
                          scale, t, NlmeArena(lp, lp.unsafe_offset(HdWords[X].E)))
        _ = lw^
    else:
        var wp = ws.unsafe_offset(t * HdWords[X].WORDS)
        lap_stage_data[X](sp, fs, phi, rf, ri, off, cov, Int(ncov), eta, carry, r3, dg, Int(word), minus != Int32(0),
                          scale, t, NlmeArena(wp, wp.unsafe_offset(HdWords[X].E)))


def lap_device_data[X: Bool](
    ctx: DeviceContext, sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, eta: NF, carry: NF,
    r3: NF, dg: NF, word: Int, minus: Bool, scale: Float32, ws: NF, n_sub: Int,
) raises:
    """One launch of the data stage over the state the last Laplace evaluation with the gradient left on the device
    (its etas `eta`, the carry words, the trace passes' words); nothing is read here."""
    ctx.enqueue_function[nlme_lap_data_kernel[X]](
        sp, fs, phi, rf, ri, off, cov, Int32(ncov), eta, carry, r3, dg, Int32(word), Int32(1 if minus else 0), scale,
        ws, Int32(n_sub),
        grid_dim=(_lap_blocks(n_sub), 1, 1), block_dim=(LAP_TPB, 1, 1))


def lap_host_data[X: Bool](sp: NI, fsp: NF, php: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, n_sub: Int, eta: NF,
                           carry: NF, r3: NF, dg: NF, word: Int, minus: Bool, scale: Float32):
    """The data stage across the host's cores (a task a subject, its words on its own stack)."""

    def subject(t: Int) {imm sp, imm fsp, imm php, imm rf, imm ri, imm off, imm cov, imm ncov, imm eta, imm carry,
                          imm r3, imm dg, imm word, imm minus, imm scale}:
        var aw = Array[Float32, HdWords[X].WORDS](uninitialized=True)
        var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        lap_stage_data[X](sp, fsp, php, rf, ri, off, cov, ncov, eta, carry, r3, dg, word, minus, scale, t,
                          NlmeArena(ap, ap.unsafe_offset(HdWords[X].E)))
        _ = aw^

    # q + 1 runs of every record (nlme/laplace_hd.mojo `lap_stage_data`); MQ + 1 bounds it for the split's grain
    host_parallelize(subject, n_sub, Int(off[unsafe_offset=n_sub]) * NLME_RECORD_WORK * (MQ + 1))
