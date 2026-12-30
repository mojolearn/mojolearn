# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The two columns of FO, FOCE and FOCEI by directional passes (lane nlme-passes-1; nlme/passes.mojo): four device kernels that are the same code at every width, their launches, and the
same stages across the host's cores. One body per stage; the backends (nlme/device_backend.mojo,
nlme/host_backend.mojo) call these.

  nlme_pas_subject_kernel   one thread per subject: the objective's subject stage, the diagnostics, the EBV
                            variances and the Laplace passes' search
  nlme_pas_pass_kernel      one thread per (subject, pass)
  nlme_pas_final_kernel     one thread per subject
  nlme_pas_simulate_kernel  one thread per (replicate, subject), the value-only number

THE PARALLEL PLAN. Device: the threads above. Host: `host_parallelize` over the same units, each task's words on
its own stack.

THE VARIANT `X` (lane w802; nlme/pk.mojo `HdWords`): a compile-time word of the four kernels, of their launches and
of the host stages; the backend picks it once per fit from the admitted records (nlme/column_route.mojo
`nlme_dose_x`). Each kernel is launched from one site and calls only always-inline bodies that take the same word,
so no launched function is called from another. X False is the code these were before the lane.

THE THREAD'S WORDS (`HdWords[X].WORDS`): on Apple the kernel's own frame, on NVIDIA and AMD a device workspace the
backend allocates once per fit, sized by the largest launch (AGENTS.md part 6; nlme/laplace_hd_columns.mojo).
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.host_parallel import host_parallelize
from nlme.hd import NlmeArena
from nlme.spec import NF, NI
from nlme.layout import NLME_RECORD_WORK, NLME_SEARCH_EVALS, NLME_SUBJECT_WORK
from nlme.pk import HdWords
from nlme.passes import (
    TASK_OBJ, TASK_DIAG, TASK_EBV, pas_stage_subject, pas_stage_pass, pas_stage_final, pas_stage_simulate,
)
from nlme.passes import pas_stage_data, pas_stage_fo_tangent  # lane w1120c: the data stages (the end of this file)

comptime PAS_TPB = 64


@always_inline
def pas_ws_words[X: Bool](threads: Int) -> Int:
    """Words of the device workspace for `threads` threads: one on Apple (unused), the layout's elsewhere."""
    comptime if TARGET_HAS_APPLE_GPU:
        return 1
    else:
        return max(1, threads) * HdWords[X].WORDS


struct PasLocalWords[X: Bool]:
    """The words of a kernel's own workspace in its frame (the whole layout on Apple, one word elsewhere: `N`) and
    the device workspace's words per thread (the whole layout on NVIDIA and AMD, one word on Apple: `ARENA`), for
    the kernels that take the workspace as (arena, local) (nlme/saem_device.mojo)."""
    comptime N = HdWords[Self.X].WORDS if TARGET_HAS_APPLE_GPU else 1
    comptime ARENA = 1 if TARGET_HAS_APPLE_GPU else HdWords[Self.X].WORDS


@always_inline
def pas_thread_arena[X: Bool](arena: NF, t: Int, local: NF) -> NlmeArena:
    """Thread t's words: on Apple the kernel's own `local` words in its frame (Metal returns zeros over a device
    workspace, AGENTS.md part 6), elsewhere entry t of the device workspace (CUDA reserves a kernel's frame for
    every resident thread). Same bodies, same words, same bits."""
    comptime if TARGET_HAS_APPLE_GPU:
        return NlmeArena(local, local.unsafe_offset(HdWords[X].E))
    else:
        var wp = arena.unsafe_offset(t * HdWords[X].WORDS)
        return NlmeArena(wp, wp.unsafe_offset(HdWords[X].E))


@always_inline
def pas_host_arena[X: Bool = False](p: NF) -> NlmeArena:
    """A host task's words over HdWords[X].WORDS words of its own at p (X False: `HdLayout.WORDS`)."""
    return NlmeArena(p, p.unsafe_offset(HdWords[X].E))


def nlme_pas_subject_kernel[X: Bool](task: Int32, sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32,
                            eta_in: NF, eta_out: NF, rec: NF, carry: NF, y_out: NF, dg: NF, st: NF, flags: Int32,
                            ws: NF, n_sub: Int32):
    """`flags`: bit 0 posthoc, bit 1 residuals (the diagnostics task)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    var posthoc = (flags & Int32(1)) != Int32(0)
    var residuals = (flags & Int32(2)) != Int32(0)
    comptime if TARGET_HAS_APPLE_GPU:
        var lw = Array[Float32, HdWords[X].WORDS](uninitialized=True)
        var lp: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        pas_stage_subject[X](Int(task), sp, fs, phi, rf, ri, off, cov, Int(ncov), eta_in, eta_out, rec, carry, y_out,
                          dg, st, posthoc, residuals, t, NlmeArena(lp, lp.unsafe_offset(HdWords[X].E)))
        # the local words were used through lp: named here, after the body (AGENTS.md part 6)
        _ = lw^
    else:
        var wp = ws.unsafe_offset(t * HdWords[X].WORDS)
        pas_stage_subject[X](Int(task), sp, fs, phi, rf, ri, off, cov, Int(ncov), eta_in, eta_out, rec, carry, y_out,
                          dg, st, posthoc, residuals, t, NlmeArena(wp, wp.unsafe_offset(HdWords[X].E)))


def nlme_pas_pass_kernel[X: Bool](sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, eta: NF, rec: NF,
                         carry: NF, rp: NF, ws: NF, units: Int32):
    var g = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if g >= Int(units):
        return
    comptime if TARGET_HAS_APPLE_GPU:
        var lw = Array[Float32, HdWords[X].WORDS](uninitialized=True)
        var lp: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        pas_stage_pass[X](sp, fs, phi, rf, ri, off, cov, Int(ncov), eta, rec, carry, rp, g,
                       NlmeArena(lp, lp.unsafe_offset(HdWords[X].E)))
        _ = lw^
    else:
        var wp = ws.unsafe_offset(g * HdWords[X].WORDS)
        pas_stage_pass[X](sp, fs, phi, rf, ri, off, cov, Int(ncov), eta, rec, carry, rp, g,
                       NlmeArena(wp, wp.unsafe_offset(HdWords[X].E)))


def nlme_pas_final_kernel[X: Bool](sp: NI, fs: NF, phi: NF, cov: NF, ncov: Int32, eta: NF, carry: NF, rp: NF, y_out: NF,
                          n_sub: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    pas_stage_final[X](sp, fs, phi, cov, Int(ncov), eta, carry, rp, y_out, t)


def nlme_pas_simulate_kernel[X: Bool](sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32,
                             seed_lo: UInt32, seed_hi: UInt32, eta: NF, eta_more: NF, sim: NF, n_sub: Int32,
                             n_rep: Int32, n_rec: Int32, ws: NF):
    var u = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if u >= Int(n_sub) * Int(n_rep):
        return
    var seed = (UInt64(seed_hi) << 32) | UInt64(seed_lo)
    comptime if TARGET_HAS_APPLE_GPU:
        var lw = Array[Float32, HdWords[X].WORDS](uninitialized=True)
        var lp: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        pas_stage_simulate[X](sp, fs, phi, rf, ri, off, cov, Int(ncov), seed, Int(n_sub), Int(n_rec), eta, eta_more,
                           sim, u, u, NlmeArena(lp, lp.unsafe_offset(HdWords[X].E)))
        _ = lw^
    else:
        var wp = ws.unsafe_offset(u * HdWords[X].WORDS)
        pas_stage_simulate[X](sp, fs, phi, rf, ri, off, cov, Int(ncov), seed, Int(n_sub), Int(n_rec), eta, eta_more,
                           sim, u, u, NlmeArena(wp, wp.unsafe_offset(HdWords[X].E)))


@always_inline
def _pas_blocks(n: Int) -> Int:
    return (max(1, n) + PAS_TPB - 1) // PAS_TPB


def pas_device_subject[X: Bool](
    ctx: DeviceContext, task: Int, sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, eta_in: NF,
    eta_out: NF, rec: NF, carry: NF, y_out: NF, dg: NF, st: NF, posthoc: Bool, residuals: Bool, ws: NF, n_sub: Int,
) raises:
    """One launch of the subject stage (the one site every instantiation and task launches from)."""
    var flags = (1 if posthoc else 0) + (2 if residuals else 0)
    ctx.enqueue_function[nlme_pas_subject_kernel[X]](
        Int32(task), sp, fs, phi, rf, ri, off, cov, Int32(ncov), eta_in, eta_out, rec, carry, y_out, dg, st,
        Int32(flags), ws, Int32(n_sub),
        grid_dim=(_pas_blocks(n_sub), 1, 1), block_dim=(PAS_TPB, 1, 1))


def pas_device_evaluate[X: Bool](
    ctx: DeviceContext, sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, eta_in: NF, eta_out: NF,
    rec: NF, carry: NF, rp: NF, dg: NF, st: NF, ws: NF, y_out: NF, n_sub: Int, np: Int, want_grad: Bool,
) raises:
    """One FO / FOCE / FOCEI evaluation on the device: the stages launched in order on the one stream (no host step
    and no read between them; the caller's fixed-tree sums read the output words). Without the gradient only the
    subject stage is launched."""
    pas_device_subject[X](ctx, TASK_OBJ, sp, fs, phi, rf, ri, off, cov, ncov, eta_in, eta_out, rec, carry, y_out, dg, st,
                       False, False, ws, n_sub)
    if not want_grad or np == 0:
        return
    ctx.enqueue_function[nlme_pas_pass_kernel[X]](
        sp, fs, phi, rf, ri, off, cov, Int32(ncov), eta_out, rec, carry, rp, ws, Int32(n_sub * np),
        grid_dim=(_pas_blocks(n_sub * np), 1, 1), block_dim=(PAS_TPB, 1, 1))
    ctx.enqueue_function[nlme_pas_final_kernel[X]](
        sp, fs, phi, cov, Int32(ncov), eta_out, carry, rp, y_out, Int32(n_sub),
        grid_dim=(_pas_blocks(n_sub), 1, 1), block_dim=(PAS_TPB, 1, 1))


def pas_device_simulate[X: Bool](
    ctx: DeviceContext, sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, seed: UInt64, eta: NF,
    eta_more: NF, sim: NF, n_sub: Int, n_rep: Int, n_rec: Int, ws: NF,
) raises:
    ctx.enqueue_function[nlme_pas_simulate_kernel[X]](
        sp, fs, phi, rf, ri, off, cov, Int32(ncov), UInt32(seed & UInt64(0xFFFFFFFF)), UInt32(seed >> 32), eta,
        eta_more, sim, Int32(n_sub), Int32(n_rep), Int32(n_rec), ws,
        grid_dim=(_pas_blocks(n_sub * n_rep), 1, 1), block_dim=(PAS_TPB, 1, 1))


def pas_host_subject[X: Bool](task: Int, sp: NI, fsp: NF, php: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, n_sub: Int,
                     ein: NF, eout: NF, rec: NF, carry: NF, outp: NF, dg: NF, st: NF, posthoc: Bool,
                     residuals: Bool):
    """The subject stage across the host's cores (a task a subject, its words on its own stack)."""

    def subject(t: Int) {imm task, imm sp, imm fsp, imm php, imm rf, imm ri, imm off, imm cov, imm ncov, imm ein,
                          imm eout, imm rec, imm carry, imm outp, imm dg, imm st, imm posthoc, imm residuals}:
        var aw = Array[Float32, HdWords[X].WORDS](uninitialized=True)
        var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        pas_stage_subject[X](task, sp, fsp, php, rf, ri, off, cov, ncov, ein, eout, rec, carry, outp, dg, st, posthoc,
                          residuals, t, NlmeArena(ap, ap.unsafe_offset(HdWords[X].E)))
        _ = aw^

    # a search's evaluations of every record, or the one of a stage that reads the etas it is given
    var evals = NLME_SEARCH_EVALS if task == TASK_OBJ or posthoc else 1
    host_parallelize(subject, n_sub, Int(off[unsafe_offset=n_sub]) * evals * NLME_RECORD_WORK)


def pas_host_evaluate[X: Bool](sp: NI, fsp: NF, php: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, n_sub: Int, np: Int,
                      ein: NF, eout: NF, rec: NF, carry: NF, rp: NF, dg: NF, st: NF, outp: NF, want_grad: Bool):
    """One FO / FOCE / FOCEI evaluation on the host: the same stages in the same order, each split over its units
    across the cores."""
    pas_host_subject[X](TASK_OBJ, sp, fsp, php, rf, ri, off, cov, ncov, n_sub, ein, eout, rec, carry, outp, dg, st,
                     False, False)
    if not want_grad or np == 0:
        return

    def one_pass(g: Int) {imm sp, imm fsp, imm php, imm rf, imm ri, imm off, imm cov, imm ncov, imm eout, imm rec,
                          imm carry, imm rp}:
        var aw = Array[Float32, HdWords[X].WORDS](uninitialized=True)
        var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        pas_stage_pass[X](sp, fsp, php, rf, ri, off, cov, ncov, eout, rec, carry, rp, g, NlmeArena(ap, ap.unsafe_offset(HdWords[X].E)))
        _ = aw^

    def final(t: Int) {imm sp, imm fsp, imm php, imm cov, imm ncov, imm eout, imm carry, imm rp, imm outp}:
        pas_stage_final[X](sp, fsp, php, cov, ncov, eout, carry, rp, outp, t)

    host_parallelize(one_pass, n_sub * np, Int(off[unsafe_offset=n_sub]) * np * NLME_RECORD_WORK)
    host_parallelize(final, n_sub, n_sub * NLME_SUBJECT_WORK)


def pas_host_simulate[X: Bool](sp: NI, fsp: NF, php: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, seed: UInt64, eta: NF,
                      more: NF, sim: NF, n_sub: Int, n_rep: Int, n_rec: Int):

    def unit(u: Int) {imm sp, imm fsp, imm php, imm rf, imm ri, imm off, imm cov, imm ncov, imm seed, imm eta,
                      imm more, imm sim, imm n_sub, imm n_rec}:
        var aw = Array[Float32, HdWords[X].WORDS](uninitialized=True)
        var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        pas_stage_simulate[X](sp, fsp, php, rf, ri, off, cov, ncov, seed, n_sub, n_rec, eta, more, sim, u, u,
                           NlmeArena(ap, ap.unsafe_offset(HdWords[X].E)))
        _ = aw^

    host_parallelize(unit, n_rep * n_sub, n_rep * n_rec * NLME_RECORD_WORK)


# ---------------------------------------------------------------- the data stage (lane w1120c; nlme/passes.mojo
# `pas_stage_data`): one more kernel, one thread per subject, launched by the data run alone (nlme/driver.mojo
# `nlme_data_derivative`) after an evaluation with the gradient; the same stage across the host's cores

def nlme_pas_data_kernel[X: Bool](sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, eta: NF, rec: NF,
                                  carry: NF, rp: NF, dg: NF, word: Int32, minus: Int32, scale: Float32, ws: NF,
                                  n_sub: Int32):
    """`minus`: 1 where the word takes the difference of an earlier point's value and this one's, times `scale`."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    comptime if TARGET_HAS_APPLE_GPU:
        var lw = Array[Float32, HdWords[X].WORDS](uninitialized=True)
        var lp: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        pas_stage_data[X](sp, fs, phi, rf, ri, off, cov, Int(ncov), eta, rec, carry, rp, dg, Int(word),
                          minus != Int32(0), scale, t, NlmeArena(lp, lp.unsafe_offset(HdWords[X].E)))
        # the local words were used through lp: named here, after the body (AGENTS.md part 6)
        _ = lw^
    else:
        var wp = ws.unsafe_offset(t * HdWords[X].WORDS)
        pas_stage_data[X](sp, fs, phi, rf, ri, off, cov, Int(ncov), eta, rec, carry, rp, dg, Int(word),
                          minus != Int32(0), scale, t, NlmeArena(wp, wp.unsafe_offset(HdWords[X].E)))


def pas_device_data[X: Bool](
    ctx: DeviceContext, sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, eta: NF, rec: NF,
    carry: NF, rp: NF, dg: NF, word: Int, minus: Bool, scale: Float32, ws: NF, n_sub: Int,
) raises:
    """One launch of the data stage over the state the last evaluation with the gradient left on the device (its etas
    `eta`, the carry words, the passes' sums, FOCE's population words); nothing is read here."""
    ctx.enqueue_function[nlme_pas_data_kernel[X]](
        sp, fs, phi, rf, ri, off, cov, Int32(ncov), eta, rec, carry, rp, dg, Int32(word), Int32(1 if minus else 0),
        scale, ws, Int32(n_sub),
        grid_dim=(_pas_blocks(n_sub), 1, 1), block_dim=(PAS_TPB, 1, 1))


def pas_host_data[X: Bool](sp: NI, fsp: NF, php: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, n_sub: Int, eta: NF,
                           rec: NF, carry: NF, rp: NF, dg: NF, word: Int, minus: Bool, scale: Float32):
    """The data stage across the host's cores (a task a subject, its words on its own stack)."""

    def subject(t: Int) {imm sp, imm fsp, imm php, imm rf, imm ri, imm off, imm cov, imm ncov, imm eta, imm rec,
                          imm carry, imm rp, imm dg, imm word, imm minus, imm scale}:
        var aw = Array[Float32, HdWords[X].WORDS](uninitialized=True)
        var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        pas_stage_data[X](sp, fsp, php, rf, ri, off, cov, ncov, eta, rec, carry, rp, dg, word, minus, scale, t,
                          NlmeArena(ap, ap.unsafe_offset(HdWords[X].E)))
        _ = aw^

    host_parallelize(subject, n_sub, Int(off[unsafe_offset=n_sub]) * NLME_RECORD_WORK)


# ---------------------------------------------------------------- the first-order method's mixed derivative in closed form
# (audit w1120d; nlme/passes.mojo `pas_stage_fo_tangent`): one launch, or one split, a free estimate, by the data run alone

def nlme_pas_fo_tangent_kernel[X: Bool](sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, rec: NF,
                                        carry: NF, along: NF, dg: NF, word: Int32, ws: NF, n_sub: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    comptime if TARGET_HAS_APPLE_GPU:
        var lw = Array[Float32, HdWords[X].WORDS](uninitialized=True)
        var lp: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        pas_stage_fo_tangent[X](sp, fs, phi, rf, ri, off, cov, Int(ncov), rec, carry, along, dg, Int(word), t,
                                NlmeArena(lp, lp.unsafe_offset(HdWords[X].E)))
        # the local words were used through lp: named here, after the body (AGENTS.md part 6)
        _ = lw^
    else:
        var wp = ws.unsafe_offset(t * HdWords[X].WORDS)
        pas_stage_fo_tangent[X](sp, fs, phi, rf, ri, off, cov, Int(ncov), rec, carry, along, dg, Int(word), t,
                                NlmeArena(wp, wp.unsafe_offset(HdWords[X].E)))


def pas_device_fo_tangent[X: Bool](
    ctx: DeviceContext, sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, rec: NF, carry: NF,
    along: NF, dg: NF, word: Int, ws: NF, n_sub: Int,
) raises:
    """One launch over the state the last first-order evaluation left on the device; nothing is read here."""
    ctx.enqueue_function[nlme_pas_fo_tangent_kernel[X]](
        sp, fs, phi, rf, ri, off, cov, Int32(ncov), rec, carry, along, dg, Int32(word), ws, Int32(n_sub),
        grid_dim=(_pas_blocks(n_sub), 1, 1), block_dim=(PAS_TPB, 1, 1))


def pas_host_fo_tangent[X: Bool](sp: NI, fsp: NF, php: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, n_sub: Int,
                                 rec: NF, carry: NF, along: NF, dg: NF, word: Int):
    """The same stage across the host's cores (a task a subject, its words on its own stack)."""

    def subject(t: Int) {imm sp, imm fsp, imm php, imm rf, imm ri, imm off, imm cov, imm ncov, imm rec, imm carry,
                          imm along, imm dg, imm word}:
        var aw = Array[Float32, HdWords[X].WORDS](uninitialized=True)
        var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        pas_stage_fo_tangent[X](sp, fsp, php, rf, ri, off, cov, ncov, rec, carry, along, dg, word, t,
                                NlmeArena(ap, ap.unsafe_offset(HdWords[X].E)))
        _ = aw^

    # a run of every record per three random effects: two at most (MQ is five)
    host_parallelize(subject, n_sub, 2 * Int(off[unsafe_offset=n_sub]) * NLME_RECORD_WORK)
