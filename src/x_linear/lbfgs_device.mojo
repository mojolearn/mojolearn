# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DEVICE L-BFGS (lane cgr4-device-optim, 2026-10-03): x_linear/lbfgs.mojo's
minimizer with its state resident on the device. Before this lane the grid
fits (HuberRegressor, LogisticRegressionCV) ran `lbfgs` on a host team: every
objective's gradient came home and the two-loop recursion, the line search
and the pair updates ran on the CPU.

Here the state lives in one float32 device buffer (layout below), the
objective is enqueued on the device by the caller (`LbObjective`) and the
vector phases are lbfgs.mojo's own team functions (`lb_direction`,
`lb_accept`, `lb_pair`) run by one block of LBD_TPB threads, every entry
dealt across the block, every P-vector sum the vfold order
(x_linear/vfold.mojo). The host column runs the same functions as a team of
one: the same words. Per line-search trial the host enqueues one unit

    trial   theta[o] = theta[c] + tt dir[c]        (a thread an entry)
    f, g    the objective at theta[o]               (the caller's kernels)
    step    accept?  then the pair and the next direction into parity o

and reads TWO words home: accepted, stop. Nothing else crosses until the
fit's result. The state is double-buffered by iteration parity (c, o = 1 - c),
so a unit reads only parity c and writes only parity o: it is idempotent and
the Metal witness may rerun it (x_linear/witness.mojo). tt = 2^-k is the
host's exact sequence, passed in.

Layout (float32 words, P = p): theta[2] P | g[2] P | dir[2] P | S M*P | Y M*P |
rho M | parts vscratch(P) | sc[2] 4 (f, slope, count bits, head bits) | flags 4
(accepted, stop, halt, accepted units since the last reset).

Lane n2-cd-qn-glm-loops: in `identical` builds off Apple the host queues
LBD_BATCH first-trial units (tt = 1) back to back and reads the four flag
words once. `lbd_halt_kernel` sets the halt word after a unit that was
rejected or stopped the fit; the trial and step kernels of every unit
queued after it do nothing, and neither do the objective's kernels of those
units (`lbd_live`: every objective kernel reads the halt word at entry when
its launch is one of a queued unit). A rejected first trial then halves on
the host exactly as before. Same trials, same words, same iteration count;
one wait per LBD_BATCH accepted iterations instead of one per trial.

Lane fb3-band (2026-11-17): until this lane the objective of every unit
queued after the halt still ran in full (its row map and block parts over
all n rows, rewriting words it had already written), so a fit paid up to
LBD_BATCH - 1 whole passes over the data at each rejected first trial and at
its stop. On the L40S full board (wheel d95f805cce against 0.8.55, same
box) HuberRegressor went 125 -> 182 ms and 708 -> 928 ms and
LogisticRegressionCV 67 -> 83 ms and 8.26 -> 10.1 s; 0.8.55 read the flags
after every trial and ran no objective it did not use. The words a halted unit's
objective wrote were the words already there, so skipping them moves no bit.
`-D MOJOLEARN_LINEAR_LBD_BATCH_OFF` was the A/B arm: 0.8.55's form, one read
per trial. VERDICT 2026-11-18 (A/B ab1, owed row linear-lbd-batch, NVIDIA
L40S host 37f71a6102af, driver 595.112.07, wheel d652a4b0a1, base and arm
back to back in one job, one run per arm, digests equal on all 8 cells): the
arm was 1.00-1.02x on every cell (huber taxi fit 157.8 -> 160.4 ms, huber
istella 743.8 -> 742.8, logreg-cv taxi 72.12 -> 72.34, logreg-cv istella
8296 -> 8308; the four infer cells 1.00-1.01). No gain: the gated queue stays
the default and the arm is deleted (docs/TOMBSTONES.md). Limits: NVIDIA only
(AGENTS.md part 8); the 300,000-row and covtype rows were not run. The
one-read-per-trial loop itself stays: Apple `identical` and the `fast`
builds still take it (LBD_BATCH_ON is false there).
"""
from max.gpu import block_idx, thread_idx, block_dim
from std.memory import bitcast
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from max.gpu.host import DeviceBuffer, DeviceContext
from x_decomp.ops import FP, IP, ld, st, fm, fmad
from x_linear.team import Team, team_at
from x_linear.lbfgs import LBFGS_M, lb_direction, lb_accept, lb_pair, lb_small_decrease
from x_linear.lbfgs import owl_accept, owl_direction, owl_gradient, owl_penalized, owl_point
from x_linear.vfold import vscratch
from x_linear.witness import Witness, witness_end, WITNESS_TRIES

comptime LBD_TPB = 256
#: first-trial units queued between host reads (see the module docstring)
comptime LBD_BATCH = 8
# TOMBSTONE: MOJOLEARN_LINEAR_LBD_BATCH_OFF (DROPPED-noise: one flag read per trial 1.00-1.02x on all 8 cells, NV L40S 2026-11-18) deleted 2026-11-18 by lane/fb15-ab-verdicts; code recoverable at c989eb9222.
# Restore: git apply experiments/removed/MOJOLEARN_LINEAR_LBD_BATCH_OFF.patch; record in docs/TOMBSTONES.md.
comptime LBD_BATCH_ON = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL and not TARGET_HAS_APPLE_GPU


@always_inline
def lbd_live(halt: FP, gated: Int32) -> Bool:
    """Whether an objective kernel does its work: always for an ungated
    launch (the start and the host-driven trials, where `halt` is not read),
    and for a queued unit's launch only while the halt word is clear. Every
    thread of the launch reads the same word; only `lbd_halt_kernel`, a
    separate launch, writes it."""
    if gated == 0:
        return True
    return ld(halt, 0) == Float32(0)


@always_inline
def lbd_th(p: Int, c: Int) -> Int:
    return c * p


@always_inline
def lbd_g(p: Int, c: Int) -> Int:
    return (2 + c) * p


@always_inline
def lbd_dr(p: Int, c: Int) -> Int:
    return (4 + c) * p


@always_inline
def lbd_s(p: Int) -> Int:
    return 6 * p


@always_inline
def lbd_y(p: Int) -> Int:
    return 6 * p + LBFGS_M * p


@always_inline
def lbd_rho(p: Int) -> Int:
    return 6 * p + 2 * LBFGS_M * p


@always_inline
def lbd_parts(p: Int) -> Int:
    return lbd_rho(p) + LBFGS_M


@always_inline
def lbd_sc(p: Int, c: Int) -> Int:
    return lbd_parts(p) + vscratch(p) + 4 * c


@always_inline
def lbd_flags(p: Int) -> Int:
    return lbd_parts(p) + vscratch(p) + 8


def lbd_words(p: Int) -> Int:
    return lbd_flags(p) + 4


# the L1 driver's words after them (lane w999): the l1 weights the objective leaves (`lbd_lam`, two of LBD_LAM_WORDS),
# the pseudo-gradient of each parity, and the step a trial made
comptime LBD_LAM_WORDS = 4


@always_inline
def lbd_lam(p: Int) -> Int:
    return lbd_words(p)


@always_inline
def lbd_pg(p: Int, c: Int) -> Int:
    return lbd_words(p) + LBD_LAM_WORDS + c * p


def lbd_owl_words(p: Int) -> Int:
    return lbd_words(p) + LBD_LAM_WORDS + 3 * p


def lbd_blocks(count: Int) -> Int:
    return max((count + LBD_TPB - 1) // LBD_TPB, 1)


@always_inline
def _team(lw: FP) -> Team:
    return team_at(Int(thread_idx.x), Int(block_dim.x), lw, 0, 0, 0)


@always_inline
def _bits(v: Int) -> Float32:
    return bitcast[DType.float32](Int32(v))


@always_inline
def _int(v: Float32) -> Int:
    return Int(bitcast[DType.int32](v))


def lbd_start_kernel(lw: FP, p: Int32, tol: Float32, wf: IP, woff: Int32, nonce: Int32):
    """The first direction (an empty history) at parity 0."""
    var t = _team(lw)
    var pp = Int(p)
    var r = lb_direction(t, lw, lbd_g(pp, 0), lbd_dr(pp, 0), lbd_s(pp), lbd_y(pp), lbd_rho(pp), pp, 0, 0, tol,
                         lw.unsafe_offset(lbd_parts(pp)))
    if t.lead():
        var sc = lbd_sc(pp, 0)
        st(lw, sc + 1, r[1])
        st(lw, sc + 2, _bits(r[2]))
        st(lw, sc + 3, _bits(r[3]))
        st(lw, lbd_flags(pp), Float32(1))
        st(lw, lbd_flags(pp) + 1, Float32(r[0]))
        st(lw, lbd_flags(pp) + 2, Float32(0))
        st(lw, lbd_flags(pp) + 3, Float32(0))
    witness_end(wf, woff, nonce)


def lbd_trial_kernel(lw: FP, p: Int32, c: Int32, tt: Float32, wf: IP, woff: Int32, nonce: Int32):
    """theta[o] = tt dir[c] + theta[c], a thread an entry; nothing once the
    halt word is set."""
    var j = Int(block_idx.x) * LBD_TPB + Int(thread_idx.x)
    var pp = Int(p)
    var cc = Int(c)
    if j < pp and ld(lw, lbd_flags(pp) + 2) == Float32(0):
        st(lw, lbd_th(pp, 1 - cc) + j, fmad(tt, ld(lw, lbd_dr(pp, cc) + j), ld(lw, lbd_th(pp, cc) + j)))
    witness_end(wf, woff, nonce)


def lbd_step_kernel[DECREASE: Bool](lw: FP, p: Int32, c: Int32, tt: Float32, tol: Float32, wf: IP, woff: Int32,
                                    nonce: Int32):
    """Accept or not; on accept the pair and the next direction at parity o.
    DECREASE (compile time): a small decrease stops too (`lb_small_decrease`).
    Nothing once the halt word is set (every thread reads it at entry; only
    `lbd_halt_kernel`, a later launch, writes it)."""
    var t = _team(lw)
    var pp = Int(p)
    if ld(lw, lbd_flags(pp) + 2) == Float32(0):
        var cc = Int(c)
        var o = 1 - cc
        var parts = lw.unsafe_offset(lbd_parts(pp))
        var scc = lbd_sc(pp, cc)
        var sco = lbd_sc(pp, o)
        var f = ld(lw, scc)
        var fnew = ld(lw, sco)
        var slope = ld(lw, scc + 1)
        var ok = lb_accept(t, lw, lbd_g(pp, o), lbd_dr(pp, cc), pp, f, fnew, tt, slope, parts)
        if ok == 1:
            var r = lb_pair(t, lw, lbd_th(pp, cc), lw, lbd_th(pp, o), lw, lbd_g(pp, cc), lbd_g(pp, o), lbd_s(pp),
                            lbd_y(pp), lbd_rho(pp), pp, _int(ld(lw, scc + 2)), _int(ld(lw, scc + 3)), parts)
            var dd = lb_direction(t, lw, lbd_g(pp, o), lbd_dr(pp, o), lbd_s(pp), lbd_y(pp), lbd_rho(pp), pp, r[0], r[1],
                                  tol, parts)
            if t.lead():
                st(lw, sco + 1, dd[1])
                st(lw, sco + 2, _bits(dd[2]))
                st(lw, sco + 3, _bits(dd[3]))
                var stop = dd[0]
                comptime if DECREASE:
                    if lb_small_decrease(f, fnew, tol):
                        stop = 1
                st(lw, lbd_flags(pp) + 1, Float32(stop))
        if t.lead():
            st(lw, lbd_flags(pp), Float32(ok))
    witness_end(wf, woff, nonce)


# ------------------------------------------------ the l1 term (x_linear/lbfgs.mojo `owl_*`, lane w999)
def owl_start_kernel(lw: FP, p: Int32, stride: Int32, tol: Float32, wf: IP, woff: Int32, nonce: Int32):
    """`lbd_start_kernel` for an objective with an l1 term: the pseudo-gradient, then the first direction."""
    var t = _team(lw)
    var pp = Int(p)
    var last = ld(lw, lbd_lam(pp) + 1)
    owl_gradient(t, lw, lbd_th(pp, 0), lw, lbd_g(pp, 0), lbd_pg(pp, 0), pp, Int(stride), ld(lw, lbd_lam(pp)), last)
    var r = owl_direction(t, lw, lbd_pg(pp, 0), lbd_dr(pp, 0), lbd_s(pp), lbd_y(pp), lbd_rho(pp), pp, 0, 0, tol,
                          Int(stride), last, lw.unsafe_offset(lbd_parts(pp)))
    if t.lead():
        var sc = lbd_sc(pp, 0)
        st(lw, sc + 1, r[1])
        st(lw, sc + 2, _bits(r[2]))
        st(lw, sc + 3, _bits(r[3]))
        st(lw, lbd_flags(pp), Float32(1))
        st(lw, lbd_flags(pp) + 1, Float32(r[0]))
        st(lw, lbd_flags(pp) + 2, Float32(0))
        st(lw, lbd_flags(pp) + 3, Float32(0))
    witness_end(wf, woff, nonce)


def owl_trial_kernel(lw: FP, p: Int32, stride: Int32, c: Int32, tt: Float32, wf: IP, woff: Int32, nonce: Int32):
    """`lbd_trial_kernel`, each penalized entry kept in its orthant (`owl_point`)."""
    var j = Int(block_idx.x) * LBD_TPB + Int(thread_idx.x)
    var pp = Int(p)
    var cc = Int(c)
    if j < pp and ld(lw, lbd_flags(pp) + 2) == Float32(0):
        st(lw, lbd_th(pp, 1 - cc) + j, owl_point(tt, ld(lw, lbd_dr(pp, cc) + j), ld(lw, lbd_th(pp, cc) + j),
                                                 ld(lw, lbd_pg(pp, cc) + j), owl_penalized(j, Int(stride), ld(lw, lbd_lam(pp) + 1))))
    witness_end(wf, woff, nonce)


def owl_step_kernel(lw: FP, p: Int32, stride: Int32, c: Int32, tol: Float32, wf: IP, woff: Int32, nonce: Int32):
    """`lbd_step_kernel` for an objective with an l1 term: the trial's pseudo-gradient, accept or not on the step it
    made, then the pair of the smooth gradients and the next direction at parity o."""
    var t = _team(lw)
    var pp = Int(p)
    if ld(lw, lbd_flags(pp) + 2) == Float32(0):
        var cc = Int(c)
        var o = 1 - cc
        var sd = Int(stride)
        var parts = lw.unsafe_offset(lbd_parts(pp))
        var scc = lbd_sc(pp, cc)
        var sco = lbd_sc(pp, o)
        var last = ld(lw, lbd_lam(pp) + 1)
        owl_gradient(t, lw, lbd_th(pp, o), lw, lbd_g(pp, o), lbd_pg(pp, o), pp, sd, ld(lw, lbd_lam(pp)), last)
        var ok = owl_accept(t, lw, lbd_pg(pp, cc), lbd_pg(pp, o), lw, lbd_th(pp, cc), lw, lbd_th(pp, o), lbd_pg(pp, 2), pp,
                            ld(lw, scc), ld(lw, sco), parts)
        if ok == 1:
            var r = lb_pair(t, lw, lbd_th(pp, cc), lw, lbd_th(pp, o), lw, lbd_g(pp, cc), lbd_g(pp, o), lbd_s(pp),
                            lbd_y(pp), lbd_rho(pp), pp, _int(ld(lw, scc + 2)), _int(ld(lw, scc + 3)), parts)
            var dd = owl_direction(t, lw, lbd_pg(pp, o), lbd_dr(pp, o), lbd_s(pp), lbd_y(pp), lbd_rho(pp), pp, r[0], r[1],
                                   tol, sd, last, parts)
            if t.lead():
                st(lw, sco + 1, dd[1])
                st(lw, sco + 2, _bits(dd[2]))
                st(lw, sco + 3, _bits(dd[3]))
                st(lw, lbd_flags(pp) + 1, Float32(dd[0]))
        if t.lead():
            st(lw, lbd_flags(pp), Float32(ok))
    witness_end(wf, woff, nonce)


def lbd_halt_kernel(lw: FP, p: Int32):
    """One thread, after a queued unit's step: a live fit counts an accepted
    unit (flags[3]) and halts (flags[2] = 1) at a rejected trial or a stop."""
    if Int(block_idx.x) == 0 and Int(thread_idx.x) == 0:
        var fl = lbd_flags(Int(p))
        if ld(lw, fl + 2) == Float32(0):
            if ld(lw, fl) != Float32(0):
                st(lw, fl + 3, ld(lw, fl + 3) + Float32(1))
            if ld(lw, fl) == Float32(0) or ld(lw, fl + 1) != Float32(0):
                st(lw, fl + 2, Float32(1))


trait LbObjective(Movable):
    def blocks(self) -> Int:
        """Witness words one evaluation's kernels write."""
        ...

    def enqueue(mut self, mut ctx: DeviceContext, th: FP, g: FP, f: FP, wf: IP, woff: Int, nonce: Int32,
                halt: FP, gated: Int32) raises:
        """f[0] and g[0, P) at the device theta th, enqueued; every kernel
        ends with witness_end at its words from woff. Idempotent: it reads
        only th and data the fit does not change. Every kernel of the
        evaluation takes `halt` and `gated` and does its work only under
        `lbd_live(halt, gated)`, so the evaluation of a unit queued after
        the halt writes nothing and costs no pass over the rows."""
        ...


def lbd_witness_words(ob: Int, p: Int) -> Int:
    """Witness capacity a `lbfgs_device` fit needs."""
    return lbd_blocks(p) + ob + 1


def lbfgs_device[O: LbObjective, DECREASE: Bool = False, L1: Bool = False](
    mut ctx: DeviceContext, mut obj: O, mut wit: Witness, lw: DeviceBuffer[DType.float32], p: Int,
    max_iter: Int, tol: Float32, what: String, stride: Int = 0,
) raises -> Tuple[Int, Int]:
    """Minimizes from theta[0] (lbd_th(p, 0), set by the caller). Returns
    (lbfgs's iteration count, negative on max_iter; the parity holding
    the final theta). DECREASE: x_linear/lbfgs.mojo `lbfgs`'s. L1 (compile
    time): its OWL-QN, over rows of `stride` parameters, the last of each
    with a weight of its own; `lw` holds `lbd_owl_words(p)`, and every
    evaluation leaves the two l1 weights at `lbd_lam(p)`."""
    var lp = FP(unsafe_from_address=Int(lw.unsafe_ptr()))
    var ob = obj.blocks()
    var bt = lbd_blocks(p)
    var flags = List[Float32](length=4, fill=Float32(0))
    var fl = lw.create_sub_buffer[DType.float32](lbd_flags(p), 4)
    # the halt word and the unit count (`lbd_halt_kernel`)
    var hb = lw.create_sub_buffer[DType.float32](lbd_flags(p) + 2, 2)
    # the halt word's address for the objective's kernels (`lbd_live`)
    var hp = lp.unsafe_offset(lbd_flags(p)).unsafe_offset(2)
    var tries = 0
    while True:
        var nonce = wit.begin()
        var wf = wit.p()
        obj.enqueue(ctx, lp.unsafe_offset(lbd_th(p, 0)), lp.unsafe_offset(lbd_g(p, 0)), lp.unsafe_offset(lbd_sc(p, 0)), wf, 0, nonce, hp, Int32(0))
        comptime if L1:
            ctx.enqueue_function[owl_start_kernel](lp, Int32(p), Int32(stride), tol, wf, Int32(ob), nonce, grid_dim=1,  # small-launch(p: parameters): as lbd_start_kernel
                                                   block_dim=LBD_TPB)
        else:
            ctx.enqueue_function[lbd_start_kernel](lp, Int32(p), tol, wf, Int32(ob), nonce, grid_dim=1, block_dim=LBD_TPB)  # small-launch(p: parameters): one block strides the P-vector two-loop recursion, sequential over the history pairs
        ctx.enqueue_copy(dst_ptr=flags.unsafe_ptr(), src_buf=fl)
        if wit.ok(ctx, ob + 1, what):
            break
        tries += 1
        if tries >= WITNESS_TRIES:
            wit.fail()
    ctx.synchronize()
    if max_iter <= 0:
        return (0, 0)
    if flags[1] != Float32(0):
        return (0, 0)
    var c = 0
    var it = 0
    while it < max_iter:
        var tt = Float32(1)
        var accepted = False
        var host_trials = 40
        comptime if LBD_BATCH_ON:
            var k = min(LBD_BATCH, max_iter - it)
            ctx.enqueue_memset(hb, Float32(0))
            var cu = c
            for _u in range(k):  # driver-loop: over queued first-trial units, gated by the device halt word
                var nonce = wit.begin()
                var wf = wit.p()
                comptime if L1:
                    ctx.enqueue_function[owl_trial_kernel](lp, Int32(p), Int32(stride), Int32(cu), Float32(1), wf, Int32(0),
                                                           nonce, grid_dim=bt, block_dim=LBD_TPB)
                else:
                    ctx.enqueue_function[lbd_trial_kernel](lp, Int32(p), Int32(cu), Float32(1), wf, Int32(0), nonce,
                                                           grid_dim=bt, block_dim=LBD_TPB)
                obj.enqueue(ctx, lp.unsafe_offset(lbd_th(p, 1 - cu)), lp.unsafe_offset(lbd_g(p, 1 - cu)), lp.unsafe_offset(lbd_sc(p, 1 - cu)), wf, bt, nonce,
                            hp, Int32(1))
                comptime if L1:
                    ctx.enqueue_function[owl_step_kernel](lp, Int32(p), Int32(stride), Int32(cu), tol, wf, Int32(bt + ob), nonce,  # small-launch(p: parameters): as lbd_step_kernel
                                                          grid_dim=1, block_dim=LBD_TPB)
                else:
                    ctx.enqueue_function[lbd_step_kernel[DECREASE]](lp, Int32(p), Int32(cu), Float32(1), tol, wf, Int32(bt + ob), nonce,  # small-launch(p: parameters): one block strides the P-vector accept, pair and two-loop
                                                          grid_dim=1, block_dim=LBD_TPB)
                ctx.enqueue_function[lbd_halt_kernel](lp, Int32(p), grid_dim=1, block_dim=1)
                cu = 1 - cu
            ctx.enqueue_copy(dst_ptr=flags.unsafe_ptr(), src_buf=fl)
            ctx.synchronize()
            var n_acc = Int(flags[3])
            it += n_acc
            if n_acc % 2 == 1:
                c = 1 - c
            if it >= max_iter:
                return (-it, c)
            if flags[2] == Float32(0):
                continue  # every queued unit accepted, no stop
            if flags[0] != Float32(0):
                return (it, c)  # the halting unit accepted and stopped the fit
            # the halting unit's first trial was rejected: halve on the host
            ctx.enqueue_memset(hb, Float32(0))
            tt = fm(tt, Float32(0.5))
            host_trials = 39
        for _ in range(host_trials):
            tries = 0
            while True:
                var nonce = wit.begin()
                var wf = wit.p()
                comptime if L1:
                    ctx.enqueue_function[owl_trial_kernel](lp, Int32(p), Int32(stride), Int32(c), tt, wf, Int32(0), nonce,
                                                           grid_dim=bt, block_dim=LBD_TPB)
                else:
                    ctx.enqueue_function[lbd_trial_kernel](lp, Int32(p), Int32(c), tt, wf, Int32(0), nonce,
                                                           grid_dim=bt, block_dim=LBD_TPB)
                obj.enqueue(ctx, lp.unsafe_offset(lbd_th(p, 1 - c)), lp.unsafe_offset(lbd_g(p, 1 - c)), lp.unsafe_offset(lbd_sc(p, 1 - c)), wf, bt, nonce,
                            hp, Int32(0))
                comptime if L1:
                    ctx.enqueue_function[owl_step_kernel](lp, Int32(p), Int32(stride), Int32(c), tol, wf, Int32(bt + ob), nonce,  # small-launch(p: parameters): as lbd_step_kernel
                                                          grid_dim=1, block_dim=LBD_TPB)
                else:
                    ctx.enqueue_function[lbd_step_kernel[DECREASE]](lp, Int32(p), Int32(c), tt, tol, wf, Int32(bt + ob), nonce,  # small-launch(p: parameters): one block strides the P-vector accept, pair and two-loop phases, sequential over pairs
                                                          grid_dim=1, block_dim=LBD_TPB)
                ctx.enqueue_copy(dst_ptr=flags.unsafe_ptr(), src_buf=fl)
                if wit.ok(ctx, bt + ob + 1, what):
                    break
                tries += 1
                if tries >= WITNESS_TRIES:
                    wit.fail()
            ctx.synchronize()
            if flags[0] != Float32(0):
                accepted = True
                break
            tt = fm(tt, Float32(0.5))
        if not accepted:
            return (it, c)
        it += 1
        c = 1 - c
        if it >= max_iter:
            return (-it, c)
        if flags[1] != Float32(0):
            return (it, c)
    return (-it, c)
