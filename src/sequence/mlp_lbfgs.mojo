# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""solver='lbfgs' OF THE MULTI-LAYER PERCEPTRON (lane w987, 2026-12-28): scikit-learn's `_fit_lbfgs`, the loss of every
row and its gradient minimised by limited-memory BFGS from the starting weights, in every form of the layer products
(sequence/mlp_fit.mojo `MLPStep`), on the executor the fit was given: a GPU request runs its evaluations, its line search
tests, its pair updates and its two-loop recursion on the GPU.

THE MINIMISER is the library's one L-BFGS, x_linear/lbfgs.mojo: `lb_direction` (Nocedal and Wright, Numerical
Optimization, 2nd ed., Algorithm 7.4, ten pairs, the initial scaling s'y / y'y), `lb_accept` (backtracking from step 1 by
halves under Armijo's test, with the strong Wolfe curvature test inside float32's noise) and `lb_pair`. On a device they
run as x_linear/lbfgs_device.mojo's own kernels over that file's state layout (`lbd_*`: the state is double-buffered by
the iteration's parity c, a unit reads parity c and writes parity 1 - c); on the host the same functions run as a team of
one, the same words. What is written here is the driver, because this objective is launches of an `Exec` and not of a bare
context, its evaluations are counted (`max_fun`), and it takes scikit-learn's three stops. One unit is
    trial       theta[1 - c] = theta[c] + t direction[c]
    evaluation  the network's loss and gradient at theta[1 - c]                 (`FullBatch.evaluate`)
    judgement   accept?  then the pair and the next direction into parity 1 - c
and one wait: twelve words come home (the two parities' losses, accepted, stop). x_linear/lbfgs_device.mojo's own driver
queues eight units before it reads; here a unit is a pass of every row through every layer, so a unit queued past a
rejected trial would cost more than the wait it saves.

THE BINARY64 FORM (operand_format='float64') keeps its state in binary64 words over the same layout, and its unit's three
vector steps are its own launches (`MLPStep.wide_lbfgs_*`, sequence/mlp_f64_step.mojo): x_linear/lbfgs.mojo's functions
are float32 throughout, and a float64 fit has no float32 statement. The recursion, the tests and their constants are the
same ones, stated there.

THE STOPS, scikit-learn's options to SciPy's L-BFGS-B: the largest absolute gradient is at most `tol`; `max_iter`
iterations; after an iteration the evaluations exceed `max_fun`; a step lowered the loss by at most 2.220446049250313e-09
of max(|before|, |after|, 1) (SciPy's `ftol` default, which scikit-learn leaves); no trial of 40 halvings is accepted.

THE LOSS of the iterate is the full batch's: the data term of the family's loss block over all rows (weighted: over the
weights' sum) plus 0.5 alpha ||W||^2 over the same divisor, its gradient the training step's own backward. There is no
order of rows, no batch and no learning rate: `random_state` draws the starting weights only.

A reduced operand format's gradient is the straight-through one of its rounded products (sequence/operand_mlp_step.mojo),
not the exact derivative of its loss; the line search then ends the fit when no step along the direction lowers the
loss.

CARE: reached by solver='lbfgs' only (sequence/ops_impl.mojo, one compare a fit). An iteration: one evaluation for an
accepted first trial (the training batch's launches over every row, and one copy of the parameters), two launches of the
minimiser, one wait. MEMORY: 6 + 20 vectors of the parameters, and every row's activations at once (as scikit-learn).
State: none outside a call. Serial by nature: the iterations and the trials of a line search."""
# PROVENANCE: J. Nocedal, "Updating Quasi-Newton Matrices with Limited Storage", Mathematics of Computation 35, 1980, and
# J. Nocedal and S. J. Wright, "Numerical Optimization", 2nd ed., 2006, through this repository's x_linear/lbfgs.mojo; the
# objective, its options and the meaning of max_iter, max_fun and tol: scikit-learn 1.8.0 (BSD-3-Clause)
# sklearn/neural_network/_multilayer_perceptron.py `_fit_lbfgs`, `_backprop`, read for their behaviour. No library's code
# was copied; no MAX source or other MAX-licensed material was read.
from autograd.tape import Tape
from checks.numerics import ftz, identical_mul
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from sequence.exec_device import DeviceExec
from sequence.exec_trait import Exec
from sequence.fit_loop_words import fit_loop_publish
from sequence.mlp_fit import (
    LbfgsMove, MLPNet, MLPStep, load_reals, load_target, mlp_lb_l2_parts, mlp_lb_row_parts,
    refuse_zero_sums, _l2_over_sum, _launch, _loss_block_general, _sum_column,
)
from sequence.ops import FP, Args, OP_COPY, dummy_ptr
from x_decomp.ops import FP as LFP
from x_decomp.ops import IP as LIP
from x_decomp.ops import fmad, ld, st
from x_linear.lbfgs import lb_accept, lb_direction, lb_pair
from x_linear.lbfgs_device import (
    LBD_TPB, lbd_blocks, lbd_dr, lbd_flags, lbd_g, lbd_parts, lbd_rho, lbd_s, lbd_sc, lbd_start_kernel, lbd_step_kernel,
    lbd_th, lbd_trial_kernel, lbd_words, lbd_y,
)
from x_linear.team import team_at
from x_linear.witness import WITNESS_TRIES, Witness

#: SciPy's `ftol` default (L-BFGS-B), which scikit-learn does not set
comptime LBFGS_FTOL = Float64(2.220446049250313e-09)
#: the trials of one line search (x_linear/lbfgs.mojo `lbfgs`)
comptime LBFGS_TRIALS = 40
#: the words read home a unit: the two parities' (loss, slope, count, head) and the four flags, one run of the layout
comptime _HOME = 12


def _lfp(p: FP) -> LFP:
    """An executor block's pointer in the minimiser's pointer type."""
    return LFP(unsafe_from_address=Int(p))


# ------------------------------------------------------------------ the float32 state's three steps
def _start_device(ex: DeviceExec, lw: FP, p: Int, tol: Float32, wf: LIP, nonce: Int32) raises:
    var ctx = ex.ctx.copy()
    ctx.enqueue_function[lbd_start_kernel](_lfp(lw), Int32(p), tol, wf, Int32(0), nonce, grid_dim=1, block_dim=LBD_TPB)  # small-launch(p: parameters): one block strides the P-vector recursion, sequential over the pairs


def _trial_device(ex: DeviceExec, lw: FP, p: Int, c: Int, t: Float32, wf: LIP, nonce: Int32) raises:
    var ctx = ex.ctx.copy()
    ctx.enqueue_function[lbd_trial_kernel](_lfp(lw), Int32(p), Int32(c), t, wf, Int32(0), nonce, grid_dim=lbd_blocks(p),
                                           block_dim=LBD_TPB)


def _step_device(ex: DeviceExec, lw: FP, p: Int, c: Int, t: Float32, tol: Float32, wf: LIP, nonce: Int32) raises:
    var ctx = ex.ctx.copy()
    ctx.enqueue_function[lbd_step_kernel[False]](_lfp(lw), Int32(p), Int32(c), t, tol, wf, Int32(lbd_blocks(p)), nonce,  # small-launch(p: parameters): one block strides the P-vector accept, pair and recursion, sequential over the pairs
                                                 grid_dim=1, block_dim=LBD_TPB)


def _start_host(lw: FP, p: Int, tol: Float32):
    """`lbd_start_kernel`'s statements as a team of one."""
    var w = _lfp(lw)
    var team = team_at(0, 1, w, 0, 0, 0)
    var r = lb_direction(team, w, lbd_g(p, 0), lbd_dr(p, 0), lbd_s(p), lbd_y(p), lbd_rho(p), p, 0, 0, tol,
                         w.unsafe_offset(lbd_parts(p)))
    var sc = lbd_sc(p, 0)
    lw.unsafe_store(sc + 1, r[1])
    lw.unsafe_store(sc + 2, Float32(r[2]))
    lw.unsafe_store(sc + 3, Float32(r[3]))
    lw.unsafe_store(lbd_flags(p), Float32(1))
    lw.unsafe_store(lbd_flags(p) + 1, Float32(r[0]))


def _trial_host(lw: FP, p: Int, c: Int, t: Float32):
    """`lbd_trial_kernel`'s statement for every entry: theta[1 - c] = t direction[c] + theta[c]."""
    var w = _lfp(lw)
    var dst_at = lbd_th(p, 1 - c)
    var from_at = lbd_th(p, c)
    var along = lbd_dr(p, c)
    for j in range(p):  # native data loop (the parameters, once a trial; the minimiser's host team is one thread)
        st(w, dst_at + j, fmad(t, ld(w, along + j), ld(w, from_at + j)))


def _step_host(lw: FP, p: Int, c: Int, t: Float32, tol: Float32):
    """`lbd_step_kernel`'s statements as a team of one (the pair count and the ring's head as small whole float32s: the
    host's words are read by the host only)."""
    var w = _lfp(lw)
    var team = team_at(0, 1, w, 0, 0, 0)
    var o = 1 - c
    var parts = w.unsafe_offset(lbd_parts(p))
    var scc = lbd_sc(p, c)
    var sco = lbd_sc(p, o)
    var ok = lb_accept(team, w, lbd_g(p, o), lbd_dr(p, c), p, lw.unsafe_load(scc), lw.unsafe_load(sco), t,
                       lw.unsafe_load(scc + 1), parts)
    if ok == 1:
        var pair = lb_pair(team, w, lbd_th(p, c), w, lbd_th(p, o), w, lbd_g(p, c), lbd_g(p, o), lbd_s(p), lbd_y(p),
                           lbd_rho(p), p, Int(lw.unsafe_load(scc + 2)), Int(lw.unsafe_load(scc + 3)), parts)
        var r = lb_direction(team, w, lbd_g(p, o), lbd_dr(p, o), lbd_s(p), lbd_y(p), lbd_rho(p), p, pair[0], pair[1], tol,
                             parts)
        lw.unsafe_store(sco + 1, r[1])
        lw.unsafe_store(sco + 2, Float32(r[2]))
        lw.unsafe_store(sco + 3, Float32(r[3]))
        lw.unsafe_store(lbd_flags(p) + 1, Float32(r[0]))
    lw.unsafe_store(lbd_flags(p), Float32(ok))


struct Lbfgs32(Movable):
    """The float32 minimiser over the block `lw` (lbd_words(p) words of the executor). `witness`: the Apple column's
    completion words (x_linear/witness.mojo), empty on a host executor and for a binary64 fit, whose steps are the
    form's."""
    var p: Int
    var lw: FP
    var witness: List[Witness]
    var home: List[Float32]

    def __init__(out self, lw: FP, p: Int):
        self.p = p
        self.lw = lw
        self.witness = List[Witness]()
        self.home = List[Float32](length=_HOME, fill=Float32(0))

    def open[E: Exec](mut self, mut ex: E) raises:
        """The device's completion words, once a fit."""
        comptime if E.IS_DEVICE:
            var ctx = rebind[DeviceExec](ex).ctx.copy()
            self.witness.append(Witness(ctx, lbd_blocks(self.p) + 1))

    def start[E: Exec](mut self, mut ex: E, tol: Float32) raises:
        comptime if E.IS_DEVICE:
            var nonce = self.witness[0].begin()
            _start_device(rebind[DeviceExec](ex), self.lw, self.p, tol, self.witness[0].p(), nonce)
        else:
            _start_host(self.lw, self.p, tol)

    def trial[E: Exec](mut self, mut ex: E, c: Int, t: Float32) raises:
        comptime if E.IS_DEVICE:
            var nonce = self.witness[0].begin()
            _trial_device(rebind[DeviceExec](ex), self.lw, self.p, c, t, self.witness[0].p(), nonce)
        else:
            _trial_host(self.lw, self.p, c, t)

    def step[E: Exec](mut self, mut ex: E, c: Int, t: Float32, tol: Float32) raises:
        comptime if E.IS_DEVICE:
            _step_device(rebind[DeviceExec](ex), self.lw, self.p, c, t, tol, self.witness[0].p(), self.witness[0].nonce)
        else:
            _step_host(self.lw, self.p, c, t, tol)

    def complete[E: Exec](mut self, mut ex: E, words: Int) raises -> Bool:
        """Whether every launch of the unit ran to its end (always, off Apple)."""
        comptime if E.IS_DEVICE:
            var ctx = rebind[DeviceExec](ex).ctx.copy()
            return self.witness[0].ok(ctx, words, "MLP solver='lbfgs' fit")
        else:
            return True

    def answer[E: Exec](mut self, mut ex: E, parity: Int) raises -> LbfgsMove:
        """One wait: the flags and the loss of `parity`."""
        ex.sync()
        ex.download(FP(unsafe_from_address=Int(self.home.unsafe_ptr())), self.lw.unsafe_offset(lbd_sc(self.p, 0)), _HOME)
        return LbfgsMove(self.home[8] != Float32(0), self.home[9] != Float32(0), Float64(self.home[4 * parity]))


# ------------------------------------------------------------------ the objective
struct FullBatch(Movable):
    """The loss of every row and its gradient, over buffers taken once a fit: x [rows, D] and y [rows, O] the data, P the
    evaluated parameters (one block, as MLPStep asks: the iterate is copied into it), acts the layers' outputs; `w` the
    rows' weights and `total` their sum when `weighted`."""
    var rows: Int
    var loss_kind: Int
    var alpha: Float32
    var weighted: Bool
    var P: FP
    var y: FP
    var w: FP
    var total: FP
    var acts: List[FP]
    var seed: FP
    var rowloss: FP
    var l2: FP
    var l2parts: FP
    var rowparts: FP

    def __init__[E: Exec, S: MLPStep, //](
        out self, mut ex: E, mut step: S, net: MLPNet, x: FP, y: FP, rows: Int, loss_kind: Int, alpha: Float32,
        weights: Int,
    ) raises:
        var L = net.n_layers()
        self.rows = rows
        self.loss_kind = loss_kind
        self.alpha = alpha
        self.weighted = weights != 0
        self.P = ex.alloc(net.n_params() * S.WORDS)
        self.y = y
        self.w = dummy_ptr()
        self.total = dummy_ptr()
        self.acts = List[FP]()
        self.acts.append(x)
        for l in range(1, L + 1):  # driver-loop: over layers
            self.acts.append(ex.alloc(rows * net.sizes[l] * S.WORDS))
        self.seed = ex.alloc(rows * net.sizes[L] * S.WORDS)
        self.rowloss = ex.alloc(rows * S.WORDS)
        self.l2 = ex.alloc(L * S.WORDS)
        self.l2parts = ex.alloc(mlp_lb_l2_parts(net) * S.WORDS)
        self.rowparts = ex.alloc(mlp_lb_row_parts(rows) * S.WORDS)
        if self.weighted:
            self.w = load_reals(ex, step, FP(unsafe_from_address=weights), rows, False)
            self.total = ex.alloc(S.WORDS)
            _sum_column(ex, step, self.w, rows, self.rowparts, self.total)
            step.wide_weighted()

    def evaluate[E: Exec, S: MLPStep, //](
        mut self, mut ex: E, mut step: S, mut tape: Tape, net: MLPNet, theta: FP, gradient: FP, loss_at: FP,
    ) raises:
        """The loss at `theta` into the word `loss_at` and its gradient into `gradient`: a training batch of every row,
        without the optimizer. Enqueued; nothing is waited for."""
        var L = net.n_layers()
        var c = Args()
        c.p0 = theta
        c.p1 = self.P
        _launch[OP_COPY](ex, step, c, net.n_params())
        # (a weighted gradient takes its L2 term over the weights' sum, after the backward)
        var backward_alpha = Float32(0) if self.weighted else self.alpha
        var logits = step.train_forward(tape, ex, net, self.P, gradient, self.acts, self.rows, backward_alpha)
        step.train_link(ex, net, self.acts, self.rows)
        _loss_block_general(
            ex, step, net, self.P, self.acts[L], self.y, self.seed, self.rowparts, self.l2parts, self.l2, loss_at, 0,
            self.rows, self.loss_kind, ftz(identical_mul(Float32(0.5), self.alpha)), self.rowloss, self.weighted, self.w,
            self.total,
        )
        step.train_backward(tape, ex, net, logits, self.seed, self.P, gradient, self.acts, self.rows, backward_alpha)
        if self.weighted:
            _l2_over_sum(ex, step, net, self.P, gradient, self.total, self.alpha)


# ------------------------------------------------------------------ the fit
def _small_decrease(before: Float64, after: Float64) -> Bool:
    """SciPy's `ftol` stop of L-BFGS-B: (f - f') <= ftol max(|f|, |f'|, 1)."""
    return before - after <= LBFGS_FTOL * max(max(abs(before), abs(after)), 1.0)


def mlp_fit_lbfgs_step[E: Exec, S: MLPStep, //](
    mut ex: E, mut step: S, net: MLPNet, X: FP, Y: FP, rows: Int, Pio: FP, curve: FP, loss_kind: Int, max_iter: Int,
    max_fun: Int, alpha: Float32, tol: Float64, y_codes: Int, loop_words: Int, x_device: Bool, weights: Int,
) raises -> Int:
    """The fit from the parameters in `Pio`, which holds the fitted ones at the end; returns the iterations run (0: the
    start is already a minimum to within `tol`, or no step from it lowers the loss). curve[0 : n] is the loss after each
    iteration, and curve[0] the start's when none ran. X, Y, `y_codes`, `x_device`, `loop_words` and the words of a WIDE
    form's blocks: `mlp_fit_step`'s; `weights`: the address of `rows` float32 sample weights, or 0."""
    var p = net.n_params()
    var O = net.sizes[net.n_layers()]
    var x = load_reals(ex, step, X, rows * net.sizes[0], x_device)
    var y = load_target(ex, step, Y, rows, O, O, y_codes, False)
    var lw = ex.alloc(lbd_words(p) * S.WORDS)
    ex.upload(lw.unsafe_offset(lbd_th(p, 0) * S.WORDS), Pio, p * S.WORDS)
    var objective = FullBatch(ex, step, net, x, y, rows, loss_kind, alpha, weights)
    var tape = Tape()
    var machine = Lbfgs32(lw, p)
    comptime if not S.WIDE:
        machine.open(ex)
    ex.sync()  # the queued setup drained once before the clock, as the epoch loop's
    var loop_start = fit_loop_start()
    var tol32 = Float32(tol)
    var tries = 0
    var move = LbfgsMove(False, False, 0.0)
    while True:  # driver-loop: over reruns of a launch macOS cut (one turn anywhere else)
        objective.evaluate(
            ex, step, tape, net, lw.unsafe_offset(lbd_th(p, 0) * S.WORDS), lw.unsafe_offset(lbd_g(p, 0) * S.WORDS),
            lw.unsafe_offset(lbd_sc(p, 0) * S.WORDS),
        )
        comptime if S.WIDE:
            move = step.wide_lbfgs_start(ex, lw, p, lw.unsafe_offset(lbd_sc(p, 0) * S.WORDS), tol)
            break
        else:
            machine.start(ex, tol32)
            if machine.complete(ex, 1):
                move = machine.answer(ex, 0)
                break
            tries += 1
            if tries >= WITNESS_TRIES:
                machine.witness[0].fail()
    var loss = move.loss
    var stop = move.stop
    if objective.weighted and loss != loss:
        refuse_zero_sums(ex, step, objective.total, 1)
    var c = 0
    var n_iter = 0
    var evaluations = 1
    _store_loss[S.WIDE](curve, 0, loss)
    while not stop and n_iter < max_iter:  # driver-loop: over iterations
        var t = Float64(1.0)
        var accepted = False
        for _ in range(LBFGS_TRIALS):  # driver-loop: over the trials of one line search
            var o = 1 - c
            var loss_at = lw.unsafe_offset(lbd_sc(p, o) * S.WORDS)
            tries = 0
            while True:  # driver-loop: over reruns of a launch macOS cut (one turn anywhere else)
                comptime if S.WIDE:
                    step.wide_lbfgs_trial(ex, lw, p, c, t)
                else:
                    machine.trial(ex, c, Float32(t))
                objective.evaluate(
                    ex, step, tape, net, lw.unsafe_offset(lbd_th(p, o) * S.WORDS),
                    lw.unsafe_offset(lbd_g(p, o) * S.WORDS), loss_at,
                )
                comptime if S.WIDE:
                    move = step.wide_lbfgs_step(ex, lw, p, c, loss_at, t, tol)
                    break
                else:
                    machine.step(ex, c, Float32(t), tol32)
                    if machine.complete(ex, lbd_blocks(p) + 1):
                        move = machine.answer(ex, o)
                        break
                    tries += 1
                    if tries >= WITNESS_TRIES:
                        machine.witness[0].fail()
            evaluations += 1
            if move.accepted:
                accepted = True
                break
            t *= 0.5  # (a power of two: exact in either width)
        if not accepted:
            break
        c = 1 - c
        _store_loss[S.WIDE](curve, n_iter, move.loss)
        n_iter += 1
        stop = move.stop or evaluations > max_fun or _small_decrease(loss, move.loss)
        loss = move.loss
    # every unit ended on its wait: the loop's work is done
    fit_loop_publish(loop_words, fit_loop_stop(loop_start, n_iter))
    tape.release(ex)
    ex.download(Pio, lw.unsafe_offset(lbd_th(p, c) * S.WORDS), p * S.WORDS)
    _ = machine^  # the completion words and the words read home outlive the launches and copies that wrote them
    return n_iter


@always_inline
def _store_loss[WIDE: Bool](curve: FP, at: Int, loss: Float64):
    """curve[at] in the fit's word: a float32 fit's loss is a float32 widened, so the narrowing is exact."""
    comptime if WIDE:
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(curve))[unsafe_offset=at] = loss
    else:
        curve.unsafe_store(at, Float32(loss))
