# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""solver='lbfgs' OF THE MULTI-LAYER PERCEPTRON (lane w987, 2026-12-28): scikit-learn's `_fit_lbfgs`, the loss of every
row and its gradient minimised by limited-memory BFGS from the starting weights, in every form of the layer products
whose gradient can carry it (sequence/mlp_fit.mojo `MLPStep`; the refusal of the others: training/mlp_lbfgs_formats.mojo),
on the executor the fit was given: a GPU request runs its evaluations, its line search tests, its pair updates and its
two-loop recursion on the GPU.

THE MINIMISER is the library's one L-BFGS, x_linear/lbfgs.mojo: `lb_direction` (Nocedal and Wright, Numerical
Optimization, 2nd ed., Algorithm 7.4, ten pairs, the initial scaling s'y / y'y), `lb_accept` (backtracking from step 1 by
halves under Armijo's test, with the strong Wolfe curvature test inside float32's noise) and `lb_pair`. On a device they
run as x_linear/lbfgs_device.mojo's own kernels over that file's state layout (`lbd_*`: the state is double-buffered by
the iteration's parity c, a unit reads parity c and writes parity 1 - c); on the host the same functions run as a team of
one, the same words. A binary64 fit (operand_format='float64') keeps the state in binary64 words over the same layout and
runs the same steps in that word (sequence/mlp_lbfgs_d64.mojo). What is written here is the driver, because this objective
is launches of an `Exec` and not of a bare context, its evaluations are counted (`max_fun`), and it takes scikit-learn's
three stops. One unit, in either word, is
    trial       theta[1 - c] = theta[c] + t direction[c]                                        1 launch
    evaluation  the network's loss and gradient at theta[1 - c]                 (`FullBatch.evaluate`)
    judgement   accept?  then the pair and the next direction into parity 1 - c                 1 launch
and ONE wait: twelve words come home (the two parities' losses, accepted, stop). x_linear/lbfgs_device.mojo's own driver
reads its flags once a trial too, or once for eight first trials it queues; here a unit is a pass of every row through
every layer, so a unit queued past a rejected trial would cost more than the wait it saves.

THE FULL BATCH IN ROW BLOCKS. The activations, the layers' gradients and the loss block are held for one block of rows
and never for all: `lbfgs_row_block` rows, a power of two from the width of the network alone, so that the block's
buffers stay within the family's memory rule (autograd/data.mojo GATHER_EPOCH_MAX_BYTES, 1 GiB, a small part of every
supported device's memory). The rule is a constant and not the memory a device reports, because the blocks are the order
of the sums: the loss of the full batch is the blocks' losses by their row counts (the epoch loss's blocked fold), and
the gradient is the blocks' gradients added in ascending order, one fused multiply-add a block and a parameter
(sequence/mlp.mojo op_mlp_rows_add; binary64: a rounded product added): the same order on every vendor and on the host.
The L2 terms are the first block's. A batch of one block is evaluated in place, with neither sum.

THE STOPS, scikit-learn's options to SciPy's L-BFGS-B: the largest absolute gradient is at most `tol`; `max_iter`
iterations; after an iteration the evaluations exceed `max_fun`; a step lowered the loss by at most 2.220446049250313e-09
of max(|before|, |after|, 1) (SciPy's `ftol` default, which scikit-learn leaves); no trial of 40 halvings is accepted.

THE LOSS of the iterate is the full batch's: the data term of the family's loss block over all rows (weighted: over the
weights' sum) plus 0.5 alpha ||W||^2 over the same divisor, its gradient the training step's own backward. There is no
order of rows, no minibatch and no learning rate: `random_state` draws the starting weights only.

A reduced operand format's gradient is the straight-through one of its rounded products (sequence/operand_mlp_step.mojo);
the iterate, the direction and the pairs are float32. The loss it lowers is the rounded network's, a step function of the
weights beside the smooth intercepts, so the fit ends where no step along the direction lowers it: within one unit in the
last place of a rounded weight of the minimum along the outputs.

CARE: reached by solver='lbfgs' only (sequence/ops_impl.mojo, one compare a fit). An iteration: one evaluation for an
accepted first trial (the training batch's launches a row block, one copy of the parameters, and with more than one block
one launch a block and two for the sums), two launches of the minimiser, one wait, one read of twelve words. MEMORY: 6 +
20 vectors of the parameters, one row block's activations and gradients. State: none outside a call. Serial by nature:
the iterations, the trials of a line search and the row blocks (each fills the device)."""
# PROVENANCE: J. Nocedal, "Updating Quasi-Newton Matrices with Limited Storage", Mathematics of Computation 35, 1980, and
# J. Nocedal and S. J. Wright, "Numerical Optimization", 2nd ed., 2006, through this repository's x_linear/lbfgs.mojo; the
# objective, its options and the meaning of max_iter, max_fun and tol: scikit-learn 1.9.1 (BSD-3-Clause)
# sklearn/neural_network/_multilayer_perceptron.py `_fit_lbfgs`, `_backprop` and SciPy 1.18.1 (BSD-3-Clause)
# scipy/optimize/_lbfgsb_py.py `_minimize_lbfgsb` (the order of the stops), read for their behaviour. No library's code
# was copied; no MAX source or other MAX-licensed material was read.
from autograd.data import gather_epoch_fits
from autograd.tape import Tape
from checks.numerics import ftz, identical_div, identical_mul
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from sequence.exec_device import DeviceExec
from sequence.exec_trait import Exec
from sequence.fit_loop_words import fit_loop_publish
from sequence.mlp_fit import (
    HomeReals, MLPNet, MLPStep, load_reals, load_target, mlp_lb_l2_parts, mlp_lb_row_parts, refuse_zero_sums,
    ask_nonfinite, refuse_nonfinite, _l2_over_sum, _launch, _loss_block_general, _mlp_epoch_loss_block, _sum_column,
)
from sequence.ops import FP, Args, OP_COPY, OP_MLP_ROWS_ADD, OP_ONE_HOT, dummy_ptr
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
#: the most rows of one block: every operand format's exact sum over a batch's rows holds them (65,536 products for
#: 'int15', the least of the bounds: core/operand_kinds.mojo), so the bound never refuses a full batch
comptime LBFGS_ROW_BLOCK = 1 << 16


def lbfgs_row_block(net: MLPNet, words: Int) -> Int:
    """The rows of one block of the full batch (module note): the largest power of two up to LBFGS_ROW_BLOCK whose
    inputs, activations and layer gradients, `words` float32 words an element, stay within the memory rule. A function of
    the network and the form alone: the same on every vendor and on the host."""
    var width = 0
    for l in range(len(net.sizes)):  # driver-loop: over layers
        width += net.sizes[l]
    var rows = LBFGS_ROW_BLOCK
    while rows > 1 and not gather_epoch_fits(rows, 2 * width * words):
        rows //= 2
    return rows


@always_inline
def _lfp(p: FP) -> LFP:
    """An executor block's pointer with the minimiser's origin (the same type of word: no address is taken)."""
    return p.unsafe_origin_cast[MutAnyOrigin]()


# (the two that `Witness` takes a context `mut` for: the executor's own, by reference, as sequence/fit_team_impl.mojo hands
# it; no copy of it a unit)
@always_inline
def _marks_device(mut ex: DeviceExec, words: Int) raises -> Witness:
    return Witness(ex.ctx, words)


@always_inline
def _complete_device(mut ex: DeviceExec, mut marks: Witness, words: Int) raises -> Bool:
    return marks.ok(ex.ctx, words, "MLP solver='lbfgs' fit")


# ------------------------------------------------------------------ the float32 state's three steps
def _start_device(ex: DeviceExec, lw: FP, p: Int, tol: Float32, wf: LIP, nonce: Int32) raises:
    ex.ctx.enqueue_function[lbd_start_kernel](_lfp(lw), Int32(p), tol, wf, Int32(0), nonce, grid_dim=1, block_dim=LBD_TPB)  # small-launch(p: parameters): one block strides the P-vector recursion, sequential over the pairs


def _trial_device(ex: DeviceExec, lw: FP, p: Int, c: Int, t: Float32, wf: LIP, nonce: Int32) raises:
    ex.ctx.enqueue_function[lbd_trial_kernel](_lfp(lw), Int32(p), Int32(c), t, wf, Int32(0), nonce,
                                              grid_dim=lbd_blocks(p), block_dim=LBD_TPB)


def _step_device(ex: DeviceExec, lw: FP, p: Int, c: Int, t: Float32, tol: Float32, wf: LIP, nonce: Int32) raises:
    ex.ctx.enqueue_function[lbd_step_kernel[False]](_lfp(lw), Int32(p), Int32(c), t, tol, wf, Int32(lbd_blocks(p)), nonce,  # small-launch(p: parameters): one block strides the P-vector accept, pair and recursion, sequential over the pairs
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
    """`lbd_trial_kernel`'s statement for every entry, across the host's cores: theta[1 - c] = t direction[c] + theta[c]."""
    var dst_at = lbd_th(p, 1 - c)
    var from_at = lbd_th(p, c)
    var along = lbd_dr(p, c)
    var tasks = host_predict_task_count_work(p, p)
    var chunk = host_predict_chunk(p, tasks)
    def task(worker: Int) {imm lw, imm p, imm t, imm dst_at, imm from_at, imm along, imm chunk}:
        var w = _lfp(lw)
        for j in range(worker * chunk, min((worker + 1) * chunk, p)):
            st(w, dst_at + j, fmad(t, ld(w, along + j), ld(w, from_at + j)))
    host_parallelize(task, tasks)


def _step_host(lw: FP, p: Int, c: Int, t: Float32, tol: Float32):
    """`lbd_step_kernel`'s statements as a team of one, as every host fit of x_linear/lbfgs.mojo runs them: a team is
    threads that meet at barriers, which a host split has none of (an evaluation, across the cores, is the work). The
    pair count and the ring's head are small whole float32s: the host's words are read by the host only."""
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


@fieldwise_init
struct LbfgsMove(ImplicitlyCopyable, Movable):
    """What one unit answers the host: whether the trial was accepted, whether the fit ends at the accepted point (the
    gradient is within tol, or no descent direction is left), and the trial's loss (the start's for the first)."""
    var accepted: Bool
    var stop: Bool
    var loss: Float64


struct Minimizer(Movable):
    """The minimiser over the state `lw` (lbd_words(p) elements of the executor) in the form's word: float32 (this file)
    or the WIDE form's (`MLPStep.wide_lbfgs_*`). `marks`: one `Witness`, the Apple column's completion words
    (x_linear/witness.mojo), for a device executor, none on a host; `home`: the words read back a unit."""
    var p: Int
    var lw: FP
    var marks: List[Witness]
    var home: HomeReals

    def __init__(out self, lw: FP, p: Int):
        self.p = p
        self.lw = lw
        self.marks = List[Witness]()
        self.home = HomeReals(_HOME)

    def open[E: Exec](mut self, mut ex: E) raises:
        """The device's completion words, once a fit."""
        comptime if E.IS_DEVICE:
            self.marks.append(_marks_device(rebind[DeviceExec](ex), lbd_blocks(self.p) + 1))

    def start[E: Exec, S: MLPStep, //](mut self, mut ex: E, mut step: S, tol: Float64) raises:
        comptime if S.WIDE:
            step.wide_lbfgs_start(ex, self.lw, self.p, tol, self.marks)
        elif E.IS_DEVICE:
            var nonce = self.marks[0].begin()
            _start_device(rebind[DeviceExec](ex), self.lw, self.p, Float32(tol), self.marks[0].p(), nonce)
        else:
            _start_host(self.lw, self.p, Float32(tol))

    def trial[E: Exec, S: MLPStep, //](mut self, mut ex: E, mut step: S, c: Int, t: Float64) raises:
        comptime if S.WIDE:
            step.wide_lbfgs_trial(ex, self.lw, self.p, c, t, self.marks)
        elif E.IS_DEVICE:
            var nonce = self.marks[0].begin()
            _trial_device(rebind[DeviceExec](ex), self.lw, self.p, c, Float32(t), self.marks[0].p(), nonce)
        else:
            _trial_host(self.lw, self.p, c, Float32(t))

    def judge[E: Exec, S: MLPStep, //](mut self, mut ex: E, mut step: S, c: Int, t: Float64, tol: Float64) raises:
        comptime if S.WIDE:
            step.wide_lbfgs_step(ex, self.lw, self.p, c, t, tol, self.marks)
        elif E.IS_DEVICE:
            _step_device(rebind[DeviceExec](ex), self.lw, self.p, c, Float32(t), Float32(tol), self.marks[0].p(),
                         self.marks[0].nonce)
        else:
            _step_host(self.lw, self.p, c, Float32(t), Float32(tol))

    def complete[E: Exec](mut self, mut ex: E, words: Int) raises -> Bool:
        """Whether every launch of the unit ran to its end (always, off Apple)."""
        comptime if E.IS_DEVICE:
            return _complete_device(rebind[DeviceExec](ex), self.marks[0], words)
        else:
            return True

    def answer[E: Exec, S: MLPStep, //](mut self, mut ex: E, step: S, parity: Int) raises -> LbfgsMove:
        """One wait: the flags and the loss of `parity`."""
        self.home.read[S.WIDE](ex, self.lw.unsafe_offset(lbd_sc(self.p, 0) * S.WORDS))
        return LbfgsMove(self.home.values[8] != 0.0, self.home.values[9] != 0.0, self.home.values[4 * parity])


# ------------------------------------------------------------------ the objective
struct FullBatch(Movable):
    """The loss of every row and its gradient, `block` rows at a time (module note, THE FULL BATCH IN ROW BLOCKS), over
    buffers taken once a fit: x [rows, D] and y [rows, O] the data (or, `expand`, y the rows' class codes, a block's
    one-hot rows made in yb), P the evaluated parameters (one block, as MLPStep asks: the iterate is copied into it),
    acts the layers' outputs of a block; `w` the rows' weights and `total` their sum when `weighted`; with more than one
    block, `part` a block's gradient, `losses` the blocks' losses and `lossparts` their fold's partials."""
    var rows: Int
    var block: Int
    var blocks: Int
    var loss_kind: Int
    var alpha: Float32
    var weighted: Bool
    var expand: Bool
    var P: FP
    var x: FP
    var y: FP
    var yb: FP
    var w: FP
    var total: FP
    var acts: List[FP]
    var seed: FP
    var rowloss: FP
    var l2: FP
    var l2parts: FP
    var rowparts: FP
    var part: FP
    var losses: FP
    var lossparts: FP

    def __init__[E: Exec, S: MLPStep, //](
        out self, mut ex: E, mut step: S, net: MLPNet, x: FP, Y: FP, rows: Int, loss_kind: Int, alpha: Float32,
        y_codes: Int, weights: Optional[FP], most: Int, y_device: Bool = False,
    ) raises:
        """`most`: the rows of a full block (`lbfgs_row_block`)."""
        var L = net.n_layers()
        var O = net.sizes[L]
        var block = min(most, rows)
        var blocks = (rows + block - 1) // block
        var expand = y_codes == 1 and O > 1 and blocks > 1
        self.rows = rows
        self.block = block
        self.blocks = blocks
        self.loss_kind = loss_kind
        self.alpha = alpha
        self.weighted = Bool(weights)
        self.expand = expand
        self.x = x
        self.y = load_target(ex, step, Y, rows, O, 1 if expand else O, y_codes, expand, y_device)
        self.yb = dummy_ptr()
        if expand:
            self.yb = ex.alloc(block * O * S.WORDS)
        self.P = ex.alloc(net.n_params() * S.WORDS)
        self.w = dummy_ptr()
        self.total = dummy_ptr()
        self.acts = List[FP]()
        self.acts.append(x)
        for l in range(1, L + 1):  # driver-loop: over layers
            self.acts.append(ex.alloc(block * net.sizes[l] * S.WORDS))
        self.seed = ex.alloc(block * O * S.WORDS)
        self.rowloss = ex.alloc(block * S.WORDS)
        self.l2 = ex.alloc(L * S.WORDS)
        self.l2parts = ex.alloc(mlp_lb_l2_parts(net) * S.WORDS)
        # (the partials of a block's row losses, and of the weights' one sum over every row)
        self.rowparts = ex.alloc(mlp_lb_row_parts(rows) * S.WORDS)
        self.part = dummy_ptr()
        self.losses = dummy_ptr()
        self.lossparts = dummy_ptr()
        if blocks > 1:
            self.part = ex.alloc(net.n_params() * S.WORDS)
            self.losses = ex.alloc(blocks * S.WORDS)
            self.lossparts = ex.alloc(mlp_lb_row_parts(blocks) * S.WORDS)
        if weights:
            self.w = load_reals(ex, step, weights.value(), rows, False)
            self.total = ex.alloc(S.WORDS)
            _sum_column(ex, step, self.w, rows, self.rowparts, self.total)

    def evaluate[E: Exec, S: MLPStep, //](
        mut self, mut ex: E, mut step: S, mut tape: Tape, net: MLPNet, theta: FP, gradient: FP, loss_at: FP,
    ) raises:
        """The loss at `theta` into the word `loss_at` and its gradient into `gradient`: a training batch's launches a row
        block, without the optimizer. Enqueued; nothing is waited for."""
        var L = net.n_layers()
        var D = net.sizes[0]
        var O = net.sizes[L]
        # (a copy and not `theta` itself: theta and gradient are places in the one state buffer, and a launch of the backward
        # never binds one buffer to two slots, one written: autograd/ops.mojo, the note on its slots)
        var c = Args()
        c.p0 = theta
        c.p1 = self.P
        _launch[OP_COPY](ex, step, c, net.n_params())
        for b in range(self.blocks):  # driver-loop: over row blocks
            var off = b * self.block
            var B = min(self.block, self.rows - off)
            # the L2 terms are the first block's, over B rows here and over B / rows of them in the sums below; a
            # weighted gradient takes its own over the weights' sum, after the last block
            var alpha = self.alpha if b == 0 else Float32(0.0)
            var backward_alpha = Float32(0.0) if self.weighted else alpha
            step.wide_l2(b == 0, b == 0 and not self.weighted)
            self.acts[0] = self.x.unsafe_offset(off * D * S.WORDS)
            var target = self.y.unsafe_offset(off * O * S.WORDS)
            if self.expand:
                var h = Args()
                h.p0 = self.y.unsafe_offset(off * S.WORDS)
                h.p1 = self.yb
                h.i0 = O
                h.i1 = 2
                _launch[OP_ONE_HOT](ex, step, h, B * O)
                target = self.yb
            var into = gradient
            var losses = loss_at
            if self.blocks > 1:  # an if, never a pointer ternary
                into = self.part
                losses = self.losses
            var logits = step.train_forward(tape, ex, net, self.P, into, self.acts, B, backward_alpha)
            step.train_link(ex, net, self.acts, B)
            _loss_block_general(
                ex, step, net, self.P, self.acts[L], target, self.seed, self.rowparts, self.l2parts, self.l2, losses, b,
                B, self.loss_kind, ftz(identical_mul(Float32(0.5), alpha)), self.rowloss, self.weighted,
                self.w.unsafe_offset(off * S.WORDS), self.total, self.rows,
            )
            step.train_backward(tape, ex, net, logits, self.seed, self.P, into, self.acts, B, backward_alpha)
            if self.blocks > 1:
                var a = Args()
                a.p0 = gradient
                a.p1 = self.part
                a.i0 = 1 if b == 0 else 0
                a.i1 = B
                a.i2 = self.rows
                a.f0 = ftz(identical_div(Float32(B), Float32(self.rows)))
                _launch[OP_MLP_ROWS_ADD](ex, step, a, net.n_params())
                if b + 1 < self.blocks:
                    step.weights_unchanged()
        if self.blocks > 1:
            _mlp_epoch_loss_block(ex, step, self.losses, self.lossparts, loss_at, self.blocks, self.block, self.rows, 0)
        if self.weighted:
            _l2_over_sum(ex, step, net, self.P, gradient, self.total, self.alpha)


# ------------------------------------------------------------------ the fit
def _small_decrease(before: Float64, after: Float64) -> Bool:
    """SciPy's `ftol` stop of L-BFGS-B: (f - f') <= ftol max(|f|, |f'|, 1)."""
    return before - after <= LBFGS_FTOL * max(max(abs(before), abs(after)), 1.0)


def mlp_fit_lbfgs_step[E: Exec, S: MLPStep, //](
    mut ex: E, mut step: S, net: MLPNet, X: FP, Y: FP, rows: Int, Pio: FP, curve: FP, loss_kind: Int, max_iter: Int,
    max_fun: Int, alpha: Float32, tol: Float64, y_codes: Int, loop_words: Int, x_device: Bool,
    weights: Optional[FP] = None, y_device: Bool = False,
) raises -> Int:
    """The fit from the parameters in `Pio`, which holds the fitted ones at the end; returns the iterations run (0: the
    start is already a minimum to within `tol`, or no step from it lowers the loss). curve[0 : n] is the loss after each
    iteration, and curve[0] the start's when none ran. X, Y, `y_codes`, `x_device`, `loop_words`, `weights` and the words
    of a WIDE form's blocks: `mlp_fit_step`'s."""
    var p = net.n_params()
    var x = load_reals(ex, step, X, rows * net.sizes[0], x_device)
    var lw = ex.alloc(lbd_words(p) * S.WORDS)
    ex.upload(lw.unsafe_offset(lbd_th(p, 0) * S.WORDS), Pio, p * S.WORDS)
    var objective = FullBatch(
        ex, step, net, x, Y, rows, loss_kind, alpha, y_codes, weights, lbfgs_row_block(net, S.WORDS), y_device,
    )
    var tape = Tape()
    var machine = Minimizer(lw, p)
    machine.open(ex)
    ex.sync()  # the queued setup drained once before the clock, as the epoch loop's
    var loop_start = fit_loop_start()
    var tries = 0
    var move = LbfgsMove(False, False, 0.0)
    while True:  # driver-loop: over reruns of a launch macOS cut (one turn anywhere else)
        objective.evaluate(
            ex, step, tape, net, lw.unsafe_offset(lbd_th(p, 0) * S.WORDS), lw.unsafe_offset(lbd_g(p, 0) * S.WORDS),
            lw.unsafe_offset(lbd_sc(p, 0) * S.WORDS),
        )
        machine.start(ex, step, tol)
        if machine.complete(ex, 1):
            move = machine.answer(ex, step, 0)
            break
        tries += 1
        if tries >= WITNESS_TRIES:
            machine.marks[0].fail()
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
            tries = 0
            while True:  # driver-loop: over reruns of a launch macOS cut (one turn anywhere else)
                machine.trial(ex, step, c, t)
                objective.evaluate(
                    ex, step, tape, net, lw.unsafe_offset(lbd_th(p, o) * S.WORDS),
                    lw.unsafe_offset(lbd_g(p, o) * S.WORDS), lw.unsafe_offset(lbd_sc(p, o) * S.WORDS),
                )
                machine.judge(ex, step, c, t, tol)
                if machine.complete(ex, lbd_blocks(p) + 1):
                    move = machine.answer(ex, step, o)
                    break
                tries += 1
                if tries >= WITNESS_TRIES:
                    machine.marks[0].fail()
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
    var fitted = lw.unsafe_offset(lbd_th(p, c) * S.WORDS)
    var finite = HomeReals(1)
    ask_nonfinite(ex, step, fitted, p, finite)
    ex.download_async(Pio, fitted, p * S.WORDS)
    ex.sync()
    refuse_nonfinite[S.WIDE](finite)
    _ = machine^  # the completion words and the words read home outlive the launches and copies that wrote them
    return n_iter


@always_inline
def _store_loss[WIDE: Bool](curve: FP, at: Int, loss: Float64):
    """curve[at] in the fit's word: a float32 fit's loss is a float32 widened, so the narrowing is exact."""
    comptime if WIDE:
        curve.unsafe_bitcast[Float64]().unsafe_store(at, loss)
    else:
        curve.unsafe_store(at, Float32(loss))
