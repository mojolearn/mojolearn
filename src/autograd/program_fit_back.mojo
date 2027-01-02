# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TRANSPOSE OF A FIT: the gradient of a number in the weights Program.fit leaves, taken back through every step of the optimizer to
the weights it began with, to the other tensors its loss reads, to the rows of its arrays and to its rate (lane w1446, 2027-01-01; the
design: ~/mojolearn-evidence/w1446/design.md; asked by lane S7a for neuralops.network_fit and pino_fit, whose calls are
autograd/network_fit.mojo `network_fit_call[.., True]` and autograd/pino_fit.mojo `pino_fit_call[.., True]`).

WHAT IS TRANSPOSED IS WHAT THE FIT RAN. The steps are run by Program.fit's own loop, in its instance that keeps
(autograd/program_runtime.mojo `train_program_kept`; autograd/program_fit_keep.mojo `FitKeep`): before a step's update, each trained
tensor's weights w, the loss's gradient g and the optimizer's moments m, v, and the step's count t, its rate, its epoch and its batch's rows.
No training loop is written here; the draws and the order of the batches are the fit's (an epoch's order is a function of the seed and
the epoch).

ONE STEP OF ADAM OR ADAMW BACKWARD (sequence/opt_torch_body.mojo `torch_adam_step`, seams O1 to O14; lam, mu, nu: the gradients in the
step's w', m', v'):
    s = sqrt(v'),  dn = s / rt + eps,  q = m' / dn,  qb = -step lam                 (step = rate / (1 - b1^t), rt = sqrt(1 - b2^t))
    M = mu + qb / dn,   V = nu - (qb q / dn) / (rt 2 s) where s > 0 (where s = 0, g and m' are 0: the root has no part)
    gam = c1 M + 2 c2 g V                                                           (the gradient in g; c = 1 - beta)
    mu <- b1 M,  nu <- b2 V,  lam <- decay lam + wd gam + H gam                      (decay, wd: the decoupled and the coupled decay)
    every other tensor the loss reads, and the batch's rows: += the gradient in it of <dL/dw, gam>
    the rate: += -sum(lam q) / (1 - b1^t)                                            (AdamW: - wd sum(lam w) too)
The formulas are the session's elementwise operations on each tensor as one row: no kernel of this file's, so the same words on every
column. H gam and the gradients beside it are ONE run of a derived program a step (autograd/program_derive.mojo `program_second` of the
loss with its parameters made inputs): no derivative rule is written here. A loss outside the reverse pass's language (a call of the
library, a tensor of three axes) takes the same form in pulls, which refuse by its name an operation without a recorded rule.

MEMORY, stated. T the trained numbers: a kept step is 16 T bytes, a mark (w, m, v at an epoch's start) 12 T. Every step is kept where
core/session_room.mojo says the device holds them (steps x 16 T bytes). Else CHECKPOINTS: a mark every k epochs, k the most epochs whose
steps fit and at most ceil(sqrt(epochs)); one forward pass takes the marks, then a segment at a time, last first, is run again kept and
transposed: (epochs / k) x 12 T + k x batches x 16 T bytes. A fit of one batch an epoch is so checkpointed every k steps. Where one
epoch's steps do not fit, the call is refused in words that state the bytes. THE ANSWER DOES NOT DEPEND ON k: a segment run again is the
fit's own steps, the same words (the condition core/device_room.mojo sets for asking the device).

REFUSED IN WORDS: an optimizer other than Adam and AdamW (the step's transpose is written for the one family its two callers use; a
formula no call reaches has no test), parameter groups, a gradient clip, a program that draws, an input or a parameter of integer words.

CARE (loops): over a fit's steps, last first: a step is one gather a program input, about sixteen elementwise launches a trained
tensor, one run of the derived program, three copies a trained tensor, one reset of the session's handles; an epoch: one order, and for a
shuffled epoch whose rows' gradient is asked one scatter (`nn_segment`, with its one read-back). Nothing here is reached by a fit that
is not transposed. State: none. Unsafe memory operations: the addresses of this file's own buffers (4 bytes a float32), as the fit's."""
from autograd.ce_classes_body import slo_codes_ids
from autograd.data import gather_rows, permutation
from autograd.nn_cbw import _split_nodes
from autograd.nn_scatter import SEGMENT_SUM, nn_segment
from autograd.ops_api import OPS_ADD, OPS_COMPARE, OPS_DIV, OPS_MUL, OPS_SCALE, OPS_SQRT, OPS_SUM, OpsSession
from autograd.program import OpsProgram, PROGRAM_IN_IDS
from autograd.program_derive import program_second
from autograd.program_fit_keep import FitKeep
from autograd.program_pull import pull_lifted
from autograd.program_random import program_node_random
from autograd.program_runtime import train_program_control, train_program_kept
from autograd.rankn import ShapeN
from checks.numerics import identical_div
from core.cast_in import CastIn
from core.session_room import session_room
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OP_COPY, OP_FILL, OP_SEQ_IOTA, OPT_ADAM, OPT_ADAMW
from sequence.opt_torch_body import torch_adam_scalars


# ---------------------------------------------------------------- what a caller hands over
struct FitRound(Movable):
    """One call of Program.fit, as `train_program_control` takes it with device arrays: the loss's program (its one output), the arrays
    and their shapes, the optimizer, the trained tensors, the epochs, the batch, whether the rows are shuffled, the seed."""
    var pid: Int
    var srcs: List[CastIn]
    var shapes: List[ShapeN]
    var optimizer: Int
    var parameters: List[Int]
    var epochs: Int
    var batch: Int
    var shuffle: Bool
    var seed: UInt64

    def __init__(
        out self, pid: Int, var srcs: List[CastIn], var shapes: List[ShapeN], optimizer: Int, var parameters: List[Int], epochs: Int,
        batch: Int, shuffle: Bool, seed: UInt64,
    ):
        self.pid = pid
        self.srcs = srcs^
        self.shapes = shapes^
        self.optimizer = optimizer
        self.parameters = parameters^
        self.epochs = epochs
        self.batch = batch
        self.shuffle = shuffle
        self.seed = seed


struct FitState(Movable):
    """A mark: tensors' weights and two moments (one buffer: every w, then every m, then every v, the tensors in the order they were
    handed), and the optimizer's host numbers."""
    var words: Int
    var total: Int
    var epoch: Int
    var t: List[Int]
    var pw1: List[Float32]
    var pw2: List[Float32]
    var mu_prod: List[Float32]

    def __init__(out self):
        self.words = 0
        self.total = 0
        self.epoch = 0
        self.t = List[Int]()
        self.pw1 = List[Float32]()
        self.pw2 = List[Float32]()
        self.mu_prod = List[Float32]()


struct FitAdjoint(Movable):
    """The gradients a transpose carries, each a tensor of the session's own, ONE ROW of its tensor's numbers.
      handles, lam   every weight of the model, and the gradient in it: before `fit_transposed`, in its values after the round; after,
                     in its values before the round (a weight the round does not train keeps its gradient)
      mu, nu         the gradients in its two moments (0: none yet; made at the first round that trains it)
      others, bars   tensors the loss reads and no round trains, and the gradient in each, added to
      rate           the gradient in the rate, one number, added to (0: not asked)"""
    var handles: List[Int]
    var lam: List[Int]
    var mu: List[Int]
    var nu: List[Int]
    var others: List[Int]
    var bars: List[Int]
    var rate: Int

    def __init__(out self):
        self.handles = List[Int]()
        self.lam = List[Int]()
        self.mu = List[Int]()
        self.nu = List[Int]()
        self.others = List[Int]()
        self.bars = List[Int]()
        self.rate = 0


def fit_row_zero[E: Exec & Movable & Deinitable](mut s: OpsSession[E], n: Int) raises -> Int:
    """A row of n zeros, a tensor of the session's own."""
    return s.own_words(s.ex.alloc(max(n, 1)), ShapeN.matrix(1, max(n, 1)), False)


def fit_row_of[E: Exec & Movable & Deinitable](mut s: OpsSession[E], src: FP, n: Int) raises -> Int:
    """A row with a copy of the n executor words at `src`, a tensor of the session's own."""
    var buf = s.ex.alloc(max(n, 1))
    var c = Args()
    c.p0 = src
    c.p1 = buf
    s.ex.launch[OP_COPY](c, n)
    return s.own_words(buf, ShapeN.matrix(1, max(n, 1)), False)


def _copy[E: Exec](mut ex: E, src: FP, dst: FP, n: Int) raises:
    var c = Args()
    c.p0 = src
    c.p1 = dst
    ex.launch[OP_COPY](c, n)


def _words(address: Int, word: Int) -> FP:
    return FP(unsafe_from_address=address + 4 * word)


def fit_mark[E: Exec & Movable & Deinitable](mut s: OpsSession[E], optimizer: Int, handles: List[Int]) raises -> FitState:
    """The weights, the moments and the optimizer's host numbers of `handles` as they are now (a tensor the optimizer has not stepped
    gets its state here, zeros at step 0, as its first step would make it)."""
    var oi = s._opt_index(optimizer)
    var made = FitState()
    for i in range(len(handles)):  # driver-loop: over the tensors
        made.total += s.shape_nd(handles[i]).count()
    made.words = Int(s.ex.alloc(max(1, 3 * made.total)))
    made.epoch = s.opts[oi].epoch
    var at = 0
    for i in range(len(handles)):  # driver-loop: over the tensors (three copies each)
        var n = s.shape_nd(handles[i]).count()
        var si = s._state_of(oi, handles[i], n)
        _copy(s.ex, FP(unsafe_from_address=s.owned[s._slot(handles[i])]), _words(made.words, at), n)
        _copy(s.ex, s.opt_states[si].s1, _words(made.words, made.total + at), n)
        _copy(s.ex, s.opt_states[si].s2, _words(made.words, 2 * made.total + at), n)
        made.t.append(s.opt_states[si].t)
        made.pw1.append(s.opt_states[si].pw1)
        made.pw2.append(s.opt_states[si].pw2)
        made.mu_prod.append(s.opt_states[si].mu_prod)
        at += n
    return made^


def fit_restore[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], optimizer: Int, handles: List[Int], state: FitState,
) raises:
    """`handles` (the list `fit_mark` was given) back at the mark: their weights, moments and the optimizer's host numbers."""
    var oi = s._opt_index(optimizer)
    s.opts[oi].epoch = state.epoch
    var at = 0
    for i in range(len(handles)):  # driver-loop: over the tensors (three copies each)
        var n = s.shape_nd(handles[i]).count()
        var si = s._state_of(oi, handles[i], n)
        _copy(s.ex, _words(state.words, at), FP(unsafe_from_address=s.owned[s._slot(handles[i])]), n)
        _copy(s.ex, _words(state.words, state.total + at), s.opt_states[si].s1, n)
        _copy(s.ex, _words(state.words, 2 * state.total + at), s.opt_states[si].s2, n)
        s.opt_states[si].t = state.t[i]
        s.opt_states[si].pw1 = state.pw1[i]
        s.opt_states[si].pw2 = state.pw2[i]
        s.opt_states[si].mu_prod = state.mu_prod[i]
        at += n


def fit_state_free[E: Exec & Movable & Deinitable](mut s: OpsSession[E], mut state: FitState) raises:
    if state.words != 0:
        s.ex.free(FP(unsafe_from_address=state.words))
    state.words = 0


# ---------------------------------------------------------------- the derived program of a step
struct _Held(Movable):
    """A derived program and each node's words split once; `rows`: the batch's rows it was derived for."""
    var program: OpsProgram
    var ints: List[List[Int]]
    var fs: List[List[Float32]]
    var rows: Int

    def __init__(out self, var program: OpsProgram, rows: Int):
        var ints = List[List[Int]]()
        var fs = List[List[Float32]]()
        _split_nodes(program, ints, fs)
        self.program = program^
        self.ints = ints^
        self.fs = fs^
        self.rows = rows

    def run[E: Exec & Movable & Deinitable](
        self, mut s: OpsSession[E], feeds: List[Int], mut made: List[Int], mut hs: List[Int],
    ) raises:
        """The program's nodes as the session's own operations on `feeds` (no log: nothing is captured from them); `made`: a handle a
        node."""
        made.clear()
        for k in range(self.program.n_nodes()):  # driver-loop: over the derived program's operations
            hs.clear()
            for j in range(self.program.a_at[k], self.program.a_at[k + 1]):  # small-loop(a node's operands)
                var at = self.program.args[j]
                hs.append(self.program.params[-at - 1] if at < 0 else (
                    feeds[at] if at < self.program.n_in else made[at - self.program.n_in]))
            made.append(s.run_op(self.program.code[k], hs, self.ints[k], self.fs[k]))

    def answer(self, feeds: List[Int], made: List[Int], o: Int) -> Int:
        """Output o of the run."""
        var at = self.program.outs[o]
        return self.program.params[-at - 1] if at < 0 else (feeds[at] if at < self.program.n_in else made[at - self.program.n_in])


def _derived(lifted: OpsProgram, batch_inputs: Int, rows: Int, asked: List[Int], firsts: List[Int], what: String) raises -> _Held:
    """The second-order form of the lifted loss for a batch of `rows` rows (module note)."""
    var sized = lifted.copy()
    var shapes = lifted.in_shapes.copy()
    for k in range(batch_inputs):  # small-loop(the program's arrays)
        var one = shapes[k]
        one.d[0] = rows
        shapes[k] = one
    sized.in_shapes = shapes^
    try:
        return _Held(program_second(sized, asked, firsts, what), rows)
    except:
        # (an operation the reverse pass has no rule for in nodes: differentiated when it runs, which names what it refuses)
        return _Held(program_second(sized, asked, firsts, what, True), rows)


# ---------------------------------------------------------------- elementwise, without the log
def _e1[E: Exec & Movable & Deinitable](mut s: OpsSession[E], code: Int, a: Int) raises -> Int:
    var hs: List[Int] = [a]
    return s.run_op(code, hs, List[Int](), List[Float32]())


def _e2[E: Exec & Movable & Deinitable](mut s: OpsSession[E], code: Int, a: Int, b: Int) raises -> Int:
    var hs: List[Int] = [a, b]
    return s.run_op(code, hs, List[Int](), List[Float32]())


def _es[E: Exec & Movable & Deinitable](mut s: OpsSession[E], a: Int, f: Float32) raises -> Int:
    var hs: List[Int] = [a]
    var fs: List[Float32] = [f]
    return s.run_op(OPS_SCALE, hs, List[Int](), fs)


def _total[E: Exec & Movable & Deinitable](mut s: OpsSession[E], a: Int) raises -> Int:
    """The sum of every number of a, one number."""
    var hs: List[Int] = [a]
    var every: List[Int] = [-1]
    return s.run_op(OPS_SUM, hs, every, List[Float32]())


def _row[E: Exec & Movable & Deinitable](mut s: OpsSession[E], words: FP, n: Int) raises -> Int:
    """The n words at `words` as a row, a handle until the next reset."""
    return s._leaf(words, ShapeN.matrix(1, n))


def _as[E: Exec & Movable & Deinitable](mut s: OpsSession[E], h: Int, shape: ShapeN) raises -> Int:
    """The words of tensor h read in another shape of the same count, a handle until the next reset."""
    var t = s.tensor(h)
    return s._leaf(s.tape.value_of(s.ex, t), shape)


def _into[E: Exec & Movable & Deinitable](mut s: OpsSession[E], h: Int, owned: Int, n: Int) raises:
    """The n words of tensor h into the session's own tensor `owned`, in place (queued behind what computes h)."""
    var t = s.tensor(h)
    _copy(s.ex, s.tape.value_of(s.ex, t), FP(unsafe_from_address=s.owned[s._slot(owned)]), n)


def _const_row[E: Exec & Movable & Deinitable](mut s: OpsSession[E], shape: ShapeN, value: Float32) raises -> Int:
    """A tensor of the session's own of `shape`, every word `value`."""
    var n = max(shape.count(), 1)
    var buf = s.ex.alloc(n)
    var a = Args()
    a.p0 = buf
    a.f0 = value
    s.ex.launch[OP_FILL](a, n)
    return s.own_words(buf, shape, False)


# ---------------------------------------------------------------- the transpose
struct _Scratch(Movable):
    """The buffers of one `fit_transposed`: the epoch's order, a batch an array, an epoch's rows of an asked array, the moments after
    a segment's last step; and the session's own constants."""
    var raw: List[Int]
    var order: Int
    var batches: List[Int]
    var epochs: List[Int]
    var end: Int
    var eps: Int
    var zero: Int
    var one: Int
    var seed: Int

    def __init__(out self):
        self.raw = List[Int]()
        self.order = 0
        self.batches = List[Int]()
        self.epochs = List[Int]()
        self.end = 0
        self.eps = 0
        self.zero = 0
        self.one = 0
        self.seed = 0

    def take[E: Exec](mut self, mut ex: E, n: Int) raises -> Int:
        var address = Int(ex.alloc(max(n, 1)))
        self.raw.append(address)
        return address

    def drop[E: Exec & Movable & Deinitable](mut self, mut s: OpsSession[E]) raises:
        for k in range(len(self.raw)):  # driver-loop: over this call's buffers
            s.ex.free(FP(unsafe_from_address=self.raw[k]))
        self.raw.clear()
        var owned: List[Int] = [self.eps, self.zero, self.one, self.seed]
        for k in range(len(owned)):  # small-loop(the four constants)
            if owned[k] != 0:
                s.free(owned[k])
        self.eps = 0
        self.zero = 0
        self.one = 0
        self.seed = 0


def fit_transposed[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], fitted: FitRound, mut adj: FitAdjoint, inputs_bar: List[Int], what: String,
) raises:
    """The transpose of the round (module note). BEFORE: the session's weights and optimizer are those the round begins at (the call
    runs the round's steps itself), and `adj` holds the gradients in the round's last weights. AFTER: `adj.lam` holds those in its
    first weights, `adj.mu` / `adj.nu` those in the moments it began with, `adj.bars`, `adj.rate` and `inputs_bar` have the round's
    part added. The weights and the optimizer are left where the last kept run ended (the round's end, or with checkpoints the first
    segment's): a caller that reads them again restores a mark of its own. Every computed tensor of the session is dropped
    (Session.reset, a step): the caller holds its own tensors alone across this call. `inputs_bar`: for each array of the round a row
    of the session's own for the gradient in all its numbers, or 0 where it is not asked."""
    var oi = s._opt_index(fitted.optimizer)
    var cfg = s.opts[oi].cfg
    if cfg.kind != OPT_ADAM and cfg.kind != OPT_ADAMW:
        raise Error("ValueError: " + what + ": the gradient of a fit is taken through the steps of Adam and AdamW; this optimizer's "
                    + "step has no transpose here")
    if cfg.clip > Float32(0.0) or cfg.clip_global or cfg.clip_value > Float32(0.0):
        raise Error("ValueError: " + what + ": the gradient of a fit is taken through steps without a gradient clip")
    var p = s.program(fitted.pid)
    var n_in = p.n_in
    if len(p.outs) != 1 or p.out_shapes[0].count() != 1 or len(fitted.srcs) != n_in or n_in < 1:
        raise Error("ValueError: " + what + ": the gradient of a fit is taken where the program answers its loss, one number, and "
                    + "every input is an array of the fit")
    for k in range(p.n_nodes()):  # driver-loop: over the program's operations, once a transposed round
        if program_node_random(p.code[k]):
            raise Error("ValueError: " + what + ": the gradient of a fit is taken where the program draws nothing (node "
                        + String(k) + " draws)")
    for k in range(n_in):  # small-loop(the program's arrays)
        if p.in_kinds[k] == PROGRAM_IN_IDS:
            raise Error("TypeError: " + what + ": input " + String(k) + " holds integer ids; the gradient of a fit is taken "
                        + "where its arrays hold numbers")
    var n = fitted.shapes[0].d[0]
    var bs = min(n, fitted.batch)
    var n_batches = (n + bs - 1) // bs
    # the trained tensors in the program's order; the other asked tensors the program reads
    var sizes = List[Int](length=len(p.params), fill=0)
    var trained = List[Int]()      # program parameters
    var carried = List[Int]()      # each one's place in `adj.handles`
    var ordered = List[Int]()      # each one's handle
    var total = 0
    for j in range(len(p.params)):  # driver-loop: over the program's parameters, once a transposed round
        if s.int_words[s._slot(p.params[j])]:
            raise Error("TypeError: " + what + ": the program reads a tensor of integer words (parameter " + String(j)
                        + "); the gradient of a fit is taken where its tensors hold numbers")
        if not (p.params[j] in fitted.parameters):
            continue
        var place = -1
        for a in range(len(adj.handles)):  # small-loop(the model's weights)
            if adj.handles[a] == p.params[j]:
                place = a
        if place < 0:
            raise Error("RuntimeError: " + what + ": a trained tensor has no gradient to carry (a defect of the fit's transpose, "
                        + "not of the call)")
        sizes[j] = p.param_shapes[j].count()
        total += sizes[j]
        trained.append(j)
        carried.append(place)
        ordered.append(p.params[j])
    if total == 0:
        return
    var unfit = List[Int]()        # program parameters among `adj.others` (not named `read`: a reserved word, AGENTS.md part 6)
    var read_bar = List[Int]()     # each one's accumulator
    for o in range(len(adj.others)):  # small-loop(the other asked tensors)
        for j in range(len(p.params)):  # small-loop(the program's parameters)
            if p.params[j] == adj.others[o] and sizes[j] == 0:
                unfit.append(j)
                read_bar.append(adj.bars[o])
    var arrays = List[Int]()       # the arrays whose rows' gradient is asked
    for k in range(min(n_in, len(inputs_bar))):  # small-loop(the program's arrays)
        if inputs_bar[k] != 0:
            arrays.append(k)
    # the loss with its parameters made inputs, and what a step asks of it
    var lifted = pull_lifted(p)
    var firsts = List[Int]()
    var asked = List[Int]()
    for x in range(len(trained)):  # small-loop(the trained tensors)
        firsts.append(n_in + trained[x])
        asked.append(n_in + trained[x])
    for x in range(len(unfit)):  # small-loop(the other asked tensors)
        asked.append(n_in + unfit[x])
    for x in range(len(arrays)):  # small-loop(the asked arrays)
        asked.append(arrays[x])
    var held = List[_Held]()
    # memory (module note)
    var steps = fitted.epochs * n_batches
    var fit_steps = session_room(steps, 16 * total)
    var k_epochs = fitted.epochs
    if fit_steps < steps:
        if fit_steps < n_batches:
            raise Error("MemoryError: " + what + ": the gradient of a fit keeps 16 bytes a trained number for every step of one "
                        + "epoch at least: " + String(n_batches) + " steps of " + String(total) + " numbers are "
                        + String(16 * total * n_batches) + " bytes, more than the device has free; a larger batch_size takes "
                        + "fewer steps an epoch")
        var root = 1
        while root * root < fitted.epochs:  # driver-loop: to the square root of the epochs, host integers, once a transposed round
            root += 1
        k_epochs = max(1, min(fit_steps // n_batches, root))
    var segments = (fitted.epochs + k_epochs - 1) // k_epochs
    if segments > 1 and session_room(segments, 12 * total) < segments:
        raise Error("MemoryError: " + what + ": the gradient of a fit keeps a checkpoint of 12 bytes a trained number every "
                    + String(k_epochs) + " epochs: " + String(segments) + " of " + String(total) + " numbers are "
                    + String(12 * total * segments) + " bytes, more than the device has free; fewer epochs, or a larger batch_size")
    var widths = List[Int]()
    for k in range(n_in):  # small-loop(the program's arrays)
        if fitted.shapes[k].ndim < 2 or fitted.shapes[k].d[0] != n or not fitted.srcs[k].is_f32_c():
            raise Error("ValueError: " + what + ": the arrays of a fit whose gradient is taken are float32 of one count of rows, "
                        + "two axes or more")
        widths.append(fitted.shapes[k].count() // n)
    var scratch = _Scratch()
    var keep = FitKeep()
    var marks = List[FitState]()
    var curve = List[Float32](length=fitted.epochs, fill=Float32(0))
    var curve_at = FP(unsafe_from_address=Int(curve.unsafe_ptr()))
    try:
        scratch.order = scratch.take(s.ex, n)
        for k in range(n_in):  # small-loop(the program's arrays)
            var batch_words = scratch.take(s.ex, bs * widths[k])  # (a local first: `take` and the append both change `scratch`)
            scratch.batches.append(batch_words)
        for x in range(len(arrays)):  # small-loop(the asked arrays)
            var epoch_words = scratch.take(s.ex, n * widths[arrays[x]])
            scratch.epochs.append(epoch_words)
        scratch.end = scratch.take(s.ex, 2 * total)
        scratch.eps = _const_row(s, ShapeN.matrix(1, 1), cfg.eps)
        scratch.zero = _const_row(s, ShapeN.matrix(1, 1), Float32(0.0))
        scratch.one = _const_row(s, ShapeN.matrix(1, 1), Float32(1.0))
        scratch.seed = _const_row(s, p.out_shapes[0], Float32(1.0))
        for x in range(len(trained)):  # small-loop(the trained tensors: the moments' gradients begin at 0)
            if adj.mu[carried[x]] == 0:
                adj.mu[carried[x]] = fit_row_zero(s, sizes[trained[x]])
                adj.nu[carried[x]] = fit_row_zero(s, sizes[trained[x]])
        keep.open(s.ex, sizes.copy(), k_epochs * n_batches)
        if segments == 1:
            _ = train_program_kept(s, fitted.pid, fitted.srcs, fitted.shapes, fitted.optimizer, fitted.parameters, fitted.epochs,
                                   fitted.batch, fitted.shuffle, fitted.seed, curve_at, keep, True)
            _end_of(s, oi, ordered, sizes, trained, total, scratch.end)
            _steps_back(s, fitted, p, lifted, held, keep, adj, inputs_bar, scratch, cfg.kind == OPT_ADAMW, sizes, trained, carried,
                        unfit, read_bar, arrays, asked, firsts, widths, total, what)
        else:
            for seg in range(segments):  # driver-loop: over the segments, forward (a mark each)
                marks.append(fit_mark(s, fitted.optimizer, ordered))
                _ = train_program_control(
                    s, fitted.pid, fitted.srcs, fitted.shapes, CastIn.f32_c(0, 1, 1), 0, Float32(1), fitted.optimizer, fitted.parameters,
                    min(k_epochs, fitted.epochs - seg * k_epochs), fitted.batch, fitted.shuffle, fitted.seed, curve_at, 0, 0,
                    device_srcs=True)
            for back in range(segments):  # driver-loop: over the segments, last first
                var at_seg = segments - 1 - back
                if back == 0:
                    _end_of(s, oi, ordered, sizes, trained, total, scratch.end)
                else:
                    # (the moments after this segment's last step are those the next segment began with)
                    _copy(s.ex, _words(marks[at_seg + 1].words, total), FP(unsafe_from_address=scratch.end), 2 * total)
                fit_restore(s, fitted.optimizer, ordered, marks[at_seg])
                keep.clear()
                _ = train_program_kept(s, fitted.pid, fitted.srcs, fitted.shapes, fitted.optimizer, fitted.parameters,
                                       min(k_epochs, fitted.epochs - at_seg * k_epochs), fitted.batch, fitted.shuffle, fitted.seed,
                                       curve_at, keep, True)
                _steps_back(s, fitted, p, lifted, held, keep, adj, inputs_bar, scratch, cfg.kind == OPT_ADAMW, sizes, trained,
                            carried, unfit, read_bar, arrays, asked, firsts, widths, total, what)
    finally:
        _ = len(curve)  # (alive to the fits' copies into it)
        try:
            s.ex.sync()  # (once a transposed round: nothing queued reads a buffer that is given back below)
        except:
            pass  # a failure above is the one the caller sees
        keep.close(s.ex)
        for k in range(len(marks)):  # driver-loop: over the segments' marks
            fit_state_free(s, marks[k])
        scratch.drop(s)
        s.reset()


def _end_of[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], oi: Int, ordered: List[Int], sizes: List[Int], trained: List[Int], total: Int, end: Int,
) raises:
    """The trained tensors' moments as they are now, every m and then every v, at `end`."""
    var at = 0
    for x in range(len(trained)):  # small-loop(the trained tensors: two copies each)
        var n = sizes[trained[x]]
        var si = s._state_of(oi, ordered[x], n)
        _copy(s.ex, s.opt_states[si].s1, _words(end, at), n)
        _copy(s.ex, s.opt_states[si].s2, _words(end, total + at), n)
        at += n


def _rows_home[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], fitted: FitRound, inputs_bar: List[Int], scratch: _Scratch, arrays: List[Int], widths: List[Int],
) raises:
    """An epoch's gradients in the asked arrays' rows, which lie in the epoch's order, added to each array's gradient at the rows' own
    places: the session's scatter of rows (`nn_segment`, a sum) by the order as ids for a shuffled epoch, the rows as they lie for
    an epoch in order."""
    if len(arrays) == 0:
        return
    var n = fitted.shapes[0].d[0]
    var ids = FP(unsafe_from_address=scratch.order)
    if fitted.shuffle:
        ids = slo_codes_ids(s.tape, s.ex, FP(unsafe_from_address=scratch.order), n)
    for x in range(len(arrays)):  # small-loop(the asked arrays)
        var array = arrays[x]
        var count = n * widths[array]
        var home = 0
        if fitted.shuffle:
            var lying = s._leaf(FP(unsafe_from_address=scratch.epochs[x]), fitted.shapes[array])
            var lying_t = s.tensor(lying)
            var placed = nn_segment(s.tape, s.ex, lying_t, ids, n, n, SEGMENT_SUM)
            home = _as(s, s._add(placed, 0, False, 0), ShapeN.matrix(1, count))
        else:
            home = _row(s, FP(unsafe_from_address=scratch.epochs[x]), count)
        _into(s, _e2(s, OPS_ADD, inputs_bar[array], home), inputs_bar[array], count)
    s.reset()


def _steps_back[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], fitted: FitRound, p: OpsProgram, lifted: OpsProgram, mut held: List[_Held], keep: FitKeep,
    mut adj: FitAdjoint, inputs_bar: List[Int], scratch: _Scratch, adamw: Bool, sizes: List[Int], trained: List[Int],
    carried: List[Int], unfit: List[Int], read_bar: List[Int], arrays: List[Int], asked: List[Int], firsts: List[Int],
    widths: List[Int], total: Int, what: String,
) raises:
    """The kept steps backward, last first (module note: ONE STEP OF ADAM OR ADAMW BACKWARD). `scratch.end`: the moments after the
    last kept step."""
    var oi = s._opt_index(fitted.optimizer)
    var cfg = s.opts[oi].cfg
    var n_in = p.n_in
    var n = fitted.shapes[0].d[0]
    var b1 = cfg.beta1
    var b2 = cfg.beta2
    var c1 = Float32(1.0) - b1
    var c2 = Float32(1.0) - b2
    var wd = cfg.weight_decay
    var order = FP(unsafe_from_address=scratch.order)
    var epoch = -1
    var feeds = List[Int]()
    var made = List[Int]()
    var hs = List[Int]()
    var gammas = List[Int]()
    var ms = List[Int]()
    var vs = List[Int]()
    var qs = List[Int]()
    for back in range(keep.steps()):  # driver-loop: over the kept steps, last first
        var step = keep.steps() - 1 - back
        var rows = keep.rows[step]
        if keep.epoch[step] != epoch:
            if epoch >= 0:
                _rows_home(s, fitted, inputs_bar, scratch, arrays, widths)
            epoch = keep.epoch[step]
            if fitted.shuffle:
                permutation(s.ex, fitted.seed, epoch, n, order)
            else:
                var iota = Args()
                iota.p0 = order
                s.ex.launch[OP_SEQ_IOTA](iota, n)
        # the derived program of a batch of this many rows (one, or two where an epoch's last batch is short)
        var which = -1
        for k in range(len(held)):  # small-loop(the derived programs: one or two)
            if held[k].rows == rows:
                which = k
        if which < 0:
            held.append(_derived(lifted, n_in, rows, asked, firsts, what))
            which = len(held) - 1
        feeds.clear()
        for k in range(n_in):  # small-loop(the program's arrays: the batch's rows, gathered as the step gathered them)
            var batch_at = FP(unsafe_from_address=scratch.batches[k])
            gather_rows(s.ex, FP(unsafe_from_address=fitted.srcs[k].addr), order, keep.start[step], rows, widths[k], batch_at)
            var shape = fitted.shapes[k]
            shape.d[0] = rows
            feeds.append(s._leaf(batch_at, shape))
        var scalars = torch_adam_scalars(keep.rate[step], b1, b2, keep.t[step])
        var step_size = scalars[4]
        var rt_inverse = identical_div(Float32(1.0), scalars[5])
        var decay = Float32(1.0)
        if adamw and wd != Float32(0.0):
            decay = Float32(1.0) - keep.rate[step] * wd
        gammas.clear()
        ms.clear()
        vs.clear()
        qs.clear()
        for j in range(len(p.params)):  # driver-loop: over the program's parameters: the step's own weights where it trains one
            if sizes[j] == 0:
                feeds.append(p.params[j])
            else:
                feeds.append(s._leaf(keep.at(step, 0, j), p.param_shapes[j]))
        feeds.append(scratch.seed)
        for x in range(len(trained)):  # driver-loop: over the trained tensors: the step's transpose up to the gradient in g
            var tj = trained[x]
            var words = sizes[tj]
            var m_after = _words(scratch.end, keep.offsets[tj])
            var v_after = _words(scratch.end, total + keep.offsets[tj])
            if step + 1 < keep.steps():
                m_after = keep.at(step + 1, 2, tj)
                v_after = keep.at(step + 1, 3, tj)
            var root = _e1(s, OPS_SQRT, _row(s, v_after, words))
            var dn = _e2(s, OPS_ADD, _es(s, root, rt_inverse), scratch.eps)
            var q = _e2(s, OPS_DIV, _row(s, m_after, words), dn)
            var qb = _es(s, adj.lam[carried[x]], -step_size)
            var m_bar = _e2(s, OPS_ADD, adj.mu[carried[x]], _e2(s, OPS_DIV, qb, dn))
            var pair: List[Int] = [root, scratch.zero]
            var above: List[Int] = [1]
            var positive = s.run_op(OPS_COMPARE, pair, above, List[Float32]())
            # (root where it is above 0, 1 where it is 0: the quotient below is multiplied by 0 there)
            var safe = _e2(s, OPS_ADD, _e2(s, OPS_ADD, root, _es(s, positive, Float32(-1.0))), scratch.one)
            var s_bar = _es(s, _e2(s, OPS_DIV, _e2(s, OPS_MUL, qb, q), dn), -rt_inverse)
            var v_bar = _e2(s, OPS_ADD, adj.nu[carried[x]],
                            _e2(s, OPS_MUL, positive, _es(s, _e2(s, OPS_DIV, s_bar, safe), Float32(0.5))))
            var g = _row(s, keep.at(step, 1, tj), words)
            if not adamw and wd != Float32(0.0):
                g = _e2(s, OPS_ADD, g, _es(s, _row(s, keep.at(step, 0, tj), words), wd))
            var gamma = _e2(s, OPS_ADD, _es(s, m_bar, c1), _es(s, _e2(s, OPS_MUL, g, v_bar), Float32(2.0) * c2))
            gammas.append(gamma)
            ms.append(m_bar)
            vs.append(v_bar)
            qs.append(q)
            feeds.append(_as(s, gamma, p.param_shapes[tj]))
        held[which].run(s, feeds, made, hs)
        if adj.rate != 0:
            # the rate's part, with the gradients in the step's w' (before they are written over below)
            var summed = 0
            for x in range(len(trained)):  # small-loop(the trained tensors)
                var term = _total(s, _e2(s, OPS_MUL, adj.lam[carried[x]], qs[x]))
                summed = term if summed == 0 else _e2(s, OPS_ADD, summed, term)
            var part = _es(s, summed, -identical_div(Float32(1.0), scalars[2]))
            if adamw and wd != Float32(0.0):
                for x in range(len(trained)):  # small-loop(the trained tensors: the decoupled decay reads the rate too)
                    var before = _row(s, keep.at(step, 0, trained[x]), sizes[trained[x]])
                    part = _e2(s, OPS_ADD, part, _es(s, _total(s, _e2(s, OPS_MUL, adj.lam[carried[x]], before)), -wd))
            _into(s, _e2(s, OPS_ADD, adj.rate, part), adj.rate, 1)
        for x in range(len(trained)):  # driver-loop: over the trained tensors: what the step hands on
            var size = sizes[trained[x]]
            var carries = adj.lam[carried[x]]
            var through = _as(s, held[which].answer(feeds, made, x), ShapeN.matrix(1, size))
            var on = _e2(s, OPS_ADD, carries if decay == Float32(1.0) else _es(s, carries, decay), through)
            if not adamw and wd != Float32(0.0):
                on = _e2(s, OPS_ADD, on, _es(s, gammas[x], wd))
            _into(s, on, carries, size)
            _into(s, _es(s, ms[x], b1), adj.mu[carried[x]], size)
            _into(s, _es(s, vs[x], b2), adj.nu[carried[x]], size)
        for x in range(len(unfit)):  # small-loop(the other asked tensors)
            var held_words = p.param_shapes[unfit[x]].count()
            var more = _as(s, held[which].answer(feeds, made, len(trained) + x), ShapeN.matrix(1, held_words))
            _into(s, _e2(s, OPS_ADD, read_bar[x], more), read_bar[x], held_words)
        for x in range(len(arrays)):  # small-loop(the asked arrays: the batch's rows where they lie in the epoch's order)
            var array = arrays[x]
            var rows_t = s.tensor(held[which].answer(feeds, made, len(trained) + len(unfit) + x))
            _copy(s.ex, s.tape.value_of(s.ex, rows_t), _words(scratch.epochs[x], keep.start[step] * widths[array]),
                  rows * widths[array])
        s.reset()
    if epoch >= 0:
        _rows_home(s, fitted, inputs_bar, scratch, arrays, widths)
