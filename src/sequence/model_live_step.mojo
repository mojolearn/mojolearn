# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BOUND OPTIMIZER'S STEP, ONE BODY FOR EVERY COLUMN (lane w605, 2026-12-22; sequence/module_params_words.mojo
THE STEP IN THE MODEL'S OWN LIBRARY).

A standalone optimizer constructed over Sequentials (`SGD(model.parameters())`, the C form `module=`) steps the models'
own storage. Its update runs here, in the model's library, on that storage where it lives: the training session's
device buffers on a GPU column (sequence/model_live_device.mojo), params_ itself on the CPU column
(sequence/model_live_host.mojo). The kernels are the compiled fit's own (autograd/model.mojo `_model_fit_state`'s
optimizer step, word for word):

  LIVE_FORM_OPT        sequence/ops.mojo op_opt: ONE launch per update range (one range for an optimizer without
                       parameter groups and with its tensors adjacent; a range per group's run of tensors otherwise:
                       autograd/nn_pgseq.mojo pgseq_step's runs), the host scalars f5, f6, f7 of the step given (the
                       optimizer computes them with sequence/recurrent.mojo opt_scalars, as opt_step does);
  LIVE_FORM_LAMB       sequence/lamb_core.mojo lamb_core over every tensor (7 launches at most), its table and
                       buffers the block's (made once);
  LIVE_FORM_ADAFACTOR  sequence/adafactor_update.mojo adafactor_update per tensor, its scratch the block's;
  the clip             clip_grad_norm_(max_norm) as the fit clips (autograd/nn_optim.mojo NnTrainLane.before_step:
                       OP_AGO_SUMSQ_PART, OP_AGO_NORM_ACC, OP_NNO_CLIP_APPLY; 3 launches);
  the GradScaler       autograd/amp_ops.mojo op_amp_unscale (the standalone scaler's own body, autograd/amp_scaler.mojo
                       `_unscale_words`, with its host 1 / scale), after one OP_FILL of the flag word;
  maximize             one OP_SCALE by -1 of the block's gradient (the update reads -g, torch's maximize; the caller's
                       gradient is never the negated one: the column module copies it into the block first).

A body takes typed pointers and words and has no allocation, transfer or lock in it (AGENTS.md "One body per
operation"); the column modules own the buffers, the transfers and the session. Every launch is the Exec's (`launch`
over Args whose pointer fields are the buffers' own addresses in this library: never an integer made a pointer inside
a kernel, never a buffer of another library; AGENTS.md part 6).

PACKED AND IN PLACE. One model whose tensors tile its params_ is stepped IN PLACE (LS_PACKED 0: P is the session's
buffer). Several models, or tensors with words between them (a block layer's running statistics), are PACKED: the
block holds the tensors end to end (`live_pack`: one OP_COPY launch per run of adjacent tensors, model by model), the
update runs over the packed words, and `live_pack` copies them back. The packed order is the optimizer's registry
order (training/module_live_params.mojo), so the block's state words are its state_dict's.
"""
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OP_OPT, OP_COPY, OP_FILL, OP_SCALE
from sequence.lamb_core import lamb_core
from sequence.adafactor_update import adafactor_update
from autograd.optim import OP_AGO_SUMSQ_PART, OP_AGO_NORM_ACC
from autograd.nn_optim_ops import OP_NNO_CLIP_APPLY
from autograd.amp_ops import OP_AMP_UNSCALE, AMP_CELL_FOUND
from sequence.module_params_words import (
    LIVE_FORM_OPT, LIVE_FORM_LAMB, LIVE_FORM_ADAFACTOR, LS_PHASE, LS_KEY, LS_FORM, LS_MODELS, LS_N, LS_PACKED,
    LS_GRAD, LS_CLIP, LS_SCALED, LS_WRITE_BACK, LS_NEGATE, LS_RANGES, LS_RUNS, LS_TENSORS, LS_SLOTS, LS_T,
    LS_LAMB_FLAGS, LS_STATES, LS_HEAD, LS_MODEL_WORDS, LS_RUN_WORDS, LS_RANGE_WORDS, LS_TENSOR_WORDS, LS_STATE_WORDS,
    LS_M_PARAMS,
    LF_MAX_NORM, LF_INV_SCALE, LF_FORM, LF_RANGE, LF_RANGE_WORDS,
)

comptime _I64W = MutPointer[Int64, MutUntrackedOrigin]
comptime _F64W = MutPointer[Float64, MutUntrackedOrigin]


struct LiveRequest(ImplicitlyCopyable, Movable):
    """The step request's words, read in place (the optimizer's kept lists; nothing is copied). Its sections follow
    the head in the order of sequence/module_params_words.mojo: the models, the runs, the ranges, the tensors, the
    state entries."""
    var ints: Int
    var n_ints: Int
    var floats: Int
    var n_floats: Int

    def __init__(out self, ints: Int, n_ints: Int, floats: Int, n_floats: Int) raises:
        if ints == 0 or n_ints < LS_HEAD:
            raise Error("RuntimeError: mojolearn core: a bound optimizer's step request holds " + String(n_ints)
                + " words, fewer than its head's " + String(LS_HEAD))
        self.ints = ints
        self.n_ints = n_ints
        self.floats = floats
        self.n_floats = n_floats
        var need = (LS_HEAD + self.models() * LS_MODEL_WORDS + self.runs() * LS_RUN_WORDS
                    + self.ranges() * LS_RANGE_WORDS + self.tensors() * LS_TENSOR_WORDS
                    + self.states() * LS_STATE_WORDS)
        if need > n_ints:
            raise Error("RuntimeError: mojolearn core: a bound optimizer's step request names " + String(need)
                + " words and holds " + String(n_ints))
        if self.form() == LIVE_FORM_OPT and LF_RANGE + LF_RANGE_WORDS * self.ranges() > n_floats:
            raise Error("RuntimeError: mojolearn core: a bound optimizer's step request has too few scalars")

    @always_inline
    def word(self, k: Int) -> Int:
        return Int(_I64W(unsafe_from_address=self.ints)[k])

    @always_inline
    def real(self, k: Int) -> Float64:
        if k >= self.n_floats:
            return 0.0
        return _F64W(unsafe_from_address=self.floats)[k]

    def phase(self) -> Int:
        return self.word(LS_PHASE)

    def key(self) -> Int:
        return self.word(LS_KEY)

    def form(self) -> Int:
        return self.word(LS_FORM)

    def models(self) -> Int:
        return self.word(LS_MODELS)

    def n(self) -> Int:
        return self.word(LS_N)

    def packed(self) -> Bool:
        return self.word(LS_PACKED) != 0

    def grad(self) -> Int:
        return self.word(LS_GRAD)

    def clip(self) -> Bool:
        return self.word(LS_CLIP) != 0

    def scaled(self) -> Bool:
        return self.word(LS_SCALED) != 0

    def write_back(self) -> Bool:
        return self.word(LS_WRITE_BACK) != 0

    def negate(self) -> Bool:
        return self.word(LS_NEGATE) != 0

    def ranges(self) -> Int:
        return self.word(LS_RANGES)

    def runs(self) -> Int:
        return self.word(LS_RUNS)

    def tensors(self) -> Int:
        return self.word(LS_TENSORS)

    def slots(self) -> Int:
        return self.word(LS_SLOTS)

    def t(self) -> Int:
        return self.word(LS_T)

    def lamb_flags(self) -> Int:
        return self.word(LS_LAMB_FLAGS)

    def states(self) -> Int:
        return self.word(LS_STATES)

    def model(self, m: Int, k: Int) -> Int:
        """Word k (LS_M_*) of model m."""
        return self.word(LS_HEAD + m * LS_MODEL_WORDS + k)

    def set_model(self, m: Int, k: Int, value: Int):
        """Word k of model m written (the device column writes each model's session buffer address into its
        LS_M_PARAMS word: the request is the optimizer's scratch, refilled every call, so no list is built here)."""
        _I64W(unsafe_from_address=self.ints)[LS_HEAD + m * LS_MODEL_WORDS + k] = Int64(value)

    def run(self, q: Int, k: Int) -> Int:
        """Word k of packing run q: [model, offset in its params_, offset in the block, floats]."""
        return self.word(LS_HEAD + self.models() * LS_MODEL_WORDS + q * LS_RUN_WORDS + k)

    def range_word(self, r: Int, k: Int) -> Int:
        """Word k of update range r: [lo, hi, op_opt kind, flags, op_opt's step word]."""
        return self.word(LS_HEAD + self.models() * LS_MODEL_WORDS + self.runs() * LS_RUN_WORDS
                         + r * LS_RANGE_WORDS + k)

    def tensor(self, j: Int, k: Int) -> Int:
        """Word k of tensor j: [block offset, rows, cols]."""
        return self.word(LS_HEAD + self.models() * LS_MODEL_WORDS + self.runs() * LS_RUN_WORDS
                         + self.ranges() * LS_RANGE_WORDS + j * LS_TENSOR_WORDS + k)

    def state(self, e: Int, k: Int) -> Int:
        """Word k of state entry e: [slot, block offset, floats, host address]."""
        return self.word(LS_HEAD + self.models() * LS_MODEL_WORDS + self.runs() * LS_RUN_WORDS
                         + self.ranges() * LS_RANGE_WORDS + self.tensors() * LS_TENSOR_WORDS + e * LS_STATE_WORDS
                         + k)

    def range_real(self, r: Int, k: Int) -> Float32:
        """Scalar k of update range r: lr, f1, f2, eps, weight_decay, f5, f6, f7."""
        return Float32(self.real(LF_RANGE + r * LF_RANGE_WORDS + k))

    def max_norm(self) -> Float32:
        return Float32(self.real(LF_MAX_NORM))

    def inv_scale(self) -> Float32:
        return Float32(self.real(LF_INV_SCALE))

    def form_real(self, k: Int) -> Float64:
        return self.real(LF_FORM + k)


struct LiveBufs(ImplicitlyCopyable, Movable):
    """The block's buffers as addresses of this column (sequence/model_live_device.mojo / _host.mojo own them): the
    stepped parameters (the session's or the packed words), the gradient the update reads, the three state slots,
    the clip's partials and cell, the GradScaler's cell, LAMB's table and scratch, Adafactor's scratch. An address a
    form does not use is the parameters' (never read: op_opt's unused slots, as opt_step_impl hands them)."""
    var P: Int
    var G: Int
    var S1: Int
    var S2: Int
    var S3: Int
    var parts: Int
    var nparts: Int
    var block: Int
    var cell: Int
    var amp: Int
    var lamb_U: Int
    var lamb_tab: Int
    var lamb_a: Int
    var lamb_b: Int
    var lamb_nrm: Int
    var lamb_ratio: Int
    var lamb_scal: Int
    var lamb_nb: Int
    var af_U: Int
    var af_scales: Int
    var af_parts: Int

    def __init__(out self):
        self.P = 0
        self.G = 0
        self.S1 = 0
        self.S2 = 0
        self.S3 = 0
        self.parts = 0
        self.nparts = 0
        self.block = 1
        self.cell = 0
        self.amp = 0
        self.lamb_U = 0
        self.lamb_tab = 0
        self.lamb_a = 0
        self.lamb_b = 0
        self.lamb_nrm = 0
        self.lamb_ratio = 0
        self.lamb_scal = 0
        self.lamb_nb = 0
        self.af_U = 0
        self.af_scales = 0
        self.af_parts = 0


@always_inline
def _fp(address: Int) -> FP:
    return FP(unsafe_from_address=address)


def live_copy[E: Exec](mut ex: E, dst: Int, src: Int, n: Int) raises:
    """n words from src to dst on this column (autograd/model.mojo `_copy`'s launch: OP_COPY, p0 the source)."""
    if n <= 0:
        return
    var a = Args()
    a.p0 = _fp(src)
    a.p1 = _fp(dst)
    ex.launch[OP_COPY](a, n)


def live_pack[E: Exec](mut ex: E, req: LiveRequest, packed: Int, into_block: Bool) raises:
    """The runs of every model between its storage (its LS_M_PARAMS word: the session's buffer, written there by
    the device column, or params_) and the packed words at `packed`: into the block before the update
    (`into_block`), back after it. One OP_COPY a run."""
    for q in range(req.runs()):  # driver-loop: over the runs of adjacent tensors (one a model when they tile it)
        var m = req.run(q, 0)
        var at_model = req.model(m, LS_M_PARAMS) + 4 * req.run(q, 1)
        var at_block = packed + 4 * req.run(q, 2)
        var count = req.run(q, 3)
        if into_block:
            live_copy(ex, at_block, at_model, count)
        else:
            live_copy(ex, at_model, at_block, count)


def live_unscale[E: Exec](mut ex: E, G: Int, n: Int, amp: Int, inv: Float32, clear: Bool) raises:
    """GradScaler's unscale_ of the gradient at G (in place): with `clear` the flag word of the cell at `amp` cleared
    first (the first of several models' gradients: the flag is the OR over them, as the host scaler's over its
    tensors), then op_amp_unscale with the host's 1 / scale (i1 1), the standalone scaler's own body
    (autograd/amp_scaler.mojo `_unscale_words`). The flag is read by the column module (one word)."""
    if clear:
        var f = Args()
        f.p0 = _fp(amp + 4 * AMP_CELL_FOUND)
        f.f0 = Float32(0.0)
        ex.launch[OP_FILL](f, 1)
    var a = Args()
    a.p0 = _fp(G)
    a.p1 = _fp(amp)
    a.f0 = inv
    a.i1 = 1
    ex.launch[OP_AMP_UNSCALE](a, n)


def live_clip[E: Exec](mut ex: E, b: LiveBufs, n: Int, max_norm: Float32) raises:
    """clip_grad_norm_(max_norm) of the gradient at b.G in place, as the compiled fit clips (autograd/nn_optim.mojo
    NnTrainLane.before_step, bit 0): the sum-of-squares partials, the norm and coefficient into b.cell [total_norm,
    coef], the scale. Three launches; the cell is read by the column module (two words) for total_norm_."""
    var p = Args()
    p.p0 = _fp(b.G)
    p.p1 = _fp(b.parts)
    p.i0 = n
    p.i1 = b.block
    ex.launch[OP_AGO_SUMSQ_PART](p, b.nparts)
    var q = Args()
    q.p0 = _fp(b.parts)
    q.p1 = _fp(b.cell)
    q.i0 = b.nparts
    q.i1 = 3  # the vector's one tensor is the step's first and last
    q.f0 = max_norm
    ex.launch[OP_AGO_NORM_ACC](q, 1)
    var c = Args()
    c.p0 = _fp(b.G)
    c.p1 = _fp(b.cell)
    c.i0 = 1
    c.f0 = Float32(0.0)
    ex.launch[OP_NNO_CLIP_APPLY](c, n)


def live_negate[E: Exec](mut ex: E, G: Int, n: Int) raises:
    """maximize: the block's gradient negated in place (a product by -1 is exact: the sign bit)."""
    var a = Args()
    a.p0 = _fp(G)
    a.f0 = Float32(-1.0)
    ex.launch[OP_SCALE](a, n)


def live_update[E: Exec](mut ex: E, req: LiveRequest, b: LiveBufs) raises:
    """The optimizer's update of the parameters at b.P from the gradient at b.G and the state slots, by the form
    (module note). The compiled fit's kernels on the same values in the same order: op_opt's Args field for field as
    sequence/recurrent.mojo opt_step builds them (the scalars given), lamb_core's and adafactor_update's arguments as
    autograd/model.mojo passes them."""
    var form = req.form()
    if form == LIVE_FORM_OPT:
        for r in range(req.ranges()):  # driver-loop: over the update ranges (one, or a run of a group's tensors)
            var lo = req.range_word(r, 0)
            var hi = req.range_word(r, 1)
            if hi <= lo:
                continue
            var a = Args()
            a.p0 = _fp(b.P + 4 * lo)
            a.p1 = _fp(b.G + 4 * lo)
            a.p2 = _fp((b.S1 if b.S1 != 0 else b.P) + 4 * lo)
            a.p3 = _fp((b.S2 if b.S2 != 0 else b.P) + 4 * lo)
            a.p4 = _fp((b.S3 if b.S3 != 0 else b.P) + 4 * lo)
            a.i0 = req.range_word(r, 2)
            a.i1 = req.range_word(r, 4)
            a.i2 = req.range_word(r, 3)
            a.f0 = req.range_real(r, 0)
            a.f1 = req.range_real(r, 1)
            a.f2 = req.range_real(r, 2)
            a.f3 = req.range_real(r, 3)
            a.f4 = req.range_real(r, 4)
            a.f5 = req.range_real(r, 5)
            a.f6 = req.range_real(r, 6)
            a.f7 = req.range_real(r, 7)
            ex.launch[OP_OPT](a, hi - lo)
        return
    if form == LIVE_FORM_LAMB:
        lamb_core(ex, _fp(b.P), _fp(b.G), _fp(b.S1), _fp(b.S2), _fp(b.lamb_U), _fp(b.lamb_tab), _fp(b.lamb_a),
                  _fp(b.lamb_b), _fp(b.lamb_nrm), _fp(b.lamb_ratio), _fp(b.lamb_scal), req.n(), req.tensors(),
                  b.lamb_nb, req.lamb_flags(), Float32(req.form_real(0)), Float32(req.form_real(1)),
                  Float32(req.form_real(2)), Float32(req.form_real(3)), Float32(req.form_real(4)),
                  Float32(req.form_real(5)), Float32(req.form_real(6)), Float32(req.form_real(7)))
        return
    if form == LIVE_FORM_ADAFACTOR:
        # the state words: tensor j's row slot (or a vector's variance) at S1 + its row offset, its column slot at
        # S2 + its column offset; both offsets are the running sums of the rows and the columns (the column module's
        # layout, the optimizer's state entries the same)
        var row_at = 0
        var col_at = 0
        for j in range(req.tensors()):  # driver-loop: over the parameter tensors on the executor
            var off = req.tensor(j, 0)
            var rows = req.tensor(j, 1)
            var cols = req.tensor(j, 2)
            adafactor_update(ex, _fp(b.P + 4 * off), _fp(b.G + 4 * off), _fp(b.S1 + 4 * row_at),
                             _fp(b.S2 + 4 * col_at) if cols > 0 else _fp(b.S1 + 4 * row_at), rows, cols, req.t(),
                             req.form_real(0), req.form_real(1), req.form_real(2), req.form_real(3),
                             req.form_real(4), req.form_real(5), _fp(b.af_U), _fp(b.af_scales), _fp(b.af_parts),
                             req.negate())
            row_at += rows
            col_at += cols
        return
    raise Error("RuntimeError: mojolearn core: unknown bound optimizer form " + String(form))


def live_adafactor_rows_cols(req: LiveRequest) -> Tuple[Int, Int, Int]:
    """(the rows' total, the columns' total, the largest tensor) of an Adafactor request: S1 and S2's sizes and the
    scratch's (once, when the block is made)."""
    var rows = 0
    var cols = 0
    var largest = 1
    for j in range(req.tensors()):  # driver-loop: over the parameter tensors (block creation, once)
        var r = req.tensor(j, 1)
        var c = req.tensor(j, 2)
        rows += r
        cols += c
        largest = max(largest, r * c if c > 0 else r)
    return (rows, cols, largest)
