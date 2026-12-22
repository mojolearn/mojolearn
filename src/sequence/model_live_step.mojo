# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BOUND OPTIMIZER'S STEP, ONE BODY FOR EVERY COLUMN (lane w605, 2026-12-22; sequence/module_params_words.mojo
THE STEP IN THE MODEL'S OWN LIBRARY).

A standalone optimizer constructed over Sequentials (`SGD(model.parameters())`, the C form `module=`) steps the models'
own storage. Its update runs here, in the model's library, on that storage where it lives: the training session's
device buffers on a GPU column (sequence/model_live_device.mojo), params_ itself on the CPU column
(sequence/model_live_host.mojo). The kernels are the compiled fit's own (autograd/model.mojo `_model_fit_state`'s
optimizer step, word for word):

  LIVE_FORM_OPT        sequence/ops.mojo op_opt (RAdam and Adadelta: autograd/nn_optim_ops.mojo op_nno_radam /
                       op_nno_adadelta, the fit's nn_opt2_step launch): ONE launch per update range (one range for an
                       optimizer without parameter groups; a range per group otherwise, SGD's split where its momentum
                       buffers start), the host scalars f5, f6, f7 of the step given (the optimizer computes them
                       with sequence/recurrent.mojo opt_scalars, as opt_step does);
  LIVE_FORM_LAMB       sequence/lamb_core.mojo lamb_core over each range's (parameter group's) tensors (7 launches at
                       most a group), its tables and buffers the block's (made once);
  LIVE_FORM_ADAFACTOR  sequence/adafactor_update.mojo adafactor_update per tensor of each range, its scratch the
                       block's;
  the clip             clip_grad_norm_(max_norm) as the fit clips (autograd/nn_optim.mojo NnTrainLane.before_step:
                       OP_AGO_SUMSQ_PART, OP_AGO_NORM_ACC, OP_NNO_CLIP_APPLY; 3 launches);
  the GradScaler       autograd/amp_ops.mojo op_amp_unscale (the standalone scaler's own body, autograd/amp_scaler.mojo
                       `_unscale_words`, with its host 1 / scale), after one OP_FILL of the flag word;
  maximize             a range's own (torch's `maximize` is a group's option): the kernel's compile-time variant negates
                       the gradient in the register (OP_OPT_NEG, OP_NNO_OPT2_NEG; Adafactor's reversed relative step),
                       so no gradient, the caller's or the kept one, is ever written by it. (Was one OP_SCALE by -1 of
                       the block's gradient, and a copy of a caller's: a kept gradient stepped twice was negated twice.)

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
from sequence.ops import FP, Args, OP_OPT, OP_OPT_NEG, OP_COPY, OP_FILL
from sequence.lamb_core import lamb_core, lamb_table
from sequence.adafactor_update import adafactor_update
from autograd.optim import OP_AGO_SUMSQ_PART, OP_AGO_NORM_ACC
from autograd.nn_optim_ops import OP_NNO_CLIP_APPLY, OP_NNO_RADAM, OP_NNO_ADADELTA, OP_NNO_OPT2_NEG
from autograd.nn_optim import NN_OPT_RADAM, NN_OPT_ADADELTA  # lane w703: the two kinds nn_optim_ops.mojo steps
from autograd.amp_ops import OP_AMP_UNSCALE, AMP_CELL_FOUND
from sequence.module_params_words import (
    LIVE_FORM_OPT, LIVE_FORM_LAMB, LIVE_FORM_ADAFACTOR, LS_PHASE, LS_KEY, LS_FORM, LS_MODELS, LS_N, LS_PACKED,
    LS_GRAD, LS_CLIP, LS_SCALED, LS_WRITE_BACK, LS_RANGES, LS_RUNS, LS_TENSORS, LS_SLOTS, LS_STATES, LS_HEAD,
    LS_MODEL_WORDS, LS_RUN_WORDS, LS_RANGE_WORDS, LS_TENSOR_WORDS, LS_STATE_WORDS, LS_M_PARAMS,
    LS_R_LO, LS_R_HI, LS_R_KIND, LS_R_FLAGS, LS_R_STEP, LS_R_NEGATE, LS_R_FIRST, LS_R_COUNT,
    LF_MAX_NORM, LF_INV_SCALE, LF_RANGE, LF_RANGE_WORDS,
)

comptime _I64W = MutPointer[Int64, MutUntrackedOrigin]
comptime _F64W = MutPointer[Float64, MutUntrackedOrigin]
comptime _INTW = MutPointer[Int, MutUntrackedOrigin]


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
        if LF_RANGE + LF_RANGE_WORDS * self.ranges() > n_floats:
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

    def ranges(self) -> Int:
        return self.word(LS_RANGES)

    def runs(self) -> Int:
        return self.word(LS_RUNS)

    def tensors(self) -> Int:
        return self.word(LS_TENSORS)

    def slots(self) -> Int:
        return self.word(LS_SLOTS)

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
        """Word k (LS_R_*) of update range r."""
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
        """Scalar k of update range r (LF_RANGE's eight, by the form), as the kernel's float32."""
        return Float32(self.range_float64(r, k))

    def range_float64(self, r: Int, k: Int) -> Float64:
        """Scalar k of update range r as given (Adafactor's host scalars are float64)."""
        return self.real(LF_RANGE + r * LF_RANGE_WORDS + k)

    def max_norm(self) -> Float32:
        return Float32(self.real(LF_MAX_NORM))

    def inv_scale(self) -> Float32:
        return Float32(self.real(LF_INV_SCALE))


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
    var lamb_at: Int  # the host address of the ranges' [table offset, block count] pairs (Int; `live_lamb_tables`)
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
        self.lamb_at = 0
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


def live_update[E: Exec](mut ex: E, req: LiveRequest, b: LiveBufs) raises:
    """The optimizer's update of the parameters at b.P from the gradient at b.G and the state slots: every update
    range (a parameter group, one without groups) by the form (module note), each with its own words and scalars. The
    compiled fit's kernels on the same values in the same order; nothing here reads a device word or allocates."""
    var form = req.form()
    var state_at = (0, 0)  # Adafactor: the running sums of the rows and the columns (its state's layout)
    for r in range(req.ranges()):  # driver-loop: over the update ranges (one, or one a parameter group)
        if form == LIVE_FORM_OPT:
            _update_opt(ex, req, b, r)
        elif form == LIVE_FORM_LAMB:
            _update_lamb(ex, req, b, r)
        elif form == LIVE_FORM_ADAFACTOR:
            state_at = _update_adafactor(ex, req, b, r, state_at[0], state_at[1])
        else:
            raise Error("RuntimeError: mojolearn core: unknown bound optimizer form " + String(form))


def _update_opt[E: Exec](mut ex: E, req: LiveRequest, b: LiveBufs, r: Int) raises:
    """Range r of LIVE_FORM_OPT: one launch, its Args field for field as sequence/recurrent.mojo opt_step (and
    autograd/nn_optim.mojo nn_opt2_step for RAdam and Adadelta) builds them, the scalars given; the kernel and its
    maximize variant chosen once here, never inside a kernel."""
    var lo = req.range_word(r, LS_R_LO)
    var hi = req.range_word(r, LS_R_HI)
    if hi <= lo:
        return
    var kind = req.range_word(r, LS_R_KIND)
    var a = Args()
    a.p0 = _fp(b.P + 4 * lo)
    a.p1 = _fp(b.G + 4 * lo)
    a.p2 = _fp((b.S1 if b.S1 != 0 else b.P) + 4 * lo)
    a.p3 = _fp((b.S2 if b.S2 != 0 else b.P) + 4 * lo)
    a.p4 = _fp((b.S3 if b.S3 != 0 else b.P) + 4 * lo)
    a.i0 = kind
    a.i1 = req.range_word(r, LS_R_STEP)
    a.i2 = req.range_word(r, LS_R_FLAGS)
    a.f0 = req.range_real(r, 0)
    a.f1 = req.range_real(r, 1)
    a.f2 = req.range_real(r, 2)
    a.f3 = req.range_real(r, 3)
    a.f4 = req.range_real(r, 4)
    a.f5 = req.range_real(r, 5)
    a.f6 = req.range_real(r, 6)
    a.f7 = req.range_real(r, 7)
    var negate = req.range_word(r, LS_R_NEGATE) != 0
    if kind == NN_OPT_RADAM or kind == NN_OPT_ADADELTA:
        if negate:
            a.i3 = 0 if kind == NN_OPT_RADAM else 1
            ex.launch[OP_NNO_OPT2_NEG](a, hi - lo)
        elif kind == NN_OPT_RADAM:
            ex.launch[OP_NNO_RADAM](a, hi - lo)
        else:
            ex.launch[OP_NNO_ADADELTA](a, hi - lo)
    elif negate:
        ex.launch[OP_OPT_NEG](a, hi - lo)
    else:
        ex.launch[OP_OPT](a, hi - lo)


def _update_lamb[E: Exec](mut ex: E, req: LiveRequest, b: LiveBufs, r: Int) raises:
    """Range r of LIVE_FORM_LAMB: lamb_core over the group's tensors, its table (offsets from the range's first word)
    at the block's `lamb_at` pair; the scratch (U, the partials, the norms, the ratios, the clip's scale) is every
    range's in turn, each range's launches queued in order after the last one's."""
    var at = 4 * req.range_word(r, LS_R_LO)
    var table = _INTW(unsafe_from_address=b.lamb_at)
    lamb_core(ex, _fp(b.P + at), _fp(b.G + at), _fp(b.S1 + at), _fp(b.S2 + at), _fp(b.lamb_U),
              _fp(b.lamb_tab + 4 * table[2 * r]), _fp(b.lamb_a), _fp(b.lamb_b), _fp(b.lamb_nrm), _fp(b.lamb_ratio),
              _fp(b.lamb_scal), req.range_word(r, LS_R_HI) - req.range_word(r, LS_R_LO),
              req.range_word(r, LS_R_COUNT), table[2 * r + 1], req.range_word(r, LS_R_FLAGS), req.range_real(r, 0),
              req.range_real(r, 1), req.range_real(r, 2), req.range_real(r, 3), req.range_real(r, 4),
              req.range_real(r, 5), req.range_real(r, 6), req.range_real(r, 7))


def _update_adafactor[E: Exec](mut ex: E, req: LiveRequest, b: LiveBufs, r: Int, rows_before: Int,
                               cols_before: Int) raises -> Tuple[Int, Int]:
    """Range r of LIVE_FORM_ADAFACTOR: adafactor_update per tensor of the group, as autograd/model.mojo passes its
    arguments. The state words: a tensor's row slot (or a vector's variance) at S1 + its row offset, its column slot at
    S2 + its column offset; both offsets are the running sums over every range's tensors in order (the column module's
    layout, the optimizer's state entries the same), answered for the next range."""
    var row_at = rows_before
    var col_at = cols_before
    var first = req.range_word(r, LS_R_FIRST)
    var t = req.range_word(r, LS_R_STEP)
    var negate = req.range_word(r, LS_R_NEGATE) != 0
    for j in range(first, first + req.range_word(r, LS_R_COUNT)):  # driver-loop: over the group's parameter tensors
        var off = req.tensor(j, 0)
        var rows = req.tensor(j, 1)
        var cols = req.tensor(j, 2)
        adafactor_update(ex, _fp(b.P + 4 * off), _fp(b.G + 4 * off), _fp(b.S1 + 4 * row_at),
                         _fp(b.S2 + 4 * col_at) if cols > 0 else _fp(b.S1 + 4 * row_at), rows, cols, t,
                         req.range_float64(r, 0), req.range_float64(r, 1), req.range_float64(r, 2),
                         req.range_float64(r, 3), req.range_float64(r, 4), req.range_float64(r, 5), _fp(b.af_U),
                         _fp(b.af_scales), _fp(b.af_parts), negate)
        row_at += rows
        col_at += cols
    return (row_at, col_at)


def live_lamb_tables(req: LiveRequest, mut tab: List[Float32], mut at: List[Int]) raises -> Tuple[Int, Int]:
    """LAMB's tables of a block being made (once): each range's own `lamb_table` (its tensors' offsets from the range's
    first word, adjacent: the optimizer packs them so), back to back in `tab`, with its [offset in tab, block count]
    pair in `at`. Answers the largest block count and the largest tensor count of a range (the scratch's sizes)."""
    var most_blocks = 1
    var most_tensors = 1
    var one = List[Float32]()
    for r in range(req.ranges()):  # driver-loop: over the parameter groups (block creation, once)
        var lo = req.range_word(r, LS_R_LO)
        var first = req.range_word(r, LS_R_FIRST)
        var count = req.range_word(r, LS_R_COUNT)
        var offs = List[Int](capacity=count + 1)
        for j in range(first, first + count):  # driver-loop: over the group's parameter tensors (once)
            offs.append(req.tensor(j, 0) - lo)
        offs.append(req.range_word(r, LS_R_HI) - lo)
        var nb = lamb_table(offs, one)
        at.append(len(tab))
        at.append(nb)
        for k in range(len(one)):  # driver-loop: over the group's table words (2 a tensor, once)
            tab.append(one[k])
        most_blocks = max(most_blocks, nb)
        most_tensors = max(most_tensors, count)
    return (most_blocks, most_tensors)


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
