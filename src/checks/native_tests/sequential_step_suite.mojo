# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Sequential's public training step (lane p090n-step, 2026-12-01) through the whole-model descriptor entry the door
calls (`NativeModelRequest` + `model_request_execute`, FIT_STEP_MARK), on one executor of the caller's column.

The model is a version-1 description: linear(4), relu, linear(1), mse, Adam. Each fixture compares the library's
own results with each other, word for word (no reference arithmetic):

  0  A STEP request equals the same batch of a fit (batch = rows, one epoch, no shuffle, the same seed): the
     parameters, both moment buffers and the step counter; the fit counts an epoch, the step does not.
  1  A GRADS request followed by an APPLY request of its gradient equals one STEP request; GRADS changes neither
     the moments nor the step counter, and returns the loss STEP returns.
  2  The mark: FIT_STEP_MARK's two option words and two addresses are taken off, leaving the fit's own 15 words
     and 8 addresses; STATE3's word and buffer are taken off before them.
  3  The training-mode forward (model_forward_train) of a model with no dropout and no batch norm is the predict's
     output, word for word.
  4  (lane p090n-resident) One STEP request over three whole batches (train_steps) equals three STEP requests on the
     batches in turn: each batch's loss word, the parameters, both moment buffers and the step counter.
  5  (lane p090n-resident) Two STEP requests on a training session (the request's session buffers, executor storage
     of the caller's column, read and written in place) equal two STEP requests on the model's arrays; the arrays of
     the session's run are not written (the session holds the state) and its training state words are.
  6  (lane p090n-resident) The session mark: FIT_SESSION_MARK's words are taken off inside the step's, leaving the
     fit's own 15 words and 8 addresses; a STEP request over several batches that are not whole is refused.

Suite module (no `main`): `sequential_step.mojo` runs it."""
from core.cast_in import CastIn
from sequence.exec_trait import Exec
from sequence.ops import FP, OPT_ADAM
from autograd.model_descriptor import (
    MODEL_FIT, FIT_STEP_MARK, FIT_STATE3_MARK, NativeModelRequest, model_descriptor_words, model_request_execute,
)
from autograd.model_descriptor import FIT_SESSION_MARK  # lane p090n-resident
from autograd.model_execution import model_counts_native, model_float_words
from autograd.fit_state_words import FIT_STATE_WORDS, FS_EPOCH, FS_STEP
from autograd.model import STEP_PART_STEP, STEP_PART_GRADS, STEP_PART_APPLY, model_predict, model_forward_train
from autograd.model_description import parse_model
from checks.native_tests.testsuite_cases import require

comptime SEQUENTIAL_STEP_CASES = 7  # lane p090n-resident: 4, 5 and 6
comptime _ROWS = 12
comptime _FEATURES = 3


def _values(n: Int, salt: Int) -> List[Float32]:
    var out = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop(fixture values)
        out[i] = Float32((i * 7 + salt * 5) % 13 - 6) / Float32(8)
    return out^


def _program() -> List[Int]:
    # version 1: [version, inputs, layers], then (code, arg0, arg1, reserved) a layer: linear(4) with bias, relu,
    # linear(1) with bias
    var prog: List[Int] = [1, _FEATURES, 3, 1, 4, 1, 0, 2, 0, 0, 0, 1, 1, 1, 0]
    return prog^


def _same(a: List[Float32], b: List[Float32], what: String) raises:
    require(len(a) == len(b), what + ": lengths differ")
    for i in range(len(a)):  # small-loop(fixture words)
        require(a[i] == b[i] or (a[i] != a[i] and b[i] != b[i]), what + ": word " + String(i) + " differs")


struct _Run(Movable):
    """One model's training buffers (params_, optimizer_m_, optimizer_v_, _fit_state)."""

    var params: List[Float32]
    var m: List[Float32]
    var v: List[Float32]
    var state: List[Int64]

    def __init__(out self, n_params: Int):
        self.params = List[Float32](length=n_params, fill=Float32(0))
        self.m = List[Float32](length=n_params, fill=Float32(0))
        self.v = List[Float32](length=n_params, fill=Float32(0))
        self.state = List[Int64](length=FIT_STATE_WORDS, fill=Int64(0))


def _options(resume: Bool) -> List[Int]:
    # [rows, mse, dense target, adam, flags, constant schedule, step 1, batch = rows, one epoch, no shuffle, seed 5 0,
    #  patience 0, initialize unless resumed, resumed]
    var options: List[Int] = [_ROWS, 0, 0, OPT_ADAM, 0, 0, 1, _ROWS, 1, 0, 5, 0, 0, 0 if resume else 1,
                              1 if resume else 0]
    return options^


def _floats() -> List[Float64]:
    var fp: List[Float64] = [1e-2, 0.9, 0.999, 1e-8, 0.0, 0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0]
    return fp^


def _request[E: Exec](mut ex: E, mut run: _Run, x: List[Float32], y: List[Float32], part: Int,
                      loss: List[Float32], grads: List[Float32], resume: Bool, rows: Int = _ROWS, batch: Int = 0,
                      session: Int = 0) raises:
    """One whole-model request on `run`: a fit (part -1) or a step part, the door's words. Lane p090n-resident:
    `rows` and `batch` (0: one batch of every row) for train_steps' several batches; `session`, 0 or the address of
    the four session buffer addresses the request reads in place (the dispatch's resolution, set here)."""
    var prog = _program()
    var options = _options(resume)
    options[0] = rows
    options[7] = batch if batch > 0 else rows
    var curve = List[Float32](length=1, fill=Float32(0))
    var addrs: List[Int] = [0, 0, Int(run.params.unsafe_ptr()), Int(curve.unsafe_ptr()), Int(run.m.unsafe_ptr()),
                            Int(run.v.unsafe_ptr()), Int(run.state.unsafe_ptr()), Int(curve.unsafe_ptr())]
    var sources: List[CastIn] = [CastIn.f32_c(Int(x.unsafe_ptr()), rows, _FEATURES),
                                 CastIn.f32_c(Int(y.unsafe_ptr()), rows, 1)]
    if part >= 0:
        addrs.append(0 if part == STEP_PART_APPLY else Int(loss.unsafe_ptr()))
        addrs.append(0 if part == STEP_PART_STEP else Int(grads.unsafe_ptr()))
        options.append(part)
        options.append(FIT_STEP_MARK)
        if part == STEP_PART_APPLY:
            options[0] = 1
            options[7] = 1
            sources = [CastIn.f32_c(0, 1, 1), CastIn.f32_c(0, 1, 1)]
    var fp = _floats()
    var descriptor = model_descriptor_words(prog, options, sources)
    var request = NativeModelRequest(MODEL_FIT, Int(addrs.unsafe_ptr()), len(addrs), Int(descriptor.unsafe_ptr()),
                                     len(descriptor), Int(fp.unsafe_ptr()), len(fp))
    if session != 0:
        var held = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=session)
        # amp-fix: SESSION_WORDS = 5, the fifth (SESSION_A) the session's AmpSession: 0, none (no AMP model here)
        request.session_bufs = [held[0], held[1], held[2], held[3], 0]
    _ = model_request_execute(ex, MODEL_FIT, request)
    ex.sync()
    _ = curve^
    _ = addrs^
    _ = descriptor^
    _ = fp^
    _ = sources^


def _n_params() raises -> Int:
    var table: List[Float64] = [0.0, 0.0, 0.0]
    return model_counts_native(_program(), table)[0]


def _step_is_fit_batch[E: Exec](mut ex: E) raises:
    var n = _n_params()
    var x = _values(_ROWS * _FEATURES, 7)
    var y = _values(_ROWS, 8)
    var none = List[Float32](length=1, fill=Float32(0))
    var loss = List[Float32](length=1, fill=Float32(0))
    var fitted = _Run(n)
    _request(ex, fitted, x, y, -1, none, none, False)
    var stepped = _Run(n)
    _request(ex, stepped, x, y, STEP_PART_STEP, loss, none, False)
    _same(stepped.params, fitted.params, "step vs fit: params")
    _same(stepped.m, fitted.m, "step vs fit: first moments")
    _same(stepped.v, fitted.v, "step vs fit: second moments")
    require(stepped.state[FS_STEP] == 1 and fitted.state[FS_STEP] == 1, "step vs fit: the step counter")
    require(fitted.state[FS_EPOCH] == 1 and stepped.state[FS_EPOCH] == 0, "a step ends no epoch")
    require(loss[0] == loss[0], "step: the loss word was not written")
    _ = x^
    _ = y^


def _grads_then_apply[E: Exec](mut ex: E) raises:
    var n = _n_params()
    var x = _values(_ROWS * _FEATURES, 9)
    var y = _values(_ROWS, 10)
    var none = List[Float32](length=1, fill=Float32(0))
    var loss_step = List[Float32](length=1, fill=Float32(0))
    var loss_split = List[Float32](length=1, fill=Float32(0))
    var grads = List[Float32](length=n, fill=Float32(0))
    var stepped = _Run(n)
    _request(ex, stepped, x, y, STEP_PART_STEP, loss_step, none, False)
    var split = _Run(n)
    _request(ex, split, x, y, STEP_PART_GRADS, loss_split, grads, False)
    require(split.state[FS_STEP] == 0, "loss_and_grads: the step counter moved")
    var zeros = List[Float32](length=n, fill=Float32(0))
    _same(split.m, zeros, "loss_and_grads: the first moments moved")
    require(loss_split[0] == loss_step[0], "loss_and_grads: its loss differs from train_step's")
    _request(ex, split, x, y, STEP_PART_APPLY, none, grads, True)
    _same(split.params, stepped.params, "loss_and_grads + apply_gradients vs train_step: params")
    _same(split.m, stepped.m, "loss_and_grads + apply_gradients vs train_step: first moments")
    require(split.state[FS_STEP] == 1, "apply_gradients: the step counter")
    _ = x^
    _ = y^


def _mark() raises:
    var prog = _program()
    var options = _options(False)
    options.append(STEP_PART_GRADS)
    options.append(FIT_STEP_MARK)
    options.append(FIT_STATE3_MARK)
    var addrs: List[Int] = [0, 0, 11, 12, 13, 14, 15, 16, 21, 22, 31]
    var sources: List[CastIn] = [CastIn.f32_c(0, 1, 1), CastIn.f32_c(0, 1, 1)]
    var fp = _floats()
    var descriptor = model_descriptor_words(prog, options, sources)
    var request = NativeModelRequest(MODEL_FIT, Int(addrs.unsafe_ptr()), len(addrs), Int(descriptor.unsafe_ptr()),
                                     len(descriptor), Int(fp.unsafe_ptr()), len(fp))
    require(request.state3 == 31, "the mark: STATE3's buffer")
    require(request.step_part == STEP_PART_GRADS and request.step_loss == 21 and request.step_grads == 22,
            "the mark: the step's part and addresses")
    require(len(request.addresses) == 8 and len(request.options) == 15,
            "the mark: the fit's own words must stay as they were")
    _ = addrs^
    _ = descriptor^
    _ = fp^


def _forward_is_predict[E: Exec](mut ex: E) raises:
    var table: List[Float64] = [0.0, 0.0, 0.0]
    var spec = parse_model(_program(), model_float_words(table))
    var x = _values(_ROWS * _FEATURES, 11)
    var params = _values(spec.n_params, 12)
    var trained = List[Float32](length=_ROWS, fill=Float32(0))
    var predicted = List[Float32](length=_ROWS, fill=Float32(0))
    var source = CastIn.f32_c(Int(x.unsafe_ptr()), _ROWS, _FEATURES)
    var pp = FP(unsafe_from_address=Int(params.unsafe_ptr()))
    _ = model_forward_train(ex, spec, source, _ROWS, pp, FP(unsafe_from_address=Int(trained.unsafe_ptr())),
                            UInt64(5), 3)
    _ = model_predict(ex, spec, source, _ROWS, pp, FP(unsafe_from_address=Int(predicted.unsafe_ptr())), 4096, 0)
    _same(trained, predicted, "forward (training mode, no dropout) vs predict")
    _ = x^
    _ = params^


# ---------------------------------------------------------------- lane p090n-resident
comptime _BATCH = 4  # three whole batches of the fixture's 12 rows


def _rows(values: List[Float32], first: Int, count: Int, width: Int) -> List[Float32]:
    var out = List[Float32](length=count * width, fill=Float32(0))
    for i in range(count * width):  # small-loop(fixture words)
        out[i] = values[first * width + i]
    return out^


def _steps_are_one_call[E: Exec](mut ex: E) raises:
    var n = _n_params()
    var x = _values(_ROWS * _FEATURES, 13)
    var y = _values(_ROWS, 14)
    var none = List[Float32](length=1, fill=Float32(0))
    var losses = List[Float32](length=_ROWS // _BATCH, fill=Float32(0))
    var together = _Run(n)
    _request(ex, together, x, y, STEP_PART_STEP, losses, none, False, _ROWS, _BATCH)
    var apart = _Run(n)
    for k in range(_ROWS // _BATCH):  # small-loop(fixture batches)
        var xk = _rows(x, k * _BATCH, _BATCH, _FEATURES)
        var yk = _rows(y, k * _BATCH, _BATCH, 1)
        var lk = List[Float32](length=1, fill=Float32(0))
        _request(ex, apart, xk, yk, STEP_PART_STEP, lk, none, k > 0, _BATCH)
        require(lk[0] == losses[k], "train_steps: batch " + String(k) + "'s loss differs from its train_step's")
        _ = xk^
        _ = yk^
    _same(together.params, apart.params, "train_steps vs train_step loop: params")
    _same(together.m, apart.m, "train_steps vs train_step loop: first moments")
    _same(together.v, apart.v, "train_steps vs train_step loop: second moments")
    require(together.state[FS_STEP] == Int64(_ROWS // _BATCH) and apart.state[FS_STEP] == Int64(_ROWS // _BATCH),
            "train_steps vs train_step loop: the step counter")
    require(together.state[FS_EPOCH] == 0, "train_steps ends no epoch")
    _ = x^
    _ = y^


def _session_in_place[E: Exec](mut ex: E) raises:
    var n = _n_params()
    var x = _values(_ROWS * _FEATURES, 15)
    var y = _values(_ROWS, 16)
    var x2 = _values(_ROWS * _FEATURES, 17)
    var y2 = _values(_ROWS, 18)
    var none = List[Float32](length=1, fill=Float32(0))
    var loss_a = List[Float32](length=1, fill=Float32(0))
    var loss_b = List[Float32](length=1, fill=Float32(0))
    var plain = _Run(n)
    _request(ex, plain, x, y, STEP_PART_STEP, loss_a, none, False)
    _request(ex, plain, x2, y2, STEP_PART_STEP, loss_a, none, True)
    # the session: executor storage of this column (zero-filled), read and written in place by both requests
    var sp = ex.alloc(n)
    var sm = ex.alloc(n)
    var sv = ex.alloc(n)
    var bufs: List[Int] = [Int(sp), Int(sm), Int(sv), 0]
    var held = _Run(n)
    _request(ex, held, x, y, STEP_PART_STEP, loss_b, none, False, session=Int(bufs.unsafe_ptr()))
    _request(ex, held, x2, y2, STEP_PART_STEP, loss_b, none, True, session=Int(bufs.unsafe_ptr()))
    require(loss_b[0] == loss_a[0], "session: the second step's loss differs from the arrays' run")
    var zeros = List[Float32](length=n, fill=Float32(0))
    _same(held.params, zeros, "session: the model's params array was written (the session holds them)")
    _same(held.m, zeros, "session: the model's first moments were written")
    require(held.state[FS_STEP] == 2, "session: the training state words are the caller's array, written each step")
    ex.download(FP(unsafe_from_address=Int(held.params.unsafe_ptr())), sp, n)
    ex.download(FP(unsafe_from_address=Int(held.m.unsafe_ptr())), sm, n)
    ex.download(FP(unsafe_from_address=Int(held.v.unsafe_ptr())), sv, n)
    _same(held.params, plain.params, "session vs arrays: params")
    _same(held.m, plain.m, "session vs arrays: first moments")
    _same(held.v, plain.v, "session vs arrays: second moments")
    _ = bufs^
    _ = x^
    _ = y^
    _ = x2^
    _ = y2^


def _session_mark() raises:
    var prog = _program()
    var options = _options(False)
    options.append(7001)  # owner
    options.append(3)  # token
    options.append(19)  # count
    options.append(1)  # continuing
    options.append(FIT_SESSION_MARK)
    options.append(STEP_PART_STEP)
    options.append(FIT_STEP_MARK)
    var addrs: List[Int] = [0, 0, 11, 12, 13, 14, 15, 16, 21, 0]
    var sources: List[CastIn] = [CastIn.f32_c(0, 1, 1), CastIn.f32_c(0, 1, 1)]
    var fp = _floats()
    var descriptor = model_descriptor_words(prog, options, sources)
    var request = NativeModelRequest(MODEL_FIT, Int(addrs.unsafe_ptr()), len(addrs), Int(descriptor.unsafe_ptr()),
                                     len(descriptor), Int(fp.unsafe_ptr()), len(fp))
    require(request.session_owner == 7001 and request.session_token == 3 and request.session_count == 19
            and request.session_continuing, "the session mark: its words")
    require(request.step_part == STEP_PART_STEP and request.step_loss == 21, "the session mark: the step's words")
    require(len(request.addresses) == 8 and len(request.options) == 15,
            "the session mark: the fit's own words must stay as they were")
    require(request.session_address() == 0, "the session mark: no buffers before the dispatch resolves them")
    _ = addrs^
    _ = descriptor^
    _ = fp^


def _ragged_batches_refused[E: Exec](mut ex: E) raises:
    var n = _n_params()
    var x = _values(_ROWS * _FEATURES, 19)
    var y = _values(_ROWS, 20)
    var none = List[Float32](length=1, fill=Float32(0))
    var losses = List[Float32](length=3, fill=Float32(0))
    var run = _Run(n)
    var refused = False
    try:
        _request(ex, run, x, y, STEP_PART_STEP, losses, none, False, _ROWS, 5)  # 12 rows are not whole batches of 5
    except:
        refused = True
    require(refused, "train_steps: batches that are not whole must be refused")
    _ = x^
    _ = y^


def fixture[E: Exec](mut ex: E, unit: Int) raises:
    if unit == 0:
        _step_is_fit_batch(ex)
    elif unit == 1:
        _grads_then_apply(ex)
    elif unit == 2:
        _mark()
    elif unit == 3:
        _forward_is_predict(ex)
    elif unit == 4:
        _steps_are_one_call(ex)
    elif unit == 5:
        _session_in_place(ex)
    elif unit == 6:
        _session_mark()
        _ragged_batches_refused(ex)
    else:
        raise Error("sequential_step: no fixture " + String(unit))
