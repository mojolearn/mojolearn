# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ADAFACTOR AND LAMB OVER FLOAT16 AND BFLOAT16 ARRAYS (lane w1065; LAMB: audit w1065a): the two optimizers of
sequence/half_optim.mojo's set whose step is not elementwise.

WHAT. torch.optim.Adafactor (torch 2.11 torch/optim/_adafactor.py `_single_tensor_adafactor`) on a parameter in its own
dtype: the factors are tensors of that dtype, and each tensor operation computes in float32 and rounds its result to it:
every norm, its square, the mean, the lerp, the product of the factors, its quotient, the clamp and rsqrt, the update
and the sum into the parameter. The step's formulas and its scalars are sequence/adafactor.mojo's and
sequence/opt_torch_scalars64.mojo's; what differs is the rounding after each operation, so the statements stand here.
eps[0] None is the dtype's machine epsilon, as torch reads it.
LAMB is timm's `Lamb` as sequence/lamb_core.mojo's: the clip by the norm of the gradients' norms over every group, the
moments, the bias corrections, the weight decay added to the update, the ratio of the parameter's norm to the update's. The
moments and the update have the parameter's dtype, a norm and a ratio its tensor's, and each operation rounds to it.

FOLDS (the float32 step's: sequence/adafactor.mojo THE BLOCKED ORDER). A whole-tensor norm: blocks of AF_NORM_BLOCK values,
a thread each, folded ascending in float32, the block sums added ascending by one thread. A row, a column and a matrix's
mean of row factors: one ascending chain each, a thread a row, column or matrix. The order depends on the sizes alone, the
CPU column runs the same bodies, and no matrix unit is used, so every column gives the same bits.

THE ARENA is a HalfOptim's (the same transfers and layout) with three state ranges: the rows' factor (a vector's variance),
the columns' factor, the update; a second run holds the step's float32 words: [alpha, the applied scale, the block sums,
the matrices' means]. LAMB's ranges are its two moments and the update; its words are at `_TOTAL` below.

GPU PATH: two uploads a tensor, at most ten launches a tensor, one download a tensor, one wait a group."""
from std.sys.info import is_gpu, size_of
from max.gpu import block_dim, block_idx, thread_idx

from checks.numerics import ftz, identical_mul, identical_pow64, identical_rsqrt
from core.d64_words import dsqrt64, dw
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_dtypes import MEMBER_F16, MEMBER_BF16
from sequence.adafactor import AF_NORM_BLOCK, af_col_floats, af_columns, af_matrices
from sequence.half_optim import (
    HalfOptim, half_arrays_up, half_item, half_optim_drain, half_optim_open, half_optim_up, half_params_down,
    half_queue_down, half_queue_up,
)
from sequence.opt_torch_scalars64 import torch_adafactor_scalars
from sequence.seq_wide import (
    BP, WideRun, _WS_DEV, _add, _bp, _div, _fma, _lda, _lds, _lerp, _mul, _rnd, _sqrt, _sta, _stp, _sts,
)

comptime _A = DType.float32
comptime _TPB = 128
comptime _ROWS = 2     # the ranges past the parameters (0) and the gradients (1), in units of `span`
comptime _COLS = 3
comptime _UPDATE = 4
comptime _ALPHA = 0    # the scratch's words
comptime _APPLIED = 1
comptime _SUMS = 2

comptime AF_SUMSQ = 0
comptime AF_STEP_ALPHA = 1
comptime AF_DECAY = 2
comptime AF_ROW = 3
comptime AF_COL = 4
comptime AF_MEAN = 5
comptime AF_UPDATE = 6
comptime AF_VECTOR = 7
comptime AF_DENOM = 8
comptime AF_APPLY = 9
comptime LB_TOTAL = 10
comptime LB_CLIP = 11
comptime LB_UPDATE = 12
comptime LB_RATIO = 13
comptime LB_APPLY = 14


@fieldwise_init
struct _AfArgs(ImplicitlyCopyable, Movable):
    var p0: BP
    var p1: BP
    var p2: BP
    var p3: BP
    var p4: BP
    var i0: Int
    var i1: Int
    var f0: Float32
    var f1: Float32


@always_inline
def _chain[S: DType](p: BP, start: Int, n: Int, stride: Int) -> Float32:
    """The sum of n squares, ascending from zero, one fma a term."""
    var s = Float32(0.0)
    for k in range(n):
        var v = _lds[S, _A](p, start + k * stride)
        s = _fma[_A](v, v, s)
    return s


@always_inline
def _norm[S: DType](sums: BP, count: Int) -> Float32:
    """||x|| as a tensor of S, from its block sums."""
    var s = Float32(0.0)
    for k in range(count):
        s = _add[_A](s, _lda[_A](sums, k))
    return _rnd[S, _A](_sqrt[_A](s))


@always_inline
def _moved[S: DType](old: Float32, ss: Float32, count: Int, w: Float32) -> Float32:
    """A factor's lerp toward norm^2 / count: torch.norm(...).square_().div_(count), then lerp_."""
    var nrm = _rnd[S, _A](_sqrt[_A](ss))
    var mean = _rnd[S, _A](_div[_A](_rnd[S, _A](_mul[_A](nrm, nrm)), Float32(count)))
    return _lerp[_A](old, mean, w)


@always_inline
def _at_least(v: Float32, least: Float32) -> Float32:
    """The larger of v and `least`, `least` where v is a NaN; `least` is a number (an eps, its square, or 1) and never -0.0.
    A kernel takes `max` (the Metal compiler fault of sequence/adafactor.mojo op_af_alpha). The host compares and selects,
    the same word: `max` of two values widened from float16 is made a float16 maximum by the compiler, which the host has
    no instruction for and calls the platform's fmaxf (tools/ops/host_math.py refuses it)."""
    comptime if is_gpu():
        return max(v, least)
    else:
        return v if v > least else least


@always_inline
def _update_of[S: DType](estimate: Float32, g: Float32, floor: Float32) -> Float32:
    """var_estimate.clamp_(min=eps1 * eps1).rsqrt_().mul_(grad); `floor` as S holds it."""
    var r = _rnd[S, _A](ftz(identical_rsqrt(_at_least(estimate, _rnd[S, _A](floor)))))
    return _mul[_A](r, g)


@always_inline
def half_af_apply[S: DType, OP: Int](t: Int, a: _AfArgs):
    """Element t of operation OP (every column; the words of each in `_half_af_tensor`)."""
    comptime if OP == AF_SUMSQ:
        var lo = t * AF_NORM_BLOCK
        _sta[_A](a.p1, t, _chain[S](a.p0, lo, min(AF_NORM_BLOCK, a.i0 - lo), 1))
    elif OP == AF_STEP_ALPHA:
        # max(eps2, ||p|| / sqrt(numel)) rho
        var rms = _div[_A](_norm[S](a.p0, a.i1), _sqrt[_A](Float32(a.i0)))
        _sta[_A](a.p1, _ALPHA, _mul[_A](_at_least(rms, a.f0), a.f1))
    elif OP == AF_DECAY:
        _sts[S, _A](a.p0, t, _mul[_A](_lds[S, _A](a.p0, t), a.f0))
    elif OP == AF_ROW:
        _sts[S, _A](a.p1, t, _moved[S](_lds[S, _A](a.p1, t), _chain[S](a.p0, t * a.i1, a.i1, 1), a.i1, a.f0))
    elif OP == AF_COL:
        # t = (matrix b, column c)
        var b = t // a.i1
        var first = b * a.i0 * a.i1 + t - b * a.i1
        _sts[S, _A](a.p1, t, _moved[S](_lds[S, _A](a.p1, t), _chain[S](a.p0, first, a.i0, a.i1), a.i0, a.f0))
    elif OP == AF_MEAN:
        # matrix t's row_var.mean().clamp_(min=eps1)
        var s = Float32(0.0)
        for k in range(a.i0):
            s = _add[_A](s, _lds[S, _A](a.p0, t * a.i0 + k))
        _sta[_A](a.p1, t, _at_least(_rnd[S, _A](_div[_A](s, Float32(a.i0))), _rnd[S, _A](a.f0)))
    elif OP == AF_UPDATE:
        var r = t // a.i1
        var b = r // a.i0
        var both = _rnd[S, _A](_mul[_A](_lds[S, _A](a.p1, r), _lds[S, _A](a.p2, b * a.i1 + t - r * a.i1)))
        var estimate = _rnd[S, _A](_div[_A](both, _lda[_A](a.p3, b)))
        _sts[S, _A](a.p4, t, _update_of[S](estimate, _lds[S, _A](a.p0, t), a.f0))
    elif OP == AF_VECTOR:
        var g = _lds[S, _A](a.p0, t)
        var v = _rnd[S, _A](_lerp[_A](_lds[S, _A](a.p1, t), _rnd[S, _A](_mul[_A](g, g)), a.f0))
        _sts[S, _A](a.p1, t, v)
        _sts[S, _A](a.p4, t, _update_of[S](v, g, a.f1))
    elif OP == AF_DENOM:
        # -alpha / max(1, ||update|| / (sqrt(numel) d)); f1 -1, or 1 to ascend (torch negates the gradient: the squares
        # are the same and the update changes its sign, exactly)
        var over = _div[_A](_norm[S](a.p0, a.i1), _mul[_A](_sqrt[_A](Float32(a.i0)), a.f0))
        _sta[_A](a.p1, _APPLIED, _div[_A](_mul[_A](a.f1, _lda[_A](a.p1, _ALPHA)), _at_least(over, Float32(1.0))))
    elif OP == AF_APPLY:
        _stp[S, _A, True](a.p0, t, _fma[_A](_lda[_A](a.p1, _APPLIED), _lds[S, _A](a.p4, t), _lds[S, _A](a.p0, t)))
    elif OP == LB_TOTAL:
        # one gradient's norm squared into the total (i0 1: the first of them)
        var nrm = _norm[S](a.p0, a.i1)
        var before = Float32(0.0) if a.i0 != 0 else _lda[_A](a.p1, _TOTAL)
        _sta[_A](a.p1, _TOTAL, _fma[_A](nrm, nrm, before))
    elif OP == LB_CLIP:
        # ||(the norms)|| / max_grad_norm
        _sta[_A](a.p0, _CLIP, _rnd[S, _A](_div[_A](_rnd[S, _A](_sqrt[_A](_lda[_A](a.p0, _TOTAL))), a.f0)))
    elif OP == LB_UPDATE:
        # the ranges lie i0 elements apart from p0: the parameters, the gradients, exp_avg, exp_avg_sq, the update; p1 the
        # scalars [beta1, beta3, beta2, 1 - beta2, sqrt(1 - beta2^t), eps, 1 - beta1^t, weight_decay]
        var g = _lds[S, _A](a.p0, a.i0 + t)
        if a.i1 != 0:
            var c = _lda[_A](a.p2, _CLIP)
            if c > Float32(1.0):
                g = _rnd[S, _A](_div[_A](g, c))  # grad.div_(the divisor, at least 1)
        var m = _lds[S, _A](a.p0, _ROWS * a.i0 + t)
        var beta3 = _lda[_A](a.p1, 1)
        if beta3 != Float32(1.0):
            m = _rnd[S, _A](_lerp[_A](m, g, beta3))  # grad_averaging, beta3 = 1 - beta1: exp_avg.lerp_(grad, beta3)
        else:
            m = _rnd[S, _A](_mul[_A](m, _lda[_A](a.p1, 0)))
            m = _rnd[S, _A](_add[_A](m, g))  # exp_avg.mul_(beta1).add_(grad)
        var v = _rnd[S, _A](_mul[_A](_lds[S, _A](a.p0, _COLS * a.i0 + t), _lda[_A](a.p1, 2)))
        v = _rnd[S, _A](_add[_A](v, _mul[_A](_mul[_A](_lda[_A](a.p1, 3), g), g)))  # .addcmul_(grad, grad, 1 - beta2)
        _sts[S, _A](a.p0, _ROWS * a.i0 + t, m)
        _sts[S, _A](a.p0, _COLS * a.i0 + t, v)
        var denom = _rnd[S, _A](_div[_A](_rnd[S, _A](_sqrt[_A](v)), _lda[_A](a.p1, 4)))
        denom = _rnd[S, _A](_add[_A](denom, _lda[_A](a.p1, 5)))
        var u = _rnd[S, _A](_div[_A](_rnd[S, _A](_div[_A](m, _lda[_A](a.p1, 6))), denom))
        var decay = _lda[_A](a.p1, 7)
        if decay != Float32(0.0):
            u = _rnd[S, _A](_fma[_A](_lds[S, _A](a.p0, t), decay, u))  # update.add_(param, alpha=weight_decay)
        _sts[S, _A](a.p0, _UPDATE * a.i0 + t, u)
    elif OP == LB_RATIO:
        # ||param|| / ||update||, 1 where either is 0; i0 trust_clip: at most 1
        var whole = _norm[S](a.p0, a.i1)
        var moved = _norm[S](a.p2, a.i1)
        var r = Float32(1.0)
        if whole > Float32(0.0) and moved > Float32(0.0):
            r = _rnd[S, _A](_div[_A](whole, moved))
        if a.i0 != 0 and r > Float32(1.0):
            r = Float32(1.0)
        _sta[_A](a.p1, _RATIO, r)
    elif OP == LB_APPLY:
        # update.mul_(the ratio) (i0), then param.add_(update, alpha=-lr)
        var u = _lds[S, _A](a.p4, t)
        if a.i0 != 0:
            u = _rnd[S, _A](_mul[_A](u, _lda[_A](a.p1, _RATIO)))
        _stp[S, _A, True](a.p0, t, _fma[_A](u, a.f0, _lds[S, _A](a.p0, t)))


def half_af_kernel[S: DType, OP: Int](
    p0: BP, p1: BP, p2: BP, p3: BP, p4: BP, i0: Int64, i1: Int64, f0: Float32, f1: Float32, n: Int64,
):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(n):
        half_af_apply[S, OP](t, _AfArgs(p0, p1, p2, p3, p4, Int(i0), Int(i1), f0, f1))


def _launch[S: DType, OP: Int, DEV: Bool](mut rt: WideRun[DEV], a: _AfArgs, n: Int, work: Int) raises:
    """Operation OP over threads 0 .. n - 1; `work` the elements they read (the CPU column's grain)."""
    comptime if DEV:
        rt.ctx.value().enqueue_function[half_af_kernel[S, OP]](
            a.p0, a.p1, a.p2, a.p3, a.p4, Int64(a.i0), Int64(a.i1), a.f0, a.f1, Int64(n),
            grid_dim=(n + _TPB - 1) // _TPB, block_dim=_TPB,
        )
    else:
        var tasks = host_predict_task_count_work(n, max(n, work))
        var chunk = host_predict_chunk(n, tasks)
        def task(worker: Int) {imm a, imm n, imm chunk}:
            for t in range(worker * chunk, min((worker + 1) * chunk, n)):
                half_af_apply[S, OP](t, a)
        host_parallelize(task, tasks)


def _blocks(n: Int) -> Int:
    return (n + AF_NORM_BLOCK - 1) // AF_NORM_BLOCK


def half_adafactor_open(mut h: HalfOptim, sizes: List[Int], columns: List[Int]) raises:
    """The group's arena and its scratch, for the dtypes in `h.now`; `columns` each tensor's columns word
    (sequence/adafactor.mojo). Once per optimizer (again only when a parameter's dtype changes)."""
    half_optim_open(h, sizes, 3)
    var words = 0
    for j in range(len(sizes)):  # driver-loop: over the group's tensors
        words = max(words, _blocks(sizes[j]) + max(af_matrices(columns[j]), 1))
    h.run.append(WideRun[_WS_DEV](4 * (_SUMS + words)))


def _factors(mut h: HalfOptim, state: List[Int], rows: List[Int], columns: List[Int], up: Bool) raises:
    """Every tensor's factors between the arena and the host's float32 words (`state`: two addresses a tensor, the second
    0 for a vector), a copy and a conversion launch each. The copies out are waited for here."""
    for k in range(2):  # small-loop(the rows' factor, the columns')
        for q in range(len(h.pieces)):  # driver-loop: over the group's pieces
            var piece = h.pieces[q]
            for j in range(piece.tensor, piece.tensor + piece.tensors):  # driver-loop: over its tensors
                var count = rows[j] if k == 0 else af_col_floats(columns[j])
                if count == 0:
                    continue
                var at = (_ROWS + k) * h.span + piece.at + (h.offsets[j] - piece.first) * half_item(piece.code)
                # (a factor is no longer than its tensor, so the tensors' places in the transfer ranges hold it)
                if up:
                    half_queue_up(h, piece.code, state[2 * j + k], h.offsets[j], at, count)
                else:
                    half_queue_down(h, piece.code, at, h.offsets[j], count, state[2 * j + k])
    if not up:
        h.run[0].wait()


def half_adafactor_down(mut h: HalfOptim, state: List[Int], rows: List[Int], columns: List[Int]) raises:
    """The factors into the host words when the arena's are the newest (nothing otherwise)."""
    if h.resident:
        _factors(h, state, rows, columns, False)


def _half_af_tensor[S: DType, DEV: Bool](
    mut rt: WideRun[DEV], words: Int, span: Int, at: Int, n: Int, rows: Int, columns: Int, w: Float32, rho: Float32,
    shrink: Float32, eps1: Float32, eps2: Float32, d: Float32, maximize: Bool,
) raises:
    """One tensor's step: its launches in torch's order, queued. `words` the scratch's address, `at` the tensor's byte in
    every range."""
    var p = _bp(rt.at(at))
    var g = _bp(rt.at(span + at))
    var row = _bp(rt.at(_ROWS * span + at))
    var col = _bp(rt.at(_COLS * span + at))
    var u = _bp(rt.at(_UPDATE * span + at))
    var word = _bp(words)
    var sums = _bp(words + 4 * _SUMS)
    var blocks = _blocks(n)
    var means = _bp(words + 4 * (_SUMS + blocks))
    var floor = ftz(identical_mul(eps1, eps1))
    _launch[S, AF_SUMSQ](rt, _AfArgs(p, sums, p, p, p, n, 0, 0.0, 0.0), blocks, n)
    _launch[S, AF_STEP_ALPHA](rt, _AfArgs(sums, word, p, p, p, n, blocks, eps2, rho), 1, blocks)
    if shrink != Float32(1.0):
        _launch[S, AF_DECAY](rt, _AfArgs(p, p, p, p, p, 0, 0, shrink, 0.0), n, n)
    if columns > 0:
        var C = af_columns(columns)
        var matrices = max(af_matrices(columns), 1)
        var R = rows // matrices
        _launch[S, AF_ROW](rt, _AfArgs(g, row, p, p, p, R, C, w, 0.0), rows, n)
        _launch[S, AF_COL](rt, _AfArgs(g, col, p, p, p, R, C, w, 0.0), matrices * C, n)
        _launch[S, AF_MEAN](rt, _AfArgs(row, means, p, p, p, R, C, eps1, 0.0), matrices, rows)
        _launch[S, AF_UPDATE](rt, _AfArgs(g, row, col, means, u, R, C, floor, 0.0), n, n)
    else:
        _launch[S, AF_VECTOR](rt, _AfArgs(g, row, p, p, u, 0, 0, w, floor), n, n)
    _launch[S, AF_SUMSQ](rt, _AfArgs(u, sums, p, p, p, n, 0, 0.0, 0.0), blocks, n)
    _launch[S, AF_DENOM](rt, _AfArgs(sums, word, p, p, p, n, blocks, d, Float32(1.0) if maximize else Float32(-1.0)), 1,
                         blocks)
    _launch[S, AF_APPLY](rt, _AfArgs(p, word, p, p, u, 0, 0, 0.0, 0.0), n, n)


def half_adafactor_step(
    mut h: HalfOptim, lr: Float64, beta2_decay: Float64, eps1: Float64, own_eps: Bool, eps2: Float64, d: Float64,
    weight_decay: Float64, maximize: Bool, t: Int, rows: List[Int], columns: List[Int], state: List[Int],
) raises:
    """Step t (one-based) of the group: the arrays at `h.p_addr` and `h.g_addr`, the parameters written in place. `eps1`
    is torch's eps[0]; `own_eps` its None: each parameter's own dtype's machine epsilon (`eps1` is then float32's).
    `rows` and `columns` each tensor's shape words (sequence/adafactor.mojo af_shape_words). `state`: the host words,
    read when they are the newest."""
    if not h.resident:
        _factors(h, state, rows, columns, True)
    var scalars = torch_adafactor_scalars(dw(lr), dw(beta2_decay), t)
    var shrink = Float32(1.0) - ftz(identical_mul(Float32(lr), Float32(weight_decay)))
    # (flushed as `wide_word` flushes a scalar: a subnormal one is a different factor on a GPU and on a CPU)
    var given = ftz(Float32(eps1))
    var least = ftz(Float32(eps2))
    var bound = ftz(Float32(d))
    var words = h.run[1].at(0)
    half_arrays_up(h)
    for q in range(len(h.pieces)):  # driver-loop: over the group's pieces
        var piece = h.pieces[q]
        var item = half_item(piece.code)
        for j in range(piece.tensor, piece.tensor + piece.tensors):  # driver-loop: over its tensors (their launches)
            var n = h.offsets[j + 1] - h.offsets[j]
            var at = piece.at + (h.offsets[j] - piece.first) * item
            if piece.code == MEMBER_BF16:
                var small = Float32(0.0078125) if own_eps else given  # 2^-7
                _half_af_tensor[DType.bfloat16, _WS_DEV](
                    h.run[0], words, h.span, at, n, rows[j], columns[j], scalars[0], scalars[1], shrink, small, least,
                    bound, maximize)
            elif piece.code == MEMBER_F16:
                var small = Float32(0.0009765625) if own_eps else given  # 2^-10
                _half_af_tensor[DType.float16, _WS_DEV](
                    h.run[0], words, h.span, at, n, rows[j], columns[j], scalars[0], scalars[1], shrink, small, least,
                    bound, maximize)
            else:
                _half_af_tensor[DType.float32, _WS_DEV](
                    h.run[0], words, h.span, at, n, rows[j], columns[j], scalars[0], scalars[1], shrink, given, least,
                    bound, maximize)
    half_params_down(h)


# ---------------------------------------------------------------- LAMB (module note)

comptime _TOTAL = 0    # the scratch's words: the squares of the gradients' norms added up and
comptime _CLIP = 1     # the clip's divisor (both of the first group's scratch), a tensor's trust ratio
comptime _RATIO = 0    # (the first group's total is read no more when its steps begin),
comptime _SCALARS = 2  # the step's eight scalars from here (`half_lamb_step`), then the block sums
comptime _LB_SUMS = 10


def half_lamb_open(mut h: HalfOptim, sizes: List[Int]) raises:
    """The group's arena (the moments and the update) and its scratch, for the dtypes in `h.now`. Once per optimizer
    (again only when a parameter's dtype changes)."""
    half_optim_open(h, sizes, 3)
    var most = 0
    for j in range(len(sizes)):  # driver-loop: over the group's tensors
        most = max(most, _blocks(sizes[j]))
    h.run.append(WideRun[_WS_DEV](4 * (_LB_SUMS + 2 * most)))  # (a tensor's block sums and its update's)


def half_lamb_begin(mut h: HalfOptim, state: List[Int]) raises:
    """The group's arrays into its arena, and its moments when the host's are the newest. Queued."""
    half_optim_up(h, state)
    half_arrays_up(h)


def half_lamb_cell(h: HalfOptim) -> Int:
    """Where the clip's two words are: the first group's scratch."""
    return h.run[1].at(0)


def half_lamb_norms(mut h: HalfOptim, cell: Int, first: Bool) raises:
    """Every gradient's norm, a tensor of its dtype, squared into the total at `cell` in the tensors' order (`first`: the
    total starts here). Two launches a tensor, nothing read back."""
    for q in range(len(h.pieces)):  # driver-loop: over the group's pieces
        var piece = h.pieces[q]
        for j in range(piece.tensor, piece.tensor + piece.tensors):  # driver-loop: over its tensors (their launches)
            var n = h.offsets[j + 1] - h.offsets[j]
            var at = h.span + piece.at + (h.offsets[j] - piece.first) * half_item(piece.code)
            var fresh = first and j == 0
            var words = h.run[1].at(0)
            if piece.code == MEMBER_BF16:
                _half_lamb_norm[DType.bfloat16, _WS_DEV](h.run[0], at, words, cell, n, fresh)
            elif piece.code == MEMBER_F16:
                _half_lamb_norm[DType.float16, _WS_DEV](h.run[0], at, words, cell, n, fresh)
            else:
                _half_lamb_norm[DType.float32, _WS_DEV](h.run[0], at, words, cell, n, fresh)


def _half_lamb_norm[S: DType, DEV: Bool](
    mut rt: WideRun[DEV], at: Int, words: Int, cell: Int, n: Int, fresh: Bool,
) raises:
    """One gradient's launches of `half_lamb_norms`: `at` its byte in the arena, `words` its group's scratch."""
    var g = _bp(rt.at(at))
    var sums = _bp(words + 4 * _LB_SUMS)
    var blocks = _blocks(n)
    _launch[S, AF_SUMSQ](rt, _AfArgs(g, sums, g, g, g, n, 0, 0.0, 0.0), blocks, n)
    _launch[S, LB_TOTAL](rt, _AfArgs(sums, _bp(cell), g, g, g, 1 if fresh else 0, blocks, 0.0, 0.0), 1, blocks)


def half_lamb_clip(mut h: HalfOptim, code: Int, cell: Int, max_norm: Float64) raises:
    """The clip's divisor from the total at `cell`: the norm of the norms over `max_norm`, tensors of the dtype `code`
    (the gradients' common one: float32 when they differ, as torch.stack promotes them). One launch."""
    var c = _bp(cell)
    var a = _AfArgs(c, c, c, c, c, 0, 0, ftz(Float32(max_norm)), 0.0)
    if code == MEMBER_BF16:
        _launch[DType.bfloat16, LB_CLIP](h.run[0], a, 1, 1)
    elif code == MEMBER_F16:
        _launch[DType.float16, LB_CLIP](h.run[0], a, 1, 1)
    else:
        _launch[DType.float32, LB_CLIP](h.run[0], a, 1, 1)


def _half_lamb_tensor[S: DType, DEV: Bool](
    mut rt: WideRun[DEV], words: Int, cell: Int, span: Int, at: Int, n: Int, clip: Bool, adapt: Bool, cut: Bool,
    rate: Float32,
) raises:
    """One tensor's step, queued: two launches, and three for its trust ratio (`adapt`). `words` the scratch's address,
    `cell` the clip's, `at` the tensor's byte in every range; `cut` trust_clip; `rate` -lr."""
    comptime ES = size_of[Scalar[S]]()
    var p = _bp(rt.at(at))
    var u = _bp(rt.at(_UPDATE * span + at))
    var word = _bp(words)
    var blocks = _blocks(n)
    _launch[S, LB_UPDATE](rt, _AfArgs(p, _bp(words + 4 * _SCALARS), _bp(cell), p, p, span // ES, 1 if clip else 0, 0.0,
                                      0.0), n, 4 * n)
    if adapt:
        var sums = _bp(words + 4 * _LB_SUMS)
        var over = _bp(words + 4 * (_LB_SUMS + blocks))
        _launch[S, AF_SUMSQ](rt, _AfArgs(p, sums, p, p, p, n, 0, 0.0, 0.0), blocks, n)
        _launch[S, AF_SUMSQ](rt, _AfArgs(u, over, u, u, u, n, 0, 0.0, 0.0), blocks, n)
        _launch[S, LB_RATIO](rt, _AfArgs(sums, word, over, p, p, 1 if cut else 0, blocks, 0.0, 0.0), 1, blocks)
    _launch[S, LB_APPLY](rt, _AfArgs(p, word, p, p, u, 1 if adapt else 0, 0, rate, 0.0), n, n)


def half_lamb_step(
    mut h: HalfOptim, cell: Int, clip: Bool, lr: Float64, b1: Float64, b2: Float64, eps: Float64, wd: Float64,
    flags: Int, t: Int,
) raises:
    """Step t (one-based) of the group whose arrays `half_lamb_begin` put, the parameters written in place; `clip`: every
    gradient is divided by the word `half_lamb_clip` left at `cell`. `flags` LAMB's words (sequence/lamb_core.mojo): 1
    trust_clip, 2 always_adapt, 4 grad_averaging, 8 bias_correction."""
    var corrected = (flags & 8) != 0
    # formed in float64 and rounded once, as PyTorch's Python floats; LB_UPDATE reads them in this order
    var scalars: List[Float32] = [
        ftz(Float32(b1)), ftz(Float32(1.0 - b1)) if (flags & 4) != 0 else Float32(1.0),
        ftz(Float32(b2)), ftz(Float32(1.0 - b2)),
        Float32(dsqrt64(1.0 - identical_pow64(b2, Float64(t)))) if corrected else Float32(1.0),
        ftz(Float32(eps)),
        Float32(1.0 - identical_pow64(b1, Float64(t))) if corrected else Float32(1.0),
        ftz(Float32(wd)),
    ]
    try:
        h.run[1].put(4 * _SCALARS, Int(scalars.unsafe_ptr()), 4 * len(scalars))
        _half_lamb_group(h, cell, clip, wd != 0.0 or (flags & 2) != 0, (flags & 1) != 0, -ftz(Float32(lr)))
    except error:
        half_optim_drain(h)
        _ = len(scalars)  # the queued copy read it: done at the wait
        raise error^
    _ = len(scalars)  # read through its address by the queued copy, done at `half_params_down`'s wait


def _half_lamb_group(mut h: HalfOptim, cell: Int, clip: Bool, adapt: Bool, cut: Bool, rate: Float32) raises:
    """`half_lamb_step`'s launches over the group's tensors, then its parameters down (the group's one wait)."""
    var words = h.run[1].at(0)
    for q in range(len(h.pieces)):  # driver-loop: over the group's pieces
        var piece = h.pieces[q]
        var item = half_item(piece.code)
        for j in range(piece.tensor, piece.tensor + piece.tensors):  # driver-loop: over its tensors (their launches)
            var n = h.offsets[j + 1] - h.offsets[j]
            var at = piece.at + (h.offsets[j] - piece.first) * item
            if piece.code == MEMBER_BF16:
                _half_lamb_tensor[DType.bfloat16, _WS_DEV](h.run[0], words, cell, h.span, at, n, clip, adapt, cut, rate)
            elif piece.code == MEMBER_F16:
                _half_lamb_tensor[DType.float16, _WS_DEV](h.run[0], words, cell, h.span, at, n, clip, adapt, cut, rate)
            else:
                _half_lamb_tensor[DType.float32, _WS_DEV](h.run[0], words, cell, h.span, at, n, clip, adapt, cut, rate)
    half_params_down(h)
